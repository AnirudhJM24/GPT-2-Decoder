# GPT-2 Decoder

A GPT-style decoder-only transformer built from scratch — **byte-pair encoding
tokenizer, multi-head causal self-attention, learned positional embeddings,
pre-LN blocks, full training loop, and a KV cache** — written to be read and run,
not just cloned.

Every number and figure in this repository was produced by the code in this
repository. Nothing is copied from a paper, and nothing is illustrative.

```bash
pip install -r requirements.txt
make test     # correctness tests -- 30 seconds, no data needed
make demo     # train a small model end-to-end and sample from it
```

---

## What's here

| | |
|---|---|
| [`gpt/tokenizer.py`](gpt/tokenizer.py) | Byte-level BPE from scratch. GPT-2 regex pre-tokenisation, incremental merge index, lazy heap. Trains an 8K vocab on 40 MB in **14 s**. |
| [`gpt/model.py`](gpt/model.py) | The transformer. Causal MHA written out as plain tensor math (plus a fused-kernel path), learned positional embeddings, pre-LN blocks, weight tying, and `KVCache`. |
| [`gpt/data.py`](gpt/data.py) | Downloads a 40 MB public-domain corpus, tokenises it to a `uint16` memmap, cuts random windows. |
| [`gpt/train.py`](gpt/train.py) | AdamW, cosine LR with warmup, gradient accumulation and clipping, held-out eval, checkpointing. |
| [`bench/`](bench/) | The benchmarks and every figure below. |
| [`tests/`](tests/) | Proofs that causality holds and that the KV cache changes speed and nothing else. |
| [`docs/`](docs/) | Four essays working through the whole thing. |

**Read the docs in order:**
[1. The tokenizer](docs/01-tokenizer.md) ·
[2. The transformer](docs/02-transformer.md) ·
[3. The KV cache](docs/03-kv-cache.md) ·
[4. Training](docs/04-training.md)

---

## The model

```
$ python -m gpt.config

preset: gpt-12m
  token_embedding        3,145,728  ( 3.15M)     8192 x 384, tied to the output head
  position_embedding        98,304  ( 0.10M)      256 x 384
  blocks (5x)            8,872,320  ( 8.87M)     5 layers, 6 heads, head_dim 64
  final_layernorm              768  ( 0.00M)
  lm_head                        0  ( 0.00M)     free -- shares weights with wte
  TOTAL                 12,117,120  (12.12M)
```

`GPTConfig.param_count()` derives that table analytically from the config, and
[a test](tests/test_model.py) asserts it matches `sum(p.numel())` exactly. Being
able to predict a transformer's parameter count by hand is the fastest way to
stop treating it as a black box.

---

## The KV cache

This is the part worth reading closely. Full write-up:
**[docs/03-kv-cache.md](docs/03-kv-cache.md)**.

Generating token `t` needs attention over positions `0..t`. Without a cache,
every step re-encodes the entire prefix through every layer — but tokens `0..t-1`
have not changed, so their keys and values are bit-identical to what you computed
last step and discarded. Cache them, and each step projects one token and attends
it against the stored history.

### Per-token latency stops growing with context

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/01-per-token-latency-dark.png">
  <img src="plots/01-per-token-latency.png" alt="Per-token latency: flat with a KV cache, linear without one">
</picture>

**+5.48 ms per 100 tokens of context without a cache. +0.127 ms with one** — 43x
shallower, effectively flat. At full 256-token context, the *same token* costs
15.1 ms vs 2.0 ms.

### Total time goes from quadratic to linear

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/02-cumulative-time-dark.png">
  <img src="plots/02-cumulative-time.png" alt="Cumulative generation time: linear with a cache, quadratic without">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/08-time-decomposition-dark.png">
  <img src="plots/08-time-decomposition.png" alt="78% of the uncached run is recomputation">
</picture>

Both bars do identical useful work. **78% of the uncached run is recomputing keys
and values it already had.**

### The speedup grows with generation length

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/03-speedup-dark.png">
  <img src="plots/03-speedup.png" alt="Speedup rises from 1.65x at 16 tokens to 3.50x at 200">
</picture>

| tokens generated | KV cache | no cache | speedup |
|---|---|---|---|
| 16 | 41 ms | 68 ms | 1.65x |
| 32 | 84 ms | 138 ms | 1.64x |
| 64 | 181 ms | 349 ms | 1.93x |
| 128 | 339 ms | 917 ms | 2.71x |
| 200 | 537 ms | 1878 ms | **3.50x** |

A single speedup number is meaningless without a length attached, because the
work being skipped grows with context. Depth amplifies it too — every layer has
its own cache to not-recompute:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/07-speedup-heatmap-dark.png">
  <img src="plots/07-speedup-heatmap.png" alt="Speedup across model depth and context length, 1.7x to 5.3x">
</picture>

### It matches a hand-derived cost model — and where it doesn't is the interesting part

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/06-flops-vs-measured-dark.png">
  <img src="plots/06-flops-vs-measured.png" alt="Measured wall-clock against predicted FLOPs">
</picture>

The cached curve tracks its FLOP prediction almost exactly. The uncached one
beats its own prediction, because **FLOPs are not time**: re-encoding 200 tokens
is one big matmul the hardware handles well, while decoding one token is a skinny
matrix-vector product that leaves most of the machine idle. Any cost model built
from FLOPs alone misleads you in exactly this direction.

### What it costs: memory, per sequence

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/09-memory-crossover-dark.png">
  <img src="plots/09-memory-crossover.png" alt="At batch 13 the KV cache exceeds the size of the model weights">
</picture>

```
KV cache bytes = 2 x n_layer x batch x n_head x seq_len x head_dim x dtype_bytes
```

Weights are paid once; the cache is paid per sequence. **At batch 13 the cache
costs more than the entire model.** That single line of arithmetic is what
multi-query attention, PagedAttention, quantised caches and sliding windows all
exist to attack.

The payoff for spending it is batching — 5.0x total throughput from batch 1 → 16:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/05-batch-throughput-dark.png">
  <img src="plots/05-batch-throughput.png" alt="Throughput vs batch size">
</picture>

### It is the same computation

An optimisation that changes the output is a bug. Two tests hold this down, and
they are the reason to trust every number above:

```
$ python tests/test_model.py
ok  causality (max past delta 0.00e+00, future delta 8.23e-01)
ok  kv-cache equivalence (manual, max |delta| = 1.64e-07)
ok  kv-cache equivalence (sdpa,   max |delta| = 2.38e-07)
ok  cached and uncached generation produce identical tokens
ok  prefill + incremental decode
```

`test_causality` perturbs token `t` and asserts no logit at any earlier position
moves — exact zero, not merely small. `test_kv_cache_matches_full_forward` feeds
tokens one at a time through the cached path and compares against a full
recompute at every step.

---

## Inside the model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/13-attention-maps-dark.png">
  <img src="plots/13-attention-maps.png" alt="Attention maps, lower-triangular by construction">
</picture>

The blank upper-right triangle in every panel *is* the causal mask. Heads
specialise in how far back they look, which is why you cannot simply truncate the
KV cache uniformly:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/14-attention-distance-dark.png">
  <img src="plots/14-attention-distance.png" alt="Mean look-back distance per head, by layer">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="plots/15-tokenizer-lengths-dark.png">
  <img src="plots/15-tokenizer-lengths.png" alt="Distribution of BPE token lengths in bytes">
</picture>

---

## Running it

```bash
make setup                      # pip install -r requirements.txt
make test                       # correctness tests, ~30s, no data needed
make demo                       # tinyshakespeare end-to-end, a few minutes on a CPU

make data                       # download 40MB corpus + train the 8K BPE (~1 min)
make train                      # train the 12M model
make sample                     # generate text
make bench                      # re-run all benchmarks and redraw every figure
make plots                      # redraw figures from saved results, no re-timing
```

Useful one-offs:

```bash
python -m gpt.config                                  # parameter breakdown for every preset
python -m gpt.tokenizer inspect --text "hello 🎉"      # see how text gets split
python -m gpt.sample --compare                        # both code paths, same seed, same output
python -m bench.kv_cache_bench --preset gpt-44m       # bench a deeper model
```

Presets: `demo` (1.9M, laptop CPU), `gpt-12m` (12.1M, the one benchmarked here),
`gpt-44m` (45.0M, wants a GPU).

---

## Charts

The figures follow a few rules that are worth stealing:

- **One y-axis, never two.** A dual-axis chart lets you manufacture any apparent
  correlation by choosing the scales. Where two measures had to appear together
  ([the LR schedule](plots/12-lr-schedule.png)) they are stacked panels sharing an
  x-axis instead.
- **Colour is never the only channel.** Every series is directly labelled as well
  as legended. The palette is validated for colour-vision deficiency — ΔE ≥ 9
  under deuteranopia, ≥ 20 under normal vision, in both light and dark modes.
- **Ordered quantities get one hue, light → dark.** Never a rainbow.
- **Every figure renders in light and dark** ([`gpt/viz.py`](gpt/viz.py)), which
  is why they follow this page's theme.

---

## Reading order

If you are here to learn the material rather than to run it:

1. **[The tokenizer](docs/01-tokenizer.md)** — why BPE, why the regex matters,
   and the one trick that makes training it fast enough.
2. **[The transformer](docs/02-transformer.md)** — attention with every shape
   annotated, why `/sqrt(head_dim)` exists, pre-LN vs post-LN, and where the
   parameters actually sit.
3. **[The KV cache](docs/03-kv-cache.md)** — the asymptotics, the two bugs that
   do not crash, the measurements, and the memory trade.
4. **[Training](docs/04-training.md)** — the five things that matter, what
   perplexity actually means, and how to read a loss curve.

Each ends with a *Things worth trying* section — deliberately breaking the code
in specific ways and watching what happens. Deleting the causal mask and sampling
from the result teaches more than reading about it does.

---

## Acknowledgements

The architecture follows Radford et al., *Language Models are Unsupervised
Multitask Learners* (GPT-2, 2019) and Vaswani et al., *Attention Is All You Need*
(2017). BPE for NLP is Sennrich et al. (2015); byte-level BPE is GPT-2's
contribution. Corpus: [Project Gutenberg](https://www.gutenberg.org/).
The structure owes an obvious debt to Andrej Karpathy's nanoGPT and minBPE.
