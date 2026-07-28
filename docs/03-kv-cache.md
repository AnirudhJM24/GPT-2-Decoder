# 3. The KV cache

> Code: [`gpt/model.py`](../gpt/model.py) (class `KVCache`) · Benchmarks: [`bench/kv_cache_bench.py`](../bench/kv_cache_bench.py)

Every number and figure on this page came from
`python -m bench.kv_cache_bench --preset gpt-12m`, timing the 12M-parameter model
on 4 CPU threads. Raw data: [`plots/kv_cache_results.json`](../plots/kv_cache_results.json).

## The problem

Training is parallel over time: you feed a `(B, T)` batch, every position gets a
prediction, one forward pass. Generation is not. Token `t+1` depends on token
`t`, so you are forced into a sequential loop.

The naive loop looks harmless:

```python
for _ in range(n):
    logits, _ = model(idx)        # <- feeds the WHOLE sequence, every time
    idx = torch.cat([idx, sample(logits)], dim=1)
```

Step `t` re-encodes all `t` tokens through all `L` layers. But tokens `0..t-1`
have not changed since the last step. Their keys and values are bit-identical to
what you computed a moment ago and threw away. Generating `n` tokens does
`O(n^2)` projection work and `O(n^3)` attention work, and nearly all of it is
recomputation of things you already knew.

## The fix

Keys and values for position `i` depend only on tokens `0..i`. Those are frozen
once produced. So keep them:

```python
class KVCache:
    def __init__(self, n_layer, batch_size, n_head, max_len, head_dim, ...):
        shape = (batch_size, n_head, max_len, head_dim)
        self.k = [torch.zeros(shape, ...) for _ in range(n_layer)]
        self.v = [torch.zeros(shape, ...) for _ in range(n_layer)]
        self.pos = 0

    def update(self, layer, k, v):
        end = self.pos + k.size(2)
        self.k[layer][:, :, self.pos:end] = k     # in-place slice write
        self.v[layer][:, :, self.pos:end] = v
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]
```

Each step now:

1. projects **one** token into q, k, v — `O(C^2)`, independent of context
2. writes its k, v into the cache at `pos`
3. attends that single query against `pos+1` cached keys — `O(pos * C)`

**Pre-allocate `max_len` and track `pos`.** The tempting version is
`self.k = torch.cat([self.k, k], dim=2)`, which reallocates and copies the entire
cache on every single token. Pre-allocation turns the write into a strided
memcpy of one slice.

**Advance `pos` once, after all layers.** Every layer must see the same "before"
state, so `cache.advance(T)` is called by `GPT.forward` after the block loop, not
by each layer. Getting this wrong is the classic KV-cache bug, and it does not
crash — it produces text that degrades a few tokens in.

## The other half of the bug surface: positions

With a cache, `idx` holds only the new token, but its position embedding must
still reflect its *absolute* position:

```python
past_len = cache.pos if cache is not None else 0
pos = torch.arange(past_len, past_len + T, device=device)   # not arange(T)
```

And the causal mask has to be sliced to match — query at absolute position
`past_len + i` may attend to keys `0..past_len + i`:

```python
causal = self.mask[:, :, past_len : past_len + T, :T_total]
```

## Proving it is the same computation

Speed is worthless if the output changed. Two tests hold this down:

```python
def test_kv_cache_matches_full_forward():
    for t in range(seq.size(1)):
        cached_logits, _ = m(seq[:, t:t+1], cache=cache)   # incremental
        full_logits, _   = m(seq[:, :t+1])                 # recompute everything
        assert (cached_logits - full_logits).abs().max() < 1e-4
```

Measured max divergence: **1.64e-07** (manual attention), **2.38e-07** (fused
SDPA) — pure float32 accumulation-order noise. And end to end, from the same
random seed, both paths emit *identical token ids*:

```
$ python -m gpt.sample --ckpt runs/gpt-12m/ckpt.pt --compare
KV cache :    536.7 ms
no cache :   1877.5 ms
speedup  :     3.50x
identical output: YES
```

## What it buys

### Per-token latency stops growing

![Per-token latency](../plots/01-per-token-latency.png)

Without a cache, each token costs **+5.48 ms per 100 tokens of context** — a
straight line, exactly as the asymptotics predict. With a cache: **+0.127 ms per
100 tokens**, essentially flat over this range, and 43x shallower.

At full 256-token context the gap is 15.1 ms vs 2.0 ms for the *same token*.

This matters for more than throughput. Flat per-token latency is what makes
streaming output feel steady instead of gradually seizing up.

### Total time goes from quadratic to linear

![Cumulative time](../plots/02-cumulative-time.png)

The shaded region is recomputation and nothing else. Both curves do identical
useful work:

![Time decomposition](../plots/08-time-decomposition.png)

**78% of the uncached run is recomputing keys and values it already had.**

### The longer you generate, the more you win

![Speedup](../plots/03-speedup.png)

| tokens | cached | uncached | speedup |
|---|---|---|---|
| 16 | 41 ms | 68 ms | 1.65x |
| 32 | 84 ms | 138 ms | 1.64x |
| 64 | 181 ms | 349 ms | 1.93x |
| 128 | 339 ms | 917 ms | 2.71x |
| 200 | 537 ms | 1878 ms | **3.50x** |

The speedup is not a constant, and quoting one without a length is meaningless.
It grows with context because the work being *skipped* grows with context. At 16
tokens the cache barely pays for itself; at 200 it is 3.5x; at a real model's
4K–128K context the same argument gives factors in the hundreds. There is no
setting where a production system generates without one.

Depth amplifies it too — every layer has its own cache to not-recompute:

![Speedup heatmap](../plots/07-speedup-heatmap.png)

### It matches the theory

![Theory vs stopwatch](../plots/06-flops-vs-measured.png)

The analytic FLOP count in `analytic_flops()` is derived by hand from the layer
shapes and drawn against the stopwatch. The cached curve tracks its prediction
almost exactly.

The uncached curve does *not* — measured time grows more slowly than measured
FLOPs. That gap is the most instructive thing on the page: **FLOPs are not
time.** Re-encoding 200 tokens is one big matmul the CPU can parallelise and
stream efficiently; decoding one token is a skinny matrix-vector product that
leaves most of the machine idle. The uncached path wastes work but uses the
hardware well, so its real-world penalty is *smaller* than its FLOP count
suggests. Any cost model you build from FLOPs alone will mislead you in exactly
this direction.

## What it costs

```
KV cache bytes = 2 (K and V) x n_layer x batch x n_head x seq_len x head_dim x dtype_bytes
```

![Cache memory](../plots/04-cache-memory.png)

Linear in context and linear in batch. For gpt-12m at full context that is 3.75
MiB per sequence — trivial. But it is *per sequence*, while the weights are paid
once:

![Memory crossover](../plots/09-memory-crossover.png)

**At batch 13 the cache costs more than the entire model.** This is the fact that
shapes production inference: past the crossover, what fills your accelerator is
concurrency, not parameters. Everything you may have read about
multi-query/grouped-query attention, PagedAttention, quantised caches, and
sliding windows is an attack on this one line of arithmetic.

The payoff for spending that memory is batching:

![Batch throughput](../plots/05-batch-throughput.png)

5.0x total throughput from batch 1 → 16, at the cost of each individual sequence
slowing from 373 to 116 tok/s. Latency for throughput, and the cache is what
makes the trade available.

## Things worth trying

- `python -m gpt.sample --compare` — same seed, both paths, identical text.
- Delete the `cache.advance(T)` call in `GPT.forward`. Nothing crashes. Sample
  from it and watch the text fall apart a few tokens in. This is what a
  position bug looks like, and why the equivalence test exists.
- Change `KVCache` to use `torch.cat` instead of pre-allocated slice writes, then
  re-run the benchmark. The asymptotics survive; the constant gets noticeably
  worse.
- Try `--preset gpt-44m`: deeper model, longer context, larger speedup.

---

Next: [4. Training](04-training.md)
