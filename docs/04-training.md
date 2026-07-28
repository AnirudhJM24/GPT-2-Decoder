# 4. Training, and what perplexity means

> Code: [`gpt/train.py`](../gpt/train.py), [`gpt/data.py`](../gpt/data.py)

## The data pipeline

```
raw text  ->  BPE  ->  one flat uint16 array on disk  ->  np.memmap  ->  batches
```

**Flat, not per-document.** Pretraining does not care about document boundaries;
it wants a continuous stream to cut random windows from. A batch is then just
`ix = random ints; x = arr[ix:ix+T]` — no padding, no ragged tensors, no
per-example bookkeeping.

**uint16.** The vocabulary is 8192, which fits in 16 bits. 40 MB of text becomes
12.4M tokens = 24 MB on disk instead of 99 MB as int64.

**`np.memmap`.** The array is never loaded into RAM. The OS pages in only the
windows actually touched, so this exact code runs unchanged on a 100 GB corpus.

**The validation split is a contiguous tail, not a random subset of windows.**
Random windows overlap between train and val — a val window starting at token
`i+3` shares 253 of its 256 tokens with a train window starting at `i`. Your
validation perplexity would then be measuring memorisation and reporting it as
generalisation.

`y` is `x` shifted by one, so a single `(B, T)` batch supplies `B*T` training
signals rather than `B`. That density is why next-token prediction is such an
efficient objective.

## The five things that actually matter

**AdamW, decay on matrices only.**

```python
(decay if p.dim() >= 2 else no_decay).append(p)
```

Weight decay on a LayerNorm gain or a bias is not regularisation — those
parameters have no scale redundancy to shrink, so you are just pulling them
toward a worse point. Decay tensors with ≥ 2 dimensions; leave the rest alone.

**Warmup, then cosine decay.** Adam's second-moment estimate is meaningless for
the first few dozen steps, and taking full-size steps on a meaningless
denominator is how you get a loss spike you never recover from. Warm up linearly,
then decay on a cosine so the model settles into a minimum rather than bouncing
around it.

![LR schedule](../plots/12-lr-schedule.png)

Note that this is drawn as two stacked panels sharing an x-axis, not as one plot
with two y-scales. A dual-axis chart lets you manufacture any apparent
correlation you like by choosing the scales.

**Gradient clipping at global norm 1.0.** One unlucky batch can produce a huge
gradient. Clipping the *global* norm bounds the step size without changing its
direction — the cheapest stability insurance available.

**Gradient accumulation.** Run several forward/backward passes before stepping.
Mathematically identical to a batch `grad_accum_steps` times larger, but only one
micro-batch of activations is ever live. This is how you get a large effective
batch on small hardware.

```python
loss = loss / cfg.grad_accum_steps   # so the accumulated sum is a mean
```

**`model.eval()` during evaluation.** Leaving dropout on inflates validation loss
and makes the model look worse than it is. And average over many batches —
single-batch loss is far too noisy to make decisions on.

## Perplexity, demystified

```
perplexity = exp(cross_entropy_loss)
```

That is the entire definition. The interpretation: **the effective number of
tokens the model is choosing between at each step.**

- Perplexity 8192 = the vocabulary size = the model has learned nothing.
- Perplexity 24 = at each position the model has narrowed 8192 possibilities down
  to being genuinely torn between about 24.

![Perplexity](../plots/11-perplexity.png)

![Training loss](../plots/10-training-loss.png)

Two caveats that make published perplexity numbers less comparable than they look:

1. **Perplexity depends on the tokenizer.** Per-token perplexity with an 8K
   vocabulary is not comparable to per-token perplexity with a 50K vocabulary,
   because the tokens mean different amounts of text. Bits-per-byte is the
   comparable metric.
2. **Perplexity depends on the corpus.** Public-domain 19th-century prose is
   more predictable than web text. A number is only meaningful against a stated
   dataset and split.

## Reading the loss curve

- **Both curves high and flat** → underfitting. Model too small, LR too low, or
  not trained long enough.
- **Train falling, val turning up** → overfitting. You have exhausted the data;
  add more, add dropout, or stop.
- **Both falling together** → still learning. Keep going.
- **A sudden spike** → LR too high, or a bad batch got through the clip.

## Scale, honestly

The Chinchilla result says a compute-optimal model trains on roughly **20 tokens
per parameter**. For 12M parameters that is ~240M tokens. This corpus is 12.4M
tokens, so a full pass is 1/20th of compute-optimal — meaning multiple epochs,
and eventually the val curve turning up rather than the loss continuing to fall.

That is the genuine constraint of the setup, and it is worth understanding rather
than papering over: at this size, **more data would help more than more steps.**
The run in this repo is CPU-only, and the README states exactly what it reached
and in how long. If you have a GPU, `--device cuda --compile` with a larger
`--batch-size` is roughly two orders of magnitude faster, and the same script
gets meaningfully further.

## Things worth trying

- Set `warmup_iters=0` and watch the first 50 steps.
- Turn off gradient clipping (`--grad-clip 0`) and look for spikes.
- Train the `demo` preset on tinyshakespeare (a few minutes on a CPU), then
  sample from it. Even a 1.9M model produces recognisable pseudo-Shakespeare.
- Compare `dropout=0.0` vs `0.1` for the same iteration count — with a small
  corpus and multiple epochs the difference in the val curve is visible.

---

Back to the [README](../README.md).
