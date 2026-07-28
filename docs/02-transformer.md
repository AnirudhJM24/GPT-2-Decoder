# 2. The transformer, one tensor at a time

> Code: [`gpt/model.py`](../gpt/model.py) · Tests: [`tests/test_model.py`](../tests/test_model.py)

The whole model, top to bottom:

```
ids (B, T)
  └─ token embedding  wte[ids]        (B, T, C)
  └─ position embedding  wpe[0..T]    (T, C)  broadcast and added
  └─ dropout
  ├─ block 0 ┐
  ├─ block 1 │  x = x + attn(ln_1(x))
  ├─ ...     │  x = x + mlp(ln_2(x))
  ├─ block N ┘
  └─ final LayerNorm
  └─ lm_head  (C -> vocab_size)       (B, T, V) logits
```

`B` = batch, `T` = sequence length, `C` = `n_embd`. That is the entire
architecture. Everything below is why each piece is shaped the way it is.

## Attention, with shapes

```python
q, k, v = c_attn(x).split(C, dim=2)          # (B, T, C) each, from one fused matmul
q = q.view(B, T, nh, hd).transpose(1, 2)     # (B, nh, T, hd)

att = (q @ k.transpose(-2, -1)) / sqrt(hd)   # (B, nh, T, T)   <- the quadratic part
att = att.masked_fill(causal == 0, -inf)     # a token may not look right
att = softmax(att, dim=-1)                   # each row sums to 1
y   = att @ v                                # (B, nh, T, hd)

y = y.transpose(1, 2).contiguous().view(B, T, C)   # heads back together
y = c_proj(y)
```

Six things in that block are worth knowing:

**One fused `c_attn`.** Q, K and V come from a single `C -> 3C` matmul, then a
split. Three separate `nn.Linear` layers would be mathematically identical and
measurably slower — one big GEMM beats three small ones on every accelerator.

**The transpose to `(B, nh, T, hd)`.** Putting the head axis next to batch makes
every head an independent `(T, hd)` matrix as far as the matmul is concerned.
Multi-head attention is not a loop over heads; it is one batched matmul.

**`/ sqrt(hd)`.** For random q and k with unit variance, the dot product over
`hd` dimensions has variance `hd`. Feed variance-64 logits into a softmax and it
saturates into a near-one-hot at initialisation, gradients vanish, and the model
never starts learning. Dividing by `sqrt(hd)` restores unit variance.

**The mask.** Additive `-inf` before the softmax, which becomes exactly zero
after it. This is the only thing making the model a *decoder*.

**`.contiguous()` before `.view()`.** `transpose` changes strides, not memory
layout; `view` requires a compact one. Forget this and you get a runtime error —
which is the good outcome, because the alternative (`reshape`, which silently
copies) hides the cost.

**`c_proj`.** After concatenating heads you need one more projection to let them
mix. Without it the heads never talk to each other.

### Proving causality rather than assuming it

A decoder that peeks at the future trains beautifully and generates nonsense —
the shapes are right and the loss looks great, it is just cheating. So test it
directly: change token `t`, and check that no logit at any position `< t` moves.

```python
def test_causality():
    logits_a, _ = m(idx, targets=idx)
    idx_b = idx.clone(); idx_b[0, 9] = (idx_b[0, 9] + 41) % 97
    logits_b, _ = m(idx_b, targets=idx_b)
    assert (logits_a[:, :9] - logits_b[:, :9]).abs().max() < 1e-6   # nothing leaked
    assert (logits_a[:, 9:] - logits_b[:, 9:]).abs().max() > 1e-4   # and it did change the rest
```

Measured: max past-position delta `0.00e+00`, future delta `8.23e-01`. Exact zero,
not merely small.

Here is the same fact as a picture — the blank upper-right triangle *is* the mask:

![Attention maps](../plots/13-attention-maps.png)

## Pre-LN, and why it is not a detail

```python
x = x + attn(ln_1(x))     # pre-LN  (this repo, GPT-2, everything modern)
x = ln_1(x + attn(x))     # post-LN (the original 2017 paper)
```

With pre-LN, the residual stream runs from the embeddings to the output with
nothing on it — every block reads a normalised copy and adds a correction. That
clean path is why gradients reach layer 0 in a deep network, and why you can
train without the elaborate warmup schedules post-LN models needed.

Related: **scaled residual init**. Each block *adds* to the residual stream, so
after `L` blocks its variance has grown by roughly `L`. GPT-2's fix, which this
repo copies, is to shrink every projection that writes into the stream by
`1/sqrt(2L)` at initialisation:

```python
if name.endswith("c_proj.weight"):
    nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))
```

## Where the parameters actually are

```
token_embedding      3,145,728  ( 3.15M)     8192 x 384
position_embedding      98,304  ( 0.10M)      256 x 384
blocks (5x)          8,872,320  ( 8.87M)
final_layernorm            768  ( 0.00M)
lm_head                      0  ( 0.00M)     tied to wte -- free
TOTAL               12,117,120  (12.12M)
```

Run `python -m gpt.config` to print this for any preset. Two observations:

**Weight tying saves 3.1M parameters** — a quarter of the model. `lm_head` and
`wte` share one matrix, so mapping id → vector and vector → logits are transposes
of each other. Beyond the saving it acts as a regulariser: a token's input and
output representations are forced to agree.

**Two thirds of each block is the MLP**, not attention. The `4x` expansion
(`C -> 4C -> C`) is where the parameters live; attention is where the *time*
goes. They are different bottlenecks, and conflating them leads to optimising the
wrong one.

## Things worth trying

- Delete the `masked_fill` line and retrain the demo. Loss will collapse toward
  zero — the model has learned to read the answer. Then sample from it.
- Set `bias=False` and compare. Modern LLMs drop biases entirely; you lose ~0.1%
  of parameters and typically nothing else.
- Swap `attn_impl="sdpa"` and re-run `tests/test_model.py`. Both paths are tested
  against each other; the fused kernel never materialises the `(T, T)` matrix.

---

Next: [3. The KV cache](03-kv-cache.md)
