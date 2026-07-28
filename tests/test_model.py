"""Correctness tests for the transformer.

These are the two properties that are easy to get wrong and hard to notice:
a decoder that peeks at the future will train beautifully and generate garbage,
and a KV cache with an off-by-one in the position offset produces text that only
degrades a few tokens in. Both are tested here by construction, not by eyeball.

Run with:  python -m pytest tests -q      (or just: python tests/test_model.py)
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpt.config import GPTConfig
from gpt.model import GPT, KVCache


def _tiny_model(seed: int = 0, **kw) -> GPT:
    torch.manual_seed(seed)
    cfg = GPTConfig(
        vocab_size=97, block_size=32, n_layer=3, n_head=4, n_embd=64, dropout=0.0, **kw
    )
    return GPT(cfg).eval()


def test_shapes_and_loss():
    m = _tiny_model()
    idx = torch.randint(0, 97, (2, 16))
    logits, loss = m(idx, targets=idx)
    assert logits.shape == (2, 16, 97)
    assert loss.item() > 0
    # A randomly initialised model should sit near ln(V) = uniform-guess loss.
    assert abs(loss.item() - torch.log(torch.tensor(97.0)).item()) < 1.0

    logits_only, none_loss = m(idx)
    assert logits_only.shape == (2, 1, 97), "inference path should only project last pos"
    assert none_loss is None
    print("ok  shapes and loss")


def test_causality():
    """Changing token t must not change the logits at any position < t.

    This is the real test of the mask. A model that leaks the future still gets
    the right shapes and a plausible loss -- it just cheats.
    """
    m = _tiny_model()
    idx = torch.randint(0, 97, (1, 16))
    logits_a, _ = m(idx, targets=idx)

    idx_b = idx.clone()
    t = 9
    idx_b[0, t] = (idx_b[0, t] + 41) % 97
    logits_b, _ = m(idx_b, targets=idx_b)

    past = (logits_a[:, :t] - logits_b[:, :t]).abs().max().item()
    future = (logits_a[:, t:] - logits_b[:, t:]).abs().max().item()
    assert past < 1e-6, f"information leaked backwards from position {t}: {past}"
    assert future > 1e-4, "changing a token should change its own/later logits"
    print(f"ok  causality (max past delta {past:.2e}, future delta {future:.2e})")


def test_kv_cache_matches_full_forward():
    """Incremental decoding with a cache == recomputing the whole prefix.

    Token by token, feed one id at a time through the cached path and compare
    against a full forward over the prefix. Any position-embedding offset error
    or stale cache slice shows up here as a growing divergence.
    """
    for impl in ("manual", "sdpa"):
        m = _tiny_model(attn_impl=impl)
        seq = torch.randint(0, 97, (2, 20))

        cache = KVCache(
            m.config.n_layer, 2, m.config.n_head, m.config.block_size, m.config.head_dim
        )
        worst = 0.0
        for t in range(seq.size(1)):
            cached_logits, _ = m(seq[:, t : t + 1], cache=cache)
            full_logits, _ = m(seq[:, : t + 1])
            worst = max(worst, (cached_logits - full_logits).abs().max().item())
        assert worst < 1e-4, f"[{impl}] cache diverges from full forward: {worst}"
        print(f"ok  kv-cache equivalence ({impl}, max |delta| = {worst:.2e})")


def test_prefill_then_decode():
    """A multi-token prefill followed by single-token steps must also match."""
    m = _tiny_model()
    seq = torch.randint(0, 97, (1, 24))
    cache = KVCache(m.config.n_layer, 1, m.config.n_head, m.config.block_size, m.config.head_dim)

    m(seq[:, :10], cache=cache)  # prefill 10 tokens at once
    for t in range(10, 24):
        cached_logits, _ = m(seq[:, t : t + 1], cache=cache)
        full_logits, _ = m(seq[:, : t + 1])
        d = (cached_logits - full_logits).abs().max().item()
        assert d < 1e-4, f"prefill+decode diverges at t={t}: {d}"
    print("ok  prefill + incremental decode")


def test_generation_identical_with_and_without_cache():
    """Same seed, same samples -- the cache is an optimisation, not a change."""
    m = _tiny_model()
    prompt = torch.randint(0, 97, (1, 5))

    torch.manual_seed(123)
    a = m.generate(prompt.clone(), max_new_tokens=15, temperature=0.8, top_k=20, use_cache=True)
    torch.manual_seed(123)
    b = m.generate(prompt.clone(), max_new_tokens=15, temperature=0.8, top_k=20, use_cache=False)
    assert torch.equal(a, b), f"cached and uncached generation differ:\n{a}\n{b}"
    print("ok  cached and uncached generation produce identical tokens")


def test_cache_memory_accounting():
    cfg = GPTConfig(vocab_size=97, block_size=64, n_layer=3, n_head=4, n_embd=64)
    cache = KVCache(cfg.n_layer, 2, cfg.n_head, cfg.block_size, cfg.head_dim)
    expected = 2 * 3 * 2 * 4 * 64 * 16 * 4  # 2(kv) L B nh T hd  x 4 bytes
    assert cache.memory_bytes() == expected
    assert cfg.kv_cache_bytes(batch_size=2) == expected
    assert cache.used_bytes() == 0
    cache.advance(10)
    assert cache.used_bytes() == expected * 10 // 64
    print(f"ok  cache memory accounting ({expected/2**20:.2f} MiB reserved)")


def test_param_count_matches_analytic():
    from gpt.config import MODEL_PRESETS

    for name, cfg in MODEL_PRESETS.items():
        m = GPT(cfg)
        assert m.num_params() == cfg.param_count()["TOTAL"], name
        print(f"ok  {name}: {m.num_params():,} params matches analytic count")


def test_weight_tying():
    m = _tiny_model()
    assert m.transformer.wte.weight.data_ptr() == m.lm_head.weight.data_ptr()
    print("ok  embedding and lm_head share storage")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    print("\nall model tests passed")
