"""A GPT-style decoder-only transformer, written for reading.

The whole model is:

    ids ──> token embedding  +  position embedding
        ──> N x [ LayerNorm -> causal self-attention -> (+) residual
                  LayerNorm -> MLP                   -> (+) residual ]
        ──> LayerNorm ──> linear to vocab ──> logits

Two implementation notes that matter more than they look:

* **Pre-LN.** The LayerNorm sits *inside* the residual branch (``x + attn(ln(x))``)
  rather than after it. That leaves an unnormalised "residual highway" running
  clean from the embeddings to the output, which is what makes deep transformers
  trainable without a warmup-heavy learning-rate schedule.

* **Causality.** A decoder must never look right. We enforce this with an
  additive ``-inf`` mask on the attention scores before the softmax. See
  ``tests/test_model.py::test_causality`` for a test that actually proves it by
  perturbing a future token and checking earlier logits do not move.

Attention, with shapes, for a batch of B sequences of length T:

    x        (B, T, C)                       C = n_embd
    q,k,v    (B, nh, T, hd)                  nh = n_head, hd = C // nh
    att      (B, nh, T, T)   = q @ k^T / sqrt(hd), then masked, then softmax
    y        (B, nh, T, hd)  = att @ v
    y        (B, T, C)       heads concatenated, then one output projection

The ``(B, nh, T, T)`` tensor is the reason attention is quadratic, and the KV
cache in this file is the reason generation does not have to be cubic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F

from .config import GPTConfig


# ---------------------------------------------------------------------------
# KV cache
# ---------------------------------------------------------------------------
class KVCache:
    """Pre-allocated key/value storage for incremental decoding.

    WHY IT EXISTS
    -------------
    Generating token ``t`` needs attention over keys/values for positions
    ``0..t``. Without a cache you re-run the whole prefix through every layer at
    every step, so producing ``n`` tokens costs ``O(n^2)`` projections and
    ``O(n^3)`` attention FLOPs in total. But the keys and values for position
    ``i`` depend only on tokens ``0..i`` -- and those tokens never change. So
    compute them once, keep them, and each new step only has to:

        1. project the *single* new token into q, k, v          (O(C^2))
        2. append its k, v to the cache
        3. attend the 1 query against t+1 cached keys           (O(t * C))

    Per-token work drops from "grows quadratically" to "grows linearly", and the
    constant factor drops too because the projections stop being redone.

    WHAT IT COSTS
    -------------
    Memory: ``2 * n_layer * batch * n_head * max_len * head_dim`` elements.
    That is the classic time/memory trade -- and at production scale the KV
    cache, not the weights, is usually what limits your batch size.

    Shape of each buffer: ``(B, n_head, max_len, head_dim)``. We allocate the
    full length up front and track how much is valid in ``self.pos``; growing a
    tensor by concatenation every step would quietly reallocate and copy the
    whole cache each time.
    """

    def __init__(
        self,
        n_layer: int,
        batch_size: int,
        n_head: int,
        max_len: int,
        head_dim: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.n_layer = n_layer
        self.max_len = max_len
        self.pos = 0  # number of valid timesteps currently stored
        shape = (batch_size, n_head, max_len, head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layer)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(n_layer)]

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Append this step's k/v for ``layer`` and return the full history.

        ``k``/``v`` are ``(B, nh, T_new, hd)``. Returns ``(B, nh, pos+T_new, hd)``.
        The write is an in-place slice assignment: no allocation, no copy of the
        existing cache.
        """
        t_new = k.size(2)
        end = self.pos + t_new
        assert end <= self.max_len, f"KV cache overflow: {end} > {self.max_len}"
        self.k[layer][:, :, self.pos : end] = k
        self.v[layer][:, :, self.pos : end] = v
        return self.k[layer][:, :, :end], self.v[layer][:, :, :end]

    def advance(self, t_new: int) -> None:
        """Bump the write pointer once, after *all* layers have written."""
        self.pos += t_new

    def reset(self) -> None:
        self.pos = 0

    def memory_bytes(self) -> int:
        per = self.k[0].numel() * self.k[0].element_size()
        return 2 * self.n_layer * per

    def used_bytes(self) -> int:
        """Bytes actually holding live data (as opposed to pre-allocated)."""
        b, nh, _, hd = self.k[0].shape
        return 2 * self.n_layer * b * nh * self.pos * hd * self.k[0].element_size()

    def __repr__(self) -> str:
        b, nh, T, hd = self.k[0].shape
        return (
            f"KVCache(layers={self.n_layer}, B={b}, heads={nh}, max_len={T}, "
            f"head_dim={hd}, pos={self.pos}, reserved={self.memory_bytes()/2**20:.2f}MiB)"
        )


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with optional KV caching."""

    def __init__(self, config: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.head_dim
        self.dropout_p = config.dropout
        self.impl = config.attn_impl

        # One fused matmul produces q, k and v: (C -> 3C), split afterwards.
        # Three separate Linears would be mathematically identical but slower.
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Lower-triangular mask, registered as a buffer so it moves with .to(device)
        # and is saved/loaded as non-learnable state.
        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("mask", mask.view(1, 1, config.block_size, config.block_size))

        self.last_attn: torch.Tensor | None = None  # populated when store_attn=True

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
        store_attn: bool = False,
    ) -> torch.Tensor:
        B, T, C = x.shape

        # (B, T, 3C) -> three (B, T, C)
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)

        # (B, T, C) -> (B, T, nh, hd) -> (B, nh, T, hd)
        # The transpose puts the head axis next to batch so every head is an
        # independent (T, hd) matrix as far as the matmul is concerned.
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        past_len = 0
        if cache is not None:
            past_len = cache.pos
            k, v = cache.update(self.layer_idx, k, v)  # k,v now cover 0..past_len+T

        if self.impl == "sdpa" and not store_attn:
            y = self._sdpa(q, k, v, T, past_len)
        else:
            y = self._manual(q, k, v, T, past_len, store_attn)

        # (B, nh, T, hd) -> (B, T, nh, hd) -> (B, T, C). contiguous() because
        # transpose only changes strides and view() needs a compact layout.
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.c_proj(y))

    def _manual(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        T: int,
        past_len: int,
        store_attn: bool,
    ) -> torch.Tensor:
        # scores: (B, nh, T, hd) @ (B, nh, hd, T_total) -> (B, nh, T, T_total)
        # The 1/sqrt(hd) keeps the dot products' variance ~1 so softmax does not
        # saturate into a one-hot at initialisation.
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))

        T_total = k.size(2)
        # Query at absolute position past_len+i may attend to keys 0..past_len+i.
        # With a cache and T == 1 this is the whole cache, so the mask is a no-op;
        # we still slice it so prefill (T > 1) is masked correctly.
        causal = self.mask[:, :, past_len : past_len + T, :T_total]
        att = att.masked_fill(causal == 0, float("-inf"))

        att = F.softmax(att, dim=-1)
        if store_attn:
            self.last_attn = att.detach()
        att = self.attn_dropout(att)

        # (B, nh, T, T_total) @ (B, nh, T_total, hd) -> (B, nh, T, hd)
        return att @ v

    def _sdpa(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, T: int, past_len: int
    ) -> torch.Tensor:
        # torch's fused kernel (FlashAttention where available) never materialises
        # the (T, T) score matrix, so memory is O(T) instead of O(T^2).
        # is_causal only does the right thing when query and key lengths match;
        # with a cache and T == 1 every key is legal, so no mask is needed at all.
        if past_len == 0:
            return F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout_p if self.training else 0.0, is_causal=True
            )
        if T == 1:
            return F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout_p if self.training else 0.0
            )
        attn_mask = self.mask[:, :, past_len : past_len + T, : k.size(2)].bool()
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout_p if self.training else 0.0
        )


class MLP(nn.Module):
    """Position-wise feed-forward: C -> 4C -> GELU -> C.

    The 4x expansion is pure convention from the original transformer paper, but
    it is where roughly two thirds of a GPT's parameters live. GELU rather than
    ReLU: it is smooth near zero, which empirically trains slightly better here.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(F.gelu(self.c_fc(x))))


class Block(nn.Module):
    """One transformer block: communicate (attention), then think (MLP)."""

    def __init__(self, config: GPTConfig, layer_idx: int) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, elementwise_affine=True, bias=config.bias)
        self.attn = CausalSelfAttention(config, layer_idx)
        self.ln_2 = nn.LayerNorm(config.n_embd, elementwise_affine=True, bias=config.bias)
        self.mlp = MLP(config)

    def forward(
        self, x: torch.Tensor, cache: KVCache | None = None, store_attn: bool = False
    ) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x), cache=cache, store_attn=store_attn)
        x = x + self.mlp(self.ln_2(x))
        return x


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------
@dataclass
class GenerationStats:
    per_token_seconds: list[float]
    total_seconds: float
    used_cache: bool
    prompt_tokens: int
    generated_tokens: int
    peak_cache_bytes: int = 0

    @property
    def tokens_per_second(self) -> float:
        return self.generated_tokens / self.total_seconds if self.total_seconds else 0.0


class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),  # token embedding
                wpe=nn.Embedding(config.block_size, config.n_embd),  # position embedding
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd, bias=config.bias),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        if config.tie_weights:
            # Weight tying: the same matrix maps id -> vector and vector -> logits.
            # Saves V*C parameters (3.1M of our 12M!) and acts as a regulariser,
            # since a token's input and output representations must agree.
            self.transformer.wte.weight = self.lm_head.weight

        self.apply(self._init_weights)
        # Scaled init for the residual projections. Each block *adds* to the
        # residual stream, so without this the stream's variance grows with depth.
        # GPT-2's fix: shrink the projections that write into it by 1/sqrt(2L).
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------ bookkeeping
    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.transformer.wpe.weight.numel()
            if not self.config.tie_weights:
                n -= self.transformer.wte.weight.numel()
        return n

    def flops_per_token(self) -> float:
        """Rough forward+backward FLOPs per token (the 6N + attention rule)."""
        cfg = self.config
        n = self.num_params(non_embedding=True)
        return 6 * n + 12 * cfg.n_layer * cfg.n_head * cfg.head_dim * cfg.block_size

    # ---------------------------------------------------------------- forward
    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: KVCache | None = None,
        store_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """``idx`` is (B, T) of token ids. Returns ``(logits, loss)``.

        With a ``cache``, ``idx`` holds only the *new* tokens and positions are
        offset by ``cache.pos`` -- getting that offset wrong is the single most
        common KV-cache bug, and it shows up as text that degenerates a few
        tokens in rather than as a crash.
        """
        device = idx.device
        B, T = idx.shape
        past_len = cache.pos if cache is not None else 0
        assert past_len + T <= self.config.block_size, (
            f"sequence of length {past_len + T} exceeds block_size {self.config.block_size}"
        )

        pos = torch.arange(past_len, past_len + T, dtype=torch.long, device=device)

        tok_emb = self.transformer.wte(idx)  # (B, T, C)
        pos_emb = self.transformer.wpe(pos)  # (T, C), broadcast over batch
        x = self.transformer.drop(tok_emb + pos_emb)

        for block in self.transformer.h:
            x = block(x, cache=cache, store_attn=store_attn)
        x = self.transformer.ln_f(x)

        if cache is not None:
            # All layers have consumed the old pos; now make the new tokens visible.
            cache.advance(T)

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1
            )
        else:
            # Inference shortcut: only the last position can produce the next
            # token, so skip the (T-1) wasted V-way projections.
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        return logits, loss

    # -------------------------------------------------------------- sampling
    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        use_cache: bool = True,
        return_stats: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, GenerationStats]:
        """Autoregressive sampling.

        ``use_cache=False`` is the honest baseline: it re-runs the full prefix
        through the network at every step, exactly as a naive implementation
        would. Both paths are numerically identical (see
        ``tests/test_model.py::test_kv_cache_matches_full_forward``); only the
        cost differs. That is what ``bench/kv_cache_bench.py`` measures.
        """
        import time

        was_training = self.training
        self.eval()
        device = idx.device
        cache = None
        per_token: list[float] = []
        peak_bytes = 0

        n_prompt = idx.size(1)
        t_start = time.perf_counter()

        if use_cache:
            cache = KVCache(
                n_layer=self.config.n_layer,
                batch_size=idx.size(0),
                n_head=self.config.n_head,
                max_len=self.config.block_size,
                head_dim=self.config.head_dim,
                device=device,
                dtype=next(self.parameters()).dtype,
            )
            # "Prefill": push the whole prompt through once to populate the cache.
            # This step is O(T^2) like any training forward pass -- the win is
            # that it happens once instead of once per generated token.
            t0 = time.perf_counter()
            logits, _ = self(idx[:, -self.config.block_size :], cache=cache)
            next_id = self._sample_from(logits, temperature, top_k)
            idx = torch.cat((idx, next_id), dim=1)
            per_token.append(time.perf_counter() - t0)
            peak_bytes = cache.used_bytes()
            remaining = max_new_tokens - 1
        else:
            remaining = max_new_tokens

        for _ in range(remaining):
            t0 = time.perf_counter()
            if use_cache:
                if cache.pos >= self.config.block_size:
                    break  # context full; a real system would evict or slide here
                logits, _ = self(idx[:, -1:], cache=cache)
                peak_bytes = cache.used_bytes()
            else:
                # No cache: every single step recomputes attention over the
                # entire context from scratch. This is the O(n^2) baseline.
                logits, _ = self(idx[:, -self.config.block_size :])
            next_id = self._sample_from(logits, temperature, top_k)
            idx = torch.cat((idx, next_id), dim=1)
            per_token.append(time.perf_counter() - t0)
        total = time.perf_counter() - t_start

        if was_training:
            self.train()
        if not return_stats:
            return idx
        stats = GenerationStats(
            per_token_seconds=per_token,
            total_seconds=total,
            used_cache=use_cache,
            prompt_tokens=n_prompt,
            generated_tokens=len(per_token),
            peak_cache_bytes=peak_bytes,
        )
        return idx, stats

    @staticmethod
    def _sample_from(logits: torch.Tensor, temperature: float, top_k: int | None) -> torch.Tensor:
        logits = logits[:, -1, :]  # (B, V)
        if temperature <= 0:  # greedy
            return logits.argmax(dim=-1, keepdim=True)
        logits = logits / temperature
        if top_k is not None:
            # Keep only the k most likely tokens; everything else gets -inf so
            # the softmax can never sample it. Cheap guard against the long tail.
            k = min(top_k, logits.size(-1))
            thresh = torch.topk(logits, k, dim=-1).values[:, [-1]]
            logits = logits.masked_fill(logits < thresh, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    # ------------------------------------------------------------- optimiser
    def configure_optimizers(
        self, weight_decay: float, learning_rate: float, betas: tuple[float, float]
    ) -> torch.optim.Optimizer:
        """AdamW with decay on matrices only.

        Weight decay on a LayerNorm gain or a bias is not regularisation, it is
        just a pull toward a worse point -- those parameters have no scale
        redundancy to shrink. Rule of thumb: decay tensors with >= 2 dims.
        """
        decay, no_decay = [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            (decay if p.dim() >= 2 else no_decay).append(p)
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=learning_rate, betas=betas)

    # ------------------------------------------------------------- utilities
    @torch.no_grad()
    def attention_maps(self, idx: torch.Tensor) -> list[torch.Tensor]:
        """Run a forward pass and return each layer's ``(B, nh, T, T)`` attention."""
        self.eval()
        self(idx, store_attn=True)
        return [blk.attn.last_attn for blk in self.transformer.h]
