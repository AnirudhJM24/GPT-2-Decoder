"""Model + training configuration.

Everything about the architecture lives in one small dataclass so you can see the
whole model's shape at a glance. Read `param_count()` alongside `model.py` --
being able to predict a transformer's parameter count from its config is one of
the fastest ways to build intuition for where the capacity actually sits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class GPTConfig:
    # --- vocabulary / sequence ---
    vocab_size: int = 8192  # set by the BPE tokenizer we train ourselves
    block_size: int = 256  # max context length (T); positions 0..block_size-1

    # --- transformer shape ---
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384  # must be divisible by n_head; head_dim = n_embd // n_head

    # --- regularisation ---
    dropout: float = 0.1
    bias: bool = True  # biases in Linear/LayerNorm. GPT-2 has them; modern LLMs drop them.

    # --- implementation switches (useful for teaching + benchmarking) ---
    attn_impl: str = "manual"  # "manual" = the einsum-y math written out; "sdpa" = fused kernel
    tie_weights: bool = True  # share token embedding matrix with the output head

    def __post_init__(self) -> None:
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"
        assert self.attn_impl in ("manual", "sdpa")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    def param_count(self) -> dict[str, int]:
        """Analytic parameter count, broken down by component.

        Do this by hand once and the transformer stops being a black box:
          * token embedding   V * C
          * position embedding T * C
          * per block:
              - 2 LayerNorms          2 * 2C   (weight + bias)
              - attention qkv proj    C * 3C + 3C
              - attention out proj    C * C  + C
              - MLP up  (4x)          C * 4C + 4C
              - MLP down              4C * C + C
          * final LayerNorm    2C
          * LM head            V * C  (free if weights are tied)
        """
        C, V, T, L = self.n_embd, self.vocab_size, self.block_size, self.n_layer
        b = 1 if self.bias else 0

        tok_emb = V * C
        pos_emb = T * C

        ln = 2 * C if self.bias else C  # weight (+bias)
        attn = (C * 3 * C + b * 3 * C) + (C * C + b * C)
        mlp = (C * 4 * C + b * 4 * C) + (4 * C * C + b * C)
        block = 2 * ln + attn + mlp

        head = 0 if self.tie_weights else V * C

        parts = {
            "token_embedding": tok_emb,
            "position_embedding": pos_emb,
            f"blocks ({L}x)": L * block,
            "final_layernorm": ln,
            "lm_head": head,
        }
        parts["TOTAL"] = sum(parts.values())
        return parts

    def kv_cache_bytes(self, batch_size: int = 1, seq_len: int | None = None, dtype_bytes: int = 4) -> int:
        """Bytes held by a full KV cache: 2 (K and V) * L * B * n_head * T * head_dim."""
        T = self.block_size if seq_len is None else seq_len
        return 2 * self.n_layer * batch_size * self.n_head * T * self.head_dim * dtype_bytes

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrainConfig:
    # data
    dataset: str = "gutenberg40"
    batch_size: int = 32
    grad_accum_steps: int = 1  # effective batch = batch_size * grad_accum_steps

    # optimisation
    max_iters: int = 6000
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_iters: int = 200
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    # evaluation / logging
    eval_interval: int = 250
    eval_iters: int = 40
    log_interval: int = 10

    # runtime
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "mps"
    compile: bool = False
    seed: int = 1337
    out_dir: str = "runs/default"

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Named presets. `demo` is sized so the whole pipeline runs on a laptop CPU in
# a few minutes; `gpt-12m` is the model the README's results are quoted from.
# ---------------------------------------------------------------------------

MODEL_PRESETS: dict[str, GPTConfig] = {
    # ~0.4M params -- for tests, smoke runs, and the docs' worked examples
    "demo": GPTConfig(vocab_size=8192, block_size=128, n_layer=4, n_head=4, n_embd=128, dropout=0.0),
    # ~12M params -- 8K BPE vocab, 256 ctx, 5 layers x 384 dim
    "gpt-12m": GPTConfig(vocab_size=8192, block_size=256, n_layer=5, n_head=6, n_embd=384, dropout=0.1),
    # ~44M params -- if you have a GPU and want a noticeably better sample
    "gpt-44m": GPTConfig(vocab_size=8192, block_size=512, n_layer=8, n_head=8, n_embd=640, dropout=0.1),
}

TRAIN_PRESETS: dict[str, TrainConfig] = {
    "demo": TrainConfig(
        dataset="tinyshakespeare",
        batch_size=16,
        max_iters=400,
        eval_interval=50,
        eval_iters=20,
        warmup_iters=40,
        learning_rate=1e-3,
        out_dir="runs/demo",
    ),
    "gpt-12m": TrainConfig(
        dataset="gutenberg40",
        batch_size=32,
        grad_accum_steps=2,
        max_iters=12000,
        eval_interval=500,
        out_dir="runs/gpt-12m",
    ),
}


def describe(name: str = "gpt-12m") -> str:
    cfg = MODEL_PRESETS[name]
    lines = [f"preset: {name}", f"  {cfg}"]
    width = max(len(k) for k in cfg.param_count())
    for k, v in cfg.param_count().items():
        lines.append(f"  {k:<{width}}  {v:>12,}  ({v / 1e6:6.2f}M)")
    lines.append(f"  KV cache @ full context, batch 1, fp32: {cfg.kv_cache_bytes() / 2**20:.2f} MiB")
    return "\n".join(lines)


if __name__ == "__main__":
    for name in MODEL_PRESETS:
        print(describe(name))
        print()
