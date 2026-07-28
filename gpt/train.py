"""The training loop.

Nothing exotic here -- that is the point. Every piece below is one of the small
number of things that actually matter for training a transformer, and each one
is annotated with *why* rather than *what*:

  * AdamW with decoupled weight decay, applied to matrices only
  * a linear warmup then cosine decay learning-rate schedule
  * gradient clipping at global norm 1.0
  * gradient accumulation, so "effective batch size" is decoupled from memory
  * a held-out contiguous validation split, evaluated with dropout off
  * perplexity = exp(cross-entropy), because that is all perplexity ever is

Usage:
    python -m gpt.train --preset demo                 # ~5 min on a laptop CPU
    python -m gpt.train --preset gpt-12m              # the 12M-param run
    python -m gpt.train --preset gpt-12m --max-iters 200 --out-dir runs/smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from contextlib import nullcontext

import numpy as np
import torch

from .config import MODEL_PRESETS, TRAIN_PRESETS, GPTConfig, TrainConfig
from .data import TokenStream, prepare
from .model import GPT
from .tokenizer import BPETokenizer


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_at(it: int, cfg: TrainConfig) -> float:
    """Linear warmup, then cosine decay to ``min_lr``.

    Warmup exists because Adam's second-moment estimate is garbage for the first
    few dozen steps; taking full-size steps on a garbage denominator is how you
    get a loss spike you never recover from. Cosine decay at the end lets the
    model settle into a minimum instead of bouncing around it.
    """
    if it < cfg.warmup_iters:
        return cfg.learning_rate * (it + 1) / cfg.warmup_iters
    if it > cfg.max_iters:
        return cfg.min_lr
    progress = (it - cfg.warmup_iters) / max(1, cfg.max_iters - cfg.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + coeff * (cfg.learning_rate - cfg.min_lr)


@torch.no_grad()
def estimate_loss(model: GPT, streams: dict[str, TokenStream], cfg: TrainConfig, rng) -> dict[str, float]:
    """Average loss over ``eval_iters`` batches, with dropout disabled.

    Single-batch loss is far too noisy to make decisions on. And ``model.eval()``
    matters: leaving dropout on inflates validation loss and would make the model
    look worse than it is.
    """
    model.eval()
    out = {}
    for split, stream in streams.items():
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = stream.get_batch(cfg.batch_size, rng)
            _, loss = model(x, targets=y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def train(model_cfg: GPTConfig, cfg: TrainConfig, meta: dict) -> dict:
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)

    streams = {
        "train": TokenStream(meta["train_bin"], model_cfg.block_size, device),
        "val": TokenStream(meta["val_bin"], model_cfg.block_size, device),
    }

    model = GPT(model_cfg).to(device)
    optimizer = model.configure_optimizers(cfg.weight_decay, cfg.learning_rate, (cfg.beta1, cfg.beta2))

    # bf16 autocast on CUDA: ~2x throughput, and unlike fp16 the exponent range
    # matches fp32 so no gradient scaler is needed.
    use_amp = device == "cuda" and torch.cuda.is_bf16_supported()
    amp_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else nullcontext()

    if cfg.compile and hasattr(torch, "compile"):
        print("[train] torch.compile ... (first iteration will be slow)")
        model = torch.compile(model)

    tokens_per_iter = cfg.batch_size * cfg.grad_accum_steps * model_cfg.block_size
    print(
        f"[train] device={device}  params={sum(p.numel() for p in model.parameters()):,}\n"
        f"[train] tokens/iter={tokens_per_iter:,}  "
        f"total={tokens_per_iter*cfg.max_iters/1e6:.1f}M  "
        f"corpus={meta['train_tokens']/1e6:.1f}M tokens "
        f"({tokens_per_iter*cfg.max_iters/meta['train_tokens']:.2f} epochs)"
    )

    log_path = os.path.join(cfg.out_dir, "log.csv")
    log_file = open(log_path, "w", newline="")
    logger = csv.writer(log_file)
    logger.writerow(["iter", "split", "loss", "perplexity", "lr", "elapsed_s", "tokens_seen"])

    with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
        json.dump({"model": model_cfg.to_dict(), "train": cfg.to_dict(), "data": meta}, f, indent=2)

    best_val = float("inf")
    t_start = time.time()
    running = None

    for it in range(cfg.max_iters + 1):
        lr = lr_at(it, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # ---- evaluate ----
        if it % cfg.eval_interval == 0 or it == cfg.max_iters:
            losses = estimate_loss(model, streams, cfg, rng)
            elapsed = time.time() - t_start
            print(
                f"[eval ] iter {it:>6}  train {losses['train']:.4f}  "
                f"val {losses['val']:.4f}  ppl {math.exp(losses['val']):>8.2f}  "
                f"lr {lr:.2e}  {elapsed/60:.1f}m"
            )
            for split, l in losses.items():
                logger.writerow([it, split, f"{l:.6f}", f"{math.exp(l):.4f}", f"{lr:.6e}",
                                 f"{elapsed:.1f}", it * tokens_per_iter])
            log_file.flush()

            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(
                    {
                        "model": (model._orig_mod if hasattr(model, "_orig_mod") else model).state_dict(),
                        "model_config": model_cfg.to_dict(),
                        "train_config": cfg.to_dict(),
                        "meta": meta,
                        "iter": it,
                        "val_loss": best_val,
                        "val_perplexity": math.exp(best_val),
                    },
                    os.path.join(cfg.out_dir, "ckpt.pt"),
                )

        if it == cfg.max_iters:
            break

        # ---- one optimisation step ----
        # Gradient accumulation: run several forward/backward passes before
        # stepping. Mathematically equivalent to a batch grad_accum_steps times
        # larger, but the activations for only one micro-batch are ever live.
        optimizer.zero_grad(set_to_none=True)
        for micro in range(cfg.grad_accum_steps):
            x, y = streams["train"].get_batch(cfg.batch_size, rng)
            with amp_ctx:
                _, loss = model(x, targets=y)
                loss = loss / cfg.grad_accum_steps  # so the sum is a mean
            loss.backward()

        # Clip the *global* norm of all gradients. A single bad batch can produce
        # a huge gradient; clipping bounds the step size without changing its
        # direction, which is the cheapest stability insurance there is.
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        batch_loss = loss.item() * cfg.grad_accum_steps
        running = batch_loss if running is None else 0.9 * running + 0.1 * batch_loss
        if it % cfg.log_interval == 0:
            dt = time.time() - t_start
            # "step" rows are the dense per-batch trace; "train"/"val" rows are the
            # sparse, low-noise estimates from estimate_loss().
            logger.writerow([it, "step", f"{running:.6f}", f"{math.exp(running):.4f}",
                             f"{lr:.6e}", f"{dt:.1f}", it * tokens_per_iter])
            print(
                f"[train] iter {it:>6}  loss {batch_loss:.4f}  ema {running:.4f}  "
                f"lr {lr:.2e}  {tokens_per_iter*(it+1)/max(dt,1e-9):,.0f} tok/s",
                flush=True,
            )

    log_file.close()
    result = {
        "best_val_loss": best_val,
        "best_val_perplexity": math.exp(best_val),
        "minutes": (time.time() - t_start) / 60,
        "out_dir": cfg.out_dir,
        "log_csv": log_path,
    }
    print(
        f"\n[done ] best val loss {best_val:.4f}  ->  perplexity {math.exp(best_val):.2f}  "
        f"({result['minutes']:.1f} min)"
    )
    with open(os.path.join(cfg.out_dir, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def _main() -> None:
    p = argparse.ArgumentParser(description="Train the GPT decoder")
    p.add_argument("--preset", default="demo", choices=list(TRAIN_PRESETS))
    p.add_argument("--dataset", default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--max-iters", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--eval-interval", type=int, default=None)
    p.add_argument("--eval-iters", type=int, default=None)
    p.add_argument("--learning-rate", type=float, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--n-layer", type=int, default=None)
    p.add_argument("--n-head", type=int, default=None)
    p.add_argument("--n-embd", type=int, default=None)
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--attn-impl", default="sdpa", choices=["manual", "sdpa"],
                   help="sdpa uses torch's fused kernel (faster); manual is the readable math")
    p.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = torch default)")
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)

    model_cfg = MODEL_PRESETS[args.preset]
    cfg = TRAIN_PRESETS[args.preset]
    for field in (
        "dataset", "out_dir", "max_iters", "batch_size", "grad_accum_steps",
        "eval_interval", "eval_iters", "learning_rate", "device",
    ):
        val = getattr(args, field)
        if val is not None:
            setattr(cfg, field, val)
    if args.compile:
        cfg.compile = True
    for field in ("block_size", "n_layer", "n_head", "n_embd"):
        val = getattr(args, field)
        if val is not None:
            setattr(model_cfg, field, val)
    model_cfg.attn_impl = args.attn_impl
    model_cfg.__post_init__()

    meta = prepare(dataset=cfg.dataset, vocab_size=args.vocab_size)
    model_cfg.vocab_size = meta["vocab_size"]
    print("\n" + "\n".join(f"  {k:<20} {v:,}" for k, v in model_cfg.param_count().items()) + "\n")

    train(model_cfg, cfg, meta)


if __name__ == "__main__":
    _main()
