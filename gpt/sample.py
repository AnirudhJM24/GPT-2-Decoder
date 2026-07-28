"""Generate text from a checkpoint.

Also doubles as a demonstration that the KV cache changes speed and nothing
else: ``--compare`` runs the same seed through both code paths and asserts the
output is character-for-character identical, then prints the timings.

    python -m gpt.sample --ckpt runs/gpt-12m/ckpt.pt --prompt "It was a" -n 200
    python -m gpt.sample --ckpt runs/gpt-12m/ckpt.pt --compare
"""

from __future__ import annotations

import argparse
import time

import torch

from .config import GPTConfig
from .model import GPT
from .tokenizer import BPETokenizer


def load(ckpt_path: str, device: str = "cpu", attn_impl: str | None = None):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = GPTConfig(**ckpt["model_config"])
    cfg.dropout = 0.0
    if attn_impl:
        cfg.attn_impl = attn_impl
    model = GPT(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    tok = BPETokenizer.load(ckpt["meta"]["tokenizer"])
    return model, tok, ckpt


def main() -> None:
    p = argparse.ArgumentParser(description="Sample from a trained checkpoint")
    p.add_argument("--ckpt", default="runs/gpt-12m/ckpt.pt")
    p.add_argument("--prompt", default="\n")
    p.add_argument("-n", "--num-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cpu")
    p.add_argument("--no-cache", action="store_true", help="use the slow recompute path")
    p.add_argument("--compare", action="store_true",
                   help="run both paths on the same seed and check they agree")
    args = p.parse_args()

    model, tok, ckpt = load(args.ckpt, args.device)
    print(
        f"[sample] {ckpt['iter']} iters, val loss {ckpt['val_loss']:.4f}, "
        f"perplexity {ckpt['val_perplexity']:.2f}, {model.num_params():,} params\n"
    )

    ids = tok.encode(args.prompt) or [tok.special_tokens.get("<|endoftext|>", 0)]
    idx = torch.tensor([ids], dtype=torch.long, device=args.device)
    n = min(args.num_tokens, model.config.block_size - len(ids) - 1)

    if args.compare:
        results = {}
        for use_cache in (True, False):
            torch.manual_seed(args.seed)
            t0 = time.perf_counter()
            out = model.generate(idx, n, args.temperature, args.top_k, use_cache=use_cache)
            results[use_cache] = (tok.decode(out[0].tolist()), time.perf_counter() - t0)
        same = results[True][0] == results[False][0]
        print(results[True][0])
        print("\n" + "-" * 70)
        print(f"KV cache : {results[True][1]*1e3:8.1f} ms")
        print(f"no cache : {results[False][1]*1e3:8.1f} ms")
        print(f"speedup  : {results[False][1]/results[True][1]:8.2f}x")
        print(f"identical output: {'YES' if same else 'NO -- BUG'}")
        return

    torch.manual_seed(args.seed)
    for k in range(args.samples):
        t0 = time.perf_counter()
        out = model.generate(idx, n, args.temperature, args.top_k, use_cache=not args.no_cache)
        dt = time.perf_counter() - t0
        print(tok.decode(out[0].tolist()))
        print(f"\n--- sample {k+1}/{args.samples}: {n} tokens in {dt*1e3:.0f} ms "
              f"({n/dt:.0f} tok/s) ---\n")


if __name__ == "__main__":
    main()
