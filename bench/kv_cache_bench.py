"""Measure what the KV cache actually buys, and draw it.

THE CLAIM UNDER TEST
--------------------
Generating token number ``t`` requires attention over positions ``0..t``.

  * Without a cache, every step re-runs the entire prefix through every layer.
    Step ``t`` therefore costs ``O(t)`` projections and ``O(t^2)`` attention
    FLOPs, so generating ``n`` tokens costs ``O(n^2)`` to ``O(n^3)`` overall.
  * With a cache, step ``t`` projects one token (``O(1)``) and attends it
    against ``t`` stored keys (``O(t)``). Generating ``n`` tokens is ``O(n^2)``
    in the attention term but with a far smaller constant, and the per-token
    latency curve is nearly flat over short contexts instead of rising linearly.

So the expected picture is: *per-token latency* flat vs rising, *cumulative
time* linear vs quadratic, and a speedup that grows with context length. The
benchmarks below produce exactly those three curves plus the costs -- memory,
and where the remaining time actually goes.

Every measurement is a real wall-clock timing of the real model. Nothing here is
modelled or extrapolated except the explicitly-labelled analytic FLOP curve in
figure 6, which is drawn precisely so you can see how well the theory matches.

    python -m bench.kv_cache_bench --preset gpt-12m --out plots
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpt import viz
from gpt.config import MODEL_PRESETS, GPTConfig
from gpt.model import GPT, KVCache


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------
def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def timeit(fn, repeats: int = 5, warmup: int = 2, device: str = "cpu") -> float:
    """Median of ``repeats`` runs. Median, not mean: one scheduler hiccup should
    not decide the result, and we care about typical latency, not the tail."""
    for _ in range(warmup):
        fn()
    sync(device)
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        sync(device)
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples)


# ---------------------------------------------------------------------------
# Experiment 1: per-token latency as the context grows
# ---------------------------------------------------------------------------
@torch.no_grad()
def bench_per_token(model: GPT, device: str, n_tokens: int, prompt_len: int = 8, repeats: int = 3):
    """Time each decode step individually, with and without the cache.

    This is the measurement that shows the asymptotics directly: with a cache the
    curve should be roughly flat (a small linear rise from the growing attention
    row), without one it should climb linearly in the number of tokens so far.
    """
    cfg = model.config
    n_tokens = min(n_tokens, cfg.block_size - prompt_len - 1)
    prompt = torch.randint(0, cfg.vocab_size, (1, prompt_len), device=device)

    cached_runs, uncached_runs = [], []
    for _ in range(repeats):
        # --- with cache ---
        cache = KVCache(cfg.n_layer, 1, cfg.n_head, cfg.block_size, cfg.head_dim, device)
        idx = prompt.clone()
        model(idx, cache=cache)  # prefill (excluded: it is a one-off, not per-token)
        times = []
        for _ in range(n_tokens):
            nxt = torch.randint(0, cfg.vocab_size, (1, 1), device=device)
            t0 = time.perf_counter()
            model(nxt, cache=cache)
            sync(device)
            times.append(time.perf_counter() - t0)
            idx = torch.cat([idx, nxt], dim=1)
        cached_runs.append(times)

        # --- without cache ---
        idx = prompt.clone()
        times = []
        for _ in range(n_tokens):
            nxt = torch.randint(0, cfg.vocab_size, (1, 1), device=device)
            idx = torch.cat([idx, nxt], dim=1)
            t0 = time.perf_counter()
            model(idx)
            sync(device)
            times.append(time.perf_counter() - t0)
        uncached_runs.append(times)

    cached = np.median(np.array(cached_runs), axis=0)
    uncached = np.median(np.array(uncached_runs), axis=0)
    positions = np.arange(prompt_len + 1, prompt_len + 1 + n_tokens)
    return positions, cached, uncached


# ---------------------------------------------------------------------------
# Experiment 2: end-to-end generation across lengths
# ---------------------------------------------------------------------------
@torch.no_grad()
def bench_end_to_end(model: GPT, device: str, lengths: list[int], repeats: int = 3):
    cfg = model.config
    prompt = torch.randint(0, cfg.vocab_size, (1, 8), device=device)
    rows = []
    for n in lengths:
        if n + 8 > cfg.block_size:
            continue
        t_cached = timeit(
            lambda: model.generate(prompt, n, temperature=1.0, top_k=50, use_cache=True),
            repeats=repeats, warmup=1, device=device,
        )
        t_plain = timeit(
            lambda: model.generate(prompt, n, temperature=1.0, top_k=50, use_cache=False),
            repeats=repeats, warmup=1, device=device,
        )
        rows.append(
            {
                "tokens": n,
                "cached_s": t_cached,
                "uncached_s": t_plain,
                "speedup": t_plain / t_cached,
                "cached_tok_s": n / t_cached,
                "uncached_tok_s": n / t_plain,
                "cache_bytes": cfg.kv_cache_bytes(1, 8 + n),
            }
        )
        print(
            f"  n={n:>4}  cached {t_cached*1e3:>8.1f} ms  "
            f"uncached {t_plain*1e3:>9.1f} ms  speedup {t_plain/t_cached:>5.2f}x",
            flush=True,
        )
    return rows


# ---------------------------------------------------------------------------
# Experiment 3: batching (the cache's other payoff)
# ---------------------------------------------------------------------------
@torch.no_grad()
def bench_batch(model: GPT, device: str, batches: list[int], n_tokens: int = 96, repeats: int = 3):
    """Throughput vs batch size.

    Decoding one sequence at a time is memory-bandwidth bound -- you drag every
    weight through the cache to compute a single token. Batching amortises that
    read across B sequences, which is why real serving systems batch aggressively.
    The cache is what makes it affordable: it is the only per-sequence state.
    """
    cfg = model.config
    rows = []
    for B in batches:
        prompt = torch.randint(0, cfg.vocab_size, (B, 8), device=device)
        t = timeit(
            lambda: model.generate(prompt, n_tokens, temperature=1.0, top_k=50, use_cache=True),
            repeats=repeats, warmup=1, device=device,
        )
        rows.append(
            {
                "batch": B,
                "seconds": t,
                "tokens_per_s": B * n_tokens / t,
                "per_seq_tokens_per_s": n_tokens / t,
                "cache_mib": cfg.kv_cache_bytes(B, 8 + n_tokens) / 2**20,
            }
        )
        print(f"  B={B:>3}  {t:>7.2f}s  {B*n_tokens/t:>8.1f} tok/s total", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Experiment 4: how speedup scales with model depth x context
# ---------------------------------------------------------------------------
@torch.no_grad()
def bench_depth_context(device: str, depths: list[int], lengths: list[int], repeats: int = 2):
    """A speedup surface. Every cell is a separate model and a real timing."""
    grid = np.zeros((len(depths), len(lengths)))
    for i, L in enumerate(depths):
        cfg = GPTConfig(vocab_size=2048, block_size=max(lengths) + 16, n_layer=L,
                        n_head=6, n_embd=384, dropout=0.0)
        model = GPT(cfg).to(device).eval()
        for j, n in enumerate(lengths):
            prompt = torch.randint(0, cfg.vocab_size, (1, 8), device=device)
            tc = timeit(lambda: model.generate(prompt, n, top_k=50, use_cache=True),
                        repeats=repeats, warmup=1, device=device)
            tu = timeit(lambda: model.generate(prompt, n, top_k=50, use_cache=False),
                        repeats=repeats, warmup=1, device=device)
            grid[i, j] = tu / tc
            print(f"  layers={L:<3} n={n:<4} speedup {tu/tc:.2f}x", flush=True)
        del model
    return grid


# ---------------------------------------------------------------------------
# Experiment 5: where the cache stops being worth it
# ---------------------------------------------------------------------------
@torch.no_grad()
def bench_crossover(device: str, presets: dict[str, GPTConfig], lengths: list[int], repeats: int = 2):
    """Speedup vs generation length, for models of different sizes.

    A cache is not free: it allocates buffers, and each decode step is a skinny
    matrix-vector product that uses the hardware far less efficiently than one
    big prefix matmul does. For a small enough model and a short enough
    generation, that overhead can exceed the recomputation it saves -- the
    speedup dips below 1.0 and the "optimisation" is a pessimisation.

    Knowing where your own crossover sits is the difference between citing a
    speedup and understanding one.
    """
    out = {}
    for name, base in presets.items():
        cfg = GPTConfig(**base.to_dict())
        cfg.dropout = 0.0
        model = GPT(cfg).to(device).eval()
        rows = []
        for n in lengths:
            if n + 8 > cfg.block_size:
                continue
            prompt = torch.randint(0, cfg.vocab_size, (1, 8), device=device)
            tc = timeit(lambda: model.generate(prompt, n, top_k=50, use_cache=True),
                        repeats=repeats, warmup=1, device=device)
            tu = timeit(lambda: model.generate(prompt, n, top_k=50, use_cache=False),
                        repeats=repeats, warmup=1, device=device)
            rows.append({"tokens": n, "speedup": tu / tc})
            print(f"  {name:<8} n={n:<4} speedup {tu/tc:.2f}x", flush=True)
        out[name] = rows
        del model
    return out


def fig_crossover(data, out_dir):
    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 4.4))
        for (name, rows), color in zip(data.items(), theme.series):
            n = [r["tokens"] for r in rows]
            s = [r["speedup"] for r in rows]
            ax.plot(n, s, color=color, marker="o", markersize=4)
            viz.label_end(ax, n[-1], s[-1], f"{name}  {s[-1]:.1f}x", color)
        ax.axhline(1.0, color=theme.axis, linewidth=1.4, linestyle=(0, (4, 4)))
        ax.annotate("1.0x — below this line the cache is a net loss",
                    xy=(0.02, 1.0), xycoords=("axes fraction", "data"),
                    xytext=(0, -15), textcoords="offset points",
                    color=theme.muted, fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64, 128, 256, 512], ["8", "16", "32", "64", "128", "256", "512"])
        ax.set_xlabel("tokens generated (log scale)")
        ax.set_ylabel("speedup from the KV cache (x)")
        ax.margins(x=0.22)
        ax.set_ylim(bottom=0)
        viz.finish(
            ax,
            "When the cache is not worth it",
            "Small model, few tokens: bookkeeping costs more than the recomputation it avoids.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "16-crossover")


# ---------------------------------------------------------------------------
# Analytic cost model (drawn against the measurements in figure 6)
# ---------------------------------------------------------------------------
def analytic_flops(cfg: GPTConfig, n_tokens: int, prompt_len: int = 8) -> dict[str, np.ndarray]:
    """Forward-pass FLOPs for generating ``n_tokens``, both strategies.

    Per token processed, one layer costs about:
        projections  2 * (4 * C^2)        qkv (3C^2) + output proj (C^2)
        MLP          2 * (8 * C^2)
        attention    2 * (2 * C * T_ctx)  scores + weighted sum, over T_ctx keys
    (the leading 2 is multiply+add). Summing over layers and steps:

        cached   : each step processes 1 token with T_ctx = t
        uncached : each step re-processes all t tokens, each with T_ctx = t
                   -> the extra factor of t is the whole story
    """
    C, L = cfg.n_embd, cfg.n_layer
    dense_per_tok = L * 2 * (4 * C * C + 8 * C * C)
    steps = np.arange(1, n_tokens + 1)
    ctx = prompt_len + steps

    cached = np.cumsum(dense_per_tok + L * 2 * 2 * C * ctx)
    uncached = np.cumsum(ctx * dense_per_tok + L * 2 * 2 * C * ctx**2)
    return {"steps": steps, "cached": cached, "uncached": uncached}


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_per_token(positions, cached, uncached, out_dir, cfg):
    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 4.4))
        ms_c, ms_u = cached * 1e3, uncached * 1e3
        ax.plot(positions, ms_u, color=theme.series[1], label="no cache")
        ax.plot(positions, ms_c, color=theme.series[0], label="KV cache")
        viz.label_end(ax, positions[-1], ms_u[-1], "no cache", theme.series[1])
        viz.label_end(ax, positions[-1], ms_c[-1], "KV cache", theme.series[0])

        # Least-squares fits make the asymptotic claim visible rather than asserted.
        slope_u = np.polyfit(positions, ms_u, 1)[0]
        slope_c = np.polyfit(positions, ms_c, 1)[0]
        q = len(positions) // 4
        ax.annotate(
            f"+{slope_u*100:.2f} ms per 100 tokens of context",
            xy=(positions[q], ms_u[q]), xytext=(6, -22), textcoords="offset points",
            color=theme.series[1], fontsize=9,
        )
        ax.annotate(
            f"+{slope_c*100:.3f} ms per 100 tokens — effectively flat",
            xy=(positions[q], ms_c[q]), xytext=(6, -22), textcoords="offset points",
            color=theme.series[0], fontsize=9,
        )
        ax.set_xlabel("context length when the token was generated")
        ax.set_ylabel("latency for that one token (ms)")
        ax.set_ylim(bottom=0)
        ax.margins(x=0.16)
        ax.legend(loc="upper left", labelcolor=theme.ink2)
        viz.finish(
            ax,
            "Per-token latency: flat vs linear",
            "Without a cache each step re-encodes the whole prefix, so cost climbs with position.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "01-per-token-latency")


def fig_cumulative(positions, cached, uncached, out_dir):
    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 4.4))
        cum_c, cum_u = np.cumsum(cached), np.cumsum(uncached)
        ax.plot(positions, cum_u, color=theme.series[1])
        ax.plot(positions, cum_c, color=theme.series[0])
        ax.fill_between(positions, cum_c, cum_u, color=theme.series[1], alpha=0.10, linewidth=0)
        viz.label_end(ax, positions[-1], cum_u[-1], f"no cache\n{cum_u[-1]:.2f}s", theme.series[1])
        viz.label_end(ax, positions[-1], cum_c[-1], f"KV cache\n{cum_c[-1]:.2f}s", theme.series[0])
        mid = len(positions) // 2
        ax.annotate(
            "shaded area = wasted recomputation",
            xy=(positions[mid], (cum_c[mid] + cum_u[mid]) / 2),
            xytext=(-40, 6), textcoords="offset points",
            color=theme.muted, fontsize=9,
        )
        ax.set_xlabel("tokens generated")
        ax.set_ylabel("cumulative wall-clock time (s)")
        ax.margins(x=0.20)
        viz.finish(
            ax,
            "Cumulative generation time",
            "Linear growth with a cache; quadratic without one. The gap is pure recomputation.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "02-cumulative-time")


def fig_speedup(rows, out_dir):
    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 4.4))
        n = [r["tokens"] for r in rows]
        s = [r["speedup"] for r in rows]
        ax.plot(n, s, color=theme.series[0], marker="o")
        for xi, yi in zip(n, s):
            ax.annotate(f"{yi:.1f}x", xy=(xi, yi), xytext=(0, 9),
                        textcoords="offset points", ha="center",
                        color=theme.ink2, fontsize=9)
        ax.axhline(1.0, color=theme.axis, linewidth=1.2, linestyle=(0, (4, 4)))
        ax.annotate("1x — no benefit", xy=(n[0], 1.0), xytext=(0, -16),
                    textcoords="offset points", color=theme.muted, fontsize=9)
        ax.set_xlabel("tokens generated")
        ax.set_ylabel("end-to-end speedup (x)")
        ax.set_ylim(bottom=0)
        ax.margins(x=0.08, y=0.20)
        viz.finish(
            ax,
            "Speedup grows with generation length",
            "The cache saves work proportional to context, so the longer you generate the more it wins.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "03-speedup")


def fig_memory(out_dir, presets: dict[str, GPTConfig]):
    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 4.4))
        # Ordered quantity (model size) -> one hue, light to dark. Not a rainbow.
        steps = [theme.ramp[2], theme.ramp[3], theme.ramp[5]]
        for (name, cfg), color in zip(presets.items(), steps):
            T = np.arange(1, cfg.block_size + 1)
            mib = np.array([cfg.kv_cache_bytes(1, int(t)) for t in T]) / 2**20
            ax.plot(T, mib, color=color)
            viz.label_end(ax, T[-1], mib[-1], f"{name}  {mib[-1]:.1f} MiB", color)
        ax.set_xlabel("tokens held in the cache")
        ax.set_ylabel("KV cache size, fp32 (MiB)")
        ax.set_xlim(0, max(c.block_size for c in presets.values()) * 1.30)
        ax.set_ylim(bottom=0)
        viz.finish(
            ax,
            "What the cache costs: memory, linear in context",
            "2 x n_layer x n_head x head_dim x tokens x 4 bytes, per sequence in the batch.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "04-cache-memory")


def fig_memory_crossover(out_dir, cfg: GPTConfig, n_params: int):
    """The production question: at what batch size does the cache outweigh the model?

    Weights are a fixed cost paid once. The KV cache is paid *per sequence*, so
    it scales with how many users you serve at once. Past the crossover, adding
    concurrency -- not adding parameters -- is what fills your accelerator.
    """

    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 4.4))
        batches = np.arange(1, 129)
        cache_mib = np.array([cfg.kv_cache_bytes(int(b)) for b in batches]) / 2**20
        weights_mib = n_params * 4 / 2**20

        ax.plot(batches, cache_mib, color=theme.series[0])
        ax.axhline(weights_mib, color=theme.series[1], linewidth=2, linestyle=(0, (5, 3)))
        viz.label_end(ax, batches[-1], cache_mib[-1], f"KV cache\n{cache_mib[-1]:.0f} MiB",
                      theme.series[0])
        ax.annotate(f"model weights, fp32 — {weights_mib:.0f} MiB (fixed)",
                    xy=(2, weights_mib), xytext=(0, 7), textcoords="offset points",
                    color=theme.series[1], fontsize=9, fontweight="bold")

        crossover = int(np.argmax(cache_mib > weights_mib)) + 1
        ax.plot([crossover], [cache_mib[crossover - 1]], marker="o", markersize=8,
                color=theme.series[0], markeredgecolor=theme.surface, markeredgewidth=2)
        ax.annotate(
            f"at batch {crossover} the cache costs\nmore than the entire model",
            xy=(crossover, cache_mib[crossover - 1]),
            xytext=(22, 44), textcoords="offset points",
            color=theme.ink2, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=theme.axis, linewidth=1),
        )
        ax.set_xlabel("concurrent sequences (batch size), each at full context")
        ax.set_ylabel("memory, fp32 (MiB)")
        ax.set_xlim(0, 140)
        ax.set_ylim(bottom=0)
        viz.finish(
            ax,
            "Where the memory actually goes",
            "Weights are paid once; the cache is paid per sequence. Concurrency, not size, fills the device.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "09-memory-crossover")


def fig_batch(rows, out_dir):
    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 4.4))
        x = np.arange(len(rows))
        total = [r["tokens_per_s"] for r in rows]
        ax.bar(x, total, width=0.62, color=theme.series[0])
        for xi, r in zip(x, rows):
            ax.annotate(f"{r['tokens_per_s']:.0f}", xy=(xi, r["tokens_per_s"]),
                        xytext=(0, 5), textcoords="offset points",
                        ha="center", color=theme.ink2, fontsize=9)
        ax.set_xticks(x, [f"B={r['batch']}\n{r['cache_mib']:.1f} MiB" for r in rows])
        first, last = rows[0], rows[-1]
        ax.annotate(
            f"{last['tokens_per_s']/first['tokens_per_s']:.1f}x total throughput, "
            f"but each sequence slows from {first['per_seq_tokens_per_s']:.0f} to "
            f"{last['per_seq_tokens_per_s']:.0f} tok/s",
            xy=(0.02, 0.92), xycoords="axes fraction",
            color=theme.muted, fontsize=9,
        )
        ax.set_xlabel("batch size, and the KV cache it requires")
        ax.set_ylabel("total throughput (tokens/s)")
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.20)
        viz.finish(
            ax,
            "Batched decoding: the cache's other payoff",
            "Weight reads amortise across the batch; the KV cache is the only per-sequence state.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "05-batch-throughput")


def fig_flops(cfg, positions, cached, uncached, out_dir):
    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 4.6))
        model = analytic_flops(cfg, len(positions))
        # Normalise both to their own first point: we are comparing *shapes*, so
        # that measured wall-clock and predicted FLOPs share one axis honestly.
        cum_c = np.cumsum(cached); cum_u = np.cumsum(uncached)
        ax.plot(model["steps"], model["uncached"] / model["uncached"][0],
                color=theme.series[1], linestyle=(0, (5, 3)), linewidth=1.8)
        ax.plot(model["steps"], model["cached"] / model["cached"][0],
                color=theme.series[0], linestyle=(0, (5, 3)), linewidth=1.8)
        ax.plot(model["steps"], cum_u / cum_u[0], color=theme.series[1])
        ax.plot(model["steps"], cum_c / cum_c[0], color=theme.series[0])

        viz.label_end(ax, model["steps"][-1], (cum_u / cum_u[0])[-1], "no cache", theme.series[1])
        viz.label_end(ax, model["steps"][-1], (cum_c / cum_c[0])[-1], "KV cache", theme.series[0])
        ax.plot([], [], color=theme.muted, linewidth=2.0, label="measured wall-clock")
        ax.plot([], [], color=theme.muted, linestyle=(0, (5, 3)), linewidth=1.8,
                label="predicted FLOPs")
        ax.legend(loc="upper left", labelcolor=theme.ink2)
        ax.set_yscale("log")
        ax.set_xlabel("tokens generated")
        ax.set_ylabel("cost relative to the first token (log scale)")
        ax.margins(x=0.16)
        # The instructive part of this chart is where theory and stopwatch part
        # company: FLOPs are not time. The uncached path feeds the CPU big
        # matmuls it can parallelise well, so it beats its own FLOP prediction.
        n = len(model["steps"])
        ax.annotate(
            "measured beats predicted:\nbig matmuls use the hardware better\nthan one-token-at-a-time does",
            xy=(model["steps"][int(n * 0.72)], (model["uncached"] / model["uncached"][0])[int(n * 0.72)]),
            xytext=(-14, -74), textcoords="offset points",
            color=theme.muted, fontsize=8.5,
            arrowprops=dict(arrowstyle="-", color=theme.axis, linewidth=1),
        )
        viz.finish(
            ax,
            "Theory vs stopwatch",
            "A hand-derived FLOP count predicts the measured curves. Solid = measured, dashed = predicted.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "06-flops-vs-measured")


def fig_heatmap(grid, depths, lengths, out_dir):
    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.0, 4.2))
        cmap = matplotlib_cmap(theme)
        im = ax.imshow(grid, cmap=cmap, aspect="auto", origin="lower")
        ax.set_xticks(range(len(lengths)), [str(n) for n in lengths])
        ax.set_yticks(range(len(depths)), [str(d) for d in depths])
        ax.set_xlabel("tokens generated")
        ax.set_ylabel("transformer layers")
        ax.grid(False)
        lo, hi = grid.min(), grid.max()
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                v = grid[i, j]
                # Label colour flips on the dark half of the ramp so text stays legible.
                fg = "#ffffff" if (v - lo) / max(hi - lo, 1e-9) > 0.55 else "#0b0b0b"
                ax.text(j, i, f"{v:.1f}x", ha="center", va="center", color=fg, fontsize=9)
        cb = fig.colorbar(im, ax=ax, pad=0.02)
        cb.set_label("speedup (x)", color=theme.ink2)
        cb.ax.tick_params(colors=theme.muted)
        cb.outline.set_visible(False)
        viz.finish(
            ax,
            "Speedup across depth and context",
            "Deeper models and longer contexts both amplify the win; every cell is a real timing.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "07-speedup-heatmap")


def matplotlib_cmap(theme: viz.Theme):
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("seq_blue", list(theme.ramp))


def fig_latency_distribution(positions, cached, uncached, out_dir):
    """Where the time actually goes, as a share of one generation run."""

    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 3.2))
        cum_c, cum_u = float(np.sum(cached)), float(np.sum(uncached))
        saved = cum_u - cum_c
        # Two stacked bars with a 2px surface gap between segments.
        ax.barh([1], [cum_c], color=theme.series[0], height=0.42)
        ax.barh([0], [cum_c], color=theme.series[0], height=0.42)
        ax.barh([0], [saved], left=cum_c, color=theme.series[1], height=0.42,
                edgecolor=theme.surface, linewidth=2)
        ax.text(cum_c + cum_u * 0.015, 1, f"useful work — {cum_c:.2f}s", ha="left", va="center",
                color=theme.ink2, fontsize=9.5, fontweight="bold")
        ax.text(cum_c + saved / 2, 0, f"recomputation  {saved:.2f}s  ({saved/cum_u:.0%})",
                ha="center", va="center", color="#ffffff", fontsize=9.5, fontweight="bold")
        ax.set_yticks([0, 1], ["no cache", "KV cache"])
        ax.set_ylim(-0.55, 1.55)
        ax.set_xlim(0, cum_u * 1.04)
        ax.set_xlabel(f"seconds to generate {len(positions)} tokens")
        ax.grid(axis="y", visible=False)
        viz.finish(
            ax,
            "The same run, decomposed",
            "Both bars do identical useful work. The orange segment is what the cache deletes.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "08-time-decomposition")


def replot(out_dir: str) -> None:
    """Redraw every figure from a saved results file. Timings are expensive;
    tweaking a label should not cost another benchmark run."""
    with open(os.path.join(out_dir, "kv_cache_results.json")) as f:
        r = json.load(f)
    cfg = GPTConfig(**r["meta"]["config"])
    positions = np.array(r["per_token"]["positions"])
    cached = np.array(r["per_token"]["cached_s"])
    uncached = np.array(r["per_token"]["uncached_s"])

    fig_per_token(positions, cached, uncached, out_dir, cfg)
    fig_cumulative(positions, cached, uncached, out_dir)
    fig_flops(cfg, positions, cached, uncached, out_dir)
    fig_latency_distribution(positions, cached, uncached, out_dir)
    fig_speedup(r["end_to_end"], out_dir)
    fig_batch(r["batch"], out_dir)
    fig_memory(out_dir, MODEL_PRESETS)
    fig_memory_crossover(out_dir, cfg, r["meta"]["params"])
    dc = r["depth_context"]
    fig_heatmap(np.array(dc["speedup"]), dc["depths"], dc["lengths"], out_dir)
    if "crossover" in r:
        fig_crossover(r["crossover"], out_dir)
    print(f"[bench] redrew all figures from {out_dir}/kv_cache_results.json")


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark and plot the KV cache")
    p.add_argument("--preset", default="gpt-12m", choices=list(MODEL_PRESETS))
    p.add_argument("--out", default="plots")
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--tokens", type=int, default=200, help="per-token sweep length")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--quick", action="store_true", help="fewer points, for a smoke test")
    p.add_argument("--replot", action="store_true",
                   help="redraw figures from a previous kv_cache_results.json, no re-timing")
    args = p.parse_args()

    if args.replot:
        replot(args.out)
        return

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    cfg = MODEL_PRESETS[args.preset]
    cfg.dropout = 0.0
    model = GPT(cfg).to(args.device).eval()
    print(
        f"[bench] {args.preset}: {model.num_params():,} params, block_size={cfg.block_size}, "
        f"device={args.device}, torch={torch.__version__}, threads={torch.get_num_threads()}"
    )

    results: dict = {
        "meta": {
            "preset": args.preset,
            "params": model.num_params(),
            "config": cfg.to_dict(),
            "device": args.device,
            "torch": torch.__version__,
            "threads": torch.get_num_threads(),
            "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(),
        }
    }
    os.makedirs(args.out, exist_ok=True)

    print("\n[1/7] per-token latency sweep ...")
    positions, cached, uncached = bench_per_token(
        model, args.device, args.tokens, repeats=1 if args.quick else args.repeats
    )
    results["per_token"] = {
        "positions": positions.tolist(),
        "cached_s": cached.tolist(),
        "uncached_s": uncached.tolist(),
    }
    fig_per_token(positions, cached, uncached, args.out, cfg)
    fig_cumulative(positions, cached, uncached, args.out)
    fig_flops(cfg, positions, cached, uncached, args.out)
    fig_latency_distribution(positions, cached, uncached, args.out)

    print("\n[2/7] end-to-end generation ...")
    lengths = [16, 32, 64, 128, 200] if not args.quick else [16, 32]
    rows = bench_end_to_end(model, args.device, lengths, repeats=1 if args.quick else args.repeats)
    results["end_to_end"] = rows
    fig_speedup(rows, args.out)

    print("\n[3/7] batch throughput ...")
    batches = [1, 2, 4, 8, 16] if not args.quick else [1, 2]
    brows = bench_batch(model, args.device, batches, n_tokens=64,
                        repeats=1 if args.quick else 2)
    results["batch"] = brows
    fig_batch(brows, args.out)

    print("\n[4/7] cache memory model ...")
    fig_memory(args.out, MODEL_PRESETS)
    fig_memory_crossover(args.out, cfg, model.num_params())
    results["memory"] = {
        name: {"full_cache_mib": c.kv_cache_bytes() / 2**20, "block_size": c.block_size}
        for name, c in MODEL_PRESETS.items()
    }

    print("\n[5/7] crossover: when the cache stops paying off ...")
    clens = [8, 16, 32, 64, 128, 256, 512] if not args.quick else [8, 16]
    cross = bench_crossover(args.device, MODEL_PRESETS, clens, repeats=1 if args.quick else 2)
    results["crossover"] = cross
    fig_crossover(cross, args.out)

    print("\n[6/7] depth x context speedup surface ...")
    depths = [2, 4, 8, 12] if not args.quick else [2, 4]
    glengths = [32, 64, 128, 256] if not args.quick else [16, 32]
    grid = bench_depth_context(args.device, depths, glengths, repeats=1 if args.quick else 2)
    results["depth_context"] = {
        "depths": depths, "lengths": glengths, "speedup": grid.tolist()
    }
    fig_heatmap(grid, depths, glengths, args.out)

    print("\n[7/7] writing results ...")
    with open(os.path.join(args.out, "kv_cache_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    best = max(r["speedup"] for r in rows)
    print(
        f"\n[bench] done. peak end-to-end speedup {best:.2f}x at "
        f"{max(rows, key=lambda r: r['speedup'])['tokens']} tokens.\n"
        f"[bench] figures + kv_cache_results.json -> {args.out}/"
    )


if __name__ == "__main__":
    main()
