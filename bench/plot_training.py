"""Plot the training run: loss curves, perplexity, and the LR schedule.

Reads the ``log.csv`` written by ``gpt.train``. Three figures:

  10. train vs validation loss -- the shape that tells you whether you are
      underfitting (both high), overfitting (val turns up), or fine (both fall)
  11. validation perplexity on a log axis, with the "always guess uniformly"
      baseline drawn in, so the y-axis has a meaning beyond "lower is better"
  12. the learning-rate schedule against the loss it produced

    python -m bench.plot_training --run runs/gpt-12m --out plots
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpt import viz


def read_log(run_dir: str):
    rows = []
    with open(os.path.join(run_dir, "log.csv")) as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "iter": int(r["iter"]),
                    "split": r["split"],
                    "loss": float(r["loss"]),
                    "ppl": float(r["perplexity"]),
                    "lr": float(r["lr"]),
                    "elapsed": float(r["elapsed_s"]),
                    "tokens": int(r["tokens_seen"]),
                }
            )
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    step = [r for r in rows if r["split"] == "step"]
    return train, val, step


def fig_loss(train, val, step, out_dir, vocab_size: int):
    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 4.4))
        it_t = [r["iter"] for r in train]
        it_v = [r["iter"] for r in val]
        l_t = [r["loss"] for r in train]
        l_v = [r["loss"] for r in val]

        uniform = math.log(vocab_size)
        ax.axhline(uniform, color=theme.axis, linewidth=1.4, linestyle=(0, (4, 4)))
        ax.annotate(f"ln({vocab_size}) = {uniform:.2f} — a model that has learned nothing",
                    xy=(it_t[-1], uniform), xytext=(0, 6), textcoords="offset points",
                    ha="right", color=theme.muted, fontsize=9)

        if step:
            # The noisy per-batch trace sits behind the clean estimates so you can
            # see both the trend and how much batch-to-batch variance it hides.
            ax.plot([r["iter"] for r in step], [r["loss"] for r in step],
                    color=theme.series[0], alpha=0.28, linewidth=1.0)
        ax.plot(it_t, l_t, color=theme.series[0])
        ax.plot(it_v, l_v, color=theme.series[1])
        viz.label_end(ax, it_t[-1], l_t[-1], f"train\n{l_t[-1]:.3f}", theme.series[0])
        viz.label_end(ax, it_v[-1], l_v[-1], f"val\n{l_v[-1]:.3f}", theme.series[1])

        ax.set_xlabel("iteration")
        ax.set_ylabel("cross-entropy loss (nats/token)")
        ax.margins(x=0.14)
        viz.finish(
            ax,
            "Training and validation loss",
            "Val tracking train means the model is still learning, not memorising.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "10-training-loss")


def fig_perplexity(val, out_dir, vocab_size: int):
    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 4.4))
        it = [r["iter"] for r in val]
        ppl = [r["ppl"] for r in val]
        ax.plot(it, ppl, color=theme.series[0], marker="o", markersize=3.5)
        ax.set_yscale("log")

        ax.axhline(vocab_size, color=theme.axis, linewidth=1.4, linestyle=(0, (4, 4)))
        ax.annotate(f"{vocab_size} — uniform guessing over the vocabulary",
                    xy=(it[0], vocab_size), xytext=(2, -14), textcoords="offset points",
                    color=theme.muted, fontsize=9)

        best = min(ppl)
        ax.annotate(
            f"best {best:.1f}\n(the model is effectively choosing\nbetween ~{best:.0f} tokens at each step)",
            xy=(it[ppl.index(best)], best), xytext=(-10, 34), textcoords="offset points",
            ha="right", color=theme.ink2, fontsize=9,
            arrowprops=dict(arrowstyle="-", color=theme.axis, linewidth=1),
        )
        viz.label_end(ax, it[-1], ppl[-1], f"{ppl[-1]:.1f}", theme.series[0])
        ax.set_xlabel("iteration")
        ax.set_ylabel("validation perplexity (log scale)")
        ax.margins(x=0.14)
        viz.finish(
            ax,
            "Validation perplexity",
            "Perplexity is exp(cross-entropy): how many equally-likely tokens the model is torn between.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "11-perplexity")


def fig_schedule(step, val, out_dir):
    """LR schedule and the loss it produced -- as small multiples, not two y-axes.

    A dual-axis chart here would let you draw any correlation you like by
    choosing the scales. Two stacked panels sharing an x-axis say the same thing
    without the invitation to misread it.
    """

    def build(theme: viz.Theme):
        fig, (ax1, ax2) = viz.plt.subplots(
            2, 1, figsize=(7.4, 5.2), sharex=True, gridspec_kw={"height_ratios": [1, 1.5]}
        )
        it_t = [r["iter"] for r in step]
        ax1.plot(it_t, [r["lr"] for r in step], color=theme.series[2])
        ax1.set_ylabel("learning rate")
        peak = max(step, key=lambda r: r["lr"])
        ax1.annotate("warmup ends, cosine decay begins",
                     xy=(peak["iter"], peak["lr"]), xytext=(12, -6),
                     textcoords="offset points", color=theme.muted, fontsize=9)
        for side in ("top", "right"):
            ax1.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax1.spines[side].set_color(theme.axis)

        ax2.plot(it_t, [r["loss"] for r in step], color=theme.series[0])
        ax2.plot([r["iter"] for r in val], [r["loss"] for r in val], color=theme.series[1])
        viz.label_end(ax2, it_t[-1], step[-1]["loss"], "train", theme.series[0])
        viz.label_end(ax2, val[-1]["iter"], val[-1]["loss"], "val", theme.series[1])
        ax2.set_ylabel("loss")
        ax2.set_xlabel("iteration")
        ax2.margins(x=0.10)
        viz.finish(ax2, "", "", theme)
        ax1.text(0.0, 1.16, "The schedule and the loss it produced", transform=ax1.transAxes,
                 color=theme.ink, fontsize=13, fontweight="bold", va="bottom")
        ax1.text(0.0, 1.04,
                 "Two panels, one x-axis — never two y-scales on one plot.",
                 transform=ax1.transAxes, color=theme.muted, fontsize=9.5, va="bottom")
        fig.subplots_adjust(hspace=0.12)
        return fig

    return viz.render_both(build, out_dir, "12-lr-schedule")


def main() -> None:
    p = argparse.ArgumentParser(description="Plot a training run")
    p.add_argument("--run", default="runs/gpt-12m")
    p.add_argument("--out", default="plots")
    args = p.parse_args()

    train, val, step = read_log(args.run)
    with open(os.path.join(args.run, "config.json")) as f:
        cfg = json.load(f)
    vocab = cfg["model"]["vocab_size"]

    fig_loss(train, val, step, args.out, vocab)
    fig_perplexity(val, args.out, vocab)
    fig_schedule(step or train, val, args.out)

    best = min(val, key=lambda r: r["loss"])
    print(
        f"[plot] {len(step)} logged steps, best val loss {best['loss']:.4f} "
        f"(perplexity {best['ppl']:.2f}) at iter {best['iter']}\n"
        f"[plot] figures -> {args.out}/"
    )


if __name__ == "__main__":
    main()
