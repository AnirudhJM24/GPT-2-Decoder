"""Look inside the model: attention maps and what the tokenizer did.

Figure 13 draws the ``(T, T)`` attention matrix for a few heads. Every one of
them is lower-triangular -- that white upper-right corner *is* causality, made
visible. Beyond that you can usually spot two recurring motifs in a trained
model: a strong diagonal (attend to yourself / the previous token) and a bright
first column (an "attention sink" -- heads park probability mass on token 0 when
they have nothing better to do, because softmax has to sum to one somewhere).

Figure 14 shows how much of the cache each head's attention is actually using:
the mean distance back that each head looks. Some heads are local, some are
global, and that spread is why you cannot just truncate the KV cache uniformly.

    python -m bench.plot_attention --ckpt runs/gpt-12m/ckpt.pt --out plots
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpt import viz
from gpt.config import GPTConfig
from gpt.model import GPT
from gpt.sample import load
from gpt.tokenizer import BPETokenizer


def fig_attention_grid(maps, tokens, out_dir, picks):
    """A small multiple per (layer, head), sharing one sequential colour scale."""

    def build(theme: viz.Theme):
        from matplotlib.colors import LinearSegmentedColormap

        cmap = LinearSegmentedColormap.from_list("seq", list(theme.ramp))
        # Masked-out cells are painted in the surface colour, so the causal
        # triangle reads as "nothing here" rather than "a very small value".
        cmap = cmap.copy()
        cmap.set_bad(theme.surface)
        n = len(picks)
        fig, axes = viz.plt.subplots(1, n, figsize=(3.1 * n, 3.4))
        axes = np.atleast_1d(axes)
        T = len(tokens)
        upper = np.triu(np.ones((T, T), dtype=bool), k=1)
        for ax, (layer, head) in zip(axes, picks):
            att = maps[layer][0, head, :T, :T].numpy().copy()
            att[upper] = np.nan
            ax.imshow(att, cmap=cmap, aspect="equal", vmin=0, vmax=np.nanmax(att))
            ax.set_title(f"layer {layer}, head {head}", color=theme.ink2,
                         fontsize=10, loc="left", pad=8)
            ax.set_xticks(range(T), tokens, rotation=90, fontsize=6.5)
            ax.set_yticks(range(T), tokens, fontsize=6.5)
            ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.tick_params(length=0, colors=theme.muted)
        axes[0].set_ylabel("query (the token doing the looking)", color=theme.ink2, fontsize=9)
        fig.text(0.5, 0.005, "key (the token being looked at)",
                 ha="center", color=theme.ink2, fontsize=9)
        axes[0].text(0.0, 1.32, "Attention is lower-triangular by construction",
                     transform=axes[0].transAxes, color=theme.ink, fontsize=13,
                     fontweight="bold", va="bottom")
        axes[0].text(0.0, 1.22,
                     "The blank upper-right of every panel is the causal mask: no token may look forward.",
                     transform=axes[0].transAxes, color=theme.muted, fontsize=9.5, va="bottom")
        fig.subplots_adjust(wspace=0.38, top=0.84, bottom=0.22)
        return fig

    return viz.render_both(build, out_dir, "13-attention-maps")


def fig_attention_distance(maps, out_dir):
    """Mean look-back distance per head -- how much cache each head really needs."""

    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 4.4))
        n_layer = len(maps)
        n_head = maps[0].shape[1]
        T = maps[0].shape[2]
        offsets = np.arange(T)[:, None] - np.arange(T)[None, :]  # query - key

        per_layer = []
        for att in maps:
            a = att[0].numpy()  # (nh, T, T)
            # Ignore the first few rows: with almost no context to choose from,
            # every head looks "local" whether it wants to or not.
            dist = (a * offsets[None]).sum(-1)[:, T // 4 :].mean(-1)
            per_layer.append(dist)
        per_layer = np.array(per_layer)  # (L, nh)

        for h in range(n_head):
            ax.plot(range(n_layer), per_layer[:, h], color=theme.muted,
                    alpha=0.45, linewidth=1.2, marker="o", markersize=3)
        ax.plot(range(n_layer), per_layer.mean(1), color=theme.series[0], linewidth=2.4)
        viz.label_end(ax, n_layer - 1, per_layer.mean(1)[-1], "mean over heads", theme.series[0])
        ax.plot([], [], color=theme.muted, alpha=0.45, linewidth=1.2,
                marker="o", markersize=3, label="individual head")
        ax.plot([], [], color=theme.series[0], linewidth=2.4, label="mean over heads")
        ax.legend(loc="upper left", labelcolor=theme.ink2)

        ax.set_xticks(range(n_layer), [f"layer {i}" for i in range(n_layer)])
        ax.set_xlabel("")
        ax.set_ylabel("mean distance looked back (tokens)")
        ax.margins(x=0.20)
        ax.grid(axis="x", visible=False)
        viz.finish(
            ax,
            "How far back each head looks",
            "Heads specialise: some stay local, some reach across the whole context.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "14-attention-distance")


def fig_tokenizer(tok: BPETokenizer, out_dir: str, sample_text: str):
    """Token-length distribution: what the 8K merges actually bought."""

    def build(theme: viz.Theme):
        fig, ax = viz.plt.subplots(figsize=(7.4, 4.2))
        lengths = [len(tok.vocab[i]) for i in sorted(tok.vocab)]
        counts = np.bincount(lengths)[:16]
        x = np.arange(1, len(counts))
        ax.bar(x, counts[1:], width=0.68, color=theme.series[0])
        for xi, c in zip(x, counts[1:]):
            if c:
                ax.annotate(f"{c}", xy=(xi, c), xytext=(0, 4), textcoords="offset points",
                            ha="center", color=theme.ink2, fontsize=8.5)
        rep = tok.compression_report(sample_text)
        ax.annotate(
            f"{rep['bytes_per_token']:.2f} bytes per token on held-out text\n"
            f"(1.00 would mean the merges bought nothing)",
            xy=(0.40, 0.80), xycoords="axes fraction", color=theme.muted, fontsize=9.5,
        )
        ax.set_xticks(x)
        ax.set_xlabel("token length (bytes)")
        ax.set_ylabel("number of tokens in the vocabulary")
        ax.grid(axis="x", visible=False)
        ax.margins(y=0.14)
        viz.finish(
            ax,
            f"What {tok.vocab_size:,} BPE merges learned",
            "Ids 0-255 are single bytes; everything longer is a merge the corpus paid for.",
            theme,
        )
        return fig

    return viz.render_both(build, out_dir, "15-tokenizer-lengths")


def held_out_sample(corpus_path: str, n_bytes: int = 400_000) -> str:
    """The tail of the corpus -- the same region the validation split comes from,
    and text the BPE trainer never saw (it only reads the first 12 MB)."""
    if not os.path.exists(corpus_path):
        return "The morning was cold, and the old man walked slowly." * 200
    size = os.path.getsize(corpus_path)
    with open(corpus_path, encoding="utf-8", errors="ignore") as f:
        f.seek(max(0, size - n_bytes))
        return f.read()


def main() -> None:
    p = argparse.ArgumentParser(description="Visualise attention and the tokenizer")
    p.add_argument("--ckpt", default="runs/gpt-12m/ckpt.pt")
    p.add_argument("--out", default="plots")
    p.add_argument("--text", default="The morning was cold, and the old man walked slowly.")
    p.add_argument("--tokenizer", default=None,
                   help="use a tokenizer directly when no checkpoint exists yet")
    p.add_argument("--corpus", default="data/gutenberg40.txt")
    args = p.parse_args()

    if os.path.exists(args.ckpt):
        model, tok, _ = load(args.ckpt, attn_impl="manual")
    else:
        print(f"[attn] no checkpoint at {args.ckpt}; using a randomly initialised model")
        tok = BPETokenizer.load(args.tokenizer or "data/tokenizer-gutenberg40-8192.json")
        cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=256, n_layer=5,
                        n_head=6, n_embd=384, dropout=0.0, attn_impl="manual")
        model = GPT(cfg).eval()

    ids = tok.encode(args.text)[: model.config.block_size]
    idx = torch.tensor([ids], dtype=torch.long)
    maps = model.attention_maps(idx)
    tokens = [t.replace(" ", "␣").replace("\n", "⏎") for t in tok.tokens(ids)]

    L = model.config.n_layer
    picks = [(0, 0), (L // 2, 1), (L - 1, model.config.n_head - 1)]
    fig_attention_grid(maps, tokens, args.out, picks)
    fig_attention_distance(maps, args.out)
    fig_tokenizer(tok, args.out, held_out_sample(args.corpus))
    print(f"[attn] figures -> {args.out}/")


if __name__ == "__main__":
    main()
