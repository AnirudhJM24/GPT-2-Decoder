"""Shared matplotlib styling.

Every figure in this repo is rendered twice -- once for a light background and
once for a dark one -- so the README looks right in both GitHub themes via a
``<picture>`` element. Colours come from a palette validated for colour-vision
deficiency: the three categorical hues below keep a perceptual separation of
ΔE >= 9 under deuteranopia and >= 20 under normal vision, in both modes.

Rules the charts follow, in case you are borrowing this file:
  * one y-axis, never two (a second scale is a second chart)
  * every series is directly labelled as well as legended, so colour is never
    the only channel carrying identity
  * grid and axes are recessive; the data is the darkest thing on the canvas
  * ordered quantities use one hue light->dark, not a rainbow
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    page: str
    ink: str
    ink2: str
    muted: str
    grid: str
    axis: str
    series: tuple[str, ...]
    ramp: tuple[str, ...]  # sequential blue, light -> dark
    good: str
    critical: str


LIGHT = Theme(
    name="light",
    surface="#fcfcfb",
    page="#f9f9f7",
    ink="#0b0b0b",
    ink2="#52514e",
    muted="#898781",
    grid="#e1e0d9",
    axis="#c3c2b7",
    series=("#2a78d6", "#eb6834", "#1baf7a"),
    ramp=("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"),
    good="#006300",
    critical="#d03b3b",
)

DARK = Theme(
    name="dark",
    surface="#1a1a19",
    page="#0d0d0d",
    ink="#ffffff",
    ink2="#c3c2b7",
    muted="#898781",
    grid="#2c2c2a",
    axis="#383835",
    series=("#3987e5", "#d95926", "#199e70"),
    ramp=("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"),
    good="#0ca30c",
    critical="#d03b3b",
)

THEMES = (LIGHT, DARK)
FONT = ["DejaVu Sans", "system-ui", "sans-serif"]


def apply(theme: Theme) -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": theme.surface,
            "axes.facecolor": theme.surface,
            "savefig.facecolor": theme.surface,
            "font.family": "sans-serif",
            "font.sans-serif": FONT,
            "font.size": 10,
            "text.color": theme.ink,
            "axes.labelcolor": theme.ink2,
            "axes.edgecolor": theme.axis,
            "axes.titlecolor": theme.ink,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 14,
            "axes.labelsize": 10,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": theme.grid,
            "grid.linewidth": 0.8,
            "xtick.color": theme.muted,
            "ytick.color": theme.muted,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2.0,
            "lines.markersize": 4,
            "figure.dpi": 140,
        }
    )


def finish(ax, title: str, subtitle: str = "", theme: Theme = LIGHT) -> None:
    """Left-aligned title with an optional explanatory subtitle underneath.

    Drawn as two ``ax.text`` calls in axes coordinates rather than ``set_title``
    so the two lines cannot collide however long the strings get.
    """
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.axis)
        ax.spines[side].set_linewidth(1.0)

    title_y = 1.115 if subtitle else 1.035
    ax.text(0.0, title_y, title, transform=ax.transAxes, color=theme.ink,
            fontsize=13, fontweight="bold", va="bottom", ha="left")
    if subtitle:
        ax.text(0.0, 1.035, subtitle, transform=ax.transAxes,
                color=theme.muted, fontsize=9.5, va="bottom", ha="left")


def label_end(ax, x, y, text: str, color: str, dx: float = 0.01, **kw) -> None:
    """Direct label at the end of a line, so colour is never the only cue."""
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(6, 0),
        textcoords="offset points",
        color=color,
        fontsize=9,
        fontweight="bold",
        va="center",
        **kw,
    )


def save(fig, out_dir: str, stem: str, theme: Theme) -> str:
    os.makedirs(out_dir, exist_ok=True)
    suffix = "" if theme.name == "light" else "-dark"
    path = os.path.join(out_dir, f"{stem}{suffix}.png")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.35, facecolor=theme.surface)
    plt.close(fig)
    return path


def render_both(build_fn, out_dir: str, stem: str) -> list[str]:
    """Call ``build_fn(theme) -> fig`` once per theme and save both PNGs."""
    paths = []
    for theme in THEMES:
        apply(theme)
        fig = build_fn(theme)
        paths.append(save(fig, out_dir, stem, theme))
    return paths
