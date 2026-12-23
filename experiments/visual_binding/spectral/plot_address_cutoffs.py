"""Render effective addresses and compare them with the archived intervention."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parents[1] / "results/address-cutoffs"
INK, MUTED, BLUE, RED = "#14212e", "#52667c", "#1f66b3", "#bf591d"
LINE, BAND = "#d7e0e8", "#edf3f9"
plt.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.titlecolor": INK,
        "pdf.fonttype": 42,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=180, facecolor="white")
    plt.close(fig)


def lattice(ax, xy, points, lim):
    from matplotlib.colors import to_rgb

    top, bottom = [
        np.array([to_rgb(c) for c in pair])
        for pair in [("#2d3a8c", "#1b998b"), ("#c8553d", "#e3b23c")]
    ]
    x, y = ((points + 4) / 8).T[..., None]
    rgb = (1 - y) * ((1 - x) * top[0] + x * top[1]) + y * (
        (1 - x) * bottom[0] + x * bottom[1]
    )
    i, j = np.where(np.triu(np.abs(points[:, None] - points).sum(-1) == 1))
    ax.add_collection(
        LineCollection(
            np.stack([xy[i], xy[j]], 1), colors=(rgb[i] + rgb[j]) / 2, lw=0.75
        )
    )
    ax.scatter(*xy.T, s=6, c=rgb, edgecolors="none", zorder=3)
    ax.set(xlim=(-lim, lim), ylim=(lim, -lim), aspect="equal")
    ax.axis("off")


def atlas(data, reader, title):
    fig = plt.figure(figsize=(13, 7.65))
    fig.text(0.022, 0.938, title, weight="bold", fontsize=16)
    fig.text(
        0.022,
        0.886,
        "Mean address over 16 held-out assignments. Color tracks physical position. Each model uses one scale across cutoffs.",
        color=MUTED,
        fontsize=11,
    )
    cuts = [2, 4, 8, 12, 16, 128]
    for row, (name, readouts) in enumerate(data.items()):
        cache = np.load(OUT / f"{name}.npz")
        points = cache["points"]
        pair = slice(0, 2) if reader == "natural" else slice(2, 4)
        xy = cache["addresses"].mean(1)[..., pair]
        lim = np.abs(xy).max() * 1.04
        y = 0.47 - row * 0.37
        fig.text(0.022, y + 0.215, name, weight="bold", fontsize=12)
        for i, metric in enumerate(["Horizontal r", "Vertical r", "Axis balance"]):
            fig.text(0.022, y + 0.079 - i * 0.036, metric, color=MUTED, fontsize=10)
        for j, k in enumerate(cuts):
            x = 0.19 + 0.144 * j
            if not row:
                fig.text(
                    x,
                    0.817,
                    "Full (128)" if k == 128 else f"{k} modes",
                    ha="center",
                    weight="bold",
                    fontsize=11,
                )
            ax = fig.add_axes([x - 0.069, y + 0.112, 0.138, 0.198])
            lattice(ax, xy[cache["cutoffs"].tolist().index(k)], points, lim)
            vals = readouts[reader]["values"][k - 1]
            for i, idx in enumerate([0, 1, 4]):
                fig.text(
                    x,
                    y + 0.079 - i * 0.036,
                    (
                        "<0.001"
                        if idx == 4 and vals[idx] < 0.0005
                        else f"{vals[idx]:.3f}".replace("-", "−")
                    ),
                    ha="center",
                    color=[BLUE, RED, MUTED][i],
                    weight="bold" if i == 0 else "normal",
                )
    fig.add_artist(
        Line2D(
            [0.021, 0.976],
            [0.452, 0.452],
            transform=fig.transFigure,
            color=LINE,
            lw=0.8,
        )
    )
    fig.text(
        0.022,
        0.027,
        "Signed correlations use off-axis positions. Axis balance is the smaller / larger singular value of the linear fit to the mean lattice.",
        color=MUTED,
    )
    save(fig, reader)


def curves(data):
    fig, axs = plt.subplots(2, 3, figsize=(12.8, 6.15))
    fig.subplots_adjust(
        left=0.113, right=0.98, bottom=0.16, top=0.756, wspace=0.22, hspace=0.33
    )
    fig.text(
        0.019,
        0.925,
        "Spatial readout and steering across smoothness cutoffs",
        fontsize=16,
        weight="bold",
    )
    legend = [
        Line2D([], [], color=c, label=l, lw=2.3)
        for c, l in [(BLUE, "Horizontal"), (RED, "Vertical")]
    ]
    legend += [
        Line2D([], [], color=INK, label=l, lw=1.6, ls=ls)
        for ls, l in [("-", "Four-site Δq"), ("--", "Motion fit")]
    ]
    legend += [
        Line2D(
            [], [], color=INK, label="Motion intervention", marker="o", ls="none", ms=5
        )
    ]
    fig.legend(
        handles=legend,
        ncol=5,
        loc="upper left",
        bbox_to_anchor=(0.011, 0.90),
        frameon=False,
        fontsize=10.5,
    )
    ranks = np.arange(1, 129)
    for r, (name, readouts) in enumerate(data.items()):
        source = ["qwen", "llava"][r]
        hits = json.loads(
            (OUT.parent / f"direct-spectrum/{source}-summary.json").read_text()
        )
        fig.text(0.012, 0.62 - 0.34 * r, name, fontsize=11, weight="bold", va="center")
        for col, ax in enumerate(axs[r]):
            ax.set_xscale("log", base=2)
            ax.axvspan(8, 16, color=BAND, zorder=-3)
            ax.set_xticks(
                [1, 2, 4, 8, 16, 32, 64, 128],
                ["1", "2", "4", "8", "16", "32", "64", "128"],
            )
            ax.set(xlim=(0.95, 138), ylim=(-0.065, 1.1), yticks=[0, 0.5, 1])
            if col == 2:
                ax.set_yticklabels(["0%", "50%", "100%"])
            ax.tick_params(length=0, pad=4, labelsize=9)
            ax.grid(axis="y", color=LINE, linewidth=0.75)
            ax.set_axisbelow(True)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if not r:
                ax.set_title(
                    [
                        "Off-axis correlation",
                        "Slope relative to full readout",
                        "Target hits at matched field norm",
                    ][col],
                    fontsize=11.5,
                    weight="bold",
                    pad=9,
                )
            for j, color in enumerate([BLUE, RED]):
                if col == 2:
                    v = hits["xy"[j]]["motion/linear"]["smooth"]["field"]["hits"]
                    ax.plot(
                        [4, 8, 16, 32, 64, 128],
                        np.array(v) / 96,
                        "o-",
                        color=color,
                        lw=1.4,
                        ms=5,
                        markeredgecolor="white",
                        markeredgewidth=0.6,
                    )
                else:
                    for key, style in [("natural", "-"), ("motion", "--")]:
                        y = np.array(readouts[key]["values"])[:, j + 2 * col]
                        if col:
                            y = y / y[-1]
                        ax.plot(
                            ranks,
                            y,
                            style,
                            lw=2.6 if key == "natural" else 1.6,
                            color=color,
                            alpha=0.6 if key == "natural" else 1,
                        )
    fig.text(0.54, 0.078, "Modes retained per head", ha="center", weight="bold")
    fig.text(
        0.019,
        0.022,
        "Shading marks the change from 8 to 16 modes. Readouts use moving objects. Hits use a separate set of 48 fixed scenes with two targets per axis.",
        color=MUTED,
    )
    save(fig, "comparison")


if __name__ == "__main__":
    data = json.loads((OUT / "summary.json").read_text())["models"]
    atlas(data, "natural", "Effective addresses from natural query differences")
    atlas(data, "motion", "Effective addresses from the fitted motion directions")
    curves(data)
