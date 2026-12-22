"""Display matched effective addresses without rotating or rescaling individual axes."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib_backend import apply_theme

from .compare_init import MODELS, NAMES, OUT, P

ink = "#162f45"
orange = "#ae5021"
blue = "#206b91"


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=320, facecolor="white")
    plt.close(fig)


def atlas(data):
    fig, axes = plt.subplots(6, 5, figsize=(15.5, 17.2))
    fig.subplots_adjust(
        left=0.235, right=0.99, top=0.862, bottom=0.095, wspace=0.1, hspace=0.38
    )
    fig.text(
        0.033,
        0.955,
        "Effective addresses of a moving object before and after rotary position encoding",
        size=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.033,
        0.904,
        "K-only ridge fits x and y from object keys. Motion ΔQ uses the change in the last prompt token’s query as the object moves and the question stays fixed.\n"
        "Both use four axial positions (±3 steps) in 8 donor scenes. Each grid averages 16 held-out scenes. RoPE refers to the current layer’s rotation.",
        linespacing=1.55,
        size=11,
        color=ink,
    )
    c = np.stack(
        [0.47 + 0.085 * P[:, 1], 0.5 + 0.068 * P[:, 0], 0.48 - 0.085 * P[:, 1]], -1
    )
    for m, model in enumerate(MODELS):
        for a, reader in enumerate(["ridge_pre", "ridge", "natural"]):
            i = m * 3 + a
            row = axes[i]
            y = row[0].get_position().y0 + row[0].get_position().height / 2
            fig.text(0.033, y + 0.024, model, size=13, color=ink, weight="bold")
            fig.text(
                0.033,
                y + 0.003,
                ["K-only ridge fit", "K-only ridge fit", "Motion ΔQ"][a],
                size=13,
                weight="bold",
                color=[blue, blue, orange][a],
            )
            fig.text(
                0.033,
                y - 0.015,
                [
                    "Fit and read object K\nbefore RoPE",
                    "Fit and read object K\nafter RoPE",
                    "Last-token Q after RoPE\nreads object K after RoPE",
                ][a],
                va="top",
                size=11.5,
                linespacing=1.35,
                color=ink,
            )
            for j, ax in enumerate(row):
                if j:
                    d = data[model][NAMES[j - 1]][reader]
                    pos = np.array(d["grid"])
                    rx, ry = d["r"]
                    ax.text(
                        0.5,
                        -0.087,
                        f"x {rx:+.2f}    y {ry:+.2f}",
                        transform=ax.transAxes,
                        ha="center",
                        color=ink,
                        size=11,
                    )
                else:
                    pos = P
                if i == 0:
                    ax.set_title(
                        [
                            "Physical grid",
                            "Random init 1",
                            "Random init 2",
                            "Random init 3",
                            "Trained",
                        ][j],
                        color=ink,
                        weight="bold",
                        pad=12,
                        size=13,
                    )
                pos = (pos / abs(pos).max()).reshape(9, 9, 2)
                for mesh in [pos, pos.transpose(1, 0, 2)]:
                    ax.plot(
                        mesh[:, :, 0],
                        mesh[:, :, 1],
                        color="#99a8b2",
                        lw=0.78,
                        alpha=0.85,
                    )
                ax.scatter(
                    *pos.reshape(-1, 2).T,
                    c=c,
                    s=11,
                    zorder=3,
                    edgecolors="white",
                    linewidth=0.2,
                )
                ax.set(xlim=(-1.09, 1.09), ylim=(1.09, -1.09), aspect="equal")
                ax.set_axis_off()
    fig.text(
        0.033,
        0.032,
        "x and y report Pearson correlations with physical coordinates across held-out, off-axis positions before averaging the grids.\n"
        "Color follows physical position. Each panel uses equal scaling on both axes, with no rotation or sign adjustment.",
        linespacing=1.5,
        size=11,
        color=ink,
    )
    save(fig, "addresses")


def rotation(data):
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.3))
    fig.subplots_adjust(
        left=0.093, right=0.98, top=0.81, bottom=0.16, wspace=0.27, hspace=0.4
    )
    fig.text(
        0.03,
        0.93,
        "Object-key geometry before and after the current rotary operation",
        size=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.03,
        0.88,
        "Each point averages 24 trajectories. Pre-RoPE keys retain all upstream position effects.",
        size=11,
        color=ink,
    )
    for m, model in enumerate(MODELS):
        for j, (field, title) in enumerate(
            [
                ("four", "Four-feature energy"),
                ("cosine", "Cosine of x and y directions"),
                ("sv_ratio", "Axis singular value ratio"),
            ]
        ):
            ax = axes[m, j]
            ax.set_title(title, color=ink, weight="bold", size=12, pad=8)
            for col, name in enumerate(NAMES):
                d = data[model][name]
                ax.plot(
                    [col - 0.1, col + 0.1],
                    [d[t][field] for t in ["pre", "post"]],
                    color="#9daeb8",
                    lw=1.5,
                )
            for offset, t, clr, label, mark in [
                (-0.1, "pre", blue, "Before", "o"),
                (0.1, "post", orange, "After", "s"),
            ]:
                ax.scatter(
                    np.arange(4) + offset,
                    [data[model][n][t][field] for n in NAMES],
                    s=55,
                    label=label,
                    c=clr,
                    marker=mark,
                    zorder=3,
                )
            ax.set(
                ylim=(-0.13, 1.06),
                xticks=np.arange(4),
                xticklabels=[
                    "Random init 1",
                    "Random init 2",
                    "Random init 3",
                    "Trained",
                ],
                xlim=(-0.45, 3.45),
            )
            ax.grid(False)
            ax.grid(axis="y", color="#dfE5eb")
            if j == 0:
                ax.set_ylabel(model, weight="bold", size=13)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.98, 0.913),
        frameon=False,
        ncol=2,
    )
    fig.text(
        0.03,
        0.05,
        "Linear axes come from standardized x and y. A singular value ratio near zero means that one linear combination dominates.",
        size=11,
        color=ink,
    )
    save(fig, "rotation")


if __name__ == "__main__":
    apply_theme()
    data = {
        m: {n: json.loads((OUT / f"{m}-{n}.json").read_text()) for n in NAMES}
        for m in MODELS
    }
    atlas(data)
    rotation(data)
