"""Plot measured per-head projections, with consistent color limits within feature."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .panels import OUT


def render(out, model, heads):
    data = json.loads((out / "laplace.json").read_text())
    bands = np.load(out / "laplace_fields.npz")["motion"]
    fields = np.stack([bands[0], bands[2], bands.sum(0)])
    fig = plt.figure(figsize=(11.4, 9.1), facecolor="white")
    gs = fig.add_gridspec(
        5,
        4,
        left=0.15,
        right=0.985,
        bottom=0.05,
        top=0.88,
        hspace=0.42,
        wspace=0.22,
        height_ratios=[1, 1, 0.87, 0.87, 0.87],
    )
    teal = "#05786c"
    navy = "#19314c"
    orange = "#c35522"
    fig.text(
        0.025,
        0.955,
        f"{model}    /    Where do spatial query directions sit in the spectrum?",
        fontsize=16,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.025,
        0.914,
        f"Score energy per within-head rank, pooled across {heads} heads. First 24 of 128 ranks shown.",
        color=navy,
        fontsize=10,
    )
    fig.text(0.79, 0.914, "●  Motion", color=teal, weight="bold")
    fig.text(0.885, 0.914, "◆  Referent", color=orange, weight="bold")
    for j, name in enumerate(["x", "y", "x²", "y²"]):
        for i, key in enumerate(["share", "gain_share"]):
            ax = fig.add_subplot(gs[i, j])
            if i == 0:
                ax.set_title(name, fontsize=15, color=navy, weight="bold")
                ax.axvspan(8.5, 16.5, color="#ebf0f8")
            vals = [
                100 * np.array(data[m][key])[:24, j] for m in ["motion", "referent"]
            ]
            hi = max(max(v) for v in vals)
            top = 5 * np.ceil(hi / 5)
            ax.bar(np.arange(1, 25), vals[0], width=0.8, color=teal)
            ax.plot(
                np.arange(1, 25),
                vals[1],
                color=orange,
                marker="D",
                markersize=2.6,
                lw=1,
            )
            ax.set(
                xlim=(0.4, 24.6),
                ylim=(0, top * 1.05),
                xticks=[1, 4, 8, 12, 16, 20, 24],
                yticks=[0, top / 2, top],
            )
            ax.yaxis.set_major_formatter("{x:g}%")
            ax.tick_params(labelsize=8, length=2, colors=navy)
            for l in ["top", "right", "left"]:
                ax.spines[l].set_visible(False)
            ax.spines["bottom"].set_color("#bdc8d4")
        scale = np.max(abs(fields[:, j]))
        for i in range(3):
            ax = fig.add_subplot(gs[2 + i, j])
            ax.imshow(
                fields[i, j],
                vmin=-scale,
                vmax=scale,
                cmap="RdBu_r",
                interpolation="nearest",
            )
            ax.axis("off")
            if j == 0:
                fig.text(
                    0.024,
                    (ax.get_position().y0 + ax.get_position().y1) / 2,
                    ["Modes 1–4", "Modes 9–16", "Full field"][i],
                    color=navy,
                    weight="bold",
                    va="center",
                )
    fig.text(0.024, 0.812, "Smoothest\nfirst", color=navy, weight="bold", va="center")
    fig.text(
        0.024, 0.626, "Highest gain\nfirst", color=navy, weight="bold", va="center"
    )
    fig.text(
        0.024,
        0.014,
        "Motion scores on held-out mean key fields    /    Smoothness ranks, signed head sums, one color scale per column",
        fontsize=10,
        color=navy,
    )
    fig.savefig(out / "laplace.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    render(OUT, "LLaVA-1.5-7B", 384)
