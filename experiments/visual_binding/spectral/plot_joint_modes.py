"""Show unrotated modes, test trajectories and alignment with the old physical basis."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib_backend import apply_theme

from .joint_modes import CUTS, MODELS, OUT

ink = "#172e43"
teal = "#006a65"
muted = "#506377"
names = ["x", "y", "x²", "y²"]
colors = ["#1b649c", "#ba5028", "#694b99", "#007763"]


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=320, facecolor="white")
    plt.close(fig)


def title(fig, head, sub):
    fig.text(0.033, 0.948, head, weight="bold", color=ink, size=21)
    fig.text(0.033, 0.906, sub, size=12, color=muted)


def tile(fig, x, y, v, w):
    ax = fig.add_axes([x - w / 2, y, w, w * fig.get_figwidth() / fig.get_figheight()])
    ax.imshow(
        v,
        cmap="RdBu_r",
        vmin=-np.max(abs(v)),
        vmax=np.max(abs(v)),
        interpolation="nearest",
    )
    ax.set_axis_off()


def atlas(stats, arrays):
    fig = plt.figure(figsize=(13.6, 12))
    title(
        fig,
        "Spatial functions from the joint QK spectrum",
        "Modes learned from motion without coordinates. Columns follow score energy on 8 donors. All three maps use 16 held-out assignments.",
    )
    for m, model in enumerate(MODELS):
        s = stats[model]
        a = arrays[model]
        y = 0.85 - m * 0.408
        fig.text(0.033, y, model, weight="bold", size=15, color=ink)
        fig.text(0.033, y - 0.022, "Donor energy", size=11, color=muted)
        for i, (label, desc, arr) in enumerate(
            [
                (
                    "Query coefficient",
                    "Target position",
                    a["query"].mean(0).T.reshape(-1, 9, 9),
                ),
                ("Object score", "Moving object", a["object"].reshape(-1, 9, 9)),
                ("Grid score", "Mean visual field", a["grid"]),
            ]
        ):
            center = y - 0.094 - i * 0.117
            fig.text(0.033, center + 0.005, label, size=12, weight="bold", color=ink)
            fig.text(0.033, center - 0.017, desc, size=11, color=muted)
            for j in range(6):
                x = 0.235 + j * 0.137
                if not i:
                    fig.text(
                        x,
                        y,
                        "Mode " + str(j + 1),
                        ha="center",
                        weight="bold",
                        size=12,
                        color=ink,
                    )
                    fig.text(
                        x,
                        y - 0.022,
                        f"{100 * s['energy'][j]:.1f}%",
                        ha="center",
                        size=11,
                        color=teal,
                    )
                tile(fig, x, center - 0.052, arr[j], 0.092)
    fig.text(
        0.033,
        0.025,
        "Blue = negative, red = positive. Each tile spans ± its own maximum magnitude. Sign is arbitrary but consistent within a column.",
        size=11,
        color=muted,
    )
    save(fig, "modes")


def heat(ax, matrix, labels):
    ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(4), names)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(matrix)), labels)
    ax.tick_params(length=0, labelsize=11)
    for i, row in enumerate(matrix):
        for j, v in enumerate(row):
            ax.text(
                j,
                i,
                f"{v:.2f}".replace("-0.00", "0.00"),
                va="center",
                ha="center",
                size=11,
                color="white" if abs(v) > 0.58 else ink,
            )


def comparison(stats):
    fig, axs = plt.subplots(
        2, 3, figsize=(14, 9), gridspec_kw={"width_ratios": [1, 1, 1.45]}
    )
    fig.subplots_adjust(
        left=0.092, right=0.973, top=0.77, bottom=0.14, hspace=0.54, wspace=0.28
    )
    title(
        fig,
        "Which physical directions do the leading modes recover?",
        "Left and middle show signed alignment for individual modes. Right shows cumulative coverage of the four original Motion directions.",
    )
    for m, model in enumerate(MODELS):
        s = stats[model]
        for j, (label, a) in enumerate(
            [
                ("Query map correlation", s["query_corr"]),
                ("Motion basis cosine", s["motion"]["cosine"]),
            ]
        ):
            ax = axs[m, j]
            heat(ax, a[:6], range(1, 7))
            ax.set_title(label, size=13, color=ink, weight="bold", pad=13)
            if j == 0:
                ax.set_ylabel(model + "   /   Mode", weight="bold", size=12)
        ax = axs[m, 2]
        ax.set_title(
            "Motion score energy covered", size=13, color=ink, weight="bold", pad=13
        )
        for j in range(4):
            ax.plot(
                CUTS[:7],
                100 * np.array(s["motion"]["coverage"])[:7, j],
                color=colors[j],
                marker="os^D"[j],
                lw=1.9,
                ms=5,
                label=names[j],
                ls=["-", "--", "-", "--"][j],
            )
        ax.set(
            ylim=(-3, 105),
            xticks=CUTS[:7],
            yticks=np.arange(0, 101, 25),
            yticklabels=[f"{i}%" for i in range(0, 101, 25)],
        )
        ax.grid(False)
        ax.grid(axis="y", color="#dce3e6")
        ax.legend(
            ncol=4,
            loc="lower right",
            fontsize=10,
            frameon=True,
            columnspacing=0.8,
            handlelength=1.6,
        )
        if m:
            ax.set_xlabel("Number of joint modes")
    fig.text(
        0.033,
        0.04,
        "Left uses the mean held-out query coefficient map. Cosines and coverage use the held-out key Gram. Coverage allows optimal mixing within each span.",
        size=11,
        color=muted,
    )
    save(fig, "alignment")


def transfer(stats, arrays):
    fig = plt.figure(figsize=(13.6, 9))
    title(
        fig,
        "Modes found by moving the object or switching the question",
        "Both fits use the same key metric. Each mode is evaluated on the same 16 held-out movement trajectories, without refitting.",
    )
    for m, model in enumerate(MODELS):
        y = 0.832 - 0.398 * m
        fig.text(0.033, y, model, color=ink, size=14, weight="bold")
        for i, (label, field) in enumerate(
            [("Motion Q", "query"), ("Switch Q", "switch_on_motion")]
        ):
            arr = arrays[model][field].mean(0).T.reshape(-1, 9, 9)
            s = stats[model] if not i else stats[model]["switch"]
            center = y - 0.105 - 0.166 * i
            fig.text(0.033, center, label, weight="bold", color=ink, size=13)
            for j in range(6):
                x = 0.221 + j * 0.14
                if not i:
                    fig.text(
                        x,
                        y,
                        f"Mode {j + 1}",
                        ha="center",
                        weight="bold",
                        color=ink,
                        size=12,
                    )
                tile(fig, x, center - 0.058, arr[j], 0.083)
                fig.text(
                    x,
                    center - 0.082,
                    f"{s['energy'][j] * 100:.1f}%",
                    size=10,
                    ha="center",
                    color=teal,
                )
    fig.text(
        0.033,
        0.035,
        "Percentages show fit energy within each source. Signs and peak magnitudes are arbitrary across fits. Source ranks have not been reordered.",
        color=muted,
        size=11,
    )
    save(fig, "switch")


if __name__ == "__main__":
    apply_theme()
    stats = {m: json.loads((OUT / f"{m}.json").read_text()) for m in MODELS}
    arrays = {m: np.load(OUT / f"{m}.npz") for m in MODELS}
    atlas(stats, arrays)
    comparison(stats)
    transfer(stats, arrays)
