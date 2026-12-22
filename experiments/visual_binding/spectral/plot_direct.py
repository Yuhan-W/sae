"""Display all spectral cuts and held-out composition controls."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .direct_analysis import OUT

ink = "#20384c"
teal = "#04796c"
rust = "#c3582a"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#bccad2",
        "axes.titleweight": "bold",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
    }
)


def spectrum(models, match):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.095, right=0.98, bottom=0.158, top=0.78, hspace=0.18, wspace=0.14
    )
    names = {
        "projected": "No rescaling",
        "qnorm": "Equal query norm",
        "field": "Equal centered score norm",
    }
    fig.text(
        0.02,
        0.92,
        "Direct query intervention    /    " + names[match],
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.02, 0.855, "Share of commands retrieving the requested color", fontsize=11
    )
    fig.text(0.49, 0.855, "Smoothest first", color=teal, weight="bold")
    fig.text(0.625, 0.855, "Highest gain first", color=rust, weight="bold")
    fig.text(0.778, 0.855, "●  Motion      ◇  Referent", weight="bold")
    for j, (panel, title) in enumerate(
        zip(
            ["x", "y", "corners", "angle"],
            ["Horizontal", "Vertical", "Four corners", "Equal radius"],
        )
    ):
        for i, (name, m) in enumerate(models.items()):
            ax = axes[i, j]
            ax.set_axisbelow(True)
            if i == 0:
                ax.set_title(title, pad=9)
            ax.grid(axis="y", color="#d6dfe6", linewidth=0.7)
            ax.set_ylim(-0.04, 1.04)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
            ax.set_xticks(range(6), ["4", "8", "16", "32", "64", "128"])
            ax.tick_params(length=0, pad=4)
            if j == 0:
                ax.set_ylabel(name, weight="bold", labelpad=8)
            tag = "linear" if j < 2 else "curved"
            for order, color in [("smooth", teal), ("gain", rust)]:
                for source, symbol, style, fill in [
                    ("motion", "o", "-", color),
                    ("referent", "D", "--", "white"),
                ]:
                    v = m[panel][source + "/" + tag][order][match]["hits"]
                    ax.plot(
                        np.arange(6),
                        np.array(v) / m[panel]["n"],
                        style,
                        marker=symbol,
                        c=color,
                        ms=4,
                        mfc=fill,
                        lw=1.7,
                    )
    fig.text(
        0.5,
        0.064,
        "Directions retained per head     ·     128 restores the complete command",
        ha="center",
        weight="bold",
    )
    fig.text(
        0.5,
        0.015,
        "48 test images per layout. Linear commands for horizontal and vertical targets. Linear plus quadratic commands for corners and equal-radius targets.",
        ha="center",
        fontsize=9,
    )
    fig.savefig(OUT / (match + ".png"), dpi=155)
    plt.close(fig)


def composition(c):
    fig, ax = plt.subplots(figsize=(11, 4.7))
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.18, top=0.75)
    fig.text(
        0.03,
        0.91,
        "LLaVA-1.5-7B    /    Diagonal retrieval after axial fitting",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.03,
        0.83,
        "Correct out of 24 scenes per layout. The six transfer layouts use the same scene groups.",
        fontsize=11,
    )
    groups = [
        "test",
        "reference",
        "translated",
        "rescaled",
        "irregular",
        "combined",
        "competing_diagonals",
    ]
    for i, (method, color, title) in enumerate(
        [
            ("axis", teal, "Composed axes"),
            ("rank_matched", rust, "Rank one, matched norm"),
            ("random", "#91a2b1", "Random, matched norm"),
            ("full_q", "#344965", "Target Q interchange"),
        ]
    ):
        y = [c[k][method]["hits"][-1] for k in groups]
        b = ax.bar(np.arange(7) + (i - 1.5) * 0.2, y, 0.18, color=color, label=title)
        ax.bar_label(b, padding=2, fontsize=9)
    ax.set_xticks(
        range(7),
        [
            "Original test",
            "Reference",
            "Translated",
            "Rescaled",
            "Irregular",
            "Combined",
            "Competing\ndiagonals",
        ],
    )
    ax.set_ylim(0, 27)
    ax.set_yticks([0, 6, 12, 18, 24])
    ax.grid(axis="y", alpha=0.23)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=6)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, frameon=False)
    fig.savefig(OUT / "composition.png", dpi=155)
    plt.close(fig)


def axes_plot(models):
    fig, axs = plt.subplots(2, 3, figsize=(10.7, 5.7), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.095, right=0.98, top=0.805, bottom=0.14, wspace=0.14, hspace=0.2
    )
    fig.text(
        0.025,
        0.924,
        "From smooth modes to target selection",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.025,
        0.865,
        "Motion directions   /   48 held-out scenes   /   96 commands per axis",
        fontsize=10,
    )
    fig.text(0.69, 0.87, "●  Horizontal", color=rust, weight="bold")
    fig.text(0.84, 0.87, "◆  Vertical", color=teal, weight="bold")
    for i, (name, d) in enumerate(models.items()):
        prior = json.loads(
            (
                OUT.parent / ("llava-ab" if i else "qwen2-laplace") / "laplace.json"
            ).read_text()
        )
        energy = np.array(prior["motion"]["share"]).cumsum(0)[[3, 7, 15, 31, 63, 127]]
        for j, ax in enumerate(axs[i]):
            ax.axvspan(1, 2, color="#edf2f7")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dae1e9", lw=0.7)
            if not i:
                ax.set_title(
                    [
                        "Donor score energy",
                        "Test field cosine",
                        "Target hits at equal field norm",
                    ][j],
                    fontsize=10,
                    pad=9,
                )
            if not j:
                ax.set_ylabel(name, weight="bold", labelpad=10)
            ax.set_xticks(range(6), ["4", "8", "16", "32", "64", "128"])
            ax.set_ylim(-0.03, 1.05)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.tick_params(length=0, pad=5, labelsize=9)
            for k, p in enumerate(["x", "y"]):
                v = d[p]["motion/linear"]["smooth"]
                y = [energy[:, k], v["cos"], np.array(v["field"]["hits"]) / 96][j]
                ax.plot(
                    range(6), y, color=[rust, teal][k], marker=["o", "D"][k], ms=4, lw=2
                )
    fig.text(
        0.5,
        0.036,
        "Smooth modes retained per head    /    Shading marks the change from 8 to 16 modes",
        ha="center",
    )
    fig.savefig(OUT / "axes.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    models = {
        label: json.loads((OUT / (n + "-summary.json")).read_text())
        for n, label in [("qwen", "Qwen2-VL"), ("llava", "LLaVA-1.5")]
    }
    for match in ("projected", "qnorm", "field"):
        spectrum(models, match)
    composition(models["LLaVA-1.5"]["composition"])
    axes_plot(models)
