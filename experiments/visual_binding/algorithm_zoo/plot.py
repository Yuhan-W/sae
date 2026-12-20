"""Inspect ground-truth calculations and causal controls."""

import json
import numpy as np
from experiments.visual_binding.addressing.plot_address import plt, colors, style, add_notes, export_figure
from .benchmark import OUT, CENTER
from .model import MIX


def save(fig, name, title, sub, note):
    add_notes(
        fig,
        title=title,
        subtitle=sub,
        caption=note,
        source="Frozen two-block models   /   9 × 9 lattice",
        x=0.042,
        subtitle_y=0.91,
        footer_y=0.025,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / name, formats=["png"], dpi=480, style=style)
    plt.close(fig)


def plot():
    z = np.load(OUT / "geometry.npz")
    results = json.loads((OUT / "summary.json").read_text())
    fig, ax = plt.subplots(2, 4, figsize=(12, 7.4))
    fig.subplots_adjust(
        left=0.098, right=0.965, bottom=0.16, top=0.783, wspace=0.25, hspace=0.34
    )
    for i, (key, name) in enumerate(
        zip(MIX, ["Quadratic", "Fourier", "Discrete ID", "Hybrid"])
    ):
        w = results[key]
        a = ax[0, i]
        # Use the actual, undifferenced query of the center site.
        scores = (
            z[key + "_q"][CENTER] @ z[key + "_k"].T / np.sqrt(z[key + "_k"].shape[1])
        )
        gap = (scores - scores.max()).reshape(9, 9)
        a.imshow(gap, cmap="inferno", vmin=-12, vmax=0)
        a.set_title(name, fontsize=12)
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        if not i:
            a.set_ylabel("Center query", fontsize=11)
        a.set_xlabel(
            "Score rank %d  /  90%% rank %d" % tuple(w["geometry"]["score_rank"]),
            fontsize=9,
        )
        g = z[key + "_g"]
        a = ax[1, i]
        a.plot(range(-3, 4), g[24, 21:28, 0, 0], "o-", color=colors[i], lw=2, ms=5)
        a.set_ylim(-4, 9)
        a.set_xticks([-3, 0, 3])
        a.axhline(0, color="#73808a", lw=0.7)
        a.set_xlabel("Horizontal offset", fontsize=10)
        if not i:
            a.set_ylabel("Horizontal pairing", fontsize=11)
    save(
        fig,
        "fields",
        "Four algorithms with identical natural accuracy",
        "Top: scores relative to the peak, clipped at −12. Bottom: query and key central differences at the center and shifted sites.",
        "The score rank uses all 81 sites after centering over queries and keys. The full lattice is a diagnostic, with six sites occupied per task.",
    )


def controls():
    data = json.loads((OUT / "summary.json").read_text())
    fig = plt.figure(figsize=(12, 7.1))
    gs = fig.add_gridspec(
        1,
        2,
        left=0.217,
        right=0.97,
        top=0.76,
        bottom=0.17,
        width_ratios=[1.18, 1],
        wspace=0.28,
    )
    ax = fig.add_subplot(gs[0, 0])
    methods = [
        "k_add",
        "k_natural_budget",
        "cardinal_add",
        "remove",
        "restore",
        "zero_slope",
        "delete_coordinate",
    ]
    labels = [
        "K-derived XY",
        "XY at natural norm",
        "Natural axis composition",
        "Subtract XY projection",
        "Restore XY projection",
        "Zero coordinate slopes",
        "Delete coordinate branch",
    ]
    x = np.array(
        [[data[n]["corners"][m]["correct"] / 768 for n in MIX] for m in methods]
    )
    ax.imshow(x, aspect="auto", cmap="Blues", vmin=-0.1, vmax=1.15)
    for (j, i), v in np.ndenumerate(x):
        ax.text(
            i,
            j,
            f"{v:.0%}",
            ha="center",
            va="center",
            color="white" if v > 0.5 else "#172b3d",
            fontsize=11,
        )
    ax.set_yticks(range(len(labels)), labels, fontsize=10)
    ax.set_xticks(range(4), ["Quadratic", "Fourier", "ID", "Hybrid"], fontsize=10)
    ax.grid(False)
    ax.set_title("Correct corner reads", fontsize=12)
    b = fig.add_subplot(gs[0, 1])
    mix = json.loads((OUT / "mixture.json").read_text())
    for j, (field, name) in enumerate(
        [
            ("share", "XY score energy"),
            ("remove", "After XY subtraction"),
            ("delete_coordinate", "After branch deletion"),
        ]
    ):
        y = [
            100
            * (
                r["xy_share"]
                if field == "share"
                else r["corners"][field]["correct"] / 256
            )
            for r in mix
        ]
        b.plot(
            range(len(mix)),
            y,
            "o",
            ms=5,
            lw=1.8,
            color=colors[j],
            label=name,
            linestyle=["-", "--", ":"][j],
        )
    b.set_xticks(
        range(len(mix)),
        ["0", ".001", ".003", ".01", ".03", ".1", "⅓", ".5", "1"],
        rotation=40,
        fontsize=9,
    )
    b.set_xlabel("Coordinate weight (sampled values)")
    b.set_ylim(-5, 107)
    b.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 0.02),
        fontsize=8,
        framealpha=0.94,
        frameon=True,
    )
    b.set_title("Changing the hybrid mixture (%)", fontsize=12)
    save(
        fig,
        "controls",
        "Steering and deletion answer different questions",
        "Left: 768 corner commands per model. Right: 256 commands per mixture. The Fourier and ID branches split the remaining weight equally.",
        "XY subtraction acts on the target-minus-center contrast. Whole-branch deletion also removes the fixed radial term.",
    )


if __name__ == "__main__":
    plot()
    controls()
