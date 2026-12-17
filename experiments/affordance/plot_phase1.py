"""Plot transfer and equal-margin drift from the checked Phase 1 tables."""

import argparse
from csv import DictReader
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from experiments.affordance import verify_phase1 as v

INK, MUTED, TEAL = "#122d3c", "#51657a", "#00776f"


def draw(axis, values, labels, limits, ticks, digits):
    axis.set(xlim=limits, ylim=(-0.7, 7.1), xticks=ticks, yticks=[])
    axis.tick_params(axis="x", labelsize=10, colors=MUTED, length=0, pad=8)
    axis.spines[:].set_visible(False)
    axis.grid(axis="x", color="#e0e7ea", linewidth=0.8)
    left, right = limits

    def x(fraction):
        return left + (right - left) * fraction

    for i, name in enumerate(("Radial → arm", "Arm → radial")):
        top = 6.85 - 4 * i
        axis.text(x(-0.27), top, name, color=INK, size=12, weight="bold", va="center")
        for pos, label, color in ((1.14, "60", MUTED), (1.34, "120", TEAL)):
            axis.text(x(pos), top, label, color=color, weight="bold", size=10, ha="right", va="center")
        for j, item in enumerate(labels):
            y = top - j - 0.96
            a, b = values[i][j]
            axis.text(x(-0.055), y, item, size=11, color=MUTED, va="center", ha="right")
            axis.plot([a, b], [y, y], lw=2.8, color="#a8bac5", solid_capstyle="round")
            axis.plot(a, y, "o", color=MUTED, mfc="white", markersize=8, mew=1.8)
            axis.plot(b, y, "o", color=TEAL, markersize=8)
            for val, pos, color in ((a, 1.14, MUTED), (b, 1.34, TEAL)):
                axis.text(x(pos), y, f"{val:.{digits}f}", size=11, va="center", ha="right",
                          color=color, weight="bold" if pos > 1.2 else "normal")
    axis.plot([x(-0.27), x(1.34)], [3.39, 3.39], color="#d3dfe3", lw=1, clip_on=False)


def plot(path):
    _, _, controls, _ = v.verify()
    with (v.RESULTS / "pilot/performance.csv").open(encoding="utf-8", newline="") as stream:
        perf = v.index(list(DictReader(stream)), "direction", "block", "size")
    scores = [[[float(perf[d, b, n]["change"]) for n in v.SIZES] for b in v.BLOCKS]
              for d in v.DIRECTIONS]

    def ratio(direction, size, control):
        row = controls[direction, "combined", size]
        return float(row[control + "_old_dev_q95"]) / float(row["old_active"])

    ratios = [[[ratio(d, n, c) for n in v.SIZES] for c in v.CONTROLS] for d in v.DIRECTIONS]
    fig = Figure(figsize=(12.8, 5.85), dpi=165, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(0.035, 0.925, "More training improved transfer. Equal-margin drift persisted.",
             fontsize=19, weight="bold", color=INK)
    fig.text(0.035, 0.866, "Same block-6 readout site and penalties in both fits",
             fontsize=12, color=MUTED)
    markers = [Line2D([], [], color=color, mfc=fill, mew=1.8, marker="o", ls="", markersize=8)
               for color, fill in ((MUTED, "white"), (TEAL, TEAL))]
    fig.legend(markers, ["60 training groups", "120 training groups"], ncol=2, loc="center right",
               bbox_to_anchor=(0.975, 0.877), frameon=False, labelcolor=INK, fontsize=11,
               handlelength=1, columnspacing=1.6)
    for x, title, detail in (
        (0.035, "Change R² on fresh scenes", "Higher is better. A and B each contain 60 groups."),
        (0.533, "Drift on the original 30 dev scenes", "95th percentile / active reference. Must be below 1."),
    ):
        fig.text(x, 0.765, title, fontsize=15, color=INK, weight="bold")
        fig.text(x, 0.712, detail, fontsize=11, color=MUTED)
    left = fig.add_axes([0.106, 0.168, 0.278, 0.49])
    right = fig.add_axes([0.607, 0.168, 0.265, 0.49])
    right.axvline(1, color="#ac5426", lw=1.8, ls="--", zorder=1.5)
    draw(left, scores, ["A", "B", "Pooled"], (0.53, 0.71), [0.55, 0.60, 0.65, 0.70], 3)
    draw(right, ratios, ["Arc", "Rotation", "Mirror"], (0.72, 3.3), [1, 1.5, 2, 2.5, 3], 2)
    fig.text(0.035, 0.044, "The active reference is the smaller median absolute response to the two real edits. "
             "Neither official test layout was scored.", fontsize=10.5, color=MUTED)
    fig.savefig(path, dpi=fig.dpi, metadata={"Software": "Q4 Phase 1"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Destination PNG")
    plot(parser.parse_args().output)
