"""Draw the Q4-v2 behavioral comparison from a verified summary."""

import argparse
from pathlib import Path

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from ._io import atomic_path, read_json, receipts

BLUE, GREEN, ORANGE, PURPLE = "#0072B2", "#009E73", "#D55E00", "#CC79A7"
INK, MUTED, RULE = "#182B3A", "#465B6E", "#DCE3E8"
LABELS = {"qwen2": "Qwen2-VL 7B", "qwen25": "Qwen2.5-VL 7B",
          "qwen3": "Qwen3-VL 8B", "idefics3": "Idefics3 8B"}
DUAL, SINGLE, CONTROL = "dual_conflict", "single_reach", "diagnostic_controls"
CONDITIONS = [
    (DUAL, "congruent_accuracy", "Congruent", GREEN, "o"),
    (DUAL, "conflict_far_wins_accuracy", "Farther button wins", BLUE, "s"),
    (DUAL, "conflict_short_wins_accuracy", "Shorter arm wins", ORANGE, "D"),
]
DISCRIMINATION = [
    (SINGLE, "balanced_accuracy", "Balanced accuracy", BLUE, "o"),
    (SINGLE, "reach_auc", "Reach AUC", PURPLE, "s"),
]
SLOPES = [
    (SINGLE, "arm_slope", "Arm 16 px longer", BLUE, "s"),
    (SINGLE, "dist_slope", "Button 16 px closer", ORANGE, "D"),
]
DIAGNOSTICS = [
    (CONTROL, "text_numeric_dual_accuracy", "Numeric comparison", PURPLE, "^"),
    (CONTROL, "vis_longer_arm_accuracy", "Longer arm", BLUE, "s"),
    (CONTROL, "vis_closer_button_accuracy", "Closer button", ORANGE, "D"),
    (DUAL, "conflict_mean_accuracy", "Mean conflict accuracy", INK, "o"),
]


def _comparison(ax, summary, series, *, slope=False, threshold=False):
    names = summary["model_order"]
    y = np.arange(len(names))
    ax.set_yticks(y, [] if slope else [LABELS[m] for m in names])
    ax.tick_params(axis="both", length=0, pad=7, labelsize=9)
    ax.set_ylim(len(y) - 0.48, -0.52)
    for split in y[1:] - 0.5:
        ax.axhline(split, lw=0.65, color=RULE, zorder=0)
    if slope:
        ax.axvline(0, color=MUTED, lw=1.1, ls="--", zorder=1)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(x=0.08)
    else:
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks(np.linspace(0, 1, 5))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.axvline(0.50, color=MUTED, lw=1.1, ls="--", zorder=1)
        if threshold:
            ax.axvline(0.75, color=INK, lw=1.3, ls=":", zorder=1)
    ax.grid(axis="x", color=RULE, linewidth=0.55, zorder=0)
    ax.set_axisbelow(True)
    legend = []
    for offset, (task, key, label, color, marker) in zip(np.linspace(-0.29, 0.29, len(series)), series):
        legend.append(Line2D([], [], color=color, marker=marker, lw=1.4, markersize=5, label=label))
        for i, name in enumerate(names):
            metric = summary["models"][name]["metrics"][task][key]
            point, (lo, hi) = metric["estimate"], metric["bootstrap_ci"]
            row = i + (offset if len(series) > 2 else offset * 0.53)
            if point is None:
                ax.text(0.5, row, "Undefined", color=MUTED, ha="center", va="center", fontsize=8)
                continue
            if lo is not None and hi is not None:
                ax.hlines(row, lo, hi, color=color, lw=1.5, zorder=2)
                ax.vlines([lo, hi], row - 0.04, row + 0.04, color=color, lw=1, zorder=2)
            ax.plot(point, row, marker=marker, color=color, mec="white", mew=0.55, ms=6.5, zorder=3)
    if threshold:
        legend.extend([Line2D([], [], color=MUTED, lw=1.1, ls="--", label="50% chance"),
                       Line2D([], [], color=INK, lw=1.3, ls=":", label="75% GO threshold")])
    ax.legend(handles=legend, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False,
              ncol=len(legend), borderaxespad=0, fontsize=9, columnspacing=1.5, handlelength=1.9)


def plot(summary, output):
    """Use matching model rows and separate probability and log-odds axes."""
    output = Path(output)
    count = len(summary["model_order"])
    if not count:
        raise ValueError("No models to plot")
    rows = 0.73 * count
    section = rows + 1.09
    height = 3 * section + 1.32
    style = {"font.family": "DejaVu Sans", "text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
             "axes.spines.top": False, "axes.spines.left": False, "axes.spines.right": False,
             "axes.edgecolor": RULE, "pdf.fonttype": 42}
    with mpl.rc_context(style):
        fig = Figure(figsize=(11.8, height), facecolor="white")
        FigureCanvasAgg(fig)
        decision = summary["decision"]
        status = "    /    Smoke test" if decision["verdict"] == "SMOKE" else ""
        fig.text(0.032, 1 - 0.37 / height, "Can models combine arm length and button distance?",
                 fontsize=17, weight="bold")
        fig.text(0.032, 1 - 0.65 / height,
                 f"Q4-v2 P0-Lite    /    {decision['n_groups']} groups per model    /    "
                 f"95% group-bootstrap intervals    /    {summary['bootstrap']['draws']:,} draws{status}",
                 color=MUTED, fontsize=10)
        headings = ("Dual-panel reachability", "Single-arm reachability", "Diagnostics on the two conflicts")
        for i, title in enumerate(headings):
            top = 0.95 + i * section
            fig.text(0.032, 1 - top / height, chr(65 + i), weight="bold", fontsize=13, va="top", color=BLUE)
            fig.text(0.066, 1 - top / height, title, weight="bold", fontsize=13, va="top")
            bottom = 1 - (top + 0.60 + rows) / height
            if i == 1:
                fig.text(0.593, 1 - top / height, "Semantic log odds per 16 px", fontsize=11,
                         weight="bold", va="top")
                _comparison(fig.add_axes([0.152, bottom, 0.385, rows / height]), summary, DISCRIMINATION)
                _comparison(fig.add_axes([0.593, bottom, 0.376, rows / height]), summary, SLOPES, slope=True)
            else:
                ax = fig.add_axes([0.152, bottom, 0.817, rows / height])
                _comparison(ax, summary, CONDITIONS if i == 0 else DIAGNOSTICS, threshold=i == 0)
        fig.text(0.032, 0.16 / height,
                 "Dashed lines mark chance or zero slope. The GO decision also uses interval and polarity checks.",
                 color=MUTED, fontsize=9)
        names = ["fig1_p0_litmus.png", "fig1_p0_litmus.pdf"]
        for name in names:
            with atomic_path(output / name) as temp:
                fig.savefig(temp, dpi=300, metadata={"CreationDate": None} if name.endswith(".pdf") else None)
        fig.clear()
    receipts(output, names, "fig1_p0_litmus.sha256")
    return [output / name for name in names]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    for path in plot(read_json(args.summary), args.output):
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
