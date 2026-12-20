"""Figure 4 from a Phase 3.5 summary, with one or both frozen models."""

import argparse
from pathlib import Path

from experiments.stroop import plot_summary as theme
from experiments.stroop.counterfactual import OUTPUT, RANDOM, VISUAL
from experiments.visual_binding.common import read_json

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter

NAME = "fig4_counterfactual_and_crossmodel"
MODELS = {"qwen2": ("Qwen2-VL", theme.BLUE, "o"), "qwen25": ("Qwen2.5-VL", theme.ORANGE, "D")}
DIRECTIONS = (
    ("D1", "Redirect    B → C", "c_top1", "C top-1, all scenes", "delta_margin_cb", "C", "B"),
    ("D2", "Intrusion    N → C", "induced_c_error", "C top-1 after a correct baseline",
     "delta_margin_ca", "C", "A"),
    ("D3", "Rescue    B → A", "rescue", "A top-1 after a B error", "delta_margin_iw", "A", "B"),
)
TASK_ROWS = (
    ("D3", "Incongruent ink"),
    ("D4/ink_neutral", "Neutral ink"),
    ("D4/ink_congruent", "Congruent ink"),
    ("D4/word_read_conflict", "Read conflict word"),
    ("D4/word_read_black", "Read black word"),
)
REPLACEMENTS = (("zero", "Zero"), ("vis_ov", "Neutral OV"), ("vis_v_fixed_w", "Neutral V"))
SWAPS = (
    ("H1/aligned/all_heads/post", "All heads · aligned"),
    ("H1/shifted/all_heads/post", "All heads · shifted"),
    ("H1/aligned/all_heads/last", "All heads · aligned, last"),
    ("H1/shifted/all_heads/last", "All heads · shifted, last"),
    ("H2/aligned/word_8/post", "Word heads · aligned"),
    ("H2/shifted/word_8/post", "Word heads · shifted"),
    ("H2/aligned/complement/post", "Complement · aligned"),
    ("H2/shifted/complement/post", "Complement · shifted"),
    *((f"H3/aligned/{lo}-{hi}/post", f"L{lo}–{hi} · aligned")
      for lo, hi in ((15, 18), (19, 21), (22, 24), (25, 27))),
)
READOUTS = (("delta_logp_ink", "Ink", theme.TEAL, "o"),
            ("delta_logp_word", "Printed word", theme.ORANGE, "D"))


def _section(fig, y, letter, title, note, legend=()):
    fig.text(.025, y, letter, color=theme.BLUE, weight="bold", size=15, va="center")
    fig.text(.053, y, title, weight="bold", size=13, va="center")
    fig.text(.025, y - .022, note, size=9.5, color="#445a6e", va="center")
    if legend:
        handles = [Line2D([], [], ls="", marker=m, color=color, label=label, ms=6)
                   for label, color, m in legend]
        fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.985, y),
                   ncol=len(handles), columnspacing=1.4, handletextpad=.25)


def _directions(fig, models):
    legend = []
    for key, data in models.items():
        label, color, marker = MODELS[key]
        legend.append((f"{label}  (n = {data['n_groups']})", color, marker))
    legend.append(("5 controls per model", theme.GRAY, "x"))
    _section(fig, .976, "A", "Counterfactual edits on eight frozen word heads",
             "A = ink color     B = receiver word     C = donor word     N = neutral word"
             "       ·       Error bars show 95% paired group bootstrap intervals.", legend)
    grid = fig.add_gridspec(2, 3, left=.075, right=.98, top=.896, bottom=.692, wspace=.23, hspace=.43)
    margin_axis = None
    for j, (task, title, rate, subtitle, margin, positive, negative) in enumerate(DIRECTIONS):
        for i, metric in enumerate((rate, margin)):
            ax = fig.add_subplot(grid[i, j], sharey=margin_axis if i else None)
            ax.grid(axis="y")
            ax.set_xlim(-.52, 3.52)
            for boundary in (.5, 1.5, 2.5):
                ax.axvline(boundary, color="#e5ebf0", lw=.6, zorder=-1)
            if i == 0:
                ax.set_title(f"{task}    {title}", pad=18, fontsize=11)
                ax.set_ylim(-.06, 1.07)
                ax.set_yticks([0, .5, 1])
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.set_xticks([])
            else:
                margin_axis = ax
                ax.set_title(rf"$\Delta[\log p({positive})-\log p({negative})]$", pad=4, fontsize=10)
                ax.set_xticks(range(4), ["V at fixed\nweights", "Weights at\nfixed V",
                                         "Visual Q", "Visual OV"], fontsize=8.5)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.axhline(0, color=theme.GRAY, lw=.85)
            if j == 0:
                ax.set_ylabel("Top-1 rate" if i == 0 else "Margin change (nats)", labelpad=7)
            undefined = []
            for k, (key, model) in enumerate(models.items()):
                _, color, marker = MODELS[key]
                effects = model["effects"]
                if effects[f"{task}/word_8/{VISUAL[0]}"][metric]["estimate"] is None:
                    undefined.append(MODELS[key][0])
                    continue
                for m, mode in enumerate(VISUAL):
                    x = m + (k - (len(models) - 1) / 2) * .40
                    for offset, draw in zip(np.linspace(-.11, .11, len(RANDOM)), RANDOM):
                        y = effects[f"{task}/{draw}/{mode}"][metric]["estimate"]
                        if y is not None:
                            ax.scatter(x + offset, y, color=theme.GRAY, marker="x", s=14, lw=.9, zorder=2)
                    theme._point(ax, x, effects[f"{task}/word_8/{mode}"][metric], color, marker, size=6)
            if i == 0:
                if len(undefined) == len(models):
                    ax.text(.5, .5, "No eligible baseline trials", transform=ax.transAxes, ha="center",
                            va="center", fontsize=8, color=theme.GRAY, bbox=dict(fc="white", ec="none"))
                elif undefined:
                    subtitle += f"  ·  no eligible {undefined[0]} trials"
                ax.text(.5, 1.05, subtitle, transform=ax.transAxes, ha="center", size=8.5)


def _matrix(fig, models):
    _section(fig, .628, "B", "Task specificity of zeroing and neutral replacement",
             "Changes in accuracy (percentage points) and target minus best rival margin (nats)."
             "   Neutral V holds receiver weights fixed.   A dash marks an untested edit.")
    grid = fig.add_gridspec(1, len(models), left=.026, right=.982, top=.59, bottom=.421, wspace=.06)
    for col, (key, data) in enumerate(models.items()):
        ax = fig.add_subplot(grid[0, col])
        ax.set_axis_off()
        ax.set_xlim(-2.3, 6)
        ax.set_ylim(5.05, -1.85)
        label, color, _ = MODELS[key]
        ax.text(-2.28, -1.1, label, va="center", color=color, weight="bold", fontsize=11)
        for i, (mode, name) in enumerate(REPLACEMENTS):
            ax.text(2*i+1, -1.27, name, ha="center", va="center", weight="bold")
            for h, text in enumerate(("Δ acc.", "Δ margin")):
                ax.text(2*i+h+.5, -.49, text, ha="center", va="center", fontsize=8)
        for j, (task, name) in enumerate(TASK_ROWS):
            ax.text(-2.28, j+.5, name, va="center", size=9)
            for i, (mode, _) in enumerate(REPLACEMENTS):
                cell = data["effects"].get(f"{task}/word_8/{mode}")
                for h, metric in enumerate(("delta_accuracy", "delta_margin")):
                    x = i*2 + h
                    value = cell[metric]["estimate"] if cell else None
                    if value is None:
                        text, fill, alpha = "—", "#f1f4f7", 1
                    else:
                        scaled = value * 100 if h == 0 else value
                        precision = 1 if h == 0 else 2
                        text = f"{scaled:+.{precision}f}" if round(scaled, precision) else "0"
                        fill = theme.TEAL if value >= 0 else theme.ORANGE
                        alpha = .04 + .38 * min(abs(value) / (1 if h == 0 else 6), 1)
                    ax.add_patch(Rectangle((x+.02, j+.04), .96, .92, fc=fill, alpha=alpha, ec="none"))
                    ax.text(x+.5, j+.5, text, ha="center", va="center", fontsize=8.5,
                            color=theme.INK if value is not None else theme.GRAY)
        for x in (2, 4):
            ax.axvline(x, color="white", lw=3)


def _swaps(fig, models):
    _section(fig, .388, "C", "Visual key and value swaps on incongruent ink trials",
             "Neutral donors replace visual K or V for all post-image queries unless labeled “last”."
             "   Layer windows include every head in the indicated blocks.",
             [item[1:] for item in READOUTS])
    grid = fig.add_gridspec(1, 2 * len(models), left=.19, right=.98, top=.312, bottom=.056, wspace=.14)
    axes = []
    for key, model in models.items():
        for mode, title in (("v_vis", "V"), ("k_vis", "K")):
            ax = fig.add_subplot(grid[0, len(axes)], sharex=axes[0] if axes else None)
            label, color, _ = MODELS[key]
            ax.set_title(f"{label}    ·    {title}", fontsize=10.5, color=color, pad=8)
            ax.set_ylim(11.65, -.65)
            ax.set_yticks(range(len(SWAPS)), [text for _, text in SWAPS], fontsize=8.6)
            ax.tick_params(labelleft=not axes, labelsize=8.5)
            ax.grid(axis="x")
            ax.axvline(0, color=theme.GRAY, lw=.9)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.axhspan(3.5, 7.5, color="#eef4f7", zorder=-2)
            for boundary in (3.5, 7.5):
                ax.axhline(boundary, color="#c1d0da", lw=.75)
            for i, (prefix, _) in enumerate(SWAPS):
                stats = model["effects"][f"{prefix}/{mode}"]
                for offset, (metric, _, tint, marker) in zip((-.15, .15), READOUTS):
                    cell = stats[metric]
                    lo, hi = cell["ci95"]
                    y = i + offset
                    ax.hlines(y, lo, hi, color=tint, lw=1.35)
                    ax.plot(cell["estimate"], y, marker=marker, ms=5, color=tint,
                            mec="white", mew=.55, zorder=4)
            axes.append(ax)
    for i, label in enumerate(("H1", "H2", "H3")):
        fig.text(.025, .312 - (i+.5) * .256/3, label, color=theme.BLUE, weight="bold",
                 va="center", ha="left")
    fig.text(.585, .019, r"Change in case-merged $\log p$ (nats)", ha="center", fontsize=10)


def figure(summary):
    models = {k: summary["models"][k] for k in MODELS if k in summary["models"]}
    if not models:
        raise ValueError("Expected at least one completed Phase 3.5 model.")
    fig = plt.figure(figsize=(13.4, 13.5))
    _directions(fig, models)
    _matrix(fig, models)
    _swaps(fig, models)
    return fig


def render(output, summary):
    with plt.rc_context(theme.THEME):
        fig = figure(read_json(summary))
        theme._save(fig, Path(output), NAME)
    return NAME


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=OUTPUT / "summary.json")
    parser.add_argument("--output", type=Path, default=OUTPUT / "figures")
    render(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
