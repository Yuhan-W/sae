"""Figure 6. Clean path clamping and Idefics3 validation from a Phase 4.1 snapshot."""

import argparse
import math
from pathlib import Path

from experiments.stroop import plot_summary as theme
from experiments.stroop.path_conditions import IDEFICS_WINDOWS
from experiments.stroop.phase41_conditions import PRIMARY, clamp_paths
from experiments.stroop.phase41_summary import OUTPUT
from experiments.visual_binding.common import read_json

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

NAME = "fig6_phase41_closure"
MUTED = "#486175"
STYLES = [(theme.BLUE, "o"), (theme.ORANGE, "D"), (theme.TEAL, "^"), ("#885995", "s")]
MODES = ("vis_ov", "text_ov", "vis_v_fixed_w", "vis_w_fixed_v")
MODE_LABELS = ("Visual OV", "Text OV", "V only", "W only")


def _section(fig, y, letter, title, detail):
    fig.text(.025, y, letter, fontsize=16, weight="bold", color=theme.BLUE, va="center")
    fig.text(.053, y, title, fontsize=13.5, weight="bold", va="center")
    fig.text(.025, y - .024, detail, fontsize=9.6, color=MUTED, va="center")


def _axis(fig, slot, title, labels, ylabel, *, rate=False, log=False):
    ax = fig.add_subplot(slot)
    ax.set_title(title, fontsize=10.7, pad=10)
    ax.set_ylabel(ylabel, labelpad=5)
    ax.set_xlim(-.5, len(labels) - .5)
    ax.set_xticks(range(len(labels)), labels, fontsize=8.5)
    ax.tick_params(axis="x", pad=6)
    ax.grid(axis="y")
    if rate:
        ax.set_ylim(-.06, 1.06)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    elif log:
        ax.set_yscale("log")
        ax.minorticks_off()
    else:
        ax.axhline(0, color=theme.GRAY, lw=.85)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(y=.14)
    return ax


def _handles(labels):
    return [Line2D([], [], ls="", marker=marker, color=color, ms=5.5, label=label)
            for label, (color, marker) in zip(labels, STYLES)]


def _draw(ax, series, *, connect=False, missing="Awaiting results"):
    visible = False
    for i, (label, points) in enumerate(series.items()):
        color, marker = STYLES[i]
        offset = (i - (len(series) - 1) / 2) * .17
        xs, ys = [], []
        for j, point in enumerate(points):
            if not point or point.get("estimate") is None:
                continue
            visible = True
            x = j + offset
            theme._point(ax, x, point, color, marker, 5.8)
            xs.append(x)
            ys.append(point["estimate"])
        if connect and len(xs) == len(points):
            ax.plot(xs, ys, color=color, lw=1.1, alpha=.55, zorder=1)
    if not visible:
        ax.text(.5, .52, missing, ha="center", va="center", transform=ax.transAxes, color=MUTED,
                bbox=dict(facecolor="white", edgecolor="none"))
    ax.legend(handles=_handles(series), loc="upper center", bbox_to_anchor=(.5, -.23),
              ncol=2 if len(series) == 4 else len(series), fontsize=8.5, handletextpad=.25, columnspacing=1.1)


def _paths(fig, models):
    labels, triples = [], []
    for model in ("qwen2", "qwen25"):
        effects = models.get(model, {}).get("effects", {})
        cohort = "t0_B_t1_A" if model == "qwen2" else "all"
        for name, (clamp, _) in clamp_paths(model).items():
            base = effects.get(name, {}).get(cohort, {})
            word = effects.get(clamp, {}).get(cohort, {})
            triples.append([base, word, word.get("random_mean", {})])
            prefix = "Qwen2  T0" if model == "qwen2" else "Qwen2.5  " + name.split("/")[1].replace("U_hard", "Hard")
            labels.append(prefix + ("\nL19–21" if name.endswith(("window", "19-21")) else "\n8 heads"))
    n2 = triples[0][0].get("n", "–")
    n25 = triples[2][0].get("n", "–")
    _section(fig, .970, "A", "How much of the upstream effect survives a visual clamp?",
             f"Qwen2 uses T1 → T0 on natural word-to-ink pairs (n = {n2}).  Qwen2.5 swaps neutral values "
             f"on all scenes (n = {n25}).  Both clamps restore the live conflict baseline.")
    grid = fig.add_gridspec(1, 2, left=.063, right=.984, top=.896, bottom=.747, wspace=.18)
    for i, (key, title, label) in enumerate((
            ("delta_margin_iw", "Ink versus printed word", r"$\Delta M_{\mathrm{iw}}$  (nats)"),
            ("delta_word8_dla", "Total attribution of the eight word heads", r"$\Delta\,\mathrm{DLA}_{\mathrm{word}\,8}$"))):
        ax = _axis(fig, grid[i], title, labels, label)
        ax.axvline(1.5, color="#a1b0bc", lw=.8)
        ax.axvspan(3.5, 5.5, color="#f2f6fa", zorder=-2)
        _draw(ax, {name: [group[j].get(key) for group in triples] for j, name in enumerate(
            ("Upstream only", "Word clamp", "Random clamp (mean of 5)"))}, missing="No eligible Qwen scenes")


def _get(results, name, metric, cohort="all"):
    return results.get(name, {}).get(cohort, {}).get(metric)


def _validation(fig, model):
    effects, free = model.get("effects", {}), model.get("free_gen_summary", {})
    _section(fig, .654, "B", "Idefics3-8B-Llama3   ·   Answer boundary and greedy decoding",
             "Mass compares bare forms with all four forms on the same conflict prompts.  Greedy decoding "
             "allows six tokens.  Rescue measures ink recovery after a printed-word error.  Hard denotes U_hard.")
    grid = fig.add_gridspec(1, 4, left=.063, right=.984, top=.580, bottom=.432, wspace=.36,
                            width_ratios=[.86, 1.4, 1.02, 1.34])
    ax = _axis(fig, grid[0], "Candidate coverage", ["T0", "Hard"], "Probability", log=True)
    mass = {label: [_get(free, t + "/rec_conflict", key) for t in PRIMARY]
            for label, key in (("Bare", "bare_candidate_mass"), ("All four", "candidate_mass"))}
    positive = [v for points in mass.values() for point in points if point
                for v in (point["estimate"], *point.get("ci95", ())) if v is not None and v > 0]
    decades = max(2, math.ceil(-math.log10(min(positive, default=1e-6))))
    ax.set_yticks([10. ** -i for i in range(0, decades + 1, math.ceil(decades / 6))])
    ax.set_ylim(.7 * 10. ** -decades, 1.5)
    _draw(ax, mass)

    for i, metric in enumerate(("accuracy", "rescue"), 1):
        labels, forced, greedy = [], [], []
        for t in PRIMARY:
            for mode, text in (("", "Base"), ("vis_ov", "Visual"), ("text_ov", "Text")):
                if not mode and metric == "rescue":
                    continue
                name = f"D3/{t}/word_8/{mode}" if mode else f"{t}/rec_conflict"
                labels.append(t.replace("U_hard", "Hard") + "\n" + text)
                forced.append(_get(effects, name, metric) if mode else _get(free, name, "forced_accuracy"))
                greedy.append(_get(free, name, metric))
        ax = _axis(fig, grid[i], "Conflict " + metric, labels, "Correct ink" if i == 1 else "Rescued", rate=True)
        ax.axvline(len(labels) / 2 - .5, color="#a1b0bc", lw=.8)
        _draw(ax, {"Forced": forced, "Greedy": greedy},
              missing="No printed-word errors" if i == 2 and model else "Awaiting Idefics3")

    ax = _axis(fig, grid[3], "D3 across prompts", ["T0", "U0", "U1", "Hard"], r"$\Delta M_{\mathrm{iw}}$  (nats)")
    _draw(ax, {label: [_get(effects, f"D3/{t}/word_8/{mode}", "delta_margin_iw")
                       for t in ("T0", "U0", "U1", "U_hard")] for label, mode in zip(MODE_LABELS, MODES)})


def _transfer(fig, model):
    effects = model.get("effects", {})
    _section(fig, .322, "C", "Idefics3   ·   Visible color transfer and depth",
             "Visible unseen requires pink or brown ink or printed text.  Classic excludes both colors from "
             "all three roles.  Counts give eligible printed-word errors.  H3 swaps all heads in each window.")
    grid = fig.add_gridspec(1, 3, left=.063, right=.984, top=.247, bottom=.099, wspace=.27)
    cohorts = ("all", "visible_unseen_color", "classic_color")
    for i, template in enumerate(PRIMARY):
        prefix = f"D3/{template}/word_8/"
        counts = [(_get(effects, prefix + "vis_ov", "rescue", cohort) or {}).get("denominator", "–")
                  for cohort in cohorts]
        labels = [f"{key}\nn = {count}" for key, count in zip(("All", "Visible unseen", "Classic"), counts)]
        ax = _axis(fig, grid[i], template.replace("U_hard", "Hard") + "   ·   D3 rescue", labels, "Rescued", rate=True)
        _draw(ax, {label: [_get(effects, prefix + mode, "rescue", cohort) for cohort in cohorts]
                   for label, mode in zip(MODE_LABELS, MODES)}, missing="No printed-word errors" if model else "Awaiting Idefics3")
    ax = _axis(fig, grid[2], "T0   ·   H3 depth profile", [w.replace("-", "–") for w in IDEFICS_WINDOWS],
               r"$\Delta\log p(\mathrm{word})$  (nats)")
    _draw(ax, {label: [_get(effects, f"H3/T0/{w}/{mode}", "dB") for w in IDEFICS_WINDOWS]
               for label, mode in (("Visual values", "v_vis"), ("Visual keys", "k_vis"))}, connect=True)
    fig.text(.063, .009, "Points show scene means with 95% group-bootstrap intervals.  "
             "V only changes visual values.  W only changes attention weights.  Blank estimates have no eligible scenes.",
             fontsize=9, color=MUTED)


def figure(summary):
    models = summary["models"]
    if not models:
        raise ValueError("Expected at least one completed model.")
    fig = plt.figure(figsize=(15.8, 13.6))
    _paths(fig, models)
    _validation(fig, models.get("idefics3", {}))
    _transfer(fig, models.get("idefics3", {}))
    return fig


def render(output, summary):
    with plt.rc_context(theme.THEME):
        theme._save(figure(read_json(summary)), Path(output), NAME)
    return NAME


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=OUTPUT / "summary.json")
    parser.add_argument("--output", type=Path, default=OUTPUT / "figures")
    render(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
