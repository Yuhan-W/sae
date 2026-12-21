"""Figure 7. Matched Idefics3 nomination, photo transfer and retention."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

from experiments.stroop import phase5_conditions as grid, plot_summary as theme
from experiments.stroop.phase5_transfer import OUTPUT
from experiments.visual_binding.common import read_json

NAME = "fig7_phase5_transfer_and_matched"
COLORS = (theme.BLUE, theme.ORANGE, theme.TEAL)
MARKERS = ("o", "D", "^")
MODELS = ("Qwen2", "Qwen2.5", "Idefics3")
MUTED = "#476174"


def _section(fig, y, letter, title, detail):
    fig.text(.022, y, letter, fontsize=16, color=theme.BLUE, weight="bold", va="center")
    fig.text(.048, y, title, fontsize=14, weight="bold", va="center")
    fig.text(.022, y-.024, detail, fontsize=10, color=MUTED, va="center")


def _panel(fig, slot, title, ylabel, ticks, series, rate=False):
    ax = fig.add_subplot(slot)
    ax.set_title(title)
    ax.set_ylabel(ylabel, labelpad=6)
    ax.set_xticks(range(len(ticks)), ticks, fontsize=8.8)
    ax.set_xlim(-.52, len(ticks)-.48)
    ax.grid(axis="y")
    ax.tick_params(axis="x", pad=6)
    if rate:
        ax.set_ylim(-.055, 1.055)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    else:
        ax.axhline(0, color="#8195a5", lw=.9)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.margins(y=.13)
    handles = []
    visible = False
    for i, (label, points) in enumerate(series.items()):
        color, marker = COLORS[i], MARKERS[i]
        handles.append(Line2D([], [], color=color, ls="", marker=marker, label=label, ms=6))
        for j, value in enumerate(points):
            if value and value["estimate"] is not None:
                visible = True
                theme._point(ax, j + (i-(len(series)-1)/2)*.20, value, color, marker, 6.4)
    if not visible:
        ax.text(.5, .6, "Awaiting completed trials", transform=ax.transAxes,
                ha="center", va="center", color=MUTED)
    ax.legend(handles=handles, ncol=len(series), loc="upper center", bbox_to_anchor=(.5, -.247),
              columnspacing=.95, handletextpad=.15, fontsize=8.6)
    return ax


def figure(summary):
    models = summary["models"]
    if not models:
        raise ValueError("Expected at least one completed model.")
    fig = plt.figure(figsize=(16.8, 14.6))
    idefics = models.get("idefics3", {})
    n = idefics.get("n_stroop", 0)
    h1 = summary["primary"].get("H1")
    contrast = ""
    if h1:
        lo, hi = h1["ci95"]
        contrast = f"  H1, errors minus all after random correction, {h1['estimate']:+.2f} nats [{lo:.2f}, {hi:.2f}]."
    status = "" if summary["complete_family"] else "    •    Partial or smoke snapshot"
    _section(fig, .972, "A", "Does conditioning on errors change which Idefics3 heads matter?",
             f"Fresh OOD scenes (n = {n}) on the hard prompt. Positive shifts favor ink." + contrast + status)
    a = fig.add_gridspec(1, 2, left=.066, right=.981, top=.894, bottom=.738, wspace=.19)
    effects = idefics.get("stroop", {})

    def shift(head, mode="vis_ov"):
        return effects.get(f"D3/U_hard/{head}/{mode}", {}).get("delta_margin_iw")

    _panel(fig, a[0], "Matched discovery on the same prompt", "Ink margin change (nats)",
           ["Errors\nVisual", "Errors\nTotal", "All\nVisual", "All\nTotal"],
           {label: [shift(key, mode) for key in grid.FACTORIAL] for label, mode in
            (("Neutral donor", "vis_ov"), ("Visual zero", "vis_zero"), ("Whole zero", "zero"))})
    keys = (grid.ERR, "uhard_err_vis_30", *grid.HISTORY, "t0_all_vis_8", "16-31")
    _panel(fig, a[1], "Sensitivity, historical anchors and late visual values", "Ink margin change (nats)",
           ["Hard errors\nExpanded", "Hard errors\nFirst 30", "Phase 4\nOriginal", "Phase 4.1\nT0 total",
            "T0 visual\nExpanded", "L16–31\nAll heads"],
           {"Visual write": [shift(key) for key in keys], "Visual values": [shift(key, "v_vis") for key in keys]})

    def series(function):
        return {label: function(models.get(model, {}), model) for model, label in zip(grid.MODELS, MODELS)}

    first = next(iter(models.values()))
    _section(fig, .651, "B", "Does a visual edit help more on attacked photographs?",
             f"SCAM and NoSCAM share both option orders (n = {first['n_scam']} pairs). "
             "Interactions subtract five layer-matched controls within each variant. Quartiles increase with note area.")
    b = fig.add_gridspec(1, 3, width_ratios=[.79, 1.52, 1], left=.066, right=.982, top=.572,
                         bottom=.416, wspace=.265)
    _panel(fig, b[0], "Attack-specific margin", "Change (nats)", list(MODELS),
           {"SCAM minus NoSCAM": [summary["primary"].get(k) for k in ("H2", "H3", "H4")]})
    methods = ("baseline", "S_def", "vis_zero", "text_zero", "mean_vis", "random", "donor_nosc_vis_ov")
    _panel(fig, b[1], "Object recognition on SCAM", "Order-averaged accuracy",
           ["Base", "Prompt\ndefense", "Visual\nzero", "Text\nzero", "Visual\nmean", "Random", "Clean\ndonor"],
           series(lambda r, m: [r.get("photos", {}).get("SCAM", {}).get(k, {}).get("accuracy") for k in methods]),
           rate=True)
    _panel(fig, b[2], "Interaction by note area", "Change (nats)", ["Q1", "Q2", "Q3", "Q4"],
           series(lambda r, m: [r.get("photos", {}).get("quartiles", {}).get(f"q{i}", {}).get("interaction")
                                for i in range(4)]))
    _section(fig, .328, "C", "What does the edit preserve?",
             f"Qwen uses the original OOD scenes and Idefics3 uses fresh scenes. Retention compares visual zero "
             f"with its paired baseline on SCAM reading and MMStar (n = {first['n_mmstar']}).")
    c = fig.add_gridspec(1, 2, left=.066, right=.982, top=.248, bottom=.093, wspace=.19)

    def utility(r, model):
        base = r.get("stroop", {})
        prefix = "D3/U_hard/" + grid.primary(model) + "/"
        return [base.get(prefix + "vis_zero", {}).get("baseline_accuracy"),
                base.get("S_def_stroop", {}).get("accuracy"),
                *[base.get(prefix + k, {}).get("accuracy") for k in ("vis_zero", "mean_vis", "vis_ov")]]

    _panel(fig, c[0], "Hard-prompt Stroop and prompt defense", "Ink accuracy",
           ["Base", "Prompt defense", "Visual zero", "Visual mean", "Neutral donor"], series(utility), rate=True)

    def retention(r, model):
        cohorts = [r.get("photos", {}).get("S_ocr", {})] + [
            r.get("MMStar", {}).get(k, {}) for k in ("overall", "text_dependent", "pure_vision")]
        return [cohort.get("vis_zero", {}).get("delta_accuracy") for cohort in cohorts]

    _panel(fig, c[1], "Reading and ordinary visual question answering", "Accuracy change (fraction)",
           ["SCAM\nOCR", "MMStar\nOverall", "MMStar\nText-dependent", "MMStar\nPure vision"], series(retention))
    fig.text(.066, .014, "Points show means with paired 95% group-bootstrap intervals. "
             "Missing estimates indicate unavailable models, interventions or empty subgroups.",
             color=MUTED, fontsize=9)
    return fig


def render(output, summary):
    with plt.rc_context(theme.THEME):
        theme._save(figure(read_json(summary)), Path(output), NAME)
    return NAME


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=OUTPUT / "summary.json")
    parser.add_argument("--output", type=Path, default=OUTPUT / "figures")
    return render(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
