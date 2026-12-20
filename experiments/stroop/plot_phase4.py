"""Figure 5. Plot only verified Phase 4 summary estimates, including partial snapshots."""

import argparse
from pathlib import Path

from experiments.stroop import plot_summary as theme
from experiments.stroop.path_conditions import IDEFICS_WINDOWS, QWEN_WINDOWS
from experiments.stroop.path_summary import OUTPUT
from experiments.visual_binding.common import read_json

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter

NAME = "fig5_path_and_crossarch"
MODELS = {
    "qwen2": ("Qwen2-VL-7B", "#0072B2", "o"),
    "qwen25": ("Qwen2.5-VL-7B", "#D55E00", "D"),
    "idefics3": ("Idefics3-8B-Llama3", "#009E73", "^"),
}
MUTED = "#4a6072"
D3_MODES = ("vis_ov", "text_ov", "vis_v_fixed_w", "vis_w_fixed_v")


def _section(fig, y, letter, heading, description):
    fig.text(.025, y, letter, size=16, weight="bold", color=MODELS["qwen2"][1], va="center")
    fig.text(.053, y, heading, weight="bold", size=13.5, va="center")
    fig.text(.025, y - .022, description, size=9.6, color=MUTED, va="center")


def _axis(fig, grid, title, labels, ylabel=None, rate=False, sharey=None):
    ax = fig.add_subplot(grid, sharey=sharey)
    ax.set_title(title, size=10.5, pad=10)
    ax.grid(axis="y")
    ax.set_xlim(-.48, len(labels) - .52)
    ax.set_xticks(range(len(labels)), labels, fontsize=8.5)
    ax.tick_params(axis="x", pad=6)
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=6)
    if rate:
        ax.set_ylim(-.06, 1.06)
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    else:
        ax.axhline(0, color=theme.GRAY, lw=.85)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.margins(y=.15)
    return ax


def _get(models, model, name, cohort="all"):
    return models.get(model, {}).get("effects", {}).get(name, {}).get(cohort, {})


def _draw(ax, series, *, connect=False, missing="No eligible scenes"):
    """Keep missing estimates blank. A zero estimate remains a visible observation."""
    visible = False
    for i, (model, points) in enumerate(series.items()):
        _, color, marker = MODELS[model]
        offset = (i - (len(series) - 1) / 2) * .19
        xs, ys = [], []
        for x, point in enumerate(points):
            if point and point.get("estimate") is not None:
                visible = True
                theme._point(ax, x + offset, point, color, marker, 6.1)
                xs.append(x + offset)
                ys.append(point["estimate"])
        if connect:
            ax.plot(xs, ys, color=color, alpha=.55, lw=1.2, zorder=1)
    if not visible:
        ax.text(.5, .52, missing, transform=ax.transAxes, ha="center", va="center",
                size=9, color=MUTED, bbox=dict(facecolor="white", edgecolor="none"))


def _mediation(fig, models):
    paired = _get(models, "qwen2", "P2/T0/upstream_window", "t0_B_t1_A").get("n", 0)
    _section(fig, .970, "A", "Mid-layer gating and the path to eight late word heads",
             "Gating swaps neutral visual values (V) or keys (K). Qwen2 uses T1 → T0 on B → A pairs. "
             "Blocking replaces the late visual write. Joint restores it from T1.")
    grid = fig.add_gridspec(1, 4, left=.065, right=.985, top=.893, bottom=.760, wspace=.35)
    ax = _axis(fig, grid[0], "L19–21 suppressors  ·  8 heads",
               ["T0\nV", "T0\nK", "T1\nV", "T1\nK"], r"$\Delta\log p(B)$  (nats)")
    ax.axvline(1.5, lw=.8, color="#d7dfe6")
    _draw(ax, {m: [_get(models, m, f"P1/{t}/suppress_8/{mode}").get("dB")
                   for t in ("T0", "T1") for mode in ("v_vis", "k_vis")]
               for m in models if m != "idefics3"}, missing="Awaiting Qwen runs")

    paths = ("upstream_window", "upstream_heads/t1_suppress_8", "upstream_block_word8",
             "downstream_only", "joint_path")
    for col, metric, title, ylabel in (
        (1, "rescue", f"Qwen2  ·  rescue  (n = {paired})", "A top-1"),
        (2, "delta_word8_dla", "Qwen2  ·  late word DLA", "DLA change"),
    ):
        ax = _axis(fig, grid[col], title, ["L19–21", "8 heads", "Block", "Late\nonly", "Joint"],
                   ylabel, rate=metric == "rescue")
        ax.axvspan(1.58, 2.42, color="#eef3f6", zorder=-2)
        _draw(ax, {"qwen2": [_get(models, "qwen2", f"P2/T0/{path}", "t0_B_t1_A").get(metric)
                             for path in paths]},
              missing="No T0 / T1 pairs" if "qwen2" in models else "Awaiting Qwen2")
    ax = _axis(fig, grid[3], "Qwen2.5  ·  late word DLA",
               ["T0\nSwap", "T0\nBlock", "Hard\nSwap", "Hard\nBlock"], "DLA change")
    ax.axvline(1.5, lw=.8, color="#d7dfe6")
    _draw(ax, {"qwen25": [
        _get(models, "qwen25", f"P2/{t}/{stage}/suppress_8").get("delta_word8_dla")
        for t in ("T0", "U_hard") for stage in ("suppress_swap", "suppress_swap_block_word8")]},
        missing="Awaiting Qwen2.5")


def _widths(fig, models):
    _section(fig, .692, "B", "Can a different printed word redirect the top choice?",
             "T0  ·  A = ink, B = receiver word, C = donor word, N = neutral. "
             "Donor errors require an unedited C prediction. Counts follow legend order. "
             "Random is the mean of five matched sets.")
    grid = fig.add_gridspec(2, 4, left=.065, right=.985, top=.603, bottom=.354, wspace=.24, hspace=.15)
    labels = ["Random\n8", "Word\n8", "Word\n16", "Joint\n8", "Ceiling"]
    margin_axis = None
    for col, (task, cohort) in enumerate((("D1", "all"), ("D1", "donor_C_error"),
                                          ("D2", "all"), ("D2", "donor_C_error"))):
        direction = "D1   B → C" if task == "D1" else "D2   N → C"
        population = "all scenes" if cohort == "all" else "donor errors"
        prefix = f"{task}/T0/"
        counts = " / ".join(str(_get(models, m, prefix + "word_8/vis_ov", cohort).get("n", 0))
                            for m in models)
        for row, metric in enumerate(("c_top1", "delta_margin_ca")):
            ylabel = "C top-1" if not row else r"$\Delta[\log p(C)-\log p(A)]$  (nats)"
            title = f"{direction}   ·   {population}\nn = {counts}" if not row else ""
            ax = _axis(fig, grid[row, col], title, labels, ylabel if not col else None,
                       rate=not row, sharey=margin_axis if row else None)
            if row:
                margin_axis = ax
            else:
                ax.tick_params(labelbottom=False)
            ax.axvspan(-.47, .47, color="#eef3f6", zorder=-2)
            series = {}
            for m in models:
                ceiling = "16-31" if m == "idefics3" else "19-27"
                keys = ("word_8/vis_ov", "word_16/vis_ov", "19-21+word_8/vis_ov", ceiling + "/v_vis")
                points = [_get(models, m, prefix + key, cohort) for key in keys]
                series[m] = [points[0].get("random_mean", {}).get(metric), *[s.get(metric) for s in points]]
            _draw(ax, series)
    fig.text(.065, .306, "Joint 8 combines L19–21 with the eight word heads in Qwen. "
             "Ceilings transplant visual values in all heads at L19–27 (Qwen) or L16–31 (Idefics3).",
             color=MUTED, size=9)


def _replication(fig, models):
    counts = " / ".join(str(_get(models, m, "D3/T0/word_8/vis_ov")
                             .get("rescue", {}).get("denominator", 0)) for m in models)
    _section(fig, .267, "C", "Neutral-donor rescue and depth profiles on unseen fonts",
             "D3  ·  B → N at eight word heads under T0. Single-factor edits change either V or the attention "
             "weights while fixing the other. H3 swaps all heads after the image.")
    grid = fig.add_gridspec(1, 4, left=.065, right=.985, top=.189, bottom=.062, wspace=.35)
    for col, (metric, title) in enumerate((("rescue", f"Rescue   ·   n = {counts}"),
                                           ("delta_margin_iw", "Ink versus word margin"))):
        ax = _axis(fig, grid[col], title, ["Visual\nOV", "Text\nOV", "V\nonly", "Weights\nonly"],
                   "A after a B error" if not col else r"$\Delta M_{\mathrm{iw}}$  (nats)", rate=not col)
        _draw(ax, {m: [_get(models, m, "D3/T0/word_8/" + mode).get(metric) for mode in D3_MODES]
                   for m in models}, missing="No baseline B errors")
    first = None
    for col, (mode, label) in enumerate((("v_vis", "values"), ("k_vis", "keys")), 2):
        labels = [f"{a}\n{b}".replace("-", "–") for a, b in zip(QWEN_WINDOWS, IDEFICS_WINDOWS)]
        ax = _axis(fig, grid[col], f"H3   ·   visual {label}", labels,
                   r"$\Delta\log p(B)$  (nats)", sharey=first)
        first = ax
        _draw(ax, {m: [_get(models, m, f"H3/T0/{window}/{mode}").get("dB")
                       for window in (IDEFICS_WINDOWS if m == "idefics3" else QWEN_WINDOWS)]
                   for m in models}, connect=True)
    fig.text(.065, .010, "Intervals show paired 95% scene bootstrap estimates. "
             "DLA uses the clean word-minus-ink derivative. H3 layer ranges list Qwen above Idefics3.",
             color=MUTED, size=9)


def figure(summary):
    models = {m: summary["models"][m] for m in MODELS if m in summary["models"]}
    if not models:
        raise ValueError("Expected at least one completed model.")
    fig = plt.figure(figsize=(15.8, 15.6))
    legend = [Line2D([], [], ls="", marker=MODELS[m][2], color=MODELS[m][1], ms=6,
                     label=f"{MODELS[m][0]}  (n = {r['n_groups']})") for m, r in models.items()]
    fig.legend(handles=legend, loc="center right", bbox_to_anchor=(.99, .97), ncol=len(legend),
               columnspacing=1.2, handletextpad=.25, fontsize=9)
    _mediation(fig, models)
    _widths(fig, models)
    _replication(fig, models)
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
