"""Render the Phase 3 figures from completed summaries, without loading a model."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from experiments.visual_binding.common import read_json

ROOT = Path("runs/q2_stroop")
INK, BLUE, ORANGE, TEAL, GRAY = "#182c41", "#2257a4", "#b74b17", "#087b70", "#748699"
SPLITS = (("test_iid", "IID", BLUE), ("test_font", "Font", ORANGE))
THEME = {
    "font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.edgecolor": "#9aaab6", "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlepad": 12, "axes.titlesize": 11, "axes.axisbelow": True,
    "grid.color": "#dce3ea", "grid.linewidth": .65, "legend.frameon": False,
}


def _load(path):
    if path and Path(path).is_file():
        return read_json(path)
    print(f"Input unavailable, omitting dependent panels ({path})")
    return {}


def _save(fig, output, name):
    output.mkdir(parents=True, exist_ok=True)
    for fmt in ("png", "pdf"):
        path = output / f"{name}.{fmt}"
        fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=.15)
        print(f"Generated {path}")
    plt.close(fig)


def _axis(ax, title, ylabel=None, percent=False):
    ax.set_title(title, loc="left")
    ax.grid(axis="y")
    if ylabel:
        ax.set_ylabel(ylabel, labelpad=7)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return ax


def _point(ax, x, cell, color, marker="o", size=5):
    if not cell or cell.get("estimate") is None:
        return
    y = cell["estimate"]
    lo, hi = cell.get("ci95", [None, None])
    if lo is not None and hi is not None:
        ax.vlines(x, lo, hi, color=color, lw=1.35, zorder=2)
        ax.plot([x, x], [lo, hi], ls="", marker="_", ms=6, color=color)
    ax.plot(x, y, marker=marker, ms=size, color=color, mec="white", mew=.55, zorder=4)


def _legend(ax, entries):
    handles = [Line2D([], [], marker=shape, ls="", color=color, label=text, ms=5)
               for text, color, shape in entries]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.15),
              ncol=len(handles), handletextpad=.25, columnspacing=1.3, fontsize=8)


def _behavior(primary, replication):
    categories = []
    for model, run, arms in (
        ("Qwen2", primary, (("test_iid", "IID"), ("test_font", "Font"))),
        ("Qwen2.5", replication.get("qwen25", {}), (("test_iid", "IID"), ("test_font", "Font"))),
        ("Qwen2", replication.get("ood-transfer", {}), (("ood_clean", "Flat"), ("ood_stylized", "Styled"))),
    ):
        for split, arm in arms:
            cells = [run.get("behavior", {}).get(f"{split}/T{t}", {}) for t in (0, 1)]
            if any(r.get("n_conflict") for r in cells):
                categories.append((f"{model}\n{arm}", cells))
    if not categories:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.65), layout="constrained")
    a, b = axes
    _axis(a, "A   Incongruent ink accuracy", "Correct ink choices", True)
    _axis(b, "B   Stroop interference", "Incongruent − neutral log probability")
    for i, (_, pair) in enumerate(categories):
        for t, (color, marker) in enumerate(((BLUE, "o"), (ORANGE, "D"))):
            x = i + (t - .5) * .24
            _point(a, x, pair[t].get("accuracy", {}).get("ink/incongruent"), color, marker, 6)
            _point(b, x, pair[t].get("interference"), color, marker, 6)
    a.set_ylim(-.04, 1.06)
    b.axhline(0, color=GRAY, lw=.8)
    for ax in axes:
        ax.set_xticks(range(len(categories)), [r[0] for r in categories], fontsize=8)
        ax.set_xlim(-.5, len(categories) - .5)
        _legend(ax, [("T0", BLUE, "o"), ("T1", ORANGE, "D")])
    return fig


def _routing(ax, effects):
    _axis(ax, "A   Prompt rescue and neutral swaps", "Change in ink − word margin")
    names = ["rescue/q_vis", "rescue/vis_ov", "rescue/text_ov", "rescue/all_attn"]
    labels = ["Image Q", "Visual\nOV", "Text\nOV", "All\nheads"]
    # Before the scope split, the unsuffixed swaps affected only the last query.
    both = any(key.endswith(("/v_vis_last", "/k_vis_last")) for key in effects)
    for mode, label in (("v_vis", "V"), ("k_vis", "K")):
        names.append(mode)
        if both:
            names.append(mode + "_last")
            labels.extend([f"{label}\npost", f"{label}\nlast"])
        else:
            labels.append(f"{label}\nlast")
    ax.axhline(0, color=GRAY, lw=.8)
    ax.axvspan(3.5, len(names) - .5, color="#edf3f6", zorder=-1)
    for j, (split, _, color) in enumerate(SPLITS):
        for i, name in enumerate(names):
            row = effects.get(f"{split}/incongruent/{name}", {})
            _point(ax, i + (j - .5) * .24, row.get("delta_margin"), color)
    ax.set_xticks(range(len(names)), labels, fontsize=8)
    ax.set_xlim(-.5, len(names) - .5)
    _legend(ax, [(label, color, "o") for _, label, color in SPLITS])


def _heatmap(fig, ax, selection):
    values = np.asarray(selection["dla"]["total"])
    limit = np.abs(values).max() or 1
    population = "word errors" if selection["n_errors"] else "all conflicts"
    ax.set_title(f"B   Dev attribution on {population}", loc="left")
    image = ax.imshow(values, aspect="auto", interpolation="nearest", cmap="RdBu_r",
                      vmin=-limit, vmax=limit)
    layers = selection["layers"]
    tick = np.arange(0, len(layers), 2 if len(layers) > 9 else 1)
    ax.set_yticks(tick, [f"L{layers[i]}" for i in tick])
    ax.set_xticks(np.arange(0, values.shape[1], max(1, values.shape[1] // 8)))
    ax.set_xlabel("Attention head")
    fig.colorbar(image, ax=ax, fraction=.046, pad=.03, label="Word − ink DLA")


def _necessity(axes, effects, budgets):
    for ax, (condition, metric, title, label) in zip(axes, (
        ("incongruent", "rescue", "C   Error rescue", "Flips / T0 word errors"),
        ("incongruent", "delta_margin", "Margin shift", "Change in ink − word margin"),
        ("neutral", "delta_margin", "Neutral specificity", "Change in ink − best rival margin"),
    )):
        _axis(ax, title, label, metric == "rescue")
        ax.axhline(0, color=GRAY, lw=.8)
        for j, (split, _, color) in enumerate(SPLITS):
            for i, k in enumerate(budgets):
                x = i + (j - .5) * .36
                prefix = f"{split}/{condition}/zero/"
                if condition == "incongruent":
                    for draw in range(5):
                        control = effects.get(f"{prefix}random{draw}_{k}/total", {}).get(metric, {})
                        if control.get("estimate") is not None:
                            ax.scatter(x + .03 * (draw - 2), control["estimate"], s=14, marker="x",
                                       color=GRAY, lw=.9, zorder=3)
                _point(ax, x, effects.get(f"{prefix}word_{k}/total", {}).get(metric), color, size=6)
        ax.set_xticks(range(len(budgets)), [f"k = {k}" for k in budgets])
        ax.set_xlim(-.5, len(budgets) - .5)
        entries = [(label, color, "o") for _, label, color in SPLITS]
        if condition == "incongruent":
            entries.append(("Random", GRAY, "x"))
        _legend(ax, entries)


def _circuit(primary):
    effects = primary.get("effects", {})
    selection = primary.get("selection", {})
    routing = any(k.startswith("test_") and k.endswith(("/rescue/all_attn", "/k_vis")) for k in effects)
    heat = "total" in selection.get("dla", {})
    budgets = sorted(map(int, selection.get("word_heads", {})))
    necessity = budgets and any(k.startswith("test_") and "/zero/word_" in k for k in effects)
    if not (routing or heat or necessity):
        return
    both = (routing or heat) and necessity
    fig = plt.figure(figsize=(11.5, 7.1 if both else 3.8), layout="constrained")
    grid = fig.add_gridspec(2 if both else 1, 6, hspace=.1)
    if routing:
        _routing(fig.add_subplot(grid[0, :3 if heat else 6]), effects)
    if heat:
        _heatmap(fig, fig.add_subplot(grid[0, 3 if routing else 0:]), selection)
    if necessity:
        axes = [fig.add_subplot(grid[-1, i:i + 2]) for i in (0, 2, 4)]
        _necessity(axes, effects, budgets)
        axes[1].set_title("Word-head zeroing", loc="left")
    return fig


def _alignment(ax, geometry):
    _axis(ax, "A   Archived ink alignment", "Cosine of SAE4 and PCA1 writes")
    order = [("p2b", "TopK"), ("p2c", "Matryoshka\n0.8"),
             ("w", "Matryoshka\nW"), ("t", "TopK\n500 steps")]
    labels = []
    for key, label in order:
        run = geometry["runs"].get(key, {})
        vals = [r for r in run.get("A", []) if r["comparison"] == "sae4_pca1"
                and r["word_type"] == "neutral"]
        if not vals:
            continue
        for j, (split, _, color) in enumerate(SPLITS):
            y = [v["primary"]["ordered"]["cos_pca"] for v in vals if v["split"] == split]
            if y:
                x = len(labels) + (j - .5) * .31
                ax.scatter(x + np.linspace(-.09, .09, len(y)), y, color=color, s=14, alpha=.8)
        labels.append(label)
    ax.axhline(.9, color=GRAY, ls="--", lw=.9)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlim(-.5, len(labels) - .5)
    _legend(ax, [(label, color, "o") for _, label, color in SPLITS])


def _projections(ax, bridge):
    k = bridge["k"]
    bounded = bridge.get("site_bounded", any(f"site_word_{k}" in cell["projections"]
                                             for cell in bridge["cells"].values()))
    prefix = "site_" if bounded else ""
    relation = "=" if bounded else "≤"
    _axis(ax, f"B   Ink subspace at c{bridge.get('site', 24)}  ·  k {relation} {k}",
          "Alignment with four decoder columns")
    groups = [[f"{prefix}ink_{k}"], [f"{prefix}random_ink{i}_{k}" for i in range(5)],
              [f"{prefix}word_{k}"], [f"{prefix}random{i}_{k}" for i in range(5)]]
    for j, (metric, color) in enumerate((("cosine", TEAL), ("fractional_projection", ORANGE))):
        for i, keys in enumerate(groups):
            values = []
            for cell in bridge["cells"].values():
                controls = [cell["projections"][name][metric]["estimate"] for name in keys
                            if name in cell["projections"]]
                if controls:
                    values.append(np.mean(controls))
            if values:
                x = i + (j - .5) * .32
                ax.scatter(x + np.linspace(-.08, .08, len(values)), values, color=color, s=14, alpha=.8)
    ax.set_xticks(range(4), ["Ink", "Ink\nrandom", "Word", "Word\nrandom"], fontsize=8)
    ax.set_xlim(-.45, 3.45)
    ax.set_ylim(bottom=-.035 * max(ax.get_ylim()[1], .01))
    _legend(ax, [("Cosine", TEAL, "o"), ("Energy fraction", ORANGE, "o")])


def _causal(ax, bridge):
    _axis(ax, "C   Causal SAE subtraction", "Change in ink − word margin on T0 errors")
    ax.axhline(0, color=GRAY, lw=.8)
    for i, (split, _, _) in enumerate(SPLITS):
        for s in range(3):
            for j, (key, color) in enumerate((("word_intrusion", TEAL), ("random_sae", GRAY))):
                record = bridge["causal"].get(f"{split}/incongruent/{key}/s{s}", {})
                _point(ax, 3 * i + s + (j - .5) * .27, record.get("delta_margin"), color)
    ax.set_xticks(range(6), [f"{label}\ns{s}" for _, label, _ in SPLITS for s in range(3)], fontsize=8)
    _legend(ax, [("Intrusion", TEAL, "o"), ("Matched norm", GRAY, "o")])


def _bridge(primary, geometry):
    bridge = primary.get("bridge", {})
    panels = []
    if any(run.get("A") for run in geometry.get("runs", {}).values()):
        panels.append((_alignment, geometry))
    if bridge.get("cells"):
        panels.append((_projections, bridge))
    if bridge.get("causal"):
        panels.append((_causal, bridge))
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.15 * len(panels), 3.85), layout="constrained")
    for ax, (panel, data) in zip(np.atleast_1d(axes), panels):
        panel(ax, data)
    return fig


def render(output, circuit=None, replication=None, geometry=None):
    primary, replica, archive = map(_load, (circuit, replication, geometry))
    written = []
    with plt.rc_context(THEME):
        for name, plot, args in (
            ("fig1_behavior_crossmodel", _behavior, (primary, replica)),
            ("fig2_attention_circuit", _circuit, (primary,)),
            ("fig3_sae_head_bridge", _bridge, (primary, archive)),
        ):
            fig = plot(*args)
            if fig is None:
                print(f"Skipped {name} because no panel has data.")
                continue
            _save(fig, Path(output), name)
            written.append(name)
    return written


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--circuit", type=Path, default=ROOT / "phase3a/summary.json")
    p.add_argument("--replication", type=Path, default=ROOT / "phase3b/summary.json")
    p.add_argument("--geometry", type=Path, default=ROOT / "geometry_v7/geometry.json")
    p.add_argument("--output", type=Path, default=ROOT / "phase3b/figures")
    render(**vars(p.parse_args(argv)))


if __name__ == "__main__":
    main()
