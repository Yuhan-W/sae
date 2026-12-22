"""Summarize paired intervention outcomes and plot dose-response curves."""
from experiments.visual_binding.spectral.basis_intervention import (
    OUT, METHODS, SCALES, LAYOUTS, summarize, np, json,
)
from experiments.visual_binding.addressing.plot_address import (
    plt, colors, style, add_notes, export_figure,
)
from matplotlib.ticker import PercentFormatter


def analyze():
    summarize()
    summary = json.loads((OUT / "summary.json").read_text())
    rng = np.random.default_rng(2026122702)
    for layout, indices in LAYOUTS.items():
        rows = []
        for offset in range(0, len(indices), 12):
            rows.extend(json.loads((OUT / f"{layout}-{indices[offset]}.json").read_text())["rows"])
        samples = rng.integers(len(rows), size=(5000, len(rows)))
        scene_rates = {}
        metrics = summary["layouts"][layout]["metrics"]
        targets = np.array([row["labels"][1:] for row in rows])
        for key, value in metrics.items():
            scores = np.array([row["results"][key]["scores"] for row in rows])
            target = np.take_along_axis(scores, targets[..., None], -1)[..., 0]
            rival = np.where(np.eye(6, dtype=bool)[targets], -np.inf, scores).max(-1)
            hits = scores.argmax(-1) == targets
            rates = hits.mean(1)
            scene_rates[key] = rates
            assert value["hits"] == hits.sum()
            value["strict_hits"] = int((target > rival).sum())
            value["accuracy_ci"] = np.quantile(rates[samples].mean(1), [.025, .975]).tolist()
        comparisons = {}
        for mode in SCALES:
            smooth = scene_rates[summary["selected"][f"{mode}/smooth"]]
            for name in METHODS:
                other = scene_rates[summary["selected"][f"{mode}/{name}"]]
                delta = smooth - other
                comparisons[f"{mode}/smooth-minus-{name}"] = [
                    float(delta.mean()), *np.quantile(delta[samples].mean(1), [.025, .975])
                ]
        summary["layouts"][layout]["paired_differences"] = comparisons
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def plot(summary, mode):
    fig, axes = plt.subplots(1, 3, figsize=(11, 5.2), sharey=True)
    fig.subplots_adjust(left=.09, right=.97, bottom=.25, top=.77, wspace=.16)
    markers = ["o", "s", "D", "^", "x"]
    for ax, layout in zip(axes, LAYOUTS):
        entry = summary["layouts"][layout]
        for j, (name, marker) in enumerate(zip(METHODS, markers)):
            keys = [f"{mode}/{name}/{scale}" for scale in SCALES[mode]]
            points = [entry["metrics"][key] for key in keys]
            rate = np.array([p["hits"]/p["total"] for p in points])
            ax.plot(SCALES[mode], rate, color=colors[j], marker=marker,
                    label=name.title(), linewidth=1.6, markersize=4)
            interval = np.array([p["accuracy_ci"] for p in points])
            ax.fill_between(SCALES[mode], interval[:, 0], interval[:, 1],
                            alpha=.10, color=colors[j], linewidth=0)
            chosen = summary["selected"][f"{mode}/{name}"]
            i = keys.index(chosen)
            ax.scatter(SCALES[mode][i], rate[i], color=colors[j], marker=marker,
                       s=58, edgecolors="white" if marker != "x" else None, zorder=5)
        ax.set_title(f"{layout.title()}  ({entry['scenes']} scenes)")
        ax.set_ylim(-.025, 1.025)
        ax.set_xticks(SCALES[mode])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlabel("Residual norm" if mode == "h" else "Query norm")
    axes[0].set_ylabel("Requested color ranked first")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .11),
               ncol=5, frameon=False)
    add_notes(fig, title=("Single L21 residual addition" if mode == "h" else
                          "Direct visual score intervention in L22–27"),
              subtitle="Four calibrated spatial functions in five query subspaces",
              caption="Larger markers indicate gains chosen on cardinal scenes. Shading is a 95% scene bootstrap interval.",
              source="Qwen2-VL-7B-Instruct  /  same scenes and score targets for every method",
              x=.05, subtitle_y=.89, footer_y=.012, reserve_layout=False, style=style)
    export_figure(fig, OUT / ("single-write" if mode == "h" else "query-write"),
                  formats=["png", "pdf"], dpi=480, style=style)
    plt.close(fig)


if __name__ == "__main__":
    result = analyze()
    for mode in SCALES:
        plot(result, mode)
