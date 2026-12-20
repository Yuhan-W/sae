"""Plot frozen head energy and summarize paired spatial steering diagnostics."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.visual_binding.steering.native_query_translation import load_fit
from experiments.visual_binding.steering.spatial_plane_diagnostics import BUDGETS, TRANSFER_ROOT, head_design


def compare_head_energy(energy, axes):
    from scipy.stats import spearmanr

    profiles = energy.reshape(-1, 2)
    ranks = np.argsort(-profiles, axis=0, kind="stable")
    overlaps = {}
    for budget in BUDGETS:
        count = round(len(profiles) * budget / 100)
        overlaps[str(count)] = len(set(ranks[:count, 0]) & set(ranks[:count, 1]))
    axes = axes.astype(np.float64)
    return {
        "pearson": float(np.corrcoef(profiles.T)[0, 1]),
        "spearman": float(spearmanr(profiles).statistic),
        "shared_top_heads": overlaps,
        "full_axis_cosine": float(axes[:, 0] @ axes[:, 1] / np.linalg.norm(axes, axis=0).prod()),
    }


def plot_energy(energy, layers, destination):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({"font.size": 11, "text.color": "#192b41", "axes.labelcolor": "#192b41",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(11, 6.2))
    grid = fig.add_gridspec(2, 3, height_ratios=(2.1, 1), width_ratios=(1, 1, 0.045),
                           left=0.09, right=0.91, bottom=0.11, top=0.80, hspace=0.64, wspace=0.23)
    palette = LinearSegmentedColormap.from_list("blue_energy", ["#f0f5fa", "#7aafd0", "#164b79"])
    for axis, name in enumerate(("Horizontal axis", "Vertical axis")):
        ax = fig.add_subplot(grid[0, axis])
        heat = ax.imshow(100 * energy[..., axis], aspect="auto", cmap=palette, vmin=0,
                         vmax=100 * energy.max(), interpolation="nearest")
        ax.set_title(name, loc="left", fontweight="bold")
        ax.set_xticks([0, 6, 13, 20, 27])
        ax.set_yticks(np.arange(len(layers)), layers if axis == 0 else [])
        ax.set_xlabel("Attention head")
        if axis == 0:
            ax.set_ylabel("Decoder layer")
    bar = fig.colorbar(heat, cax=fig.add_subplot(grid[0, 2]), format=PercentFormatter(xmax=100))
    bar.set_label("Share of axis energy")
    ax = fig.add_subplot(grid[1, :2])
    fraction = np.linspace(0, 1, energy.shape[0] * energy.shape[1] + 1)
    styles = (("#1f5783", "-"), ("#216f65", "--"))
    for axis, (name, (color, style)) in enumerate(zip(("Horizontal", "Vertical"), styles)):
        cumulative = np.r_[0, np.sort(energy[..., axis].ravel())[::-1].cumsum()]
        ax.plot(fraction, cumulative, label=name, color=color, linestyle=style, lw=2.1)
    ax.plot((0, 1), (0, 1), color="#7d8995", linewidth=1, linestyle=":", label="Uniform energy")
    for budget in BUDGETS:
        ax.axvline(budget / 100, color="#b3c0cb", lw=0.85)
    ax.set(xlim=(0, 1), ylim=(0, 1.03), xlabel="Fraction of heads retained, sorted for each axis",
           ylabel="Energy retained")
    ax.set_xticks([0, 0.10, 0.25, 0.50, 0.75, 1])
    ax.set_yticks([0, 0.5, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.legend(frameon=False, loc="lower right", ncols=3, fontsize=9)
    fig.text(0.09, 0.945, "Where the frozen spatial edit writes", fontsize=20, fontweight="bold")
    fig.text(0.09, 0.897, "Qwen2-VL-7B-Instruct  ·  336 heads  ·  squared norm normalized within each axis",
             fontsize=11)
    fig.savefig(destination, facecolor="white", dpi=480)
    plt.close(fig)


def paired_ci(values, seed=20261212):
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(values), size=(5000, len(values)))
    return np.quantile(values[indices].mean(axis=1), [0.025, 0.975], axis=0).T.tolist()


def summarize_steering(run, masks, energy, candidates):
    rows = run["rows"]
    colors = np.asarray([[candidates.index(obj["color"]) for obj in row["objects"]] for row in rows])
    base = np.asarray([row["baseline_logits"] for row in rows])
    logits = np.asarray([row["logits"] for row in rows])
    baseline_correct = base.argmax(axis=-1) == colors[:, 0]
    color_target = colors[:, None, 1:, None]
    chosen = logits.argmax(axis=-1) == color_target[..., 0]
    options = np.eye(len(candidates), dtype=bool)[colors].any(axis=1)[:, None, None, :]
    competitors = options & (np.arange(len(candidates)) != color_target)

    def margin(values):
        target = np.take_along_axis(values, color_target, axis=-1)[..., 0]
        foil = np.where(competitors, values, -np.inf).max(axis=-1)
        return target - foil

    margins = margin(logits)
    baseline = margin(np.broadcast_to(base[:, None, None, :], logits.shape))
    gains = margins - baseline
    names = run["conditions"]
    result = {}
    for i, name in enumerate(names):
        result[name] = {
            "num_heads": int(masks[name].sum()),
            "energy_by_axis": energy[masks[name]].sum(axis=0).tolist(),
            "wins_by_move": chosen[:, i].sum(axis=0).tolist(),
            "mean_margin_by_move": margins[:, i].mean(axis=0).tolist(),
            "mean_gain_by_move": gains[:, i].mean(axis=0).tolist(),
            "gain_fraction_by_move": (gains[:, i].mean(axis=0) / gains[:, 0].mean(axis=0)).tolist(),
            "paired_gain_ci": paired_ci(gains[:, i]),
        }
    comparisons = {}
    for budget in BUDGETS:
        random_indices = [i for i, name in enumerate(names) if name.startswith(f"random_{budget}_")]
        difference = gains[:, names.index(f"top_{budget}")] - gains[:, random_indices].mean(axis=1)
        comparisons[str(budget)] = {"mean_margin_advantage": difference.mean(axis=0).tolist(),
                                    "paired_ci": paired_ci(difference)}
    return {"scenes": len(rows), "baseline_correct": int(baseline_correct.sum()),
            "conditions": result, "top_vs_random": comparisons}


def summarize_transfer(run, archived):
    def index(data):
        return {(row["scene"], row["layout"], row["direction"]): row for row in data["rows"]}

    previous = index(archived)
    current = index(run)
    if len(current) != len(run["rows"]) or len(previous) != len(archived["rows"]) or current.keys() != previous.keys():
        raise ValueError("Transfer rows do not match the paired archive.")
    names = run["conditions"]
    archived_columns = [names.index(name) for name in archived["conditions"]]
    maximum = 0.0
    same_top = True
    for key, row in sorted(current.items()):
        old = previous[key]
        for field in ("positions", "objects", "background"):
            if row[field] != old[field]:
                raise ValueError(f"Receiver {field} differs for {key}.")
        replay = np.asarray(row["logits"])[archived_columns]
        saved = np.asarray(old["logits"])
        maximum = max(maximum, float(np.abs(replay - saved).max()))
        same_top &= bool(np.array_equal(replay.argmax(axis=-1), saved.argmax(axis=-1)))

    rows = [row for _, row in sorted(current.items())]
    margins = np.asarray([row["margin"] for row in rows])
    destination = np.asarray([row["correct_destination"] for row in rows])
    tv = np.asarray([row["attention_tv_from_native_end"] for row in rows])
    base, plane, orthogonal, full = map(names.index, ("native_start", "projected_native_delta",
                                                       "orthogonal_native_delta", "native_end"))
    interaction = margins[:, full] - margins[:, plane] - margins[:, orthogonal] + margins[:, base]
    switched = destination[:, full] & np.asarray([row["correct_origin"][base] for row in rows])
    scenes = sorted({row["scene"] for row in rows})
    groups = [np.asarray([row["scene"] == scene for row in rows]) for scene in scenes]
    effects = {}
    for index in (base, plane, orthogonal, full):
        change = margins[:, index] - margins[:, base]
        effects[names[index]] = {
            "destination_wins": int(destination[:, index].sum()),
            "destination_wins_on_native_switch": int(destination[switched, index].sum()),
            "mean_margin": float(margins[:, index].mean()),
            "mean_margin_change_from_start": float(change.mean()),
            "margin_change_ci": paired_ci(np.asarray([change[group].mean() for group in groups])),
            "mean_attention_tv_from_native_end": float(tv[:, index].mean()),
        }
    by_scene = np.asarray([interaction[group].mean() for group in groups])
    return {"receivers": len(rows), "scenes": len(scenes), "native_switches": int(switched.sum()),
            "archive_max_logit_difference": maximum, "archive_top1_exact": same_top,
            "mean_margin_interaction": float(interaction.mean()), "interaction_ci": paired_ci(by_scene),
            "conditions": effects}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    axes, meta = load_fit()
    energy, masks = head_design(axes, meta["layers"], meta["shape"])
    plot_energy(energy, meta["layers"], args.output / "head-energy.png")
    if args.run is not None:
        with gzip.open(args.run, "rt") as stream:
            data = json.load(stream)
        if data["fit_sha256"] != meta["fit_sha256"]:
            raise ValueError("GPU and plotted axes differ.")
        for name, mask in masks.items():
            np.testing.assert_array_equal(mask, data["masks"][name])
        archived = json.loads((TRANSFER_ROOT / "transfer.json").read_text())
        metrics = {"head_energy": compare_head_energy(energy, axes),
                   "steering": summarize_steering(data["steering"], masks, energy, data["candidates"]),
                   "transfer": summarize_transfer(data["transfer"], archived)}
        (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
