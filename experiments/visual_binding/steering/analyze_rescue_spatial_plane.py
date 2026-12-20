"""Summarize native query propagation and readout effects after an L15 rescue."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

CONDITIONS = {
    "base": "Baseline", "rescue": "L15 rescue", "remove_plane": "Remove plane",
    "remove_matched_rescue_residual": "Matched rescue residual",
    "remove_matched_random": "Matched random", "clamp_to_base": "Clamp to baseline Q",
}
TASKS = {"shape_color": "Shape-to-color", "color_shape": "Color-to-shape"}


def summarize(rows):
    label = np.array([row["labels"] for row in rows])
    origin, target = label[..., 1], label[..., 2]
    rng = np.random.default_rng(20261209)
    groups = rng.integers(len(rows), size=(5000, len(rows)))

    def average_ci(values):
        group_mean = values.mean(axis=1)
        return np.quantile(group_mean[groups].mean(axis=1), [0.025, 0.975], axis=0).tolist()

    def success(logits):
        return logits.argmax(axis=-1) == target

    measured = {}
    for condition in (*CONDITIONS, "zero_delta"):
        logits = np.array([row["results"][condition]["logits"] for row in rows])
        weights = np.array([row["results"][condition]["side_attention"] for row in rows])
        new = np.take_along_axis(logits, target[..., None], axis=-1)[..., 0]
        old = np.take_along_axis(logits, origin[..., None], axis=-1)[..., 0]
        # The two questions start on opposite sides of each fixed image.
        attention_diff = (weights[..., 1] - weights[..., 0]) * np.array([1, -1])[None, :, None]
        measured[condition] = (logits, new - old, attention_diff)
    np.testing.assert_array_equal(measured["zero_delta"][0], measured["rescue"][0])
    np.testing.assert_allclose(measured["zero_delta"][2], measured["rescue"][2], rtol=0, atol=1e-6)
    rescue_margin = measured["rescue"][1]
    base_margin = measured["base"][1]
    rescue_effect = (rescue_margin - base_margin).mean()
    output = {
        "groups": len(rows),
        "questions": target.size,
        "conditions": {
            name: {
                "target_wins": int(success(logits).sum()),
                "origin_wins": int((logits.argmax(axis=-1) == origin).sum()),
                "mean_margin": float(margin.mean()),
                "mean_margin_ci": average_ci(margin),
                "mean_margin_drop_from_rescue": float((rescue_margin - margin).mean()),
                "fraction_rescue_margin_removed": float((rescue_margin - margin).mean() / rescue_effect),
                "mean_target_minus_origin_attention_by_layer": attention.mean(axis=(0, 1)).tolist(),
            }
            for name, (logits, margin, attention) in measured.items()
        },
    }
    coords = np.array([row["geometry"]["coordinates"] for row in rows])
    coords /= np.array([1.5, -1.5])[None, :, None]
    gain = np.array([row["geometry"]["layer_gain_along_horizontal"] for row in rows])
    cosine = np.array([row["geometry"]["layer_cosine_with_horizontal"] for row in rows])
    norm = np.array([row["geometry"]["layer_delta_norm"] for row in rows])
    projected = np.array([row["geometry"]["layer_full_projection_norm"] for row in rows])
    output.update({
        "mean_global_coefficients_per_step": coords.mean(axis=(0, 1)).tolist(),
        "global_positive_horizontal": int((coords[..., 0] > 0).sum()),
        "global_plane_energy_fraction": float(np.sum(projected**2) / np.sum(norm**2)),
        "mean_layer_horizontal_gain": gain.mean(axis=(0, 1)).tolist(),
        "layer_horizontal_gain_ci": average_ci(gain),
        "layer_positive_horizontal": (gain > 0).sum(axis=(0, 1)).tolist(),
        "mean_layer_horizontal_cosine": cosine.mean(axis=(0, 1)).tolist(),
        "extra_margin_drop_vs_matched_residual": float(
            (measured["remove_matched_rescue_residual"][1] - measured["remove_plane"][1]).mean()),
        "extra_margin_drop_ci": average_ci(
            measured["remove_matched_rescue_residual"][1] - measured["remove_plane"][1]),
    })
    return output


def plot(metrics, layers, path):
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "text.color": "#182c43",
                         "axes.labelcolor": "#182c43", "axes.edgecolor": "#aeb9c5"})
    fig, panels = plt.subplots(2, 2, figsize=(10.8, 7.6), sharex="row",
                               gridspec_kw={"height_ratios": (1, 1.27)})
    for j, (task, title) in enumerate(TASKS.items()):
        metrics_task = metrics[task]
        ax = panels[0, j]
        gain = metrics_task["mean_layer_horizontal_gain"]
        lower, upper = metrics_task["layer_horizontal_gain_ci"]
        ax.axhline(0, color="#9baaba", lw=0.9)
        ax.axhline(1, color="#4f5e6e", lw=0.9, linestyle="--")
        ax.fill_between(layers, lower, upper, color="#d6e7f3")
        ax.plot(layers, gain, color="#215a85", lw=2, marker="o", ms=4)
        ax.set_title(title, loc="left", fontweight="bold", pad=9)
        ax.set_xticks(layers)
        ax.tick_params(axis="x", labelbottom=True)
        if j == 0:
            ax.set_ylabel("Horizontal gain")
        ax.set_xlabel("Decoder layer")
        ax = panels[1, j]
        ax.axvline(0, color="#9baaba", lw=0.9)
        for i, (condition, label) in enumerate(CONDITIONS.items()):
            row = metrics_task["conditions"][condition]
            mean = row["mean_margin"]
            lo, hi = row["mean_margin_ci"]
            color = "#215a85" if condition in ("rescue", "remove_plane") else "#687b8e"
            ax.errorbar(mean, i, xerr=[[mean - lo], [hi - mean]], fmt="D" if condition == "remove_plane"
                        else "o", color=color, markersize=6, capsize=3)
        ax.set_yticks(range(len(CONDITIONS)), list(CONDITIONS.values()) if j == 0 else [""] * len(CONDITIONS))
        ax.set_ylim(len(CONDITIONS) - 0.5, -0.5)
        ax.grid(axis="x", color="#e0e7ee", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Destination − origin logit margin")
    low = min(ax.get_ylim()[0] for ax in panels[0])
    high = max(ax.get_ylim()[1] for ax in panels[0])
    for ax in panels[0]:
        ax.set_ylim(low, high)
    for ax in panels[1]:
        ax.set_xlim(*panels[1, 0].get_xlim())
    fig.subplots_adjust(left=0.23, right=0.965, top=0.82, bottom=0.12, wspace=0.17, hspace=0.43)
    fig.text(0.06, 0.945, "Does the L15 rescue use the frozen spatial plane?", fontsize=18, weight="bold")
    fig.text(0.06, 0.903, "10 paired scene groups per task  ·  95% scene-bootstrap intervals", fontsize=11)
    fig.text(0.23, 0.028, "Horizontal gain of 1 matches the frozen full-step prediction. "
             "Positive margins favor the new location.", fontsize=9.5)
    fig.savefig(path, dpi=480, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.source, "rt") as stream:
        data = json.load(stream)
    metrics = {task: summarize(data["runs"][task]["rows"]) for task in TASKS}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot(metrics, data["layers"], args.output / "rescue-plane.png")


if __name__ == "__main__":
    main()
