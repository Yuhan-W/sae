"""Summarize paired native query translations and plot increments in the frozen plane."""

import argparse
import json
from pathlib import Path

import numpy as np


def edges():
    horizontal = [(3 * row + col, 3 * row + col + 1) for row in range(3) for col in range(2)]
    vertical = [(3 * row + col, 3 * (row + 1) + col) for col in range(3) for row in range(2)]
    return np.asarray((horizontal, vertical))


def rms(values):
    return float(np.sqrt(np.mean(values**2)))


def measure_layout(root, layout, scenes, axes, positions, candidates, steering_scale):
    pairs = edges()
    start, end = pairs[..., 0], pairs[..., 1]
    steps = positions[end] - positions[start]
    expected = steps @ axes.T
    kernel = np.linalg.pinv(axes)
    rows = []
    for i, scene in enumerate(scenes):
        assert scene["scene"] == i
        with np.load(root / f"{layout}-{i:02d}.npz") as data:
            q = data["q"].reshape(9, 2, -1).astype(np.float64)
            logits = data["logits"]
            attention = data["attention"].mean(axis=2)
        d = q[end] - q[start]
        coeff = d @ kernel.T
        projection = coeff @ axes.T
        norm = np.linalg.norm(d, axis=-1)
        off_plane = np.linalg.norm(d - projection, axis=-1)
        np.testing.assert_allclose(norm**2, np.linalg.norm(projection, axis=-1)**2 + off_plane**2)
        error = np.linalg.norm(d - expected[:, :, None], axis=-1)
        error_steering = np.linalg.norm(d - steering_scale * expected[:, :, None], axis=-1)
        patch_xy = (np.indices((16, 16))[::-1].reshape(2, -1).T + 0.5) * (3 / 16) - 1.5
        center = attention @ patch_xy / attention.sum(axis=-1, keepdims=True)
        progress = ((center[end] - center[start]) * steps[:, :, None]).sum(-1)
        progress /= (steps**2).sum(-1)[..., None]
        truth = [candidates.index(obj["color"]) for obj in scene["objects"][:2]]
        rows.append((coeff, norm, off_plane, error, error_steering, progress, logits.argmax(-1) == truth))

    coeff, norm, off_plane, error, error_steering, progress, correct = map(np.stack, zip(*rows))
    rng = np.random.default_rng(20261208)
    boot = rng.integers(len(rows), size=(2000, len(rows)))
    summaries = {}
    for axis, axis_name in enumerate(("right", "down")):
        summaries[axis_name] = {}
        for prompt, prompt_name in enumerate(("moving", "stationary")):
            b = coeff[:, axis, :, prompt] / np.linalg.norm(steps[axis, 0])
            qnorm = norm[:, axis, :, prompt]
            residual = off_plane[:, axis, :, prompt]
            baseline = rms(qnorm)
            aligned = b[:, :, axis].mean(axis=1)
            summaries[axis_name][prompt_name] = {
                "mean_aligned_gain": float(aligned.mean()),
                "gain_ci_scene_bootstrap": np.quantile(aligned[boot].mean(axis=1), [0.025, 0.975]).tolist(),
                "mean_cross_gain": float(b[:, :, 1-axis].mean()),
                "positive_aligned_fraction": float((b[:, :, axis] > 0).mean()),
                "aligned_gain_by_start": b[:, :, axis].mean(axis=0).tolist(),
                "plane_energy_fraction": 1 - rms(residual)**2 / baseline**2,
                "rms_delta": baseline,
                "rms_off_plane": rms(residual),
                "relative_rmse_frozen": rms(error[:, axis, :, prompt]) / baseline,
                "relative_rmse_steering": rms(error_steering[:, axis, :, prompt]) / baseline,
                "mean_attention_progress": float(progress[:, axis, :, prompt].mean()),
                "native_correct": int(correct[:, :, prompt].sum()),
                "native_total": int(correct[:, :, prompt].size),
            }
    gains = coeff / np.linalg.norm(steps, axis=-1)[None, :, :, None, None]
    return summaries, gains, off_plane / np.linalg.norm(expected, axis=-1)[None, :, :, None]


def plot(results, path):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#28384b",
                         "text.color": "#15273b", "axes.edgecolor": "#a5b1bf"})
    colors = ("#24527d", "#17786d", "#a2512a", "#795794", "#9b4271", "#666c24")
    fig, canvas = plt.subplots(2, 3, figsize=(11.4, 7.8), layout="constrained")
    span = max(1.1, max(np.abs(gains[..., 0, :]).max() for _, gains, _ in results.values()))
    max_residual = max(residual.max() for _, _, residual in results.values())
    for row, (layout, (_, gains, residual)) in enumerate(results.items()):
        for direction, title in enumerate(("Rightward step", "Downward step")):
            ax = canvas[row, direction]
            observed = gains[:, direction, :, 0]
            for j, color in enumerate(colors):
                ax.scatter(*observed[:, j].T, s=13, facecolors="none", edgecolors=color, alpha=0.38)
                x, y = observed[:, j].mean(axis=0)
                ax.annotate("", xy=(x, y), xytext=(0, 0),
                            arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.65, "mutation_scale": 11})
            prediction = np.eye(2)[direction]
            ax.annotate("", xy=prediction, xytext=(0, 0),
                        arrowprops={"arrowstyle": "-|>", "color": "#161c24", "lw": 1.4, "linestyle": "--"})
            ax.axhline(0, color="#ccd4dd", lw=0.8, zorder=0)
            ax.axvline(0, color="#ccd4dd", lw=0.8, zorder=0)
            ax.set(xlim=(-span*1.07, span*1.07), ylim=(span*1.07, -span*1.07), aspect="equal",
                   xlabel="Horizontal coefficient / step", ylabel="Vertical coefficient / step")
            ax.set_title(f"{layout.title()}  ·  {title}", loc="left", fontweight="bold", fontsize=11)
        ax = canvas[row, 2]
        for i, (direction, prompt) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            values = np.sqrt(np.mean(residual[:, direction, :, prompt]**2, axis=1))
            ax.scatter(values, i + np.linspace(-0.14, 0.14, len(values)),
                       color=("#24527d", "#677585")[prompt], alpha=0.66, s=18)
            ax.scatter(np.sqrt(np.mean(values**2)), i, marker="D", s=44, color="#111923",
                       edgecolor="white", linewidth=0.7, zorder=3)
        ax.set(yticks=range(4), yticklabels=["Right / moving", "Right / stationary",
                                           "Down / moving", "Down / stationary"],
               xlim=(0, max_residual * 1.06), ylim=(3.5, -0.5), xlabel="RMS residual / predicted edit norm")
        ax.grid(axis="x", color="#e2e7ed", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title("Change outside the frozen plane", loc="left", fontweight="bold", fontsize=11)
    handles = [
        Line2D([], [], linestyle="--", color="#161c24", label="Frozen prediction"),
        Line2D([], [], color=colors[0], label="Mean arrow at one start (6 colors)"),
        Line2D([], [], marker="o", markerfacecolor="none", color="#677585", linestyle="", label="One scene × start (open)"),
        Line2D([], [], marker="D", color="#111923", linestyle="", label="Pooled RMS (diamond)"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Native query increments for matched object translations", fontsize=17, fontweight="bold")
    fig.savefig(path, dpi=480, facecolor="white")
    plt.close(fig)


def summarize_transfer(path):
    transfer = json.loads(path.read_text())
    rows = transfer["rows"]
    keys = {(row["layout"], row["scene"], row["direction"]) for row in rows}
    if len(keys) != len(rows):
        raise ValueError("Duplicate receiver trials.")
    margin = np.asarray([row["margin"] for row in rows])
    destination = np.asarray([row["correct_destination"] for row in rows])
    origin = np.asarray([row["correct_origin"] for row in rows])
    tv = np.asarray([row["attention_tv_from_native_end"] for row in rows])
    mass = np.asarray([row["attention_mass"] for row in rows])
    switched = origin[:, 1] & destination[:, 2]
    return {
        "total": len(rows),
        "native_origin_to_destination_switches": int(switched.sum()),
        "conditions": {
            name: {
                "top_origin": int(origin[:, i].sum()),
                "top_destination": int(destination[:, i].sum()),
                "top_destination_on_native_switch": int(destination[switched, i].sum()),
                "mean_destination_minus_origin_margin": float(margin[:, i].mean()),
                "mean_absolute_margin_error_from_native_end": float(np.abs(margin[:, i] - margin[:, 2]).mean()),
                "mean_attention_tv_from_native_end": float(tv[:, i].mean()),
                "mean_destination_footprint_attention": float(mass[:, i, 1].mean()),
            }
            for i, name in enumerate(transfer["conditions"])
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((args.data / "manifest.json").read_text())
    axes = np.load(args.data / "axes.npy").astype(np.float64)
    results = {
        layout: measure_layout(args.data, layout, scenes, axes, np.asarray(meta["positions"]),
                               meta["candidates"], meta["steering_scale"])
        for layout, scenes in meta["scenes"].items()
    }
    (args.output / "metrics.json").write_text(json.dumps(
        {layout: result[0] for layout, result in results.items()}, indent=2) + "\n")
    plot(results, args.output / "query-increments.png")
    if (args.data / "transfer.json").exists():
        summary = summarize_transfer(args.data / "transfer.json")
        (args.output / "transfer-metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
