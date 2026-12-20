"""Summarize matched 2D/3D queries and visualize fixed-image steering."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.visual_binding.steering.native_query_translation import load_fit
from experiments.visual_binding.steering.spatial_axes import SIZE, render_grid
from experiments.visual_binding.transfer.spatial_render_transfer import ROOT, RENDERINGS, SWEEP, stimuli


def summarize(root, manifest):
    axes, fit = load_fit()
    if fit["fit_sha256"] != manifest["fit_sha256"]:
        raise ValueError("Saved render run and fitted axes differ.")
    axes = axes.astype(float)
    pinv = np.linalg.pinv(axes)
    scenes = [stimuli(i) for i in range(manifest["count"])]
    choices = np.array([[manifest["candidates"].index(obj["color"]) for obj in scene[1]]
                        for scene in scenes])
    steps = np.diff(np.array([scene[4] for scene in scenes]), axis=1)
    aims = choices[:, [3, 1, 2]]
    conditions, per_scene = {}, {}
    for kind in RENDERINGS:
        with np.load(root / f"{kind}.npz") as archived:
            data = {key: archived[key] for key in archived.files}
        base = data["logits"][:, 0]
        moves = data["logits"][:, 4:7]
        winners = moves.argmax(-1) == aims

        def margin(logits):
            desired = np.take_along_axis(logits, aims[..., None], axis=-1)[..., 0]
            present = np.eye(logits.shape[-1], dtype=bool)[choices].any(axis=1)[:, None, :]
            other = present & (np.arange(logits.shape[-1]) != aims[..., None])
            return desired - np.where(other, logits, -np.inf).max(axis=-1)

        clean_margin = margin(np.broadcast_to(base[:, None, :], moves.shape))
        gain = margin(moves) - clean_margin
        footprint = (data["attention"][:, :len(SWEEP)] * data["masks"][:, None, 3]).sum(axis=-1)
        q = data["motion_q"].astype(float)
        delta = np.diff(q, axis=1)
        coefficients = delta @ pinv.T
        gains = coefficients / steps[:, :, None]
        captured = np.square(coefficients @ axes.T).sum(axis=(0, 1, 3))
        total = np.square(delta).sum(axis=(0, 1, 3))
        conditions[kind] = {
            "fixed_native_correct": int((data["native"].argmax(-1) == choices).sum()),
            "motion_native_correct": (data["motion_logits"].argmax(-1) ==
                                      choices[:, None, :2]).sum(axis=(0, 1)).tolist(),
            "top1_diagonal_horizontal_vertical": winners.sum(axis=0).tolist(),
            "full_q_top1_horizontal_vertical_diagonal": (
                data["logits"][:, 7:10].argmax(-1) == choices[:, 1:]).sum(axis=0).tolist(),
            "margin_gain_diagonal_horizontal_vertical": gain.mean(axis=0).tolist(),
            "destination_attention_along_sweep": footprint.mean(axis=0).tolist(),
            "adjacent_moves_both_signs_correct_mover_stationary": (gains > 0).all(-1).sum(axis=(0, 1)).tolist(),
            "mean_native_coefficient_gain_mover_stationary": gains.mean(axis=(0, 1)).tolist(),
            "native_plane_energy_mover_stationary": (captured / total).tolist(),
        }
        per_scene[kind] = (gain, footprint[:, -1], gains[:, :, 0].mean(axis=1))
    bootstrap = np.random.default_rng(20261213).integers(len(scenes), size=(5000, len(scenes)))
    comparisons = {}
    for kind in ("flat_2d", "grid_2d"):
        differences = [x - y for x, y in zip(per_scene["blender_3d"], per_scene[kind])]
        labels = ("margin_gain_diagonal_horizontal_vertical", "endpoint_footprint_attention",
                  "mean_mover_gain_xy")
        comparisons[f"blender_minus_{kind}"] = {
            label: {"mean": dist.mean(axis=0).tolist(),
                    "ci95": np.quantile(dist[bootstrap].mean(axis=1), [0.025, 0.975], axis=0).T.tolist()}
            for label, dist in zip(labels, differences)
        }
    return {"scene_groups": len(scenes), "conditions": conditions, "paired_comparisons": comparisons}


def plot(root, output):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    index = 0
    slots, objects, _, background, _ = stimuli(index)
    labels = ("2D with grid", "2D without grid", "Blender 3D")
    ink, muted = "#162b3e", "#51647a"
    fig, panels = plt.subplots(3, 3, figsize=(9.6, 9.1))
    fig.subplots_adjust(left=.16, right=.96, bottom=.07, top=.83, wspace=.13, hspace=.43)
    images, attention, masks, answers = [], [], [], []
    stages = [0, 2, 4]
    for kind in RENDERINGS:
        if kind == "blender_3d":
            with Image.open(root / "renders" / f"{index:02d}-steer.png") as image:
                images.append(np.asarray(image.convert("RGB")))
        else:
            images.append(render_grid(slots, objects, background, grid=kind == "grid_2d")[0])
        with np.load(root / f"{kind}.npz") as data:
            attention.append(data["attention"][index, stages])
            masks.append(data["masks"][index, 3])
            answers.append(data["logits"][index, stages].argmax(axis=-1))
    levels = np.asarray(attention)
    maximum = levels.max()
    destination = SIZE * (0.5 + np.asarray(slots[3]) / 3)
    colors = json.loads((root / "manifest.json").read_text())["candidates"]
    for row, (label, image, maps) in enumerate(zip(labels, images, levels)):
        pos = panels[row, 0].get_position()
        fig.text(.026, pos.y0 + pos.height*.5, label, color=ink, fontsize=13, fontweight="bold", va="center")
        for col, (ax, weights) in enumerate(zip(panels[row], maps)):
            ax.imshow(image, extent=(0, SIZE, SIZE, 0), zorder=0)
            overlay = np.empty((16, 16, 4))
            overlay[..., :3] = np.array([8, 48, 114]) / 255
            overlay[..., 3] = .83 * (weights.reshape(16, 16) / maximum) ** .66
            ax.imshow(overlay, extent=(0, SIZE, SIZE, 0), interpolation="bilinear", zorder=1)
            ax.add_patch(Circle(destination, 51, fill=False, edgecolor="#b56616",
                                lw=1.8, linestyle="--", zorder=2))
            ax.set_axis_off()
            mass = weights[masks[row]].sum()
            answer = colors[answers[row][col]]
            ax.text(.5, -.08, f"{answer.title()}  ·  {mass:.1%} at destination",
                    transform=ax.transAxes, ha="center", fontsize=10, color=ink)
            if row == 0:
                ax.set_title(("No edit", "Half diagonal", "Full diagonal")[col],
                             color=ink, fontsize=13, fontweight="bold", pad=9)
    fig.text(.055, .945, "The same diagonal edit in three renderings", fontsize=21, weight="bold", color=ink)
    fig.text(.055, .906, "Frozen query axes and scale   ·   Same object identities and projected centers",
             color=muted, fontsize=10.8)
    fig.text(.055, .027, "Scene 0. Heat uses one scale. Captions show top color and attention mass in the destination footprint.",
             color=muted, fontsize=9.2)
    fig.savefig(output, dpi=480, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    manifest = json.loads((args.root / "manifest.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    metrics = summarize(args.root, manifest)
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    plot(args.root, args.output / "render-comparison.png")


if __name__ == "__main__":
    main()
