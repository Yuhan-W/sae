"""Summarize the Qwen2.5-VL replication from saved model outputs."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.visual_binding.steering.analyze_native_query_translation import edges
from experiments.visual_binding.steering.native_query_translation import LAYOUTS, scene as motion_scene


def count(logits, labels, foil=None):
    logits, labels = np.asarray(logits), np.asarray(labels)
    target = np.take_along_axis(logits, labels[..., None], axis=-1)[..., 0]
    if foil is None:
        foil_value = np.where(np.arange(logits.shape[-1]) == labels[..., None], -np.inf, logits).max(-1)
    else:
        foil_value = np.take_along_axis(logits, np.asarray(foil)[..., None], axis=-1)[..., 0]
    return {"wins": int(np.sum(logits.argmax(-1) == labels)), "total": int(labels.size),
            "margin": float(np.mean(target - foil_value))}


def binding_metrics(raw):
    rows = raw["holdout"]
    original, old, new, donor = np.moveaxis(np.asarray([r["labels"] for r in rows]), -1, 0)
    edited = np.asarray([r["recolored_colors"] for r in rows])
    metrics = {
        "ordinary": count([r["baseline"] for r in rows], original),
        "strict_donor": count([r["strict"] for r in rows], new),
        "early_image_swap": count([r["visual"][str(raw["early"])] for r in rows], new, old),
        "late_image_swap": count([r["visual"][str(raw["late"])] for r in rows], old, new),
    }
    for site, layer in raw["selection_sites"].items():
        for condition, target, foil in (("crossed", new, old), ("same_selection", old, new)):
            logits = [r["text"][condition][site][str(layer)] for r in rows]
            summary = count(logits, target, foil)
            summary["crossed_donor_answer_wins"] = count(logits, donor)["wins"]
            metrics[f"{site}_{condition}"] = summary
    conditions = {
        "source": original, "receiver": edited, "same_side_q": edited, "opposite_side_q": edited[:, ::-1],
        "v_forward": edited, "v_reverse": original, "v_target_half": edited, "v_other_half": edited,
        "k_forward": edited, "k_reverse": original,
    }
    metrics["readout"] = {name: count([r["readout"][name] for r in rows], labels)
                          for name, labels in conditions.items()}
    metrics["readout"]["opposite_side_q"]["donor_palette_wins"] = sum(
        int(np.isin(np.asarray(r["readout"]["opposite_side_q"]).argmax(-1), old_palette).sum())
        for r, old_palette in zip(rows, original, strict=True))
    metrics["relay"] = {name: count([r["relay"]["logits"][name] for r in rows], new, old)
                        for name in rows[0]["relay"]["logits"]}
    metrics["relay_windows"] = rows[0]["relay"]["windows"]
    return metrics


def corner_metrics(raw):
    rows = raw["corners"]
    targets = np.asarray([[raw["candidates"].index(o["color"]) for o in r["objects"]] for r in rows])
    scale = str(raw["selected_scale"])
    metrics = {"ordinary": count([r["natural"] for r in rows], targets)}
    for name in ("baseline", f"axis/{scale}", f"random/{scale}", f"rank_one/{scale}", "full_q", "self"):
        logits = [r["conditions"][name]["logits"] for r in rows]
        attention = np.asarray([r["conditions"][name]["attention"] for r in rows])
        metrics[name] = {
            target: {**count(np.asarray(logits)[:, i], targets[:, i], targets[:, 0]),
                     "mean_attention_mass_on_target": float(attention[:, :, i, i].mean())}
            for i, target in enumerate(("horizontal", "vertical", "diagonal"), start=1)
        }
    return metrics


def motion_metrics(root, raw, axes):
    pairs = edges()
    start, end = pairs[..., 0], pairs[..., 1]
    positions = np.asarray(raw["motion_positions"])
    steps = positions[end] - positions[start]
    pinv = np.linalg.pinv(axes.astype(float))
    patch_xy = (np.indices((16, 16))[::-1].reshape(2, -1).T + .5) * (3 / 16) - 1.5
    groups = []
    for layout in LAYOUTS:
        for path in sorted(root.glob(f"motion-{layout}-*.npz")):
            index = int(path.stem.rsplit("-", 1)[-1])
            objects = motion_scene(index, layout)[0]
            truth = [raw["candidates"].index(o["color"]) for o in objects[:2]]
            with np.load(path) as archive:
                q = archive["q"].reshape(9, 2, -1).astype(float)
                attention = archive["attention"].mean(axis=2)
                correct = archive["logits"].argmax(-1) == truth
            delta = q[end] - q[start]
            projection = delta @ pinv.T
            gain = projection / np.linalg.norm(steps, axis=-1)[..., None, None]
            aligned = np.stack([gain[axis, :, :, axis] for axis in range(2)])
            centroid = attention @ patch_xy / attention.sum(-1, keepdims=True)
            progress = ((centroid[end] - centroid[start]) * steps[:, :, None]).sum(-1)
            progress /= (steps ** 2).sum(-1)[..., None]
            fitted = projection @ axes.T
            energy = np.square(fitted).sum(-1)
            total_energy = np.square(delta).sum(-1)
            groups.append((aligned, progress, correct, energy, total_energy))
    gain, progress, correct, planar, total = map(np.stack, zip(*groups, strict=True))
    return {prompt: {
        "native_correct": int(correct[..., p].sum()), "native_total": int(correct[..., p].size),
        "correct_sign": int((gain[..., p] > 0).sum()), "steps": int(gain[..., p].size),
        "gain_right_down": gain[..., p].mean(axis=(0, 2)).tolist(),
        "attention_progress_right_down": progress[..., p].mean(axis=(0, 2)).tolist(),
        "plane_energy": float(planar[..., p].sum() / total[..., p].sum()),
    } for p, prompt in enumerate(("moving", "stationary"))}


def ablation_metrics(raw):
    rows = raw["ablations"]
    labels = np.asarray([[raw["candidates"].index(o["color"]) for o in r["objects"]] for r in rows])
    center = np.broadcast_to(labels[:, :1], labels[:, 1:].shape)
    out = {}
    margins = {}
    for name in rows[0]["outcomes"]:
        logits = np.asarray([r["outcomes"][name]["logits"] for r in rows])[:, 1:]
        out[name] = {**count(logits, labels[:, 1:], center), "center_wins": count(logits, center)["wins"]}
        margins[name] = (np.take_along_axis(logits, labels[:, 1:, None], axis=-1)
                         - np.take_along_axis(logits, center[..., None], axis=-1)).mean(axis=(1, 2))
    resampled = np.random.default_rng(20261210).integers(len(rows), size=(5000, len(rows)))
    out["excess_plane_margin_drop"] = {}
    for control in ("matched_residual", "matched_random"):
        excess = margins[control] - margins["plane"]
        out["excess_plane_margin_drop"][control] = {
            "mean": float(excess.mean()),
            "scene_bootstrap_95": np.quantile(excess[resampled].mean(axis=1), [.025, .975]).tolist(),
        }
    return out


def load(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("run", type=Path)
    root = args.parse_args().run
    binding = load(root / "binding.json.gz")
    geometry = load(root / "geometry.json.gz")
    with np.load(root / "fit.npz") as fit:
        axes = fit["axes"]
    metrics = {
        "model": binding["model"], "dataset_id": binding["dataset_id"],
        "binding_discovery_groups": [r["scene"] for r in binding["discovery"]],
        "binding_holdout_groups": [r["scene"] for r in binding["holdout"]],
        "patch_sites": {"early": binding["early"], "late": binding["late"], **binding["selection_sites"]},
        "geometry_layers": geometry["layers"], "geometry_scale": geometry["selected_scale"],
        "geometry_train_groups": geometry["train_groups"],
        "geometry_validation_groups": len(geometry["validation"]),
        "binding": binding_metrics(binding), "corners": corner_metrics(geometry),
        "motion": motion_metrics(root, geometry, axes), "ablation": ablation_metrics(geometry),
    }
    (root / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
