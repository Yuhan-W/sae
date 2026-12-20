"""Analyze frozen query and L15 edits in familiar-object tabletop scenes."""

import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from experiments.visual_binding.transfer.household_spatial_transfer import ROOT
from experiments.visual_binding.steering.native_query_translation import load_fit
from experiments.visual_binding.transfer.spatial_render_transfer import stimuli


def summarize(data, meta, axes):
    count = meta["count"]
    specs = [stimuli(i, household=True) for i in range(count)]
    colors = np.asarray([[meta["candidates"].index(obj["color"]) for obj in s[1]] for s in specs])
    screen_steps = np.asarray([s[0][1:] for s in specs])
    bootstrap = np.random.default_rng(20261214).integers(count, size=(5000, count))

    def interval(values):
        return np.quantile(values[bootstrap].mean(axis=1), [0.025, 0.975], axis=0).T.tolist()

    def margin(logits):
        targets = colors[:, 1:, None]
        chosen = np.take_along_axis(logits, targets, axis=-1)[..., 0]
        present = np.eye(logits.shape[-1], dtype=bool)[colors].any(axis=1)[:, None, :]
        alternatives = present & (np.arange(logits.shape[-1]) != targets)
        return chosen - np.where(alternatives, logits, -np.inf).max(axis=-1)

    fixed = data["native"].argmax(-1) == colors
    motion = data["motion_logits"].argmax(-1) == colors[:, None, :2]
    steered = data["logits"][:, [5, 6, 4]]
    self_scores = np.broadcast_to(data["logits"][:, :1], steered.shape)
    footprint = (data["attention"][:, :5] * data["masks"][:, None, 3]).sum(axis=-1)
    delta = np.diff(data["motion_q"].astype(float), axis=1)
    coefficients = delta @ np.linalg.pinv(axes).T
    steps = np.diff(np.asarray([s[4] for s in specs]), axis=1)
    gain = coefficients / steps[:, :, None]
    energy = np.square(coefficients @ axes.T).sum(axis=(0, 1, 3)) / np.square(delta).sum(axis=(0, 1, 3))

    masks = {}
    base_margin = margin(self_scores)
    for i, label in enumerate(meta["masked_steer"]):
        logits = data["masked_steer"][:, i]
        effect = margin(logits) - base_margin
        masks[label] = {"wins": (logits.argmax(-1) == colors[:, 1:]).sum(axis=0).tolist(),
                        "mean_margin_gain": effect.mean(axis=0).tolist()}
    ablation = {}
    target = colors[:, 1:]
    center = colors[:, :1]
    eligible = fixed[:, 1:] & fixed[:, :1]
    for column, name in enumerate(meta["ablation"]):
        logits = data["ablation"][:, :, column]
        ans = logits.argmax(-1)
        difference = (np.take_along_axis(logits, target[..., None], axis=-1)
                      - np.take_along_axis(logits, center[..., None], axis=-1))[..., 0]
        ablation[name] = {"target_wins": int(((ans == target) & eligible).sum()),
                          "center_wins": int(((ans == center) & eligible).sum()),
                          "margin": float(difference[eligible].mean())}

    def origin_margin(logits):
        return (np.take_along_axis(logits, target[..., None], axis=-1)
                - np.take_along_axis(logits, center[..., None], axis=-1))[..., 0]

    split = {}
    split_margins = {}
    for i, name in enumerate(meta["split_query"]):
        logits = data["split_query"][:, i]
        split_margins[name] = origin_margin(logits)
        split[name] = {"target_wins": (logits.argmax(-1) == target).sum(axis=0).tolist(),
                       "mean_margin_gain": (split_margins[name]-split_margins["start"]).mean(axis=0).tolist()}
    interaction = split_margins["full"] - split_margins["plane"] - split_margins["orthogonal"] + split_margins["start"]
    l15_success = data["l15_logits"].argmax(-1) == target
    downstream = {}
    for i, name in enumerate(("plane", "matched_residual")):
        scores = data["l15_downstream"][:, i]
        hits = scores.argmax(-1) == target
        downstream[name] = {"target_wins": hits.sum(axis=0).tolist(),
                            "retained_on_l15_success": int((hits & l15_success).sum()),
                            "mean_margin_drop": (origin_margin(data["l15_logits"])-origin_margin(scores)).mean(axis=0).tolist()}

    l15_aligned = data["l15_query_coefficients"] * screen_steps
    return {
        "scenes": count, "fixed_native_correct": int(fixed.sum()),
        "motion_native_correct": motion.sum(axis=(0, 1)).tolist(),
        "steering_top1_x_y_diagonal": (steered.argmax(-1) == target).sum(axis=0).tolist(),
        "full_q_top1_x_y_diagonal": (data["logits"][:, 7:10].argmax(-1) == target).sum(axis=0).tolist(),
        "steering_margin_gain_x_y_diagonal": (margin(steered)-base_margin).mean(axis=0).tolist(),
        "diagonal_destination_attention_sweep": footprint.mean(axis=0).tolist(),
        "motion_both_signs_mover_stationary": (gain > 0).all(-1).sum(axis=(0, 1)).tolist(),
        "motion_mean_gain_mover_stationary": gain.mean(axis=(0, 1)).tolist(),
        "motion_plane_energy_mover_stationary": energy.tolist(),
        "ablation_eligible": int(eligible.sum()), "ablation": ablation,
        "l15_top1_x_y_diagonal": (data["l15_logits"].argmax(-1) == target).sum(axis=0).tolist(),
        "l15_mean_margin_gain_x_y_diagonal": (margin(data["l15_logits"])-margin(data["l15_baseline"])).mean(axis=0).tolist(),
        "l15_correct_sign_x_y_diagonal": [int((l15_aligned[:, 0, 0] > 0).sum()),
                                        int((l15_aligned[:, 1, 1] > 0).sum()),
                                        int((l15_aligned[:, 2] > 0).all(-1).sum())],
        "l15_gain_x_y_diag_x_diag_y": [float(l15_aligned[:, 0, 0].mean()),
                                     float(l15_aligned[:, 1, 1].mean()), *l15_aligned[:, 2].mean(axis=0).tolist()],
        "masked_steer": masks, "split_query": split,
        "split_margin_interaction": interaction.mean(axis=0).tolist(),
        "split_margin_interaction_ci": interval(interaction), "l15_downstream": downstream,
        "diagonal_steering_gain_ci": interval((margin(steered)-base_margin)[:, 2]),
    }


def draw_example(data, meta, axes, path):
    from experiments.visual_binding.transfer.render_diagonal_binding_demo import STATES, draw_frame, encode, image_point

    slots, objects, _, _, native_positions = stimuli(0, household=True)
    attention = data["attention"][0, :5].astype(float)
    patch = (np.indices((16, 16))[::-1].reshape(2, -1).T + .5)*(448/16)
    centroid = attention @ patch / attention.sum(axis=1, keepdims=True)
    native = data["motion_q"][0, :, 0].astype(float)
    renders = ROOT / "renders"

    def frame(name):
        with Image.open(renders / f"00-{name}.png") as image:
            return image.convert("RGB")

    sample = {
        "fixed_image": frame("steer"), "moving_images": [frame(f"move-{i}") for i in range(3)],
        "attention": attention.reshape(5, 16, 16), "centroid": centroid,
        "footprint": attention[:, data["masks"][0, 3]].sum(axis=1),
        "upper_destination": image_point(slots[3]), "upper_prompt": objects[0]["shape"],
        "lower_prompt": objects[0]["shape"],
        "upper_answers": [meta["candidates"][i] for i in data["logits"][0, :5].argmax(axis=-1)],
        "native_answers": [meta["candidates"][i] for i in data["motion_logits"][0, :, 0].argmax(axis=-1)],
        "applied_xy": meta["steering_scale"] * np.outer(meta["sweep"], slots[3]),
        "native_xy": (native-native[:1]) @ np.linalg.pinv(axes).T,
        "native_positions": image_point(native_positions),
        "native_move": np.asarray(native_positions) - native_positions[0],
    }
    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        frames = []
        for i, (upper, lower, show_axes, duration) in enumerate(STATES):
            frame = Path(directory) / f"frame-{i}.png"
            draw_frame(sample, upper, lower, show_axes, frame)
            frames.append((frame, duration))
        encode(frames, ROOT / "household-diagonal-demo.mp4", repeats=2, extra=1.5)
        frames[-1][0].replace(path)


def main():
    meta = json.loads((ROOT / "manifest.json").read_text())
    axes, fit = load_fit()
    if fit["fit_sha256"] != meta["fit_sha256"]:
        raise ValueError("Result manifest and fit differ.")
    axes = axes.astype(float)
    with np.load(ROOT / "data.npz") as data:
        result = summarize(data, meta, axes)
        draw_example(data, meta, axes, ROOT / "household-steering-example.png")
    (ROOT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
