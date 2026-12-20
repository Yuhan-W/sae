"""Read-only paired geometry analysis of the baseline smoke dataset."""

import json
from pathlib import Path
import modal
from experiments.visual_binding.modal_app import image, runs

app = modal.App("visual-binding-paired-geometry")


@app.function(
    image=image, cpu=2, memory=4096, volumes={"/runs": runs.with_mount_options(read_only=True)}
)
def summarize():
    import numpy as np

    root = Path("/runs/baseline-smoke")
    groups = json.loads((root / "data/manifest.json").read_text())["groups"]
    out = {layer: [] for layer in (6, 13, 27)}
    spectra = {layer: [] for layer in out}
    behavior = {"shape_color": [], "position_color": []}
    for group in groups:
        folder = root / "collection/groups" / group["group_id"]
        scenes = {s["variant"]: s for s in json.loads((folder / "behavior.json").read_text())["scenes"]}
        for family in behavior:

            def by_question(variant):
                return {q["question"]: q for q in scenes[variant]["queries"] if q["family"] == family}

            a, b = by_question("position_swap"), by_question("color_binding_swap")
            assert a.keys() == b.keys() and len(a) == 2
            shifts = []
            for question, q in a.items():
                other = b[question]
                assert {q["answer"], q["foil"]} == {other["answer"], other["foil"]}
                sign = 1 if q["answer"] == other["answer"] else -1
                shifts.append(q["selection_margin"] - sign * other["selection_margin"])
            behavior[family].append(np.mean(shifts))
        pooled = {}
        for variant in ("base", "repeated_color", "color_binding_swap"):
            with np.load(folder / f"{variant}.npz") as f:
                weights = f["merged_coverage"].astype(float)
                weights /= weights.sum(axis=1, keepdims=True)
                pooled[variant] = {layer: weights @ f[f"visual_{layer}"] for layer in out}
        changed = 1 - group["edited_side"]
        assert (
            scenes["repeated_color"]["objects"][changed]
            == scenes["color_binding_swap"]["objects"][changed]
        )
        for layer in out:
            single = pooled["repeated_color"][layer] - pooled["base"][layer]
            both = pooled["color_binding_swap"][layer] - pooled["base"][layer]
            spectra[layer].append(both[0])

            def cosine(a, b):
                return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

            out[layer].append(
                [
                    np.linalg.norm(single[changed]) / np.linalg.norm(single[1 - changed]),
                    cosine(single[changed], both[changed]),
                    cosine(*both),
                ]
            )

    def quartiles(x):
        return np.round(np.percentile(x, [25, 50, 75], axis=0), 4).tolist()

    def top_energy(rows):
        x = np.asarray(rows)
        x = x - x.mean(axis=0)
        energy = np.linalg.eigvalsh(x @ x.T)[::-1]
        return [round(float(energy[:k].sum() / energy.sum()), 4) for k in (1, 3)]

    return {
        "centered_left_swap_top1_top3": {k: top_energy(v) for k, v in spectra.items()},
        "groups": len(groups),
        "visual_q25_q50_q75": {k: quartiles(v) for k, v in out.items()},
        "behavior_q25_q50_q75": {k: quartiles(v) for k, v in behavior.items()},
    }


@app.local_entrypoint()
def main():
    print(json.dumps(summarize.remote()))
