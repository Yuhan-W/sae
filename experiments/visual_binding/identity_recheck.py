import json
import modal
from experiments.visual_binding.modal_app import gpu_options, model_args, run_dir

app = modal.App("sae-visual-binding-identity-diagnostic")


@app.function(**gpu_options)
def diagnose():
    import numpy as np
    from PIL import Image
    import torch
    from experiments.visual_binding.collect import backend_from_args
    from experiments.visual_binding.common import read_json
    from experiments.visual_binding.dataset import SHAPES
    from experiments.visual_binding.model import Patch

    d = run_dir("baseline-smoke")
    locations = list((d / "patches" / "pairs").glob("*/results.json"))
    results = [read_json(p) for p in locations]
    worst = max(
        results,
        key=lambda r: max(v["max_score_change"] for v in r["rows"] if v["control"] == "identity"),
    )
    identity = max(
        (r for r in worst["rows"] if r["control"] == "identity"), key=lambda r: r["max_score_change"]
    )
    layer, group, side = identity["layer"], worst["receiver"], worst["receiver_side"]
    manifest = read_json(d / "data" / "manifest.json")
    spec = manifest["config"]
    backend = backend_from_args(model_args(spec["seed"]), spec["size"])
    scene = next(g["scenes"][0] for g in manifest["groups"] if g["group_id"] == group)
    queries = [q["question"] for q in scene["queries"]]
    with Image.open(d / "data" / scene["image"]) as image:
        image = image.convert("RGB")
        batch = backend.prepare(image, queries[:4])
        single = backend.prepare(image, [queries[side]])
    batch_logits, batch_saved = backend.forward(batch, capture=True, logit_start=-1)
    single_logits, single_saved = backend.forward(single, capture=True, logit_start=-1)
    key = f"last_{layer}"
    with np.load(d / "collection" / "groups" / group / "base.npz") as file:
        cached = file[key][side : side + 1]
    exact = single_saved[key]
    cached_patch = backend.score(single, list(SHAPES), patch=Patch(layer, torch.from_numpy(cached)))
    live_patch = backend.score(single, list(SHAPES), patch=Patch(layer, torch.from_numpy(exact)))
    raw_single = backend.score(single, list(SHAPES), prefix_logits=single_logits)
    raw_batch = backend.score(single, list(SHAPES), prefix_logits=batch_logits[side : side + 1])
    noop_score = backend.score(single, list(SHAPES), patch=Patch(layer, None))
    assert noop_score == raw_single

    def delta(a, b):
        return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))

    behavior = read_json(d / "collection" / "groups" / group / "behavior.json")["scenes"][0]["queries"][
        side
    ]
    print(
        json.dumps(
            {
                "group": group,
                "side": side,
                "layer": layer,
                "cache_vs_recaptured_batch_residual_max": delta(
                    cached, batch_saved[key][side : side + 1]
                ),
                "cache_vs_single_residual_max": delta(cached, exact),
                "batch_vs_recorded_score_max": delta(raw_batch["log_probs"], behavior["log_probs"]),
                "cached_vs_single_score_max": delta(cached_patch["log_probs"], raw_single["log_probs"]),
                "live_identity_vs_single_score_max": delta(
                    live_patch["log_probs"], raw_single["log_probs"]
                ),
                "matched_noop_vs_single_score_max": delta(
                    noop_score["log_probs"], raw_single["log_probs"]
                ),
                "live_identity_by_candidate": {
                    a: b - c for a, b, c in zip(SHAPES, live_patch["log_probs"], raw_single["log_probs"])
                },
                "single_vs_batch_score_max": delta(raw_single["log_probs"], raw_batch["log_probs"]),
                "cached_vs_recorded_score_max": delta(cached_patch["log_probs"], behavior["log_probs"]),
                "recorded_answer": behavior["prediction"],
                "cached_patch_answer": cached_patch["prediction"],
                "single_answer": raw_single["prediction"],
            }
        )
    )
