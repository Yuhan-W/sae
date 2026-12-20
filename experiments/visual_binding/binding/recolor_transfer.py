"""Leave-one-scene-group-out recolor geometry and matched visual-token interventions."""

from pathlib import Path
import json
import modal
import numpy as np
from experiments.visual_binding.modal_app import image, runs, gpu_options, model_args, run_dir
from experiments.visual_binding.common import atomic_json

app = modal.App("visual-binding-recolor-transfer")
LAYERS = (6, 13, 27)
ROOT = run_dir("baseline-smoke")
OUT = ROOT / "recolor-transfer-v1"


def pooled(grid, weights):
    return weights @ grid / weights.sum(axis=1, keepdims=True)


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def get_grid(group, variant):
    path = ROOT / "collection/groups" / group / f"{variant}.npz"
    with np.load(path) as f:
        return f["merged_coverage"], np.stack([f[f"visual_{l}"] for l in LAYERS])


@app.function(image=image, cpu=2, memory=4096, volumes={"/runs": runs})
def geometry():
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    donors, receivers = [], []
    OUT.mkdir(exist_ok=True)
    for g in manifest["groups"]:
        gid = g["group_id"]
        scenes = {s["variant"]: s["objects"] for s in g["scenes"]}
        w, base = get_grid(gid, "base")
        _, swap = get_grid(gid, "color_binding_swap")
        pair = [o["color"] for o in scenes["base"]]
        receivers.append((gid, pair, pooled(swap - base, w)))
        for variant in ("target_recolor", "repeated_color", "nonrepeated_recolor"):
            (side,) = [i for i in (0, 1) if scenes["base"][i] != scenes[variant][i]]
            _, edit = get_grid(gid, variant)
            vec = pooled(edit - base, w)[:, side]
            donors.append((gid, variant, side, pair[side], scenes[variant][side]["color"], vec))
    rows = []
    for gid, colors, observed in receivers:
        prediction = []
        provenance = []
        for side in (0, 1):
            src, dst = colors[side], colors[1 - side]
            # One vote per donor group; require observed forward edits in the exact direction.
            matches = [d for d in donors if d[0] != gid and (d[3], d[4]) == (src, dst)]
            vectors = [
                np.mean([d[-1] for d in matches if d[0] == group], axis=0)
                for group in sorted({d[0] for d in matches})
            ]
            if not vectors:
                break
            prediction.append(np.mean(vectors, axis=0))
            provenance.append([list(d[:5]) for d in matches])
        if len(prediction) < 2:
            continue
        pred = np.stack(prediction, axis=1)
        np.save(OUT / f"{gid}.npy", pred)
        for j, layer in enumerate(LAYERS):
            for s in (0, 1):
                rows.append(
                    dict(
                        group=gid,
                        layer=layer,
                        side=s,
                        donors=provenance[s],
                        aligned=cosine(pred[j, s], observed[j, s]),
                        exchanged=cosine(pred[j, 1 - s], observed[j, s]),
                        relative_error=float(
                            np.linalg.norm(pred[j, s] - observed[j, s]) / np.linalg.norm(observed[j, s])
                        ),
                    )
                )
    summary = dict(
        dataset_id=manifest["dataset_id"],
        rows=rows,
        excluded=sorted({g[0] for g in receivers} - {r["group"] for r in rows}),
    )
    atomic_json(OUT / "geometry.json", summary)
    runs.commit()
    return summary["excluded"]


@app.function(**gpu_options)
def intervene():
    from PIL import Image
    import torch
    from experiments.visual_binding.collect import backend_from_args
    from experiments.visual_binding.dataset import COLORS

    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    geo = json.loads((OUT / "geometry.json").read_text())
    backend = backend_from_args(model_args(manifest["config"]["seed"]), manifest["config"]["size"])
    colors = list(COLORS)
    ids = backend.candidate_ids(colors)
    if any(len(seq) != 1 for seq in ids):
        raise ValueError("Matched batch scoring requires single-token color candidates")
    token_ids = [s[0] for s in ids]
    details = []
    for g in manifest["groups"]:
        gid = g["group_id"]
        if gid in geo["excluded"]:
            continue
        scenes = {s["variant"]: s for s in g["scenes"]}
        queries = [
            q for q in scenes["base"]["queries"] if q["family"] in ("position_color", "shape_color")
        ]
        batches = []
        for variant in ("base", "color_binding_swap"):
            with Image.open(ROOT / "data" / scenes[variant]["image"]) as im:
                batches.append(backend.prepare(im.convert("RGB"), [q["question"] for q in queries]))
        assert torch.equal(batches[0]["input_ids"], batches[1]["input_ids"])
        mask = batches[0]["input_ids"] == backend.model.config.image_token_id
        w, cache = get_grid(gid, "base")
        weights = torch.as_tensor(w, device=backend.device)
        pred = torch.as_tensor(np.load(OUT / f"{gid}.npy"), device=backend.device)

        def score(inputs):
            logits = backend.forward(inputs, logit_start=-1)[0][:, -1].float().log_softmax(-1)
            return logits[:, token_ids].cpu().numpy()

        original, natural = map(score, batches)

        def margins(scores):
            # Fixed sign: destination minus original color for each question.
            return np.array(
                [
                    row[colors.index(q["foil"])] - row[colors.index(q["answer"])]
                    for q, row in zip(queries, scores)
                ]
            )

        for j, layer in enumerate(LAYERS):
            block = backend.model.model.language_model.layers[layer]

            def capture(inputs):
                saved = []

                def hook(module, args, out):
                    state = out[0] if isinstance(out, tuple) else out
                    saved.append(state[mask].clone())

                handle = block.register_forward_hook(hook)
                try:
                    score(inputs)
                finally:
                    handle.remove()
                return saved[0]

            live = capture(batches[0])
            donor = capture(batches[1])
            cached = torch.as_tensor(cache[j], device=backend.device).repeat(len(queries), 1)

            def run(mode):
                def hook(module, args, out):
                    state = out[0] if isinstance(out, tuple) else out
                    h = state.clone()
                    if mode in ("self", "cache", "oracle"):
                        h[mask] = {"self": live, "cache": cached, "oracle": donor}[mode].to(h.dtype)
                    else:
                        direction = pred[j].clone()
                        if mode == "exchanged":
                            direction = direction.flip([0])
                        if mode == "left_only":
                            direction[1] = 0
                        if mode == "right_only":
                            direction[0] = 0
                        edit = (weights.T @ direction).repeat(len(queries), 1)
                        h[mask] = (state[mask].float() + edit).to(h.dtype)
                    return (h, *out[1:]) if isinstance(out, tuple) else h

                handle = block.register_forward_hook(hook)
                try:
                    return score(batches[0])
                finally:
                    handle.remove()

            values = {
                m: run(m)
                for m in ("self", "cache", "oracle", "aligned", "exchanged", "left_only", "right_only")
            }
            noop = float(np.max(np.abs(values["self"] - original)))
            if noop != 0:
                raise ValueError(f"Matched self intervention changed scores: {noop}")
            for i, q in enumerate(queries):
                details.append(
                    dict(
                        group=gid,
                        layer=layer,
                        family=q["family"],
                        side=q["target_side"],
                        noop=noop,
                        cache_max=float(np.max(np.abs(values["cache"][i] - original[i]))),
                        natural=float((margins(natural) - margins(original))[i]),
                        **{m: float((margins(v) - margins(original))[i]) for m, v in values.items()},
                    )
                )
        atomic_json(OUT / f"{gid}-causal.json", details[-len(queries) * len(LAYERS) :])
        runs.commit()
    atomic_json(OUT / "causal.json", details)
    runs.commit()


@app.function(image=image, cpu=1, memory=2048, volumes={"/runs": runs})
def summarize():
    geometry = json.loads((OUT / "geometry.json").read_text())
    causal = json.loads((OUT / "causal.json").read_text())
    groups = sorted({r["group"] for r in causal})
    assert len(groups) + len(geometry["excluded"]) == 20
    rows = geometry["rows"]
    result = {
        "dataset_id": geometry["dataset_id"],
        "excluded": geometry["excluded"],
        "included": groups,
        "query_layer_rows": len(causal),
        "donor_counts": sorted({len({d[0] for d in r["donors"]}) for r in rows}),
        "max_self": max(r["noop"] for r in causal),
        "max_cached_self": max(r["cache_max"] for r in causal),
        "layers": {},
    }

    def quantiles(values):
        return np.round(np.percentile(values, [25, 50, 75]), 4).tolist()

    for layer in LAYERS:
        metrics = {}
        fractions = {}
        for g in groups:
            geom = [r for r in rows if r["layer"] == layer and r["group"] == g]
            interventions = [r for r in causal if r["layer"] == layer and r["group"] == g]
            assert len(geom) == 2 and len(interventions) == 4
            entry = {
                k: np.mean([r[k] for r in geom]) for k in ("aligned", "exchanged", "relative_error")
            }
            for key in ("oracle", "aligned", "exchanged", "natural"):
                entry["effect_" + key] = np.mean([r[key] for r in interventions])
            for side in (0, 1):
                on = [r for r in interventions if r["side"] == side]
                mode = ("left_only", "right_only")[side]
                off = [r for r in interventions if r["side"] != side]
                entry[mode + "_abs_off"] = np.mean([abs(r[mode]) for r in off])
                entry[mode + "_abs_on"] = np.mean([abs(r[mode]) for r in on])
                entry[mode + "_on"] = np.mean([r[mode] for r in on])
                entry[mode + "_off"] = np.mean([r[mode] for r in interventions if r["side"] != side])
            for family in ("position_color", "shape_color"):
                sub = [r for r in interventions if r["family"] == family]
                entry[family] = np.mean([r["aligned"] for r in sub])
            for k, v in entry.items():
                metrics.setdefault(k, []).append(v)
            for k, val in {
                "both_sides_better": entry["effect_aligned"] - entry["effect_exchanged"],
                "left_selective": entry["left_only_on"] - entry["left_only_off"],
                "left_abs_selective": entry["left_only_abs_on"] - entry["left_only_abs_off"],
                "right_abs_selective": entry["right_only_abs_on"] - entry["right_only_abs_off"],
                "right_selective": entry["right_only_on"] - entry["right_only_off"],
            }.items():
                fractions[k] = fractions.get(k, 0) + int(val > 0)
        result["layers"][layer] = {**{k: quantiles(v) for k, v in metrics.items()}, **fractions}
    atomic_json(OUT / "summary.json", result)
    runs.commit()
    return result


@app.function(image=image, cpu=2, memory=4096, volumes={"/runs": runs})
def compare_donor_sides():
    """Compare predictions learned exclusively from same-side or opposite-side donors."""
    geo = json.loads((OUT / "geometry.json").read_text())
    eligible = [r for r in geo["rows"] if r["layer"] == LAYERS[0]]
    means = {}

    def region(gid, variant):
        key = (gid, variant)
        if key not in means:
            weights, grid = get_grid(gid, variant)
            means[key] = pooled(grid, weights)
        return means[key]

    rows = []
    for r in eligible:
        gid, side = r["group"], r["side"]
        truth = (region(gid, "color_binding_swap") - region(gid, "base"))[:, side]
        for loc, source_side in (("same", side), ("opposite", 1 - side)):
            matches = [d for d in r["donors"] if d[2] == source_side]
            if not matches:
                continue
            grouped = {}
            for name, variant, s, _, _ in matches:
                grouped.setdefault(name, []).append((region(name, variant) - region(name, "base"))[:, s])
            pred = np.mean([np.mean(v, axis=0) for v in grouped.values()], axis=0)
            for j, layer in enumerate(LAYERS):
                rows.append(
                    dict(
                        group=gid, side=side, location=loc, layer=layer, cosine=cosine(pred[j], truth[j])
                    )
                )
    atomic_json(OUT / "donor-side.json", rows)
    runs.commit()
    for layer in LAYERS:
        common = {(r["group"], r["side"]) for r in rows if r["location"] == "same"} & {
            (r["group"], r["side"]) for r in rows if r["location"] == "opposite"
        }
        for loc in ("same", "opposite"):
            sub = [
                r
                for r in rows
                if r["layer"] == layer and r["location"] == loc and (r["group"], r["side"]) in common
            ]
            groups = sorted({r["group"] for r in sub})
            vals = [np.mean([r["cosine"] for r in sub if r["group"] == g]) for g in groups]
            print(layer, loc, len(common), len(groups), float(np.median(vals)) if vals else None)


@app.local_entrypoint()
def main():
    print("Excluded receiver groups:", geometry.remote())
    compare_donor_sides.remote()
    intervene.remote()
    print(json.dumps(summarize.remote()))
