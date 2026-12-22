"""Compare natural and operator-derived four-dimensional query subspaces."""
import json
from time import perf_counter

import modal
import numpy as np

from experiments.visual_binding.duality import radial_control as rc
from experiments.visual_binding.geometry.matched_qk import phi
from experiments.visual_binding.spectral import smooth_keys as sk

f, dw = rc.f, rc.dw
app = modal.App("binding-basis-intervention")
OUT = sk.OUT.parent / "basis-intervention"
SEED = 2026122701
METHODS = ("motion", "referent", "smooth", "gain", "random")
SCALES = {"h": [24, 48, 80, 120], "q": [150, 300, 450, 600]}
LAYOUTS = {"cardinal": range(1200, 1224), "corners": range(1224, 1272),
           "angle": range(1224, 1272)}


def features(points):
    points = np.asarray(points, dtype=float)
    raw = np.column_stack([points, points**2])
    grid = np.column_stack([sk.P, sk.P**2])
    return (raw - grid.mean(0)) / grid.std(0)


def construct():
    """Fit bases on archived donors, orient on separate axial key samples."""
    data = np.load(sk.CACHE / "paired-trained.npz")
    q = sk.decode(data["q"][sk.FIT]).mean(0).reshape(81, -1)
    motion = phi.T @ q / 81
    switch = np.load(sk.CACHE / "switch.npz")
    positions = switch["points"][:96].reshape(-1, 2)
    x = features(positions).reshape(96, 4, 4)
    x -= x.mean(1, keepdims=True)
    q = sk.decode(switch["q"][:96]).reshape(96, 4, -1)
    q -= q.mean(1, keepdims=True)
    referent = np.linalg.lstsq(x.reshape(-1, 4), q.reshape(-1, 43008), rcond=None)[0]
    fields = dict(np.load(sk.CACHE / "smooth-trained-fit.npz"))
    frames = sk.frames(fields)
    bases = {"motion": motion, "referent": referent}
    for name, source in [("smooth", "smooth"), ("gain", "gain"), ("random", "control")]:
        pooled = sk.pool(fields, frames[source], 4)[:, :, :4]
        bases[name] = np.repeat(pooled[:, None], 7, 1).reshape(43008, 4).T

    # Align all bases with the same downstream window and the same response objective.
    k = data["object_k"][sk.TEST].astype(float)
    k -= k.mean(1, keepdims=True)
    axial = (sk.P == 0).any(1)
    target = np.tile(phi[axial], (len(sk.TEST), 1))
    target -= target.mean(0)
    output, audit = {}, {}
    for name in METHODS:
        basis = bases[name].copy().reshape(4, 12, 4, 7, 128)
        basis[:, :6] = 0
        basis = np.linalg.qr(basis.reshape(4, -1).T)[0].T
        # Pooling the same way for every method leaves only four fit coefficients per feature.
        v = basis.reshape(4, 48, 7, 128).sum(2)
        response = np.einsum("spgd,bgd->spb", k, v)
        response = response[:, axial].copy()
        response -= response.mean(1, keepdims=True)
        design = response.reshape(-1, 4)
        w, _, rank, singular = np.linalg.lstsq(design, target, rcond=None)
        assert rank == 4, (name, singular)
        rotated = (w.T @ basis).reshape(4, 48, 7, 128)
        raw = rc.rot(rotated, True).reshape(4, 43008)
        output[name] = raw.astype(np.float32)
        audit[name] = {
            "axial_fit_r2": (1 - ((design @ w - target)**2).sum(0) /
                             (target**2).sum(0)).tolist(),
            "calibration_singular_values": singular.tolist(),
            "command_q_norms": np.linalg.norm(raw, axis=1).tolist(),
        }
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "directions.npz", **output)
    (OUT / "construction.json").write_text(json.dumps(audit, indent=2))
    return output


def scene(index, layout):
    if layout == "angle":
        return f.scene(index, "angle")
    im, prompts, row = dw.five(index, layout == "corners")
    row["pos"] = np.rint(np.asarray(row["pos"]) * 448 / 3).astype(int).tolist()
    return im, prompts, row


def residual_replay(prep, edits, targets):
    """Single residual edit with read-only downstream Q observations."""
    import torch

    runner, states, base, project = prep
    results, observations = [], []
    for start in range(0, len(edits), 15):
        batch = edits[start:start + 15]
        ideal = targets[start:start + len(batch)]
        delta = torch.zeros(16, edits.shape[1], device="cuda")
        delta[1:len(batch)+1] = batch
        captured = []
        hooks = [
            runner.blocks[l].self_attn.q_proj.register_forward_hook(
                lambda m, a, y: captured.append(y[:, -1].float()))
            for l in range(22, 28)
        ]
        try:
            y = rc.ac.l21(runner, states["res", 20][:1], delta)
        finally:
            for hook in hooks:
                hook.remove()
        torch.testing.assert_close(y[0], base, rtol=0, atol=0)
        q = torch.stack(captured, 1)
        change = torch.zeros((len(batch), 12, 3584), device="cuda")
        change[:, 6:] = q[1:len(batch)+1] - q[:1]
        change = change.flatten(1)
        actual_field, ideal_field = project(change), project(ideal)
        actual_field -= actual_field.mean(-1, keepdim=True)
        ideal_field -= ideal_field.mean(-1, keepdim=True)
        actual_field, ideal_field = actual_field.flatten(1), ideal_field.flatten(1)
        observation = torch.stack([
            change.norm(dim=1), actual_field.norm(dim=1),
            torch.nn.functional.cosine_similarity(change, ideal, dim=1),
            torch.nn.functional.cosine_similarity(actual_field, ideal_field, dim=1),
        ], 1)
        observations.extend(observation.cpu().tolist())
        results.extend(y[1:len(batch)+1].tolist())
    return results, observations


@app.function(**{**f.opts, "gpu": "H100", "max_containers": 8, "timeout": 3600})
def evaluate(directions, layout, indices):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    exp.backend.model.requires_grad_(False)
    next_block = exp.backend.model.model.language_model.layers[22]
    q_basis = {name: dw.tensor(u) for name, u in directions.items()}
    h_basis = {
        name: (u.reshape(4, 12, 3584)[:, 6] @ next_block.self_attn.q_proj.weight.float())
        * next_block.input_layernorm.weight.float()
        for name, u in q_basis.items()
    }
    rows = []
    for index in indices:
        im, prompts, row = scene(index, layout)
        prep = rc.prepare(exp, im, prompts[:1])
        row["base"] = prep[2].tolist()
        pos = np.asarray(row["pos"]) / 28
        coeff = dw.tensor(features(pos)[1:] - features(pos)[:1])
        ideal = {name: dw.unit(coeff @ u) for name, u in q_basis.items()}
        row["results"] = {}
        for mode, bases in [("h", h_basis), ("q", q_basis)]:
            keys, edits, targets = [], [], []
            for name in METHODS:
                for scale in SCALES[mode]:
                    keys.append(f"{mode}/{name}/{scale}")
                    edits.append(dw.unit(coeff @ bases[name]) * scale)
                    targets.append(ideal[name])
            changes = torch.cat(edits)
            if mode == "h":
                logits, obs = residual_replay(prep, changes, torch.cat(targets))
                obs = np.array(obs).reshape(len(keys), len(coeff), 4).tolist()
            else:
                logits = rc.replay(prep, "q", changes).tolist()
                fields = prep[3](changes)
                fields -= fields.mean(-1, keepdim=True)
                norms = fields.flatten(1).norm(dim=1).cpu().numpy()
                obs = norms.reshape(len(keys), len(coeff), 1).tolist()
            logits = np.asarray(logits).reshape(len(keys), len(coeff), 6).tolist()
            for key, scores, metrics in zip(keys, logits, obs):
                row["results"][key] = {"scores": scores, "observations": metrics}
        rows.append(row)
        print(layout, index, "seconds", round(perf_counter()-start, 1), flush=True)
    return {"layout": layout, "rows": rows, "environment": f.environment(start)}


@app.local_entrypoint()
def main():
    directions = construct()
    jobs = []
    for layout, indices in LAYOUTS.items():
        ids = list(indices)
        for offset in range(0, len(ids), 12):
            part = ids[offset:offset+12]
            path = OUT / f"{layout}-{part[0]}.json"
            if not path.exists():
                jobs.append((path, evaluate.spawn(directions, layout, part)))
    for path, job in jobs:
        result = job.get()
        path.write_text(json.dumps(result))
        print("Saved", path, flush=True)
    summarize()


def summarize():
    all_rows = {}
    for layout, indices in LAYOUTS.items():
        rows = []
        for offset in range(0, len(indices), 12):
            path = OUT / f"{layout}-{indices[offset]}.json"
            rows.extend(json.loads(path.read_text())["rows"])
        assert [row["i"] for row in rows] == list(indices)
        all_rows[layout] = rows
    summary = {"selected": {}, "layouts": {}}

    def metrics(rows, key):
        scores = np.array([row["results"][key]["scores"] for row in rows])
        targets = np.array([row["labels"][1:] for row in rows])
        hit = scores.argmax(-1) == targets
        target_scores = np.take_along_axis(scores, targets[..., None], -1)[..., 0]
        rival = np.where(np.eye(6, dtype=bool)[targets], -np.inf, scores).max(-1)
        obs = np.array([row["results"][key]["observations"] for row in rows])
        return dict(hits=int(hit.sum()), total=int(hit.size), all_targets=int(hit.all(1).sum()),
                    margin=float((target_scores-rival).mean()),
                    observations=obs.mean((0, 1)).tolist())

    for layout, rows in all_rows.items():
        summary["layouts"][layout] = {
            "baseline_hits": int(sum(np.argmax(row["base"]) == row["labels"][0] for row in rows)),
            "scenes": len(rows),
            "metrics": {key: metrics(rows, key) for key in rows[0]["results"]},
        }
    cal = summary["layouts"]["cardinal"]["metrics"]
    for mode, scales in SCALES.items():
        for name in METHODS:
            keys = [f"{mode}/{name}/{scale}" for scale in scales]
            best = max(keys, key=lambda k: (cal[k]["hits"], cal[k]["margin"]))
            summary["selected"][f"{mode}/{name}"] = best
            print(best, [summary["layouts"][l]["metrics"][best]["hits"] for l in LAYOUTS])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    summarize()
