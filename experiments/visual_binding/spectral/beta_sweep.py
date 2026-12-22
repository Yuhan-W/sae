"""Vary the relative quadratic weight in frozen four-feature Q commands."""
import json
from time import perf_counter

import modal
import numpy as np

from experiments.visual_binding.spectral import basis_intervention as prior

app = modal.App("visual-binding-beta")
OUT = prior.OUT / "beta"
BETAS = (0, .25, .5, .75, 1, 2, 4)
f, dw, rc = prior.f, prior.dw, prior.rc


@app.function(**{**f.opts, "gpu": "H100", "max_containers": 5, "timeout": 1800})
def run_panel(layout, indices, directions, scales):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(prior.SEED))
    exp.backend.model.requires_grad_(False)
    block = exp.backend.model.model.language_model.layers[22]
    weight = block.self_attn.q_proj.weight.float()
    gain = block.input_layernorm.weight.float()
    bases = {name: dw.tensor(u) for name, u in directions.items()}
    rows = []
    for i in indices:
        image, prompts, row = prior.scene(i, layout)
        prep = rc.prepare(exp, image, prompts[:1])
        row["base"] = prep[2].tolist()
        x = prior.features(np.asarray(row["pos"]) / 28)
        c = dw.tensor(x[1:] - x[:1])
        edits = {"h": [], "q": []}
        keys = []
        for name in prior.METHODS:
            u = bases[name]
            linear = dw.unit(c[:, :2] @ u[:2])
            quadratic = dw.unit(c[:, 2:] @ u[2:])
            for beta in (*BETAS, "original"):
                q = c @ u if beta == "original" else linear + beta * quadratic
                h = (q.reshape(-1, 12, 3584)[:, 6] @ weight) * gain
                keys.append(f"{name}/{beta}")
                for mode, v in [("h", h), ("q", q)]:
                    change = dw.unit(v) * scales[f"{mode}/{name}"]
                    torch.testing.assert_close(change.norm(dim=1),
                        torch.full_like(change[:, 0], scales[f"{mode}/{name}"]))
                    edits[mode].append(change)
        row["scores"] = {}
        for mode, changes in edits.items():
            logits = rc.replay(prep, mode, torch.cat(changes))
            for key, values in zip(keys, logits.reshape(len(keys), len(c), 6)):
                row["scores"][f"{mode}/{key}"] = values.tolist()
        rows.append(row)
        print(layout, i, round(perf_counter()-start, 1), flush=True)
    return dict(rows=rows, scales=scales, env=f.environment(start))


@app.local_entrypoint()
def main():
    OUT.mkdir(exist_ok=True)
    selected = json.loads((prior.OUT / "summary.json").read_text())["selected"]
    scales = {k: int(v.split("/")[-1]) for k, v in selected.items()}
    directions = dict(np.load(prior.OUT / "directions.npz"))
    jobs = []
    for layout, indices in prior.LAYOUTS.items():
        for start in range(0, len(indices), 24):
            batch = list(indices[start:start+24])
            path = OUT / f"{layout}-{batch[0]}.json"
            if not path.exists():
                jobs.append((path, run_panel.spawn(layout, batch, directions, scales)))
    for path, job in jobs:
        result = job.get()
        path.write_text(json.dumps(result))
        print(path, flush=True)


def analyze():
    selected = json.loads((prior.OUT / "summary.json").read_text())["selected"]
    result = {"selected": {}, "layouts": {}, "replay": {}}
    for layout, indices in prior.LAYOUTS.items():
        rows = [r for path in sorted(OUT.glob(f"{layout}-*.json"))
                for r in json.loads(path.read_text())["rows"]]
        old = [r for path in sorted(prior.OUT.glob(f"{layout}-*.json"))
               for r in json.loads(path.read_text())["rows"]]
        assert [r["i"] for r in rows] == list(indices)
        for r, ref in zip(rows, old, strict=True):
            for field in ("i", "labels", "pos", "base", "objects"):
                assert r[field] == ref[field]
        y = np.array([r["labels"] for r in rows])
        draws = np.random.default_rng(2026122703).integers(len(y), size=(5000, len(y)))
        table = result["layouts"][layout] = {}
        for method, original in selected.items():
            ref = np.array([r["results"][original]["scores"] for r in old])
            repeated = np.array([r["scores"][f"{method}/original"] for r in rows])
            result["replay"][f"{layout}/{method}"] = dict(
                max_logit_difference=float(abs(repeated-ref).max()),
                changed_answers=int((repeated.argmax(-1) != ref.argmax(-1)).sum()),
                changed_hits=int(((repeated.argmax(-1) == y[:, 1:]) !=
                                  (ref.argmax(-1) == y[:, 1:])).sum()))
            baseline = repeated.argmax(-1) == y[:, 1:]
            entries = table[method] = {}
            for beta in (*BETAS, "original"):
                scores = np.array([r["scores"][f"{method}/{beta}"] for r in rows])
                assert np.isfinite(scores).all()
                predicted = scores.argmax(-1)
                hit = predicted == y[:, 1:]
                delta = (hit.mean(1) - baseline.mean(1)) * 100
                requested = np.take_along_axis(scores, y[:, 1:, None], -1)[..., 0]
                rival = np.where(np.eye(6, dtype=bool)[y[:, 1:]], -np.inf, scores).max(-1)
                peripheral = np.take_along_axis(scores, y[:, None, 1:], axis=-1)
                entries[str(beta)] = dict(
                    hits=int(hit.sum()), strict=int((requested > rival).sum()),
                    total=hit.size, complete=int(hit.all(1).sum()),
                    center=int((predicted == y[:, :1]).sum()),
                    peripheral=int((peripheral.argmax(-1) == np.arange(hit.shape[1])).sum()),
                    margin=float((requested - rival).mean()), delta_pp=float(delta.mean()),
                    ci_pp=np.quantile(delta[draws].mean(1), [.025, .975]).tolist())
            if layout == "cardinal":
                result["selected"][method] = max(map(str, BETAS), key=lambda b: (
                    entries[b]["hits"], entries[b]["margin"]))
    for method, beta in result["selected"].items():
        print(method, beta, [[v["hits"] for v in t[method].values()]
                             for t in result["layouts"].values()])
    (OUT / "summary.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    analyze()
