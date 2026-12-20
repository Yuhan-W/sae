"""Scene-clustered reporting for measured attention/MLP writes and interventions."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from experiments.visual_binding.circuits.writer_alignment import ROOT, DEV, TOTAL, SEED, COLORS_LIST, MODES, KINDS
from experiments.visual_binding.circuits.writer_removal import select

OUT = Path(__file__).parents[1] / "results/2026-12-15-writer-alignment"
WEIGHTS = np.random.default_rng(SEED).multinomial(24, np.ones(24) / 24, 10000) / 24


def ci(x):
    x = np.asarray(x, dtype=float)
    assert x.shape[0] == 24
    flat = x.reshape(24, -1)
    bounds = np.quantile(WEIGHTS @ flat, [0.025, 0.975], axis=0)
    return np.stack([flat.mean(0), *bounds], -1).reshape(*x.shape[1:], 3).tolist()


def load():
    cases = []
    maps = []
    for i in range(TOTAL):
        p = ROOT / f"group-{i}"
        obj = json.loads(p.with_suffix(".json").read_text())
        assert obj["index"] == i and obj["seed"] == SEED
        assert hashlib.sha256(p.with_suffix(".npz").read_bytes()).hexdigest() == obj["sha256"]
        cases.append(obj)
        with np.load(p.with_suffix(".npz")) as f:
            maps.append(dict(f))
    return cases, {k: np.stack([m[k] for m in maps]) for k in maps[0]}


def geometry(arr, selection):
    d = {k: v[DEV:].astype(float) for k, v in arr.items()}
    anchor = d["anchor"].mean(2)
    np.testing.assert_allclose(
        anchor[:, :, 0, 5] + anchor[:, :, :, :2].sum((2, 3)), anchor[:, :, -1, 7], atol=1e-4
    )
    cum = d["cumulative"].mean(2)
    dot = d["dot"].mean(2)
    cos = d["cos"].mean(2)
    full = d["head"].mean(2)
    mask = np.array(selection["mask"])
    matrix = d["direct"].mean(1)
    per = d["via"].mean(2)
    # Signed fixed-anchor scores are additive. Local gradients are not.
    endpoint = anchor[:, 0, -1, 7]
    attr = np.column_stack([anchor[:, 0, 0, 5], anchor[:, 0, :, :2].sum(1)])
    attr = attr / endpoint[:, None]
    parts = anchor[:, 0, :, 2:5].sum(1) / endpoint[:, None]
    report = dict(
        components=KINDS,
        modes=MODES,
        fixed_share=ci(attr),
        source_share=ci(parts),
        fixed=ci(anchor),
        cumulative=ci(cum),
        local=ci(dot[..., :5]),
        cosine=ci(cos[..., :5]),
        keys=ci(d["key_cos"].mean(2)),
        endpoint_advantage=ci(cum[:, 0, -1, -1, None] - cum[:, 1:, -1, -1]),
        advantage=ci(dot[:, 0, :, :5] - dot[:, 1, :, :5]),
        via=ci(per[..., :5]),
        direct=ci(matrix.mean(-1).sum(-1)),
        direct_mlp=ci(d["direct_mlp"].mean((1, 3))),
        selected={f"L{j+13}H{h}": ci(full[:, 0, j, h] - full[:, 1, j, h]) for j, h in np.argwhere(mask)},
    )
    return report


def behavior(rows):
    target = np.array([[COLORS_LIST.index(o["color"]) for o in r["objects"]] for r in rows])
    native = np.array([r["logits"] for r in rows])
    out = dict(native=int((native.argmax(-1) == target).sum()))
    values = {}
    for name in rows[0]["outputs"]:
        l = np.array([r["outputs"][name]["logits"] for r in rows])
        read = np.array([r["outputs"][name]["read"] for r in rows])
        assert read.shape == (24, 3, 6, 2)
        if name == "zero":
            out["zero_error"] = np.abs(l - native[:, 1:]).max()
        hits = l.argmax(-1) == target[:, 1:]
        margin = (
            l[np.arange(24)[:, None], np.arange(3), target[:, 1:]]
            - l[np.arange(24)[:, None], np.arange(3), target[:, :1]]
        )
        # score margin, visual mass margin in percentage points, answer margin
        val = np.column_stack([read.mean((1, 2)) * [1, 100], margin.mean(1)])
        values[name] = val
        out[name] = dict(
            hits=int(hits.sum()),
            axes=hits.sum(0).tolist(),
            ties=int(((l == l.max(-1, keepdims=True)).sum(-1) > 1).sum()),
            mean=ci(val),
            cost=ci(values["zero"] - val),
        )
    for name in list(values):
        if name.endswith("_proj"):
            k = name[:-5]
            out[k + "_projection_cost"] = ci(values[k + "_orth"] - values[name])
    if "last_control0" in values:
        for site in ["ref", "last"]:
            out[site + "_selected_cost"] = ci(
                np.mean([values[site + "_control" + str(j)] for j in range(3)], 0) - values[site + "_attn"]
            )
    return out


def main():
    cases, data = load()
    selection = json.loads((ROOT / "selection.json").read_text())
    assert selection == select()
    sets = {
        key: [json.loads((ROOT / f"{key}-{i}.json").read_text()) for i in range(start, start + 24)]
        for key, start in [("remove", DEV), ("extra", TOTAL)]
    }
    for a, b in zip(cases[DEV:], sets["remove"]):
        assert all(a[k] == b[k] for k in ["objects", "slots", "bg", "logits", "ref", "index"])
    for i, row in enumerate(cases + sets["extra"]):
        assert row["index"] == i
    report = dict(
        seed=SEED,
        dev=DEV,
        geometry=geometry(data, selection),
        selection=selection,
        checks={k: max(c["checks"][k] for c in cases) for k in cases[0]["checks"]},
        **{k: behavior(rows) for k, rows in sets.items()},
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "metrics.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    (OUT / "rows.json.gz").write_bytes(
        gzip.compress(json.dumps(dict(cases=cases, **sets), allow_nan=False).encode(), mtime=0)
    )
    np.savez_compressed(OUT / "matrices.npz", **{k: v[DEV:].mean(0) for k, v in data.items()})
    np.savez_compressed(
        OUT / "groups.npz", **{k: v for k, v in data.items() if k not in ("direct", "head_via")}
    )


if __name__ == "__main__":
    main()
