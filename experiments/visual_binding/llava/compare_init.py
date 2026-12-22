"""Matched motion-grid geometry for Qwen2-VL and LLaVA initialization controls."""

import json
from pathlib import Path

import numpy as np

from experiments.visual_binding.geometry.functional_geometry import IDS

from .collect import REV
from .common import FIT, META, SHA, TEST, P, decode, load, phi

OUT = Path("experiments/visual_binding/results/initialization")
NAMES = ["init0", "init1", "init2", "trained"]
MODELS = ["Qwen2-VL", "LLaVA-1.5"]
OFF = (P != 0).all(1)
AXES = np.array(
    [((P == v).all(1).astype(float) - (P == -v).all(1)) / 6 for v in 3 * np.eye(2)]
)


def read(model, name):
    seed = None if name == "trained" else 2026122201 + NAMES.index(name)
    if model == MODELS[0]:
        z = np.load(f"output/binding_circuit/functional-geometry/paired-{name}.npz")
        return (
            z["object_pre"],
            z["object_k"],
            decode(z["q"].view(np.uint16)),
            z["logits"],
            {"seed": seed, "source": f"functional-geometry/paired-{name}.npz"},
        )
    z = np.load(f"tmp/llava-init/{name}.npz")
    run = json.loads(str(z["run"]))
    assert (
        run["seed"] == seed
        and run["gpu"] == "NVIDIA L40S"
        and run["panel_sha"] == SHA
        and run["revision"] == REV
    )
    q, k, logits = z["q"], z["obj"], z["logits"]
    if seed is None:
        errors = []
        for i in range(24):
            ref = load(f"A{i:02d}")
            errors.append(
                [
                    np.max(abs(decode(q[i]) - decode(ref["q"]))),
                    np.max(abs(k[i] - ref["obj"])),
                    np.max(abs(logits[i] - ref["logits"])),
                ]
            )
        run["max_replay_errors_q_k_logits"] = np.max(errors, axis=0)
        print("replay", run["max_replay_errors_q_k_logits"])
    return z["pre"], k, decode(q)[:, :, :, None, :], logits, run


def geometry(field, width, points=P):
    side = int(np.sqrt(len(points)))
    features = np.column_stack([points, points**2]).astype(float)
    features = (features - features.mean(0)) / features.std(0)
    np.testing.assert_allclose(
        features.T @ features / len(points), np.eye(4), atol=1e-10
    )
    t = points @ [1, width]
    design = np.column_stack((t, t**2)).astype(float)
    raster = np.linalg.qr(design - design.mean(0))[0]
    stats = []
    for row in field:
        k = row.reshape(len(points), -1).astype(float)
        k -= k.mean(0)
        gram = k @ k.T
        c = features.T @ gram @ features / len(points)
        energy = np.diag(c) / np.trace(gram)
        rowmeans = k.reshape(side, side, -1).mean(1)
        stats.append(
            [
                *energy,
                energy.sum(),
                np.trace(raster.T @ gram @ raster) / np.trace(gram),
                c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]),
                np.sqrt(c[1, 1] / c[0, 0]),
                1 - side * (rowmeans**2).sum() / np.trace(gram),
                np.sqrt(
                    np.linalg.eigvalsh(c[:2, :2])[0] / np.linalg.eigvalsh(c[:2, :2])[1]
                ),
            ]
        )
    return dict(
        zip(
            [
                "x",
                "y",
                "x2",
                "y2",
                "four",
                "raster",
                "cosine",
                "ratio",
                "within_row",
                "sv_ratio",
            ],
            np.mean(stats, axis=0),
        )
    )


def addresses(k, axes):
    a = np.stack([k[i].reshape(81, -1).astype(float) @ axes.T for i in TEST])
    a -= a.mean(1, keepdims=True)
    mean = a.mean(0)
    slope = np.linalg.lstsq(P, mean, rcond=None)[0]
    sv = np.linalg.svd(slope, compute_uv=False)
    y = a[:, OFF].reshape(-1, 2)
    x = np.tile(P[OFF], (len(TEST), 1))
    return {
        "grid": mean,
        "sv_ratio": sv[1] / sv[0],
        "r": [np.corrcoef(x[:, j], y[:, j])[0, 1] for j in range(2)],
    }


def analyze(model, name):
    pre, k, q, logits, run = read(model, name)
    assert all(np.isfinite(a).all() for a in [pre, k, q, logits])
    labels = np.array([META["rows"][f"A{i}_0"]["labels"][0] for i in range(24)])
    width = 16 if model == MODELS[0] else 24
    result = {
        "run": run,
        "hits": int((logits.argmax(-1) == labels[:, None]).sum()),
        "pre": geometry(pre, width),
        "post": geometry(k, width),
        "q": geometry(q, width),
    }

    even = (P % 2 == 0).all(1)
    result["even_grid"] = {
        key: geometry(values[:, even], width, P[even])
        for key, values in [("pre", pre), ("post", k)]
    }

    def secants(z):
        return sum(AXES @ z[i].reshape(81, -1) for i in FIT) / len(FIT)

    result["natural"] = addresses(k, secants(q.mean(3, dtype=float)))
    # Four-point ridge fit, using training endpoints only.
    idx = abs(AXES).sum(0) > 0
    for field, label in [(k, "ridge"), (pre, "ridge_pre")]:
        train = field[FIT][:, idx].reshape(len(FIT), 4, -1).astype(float)
        train = (train - train.mean(1, keepdims=True)).reshape(32, -1)
        gram = train @ train.T
        coef = np.linalg.solve(
            gram + np.eye(32) * 0.01 * np.trace(gram) / 32, np.tile(P[idx], (8, 1))
        )
        result[label] = addresses(field, coef.T @ train)
    matches = []
    for i in TEST:

        def directions(a):
            return (phi.T @ a.reshape(81, -1)).reshape(4, k.shape[2], -1, 128)

        u, v = directions(q[i]), directions(k[i])
        matches.append(
            (
                (u * v).sum(-1)
                / np.linalg.norm(u, axis=-1)
                / np.linalg.norm(v, axis=-1)
            ).mean((1, 2))
        )
    result["pairing"] = np.mean(matches, 0)
    print(
        model,
        name,
        result["hits"],
        np.round(list(result["post"].values()), 4),
        np.round(result["pairing"], 3),
        np.round(result["natural"]["r"], 3),
        flush=True,
    )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / f"{model}-{name}.json").write_text(
        json.dumps(result, default=lambda x: x.tolist(), allow_nan=False, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    assert list(IDS) == META["assignments"] and list(FIT) == META["fit"]
    for i in range(24):
        np.testing.assert_array_equal(
            P, [META["rows"][f"A{i}_{j}"]["points"][0] for j in range(81)]
        )
    for model in MODELS:
        for name in NAMES:
            analyze(model, name)
