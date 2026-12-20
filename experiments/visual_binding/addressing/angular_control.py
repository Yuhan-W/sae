"""Frozen Q steering and single-site steering with cardinal-only supervision."""

import json
from pathlib import Path
from time import perf_counter
import modal
import numpy as np
from experiments.visual_binding.circuits.key_write import (
    capture,
    pullback,
    apply_query,
    receiver_scene,
    render_grid,
    questions,
    QueryExperiment,
    COLORS_LIST,
    model_args,
    gpu_options,
)
from experiments.visual_binding.spectral.query_function import environment
from experiments.visual_binding.dataset import COLORS, object_mask

app = modal.App("angular-control")
OUT = Path(__file__).parents[1] / "results/2026-12-16-angular-control"
SEED = 2026121603
SCALES = [32, 48, 64, 80, 96, 128]
ANGLES = list(range(5, 90, 5))


def build(i, gap=0):
    from PIL import Image

    slots, objects, bg = receiver_scene(i, SEED)
    signs = np.array(slots[-1])
    if not gap:
        image, masks = render_grid(slots, objects, bg)
        coords = np.array(slots[1:])
    else:
        radians = np.deg2rad([45 - gap, 45, 45 + gap])
        coords = np.stack([np.cos(radians), np.sin(radians)], 1) * signs
        image = Image.new("RGB", (448, 448), bg)
        occ = np.zeros((448, 448), bool)
        for obj, (dx, dy) in zip(
            objects, np.vstack([[0, 0], np.rint(164 * coords).astype(int)])
        ):
            mask = Image.new("L", (448, 448))
            mask.paste(
                object_mask(obj["shape"], 0, 448, 0.047), (112 + int(dx), int(dy))
            )
            area = np.asarray(mask) > 0
            assert not (occ & area).any()
            occ |= area
            image.paste(COLORS[obj["color"]], mask=mask)
        masks = None
    return image, questions(slots, objects, "shape"), objects, coords, masks, signs


def fit(exp):
    import torch

    native, gradient = [], []
    for i in range(24):
        im, prompts, _, coords, masks, _ = build(i)
        runner = exp.runner(im, prompts)
        base = capture(exp, runner, -1, True)
        m = torch.tensor(masks, device="cuda", dtype=torch.float32)
        avg = torch.einsum(
            "tn,lhnd->tlhd",
            m / m.sum(1, keepdim=True),
            base["k"][:, :, runner.start : runner.end],
        )
        b, _, _ = pullback(exp, base, -1, {"contrast": avg[1:] - avg[0]})
        sign = torch.tensor(coords[:2].sum(0), device="cuda", dtype=torch.float32)[
            :, None
        ]
        native.append(sign * (base["h"][21][1:3] - base["h"][21][0]))
        gradient.append(sign * b["contrast"][:2])
    return {
        name: torch.nn.functional.normalize(torch.stack(rows).mean(0), dim=1)
        for name, rows in [("native", native), ("gradient", gradient)]
    }


def l21(runner, h, delta):
    def add(m, args, out):
        t = out[0].clone()
        t[:, -1] = t[:, -1].float() + delta
        return (t, *out[1:])

    handle = runner.blocks[21].register_forward_hook(add)
    try:
        return runner.run(edits=[[] for _ in delta], prefix=(20, h))[0][:, 0]
    finally:
        handle.remove()


def setup(exp, i, gap):
    import torch

    im, ps, objs, coords, _, sign = build(i, gap)
    native = exp.runner(im, ps).run()[0][0]
    r = exp.runner(im, ps[:1])
    base, states = r.run(
        record={("res", 15), ("res", 20)} | {("q", l) for l in exp.layers}
    )
    q = (
        torch.stack([states["q", l][0, -1] for l in exp.layers])
        .reshape(12, 28, 128)
        .float()
    )
    row = dict(
        i=i,
        gap=gap,
        objects=objs,
        sign=sign.tolist(),
        native=native.tolist(),
        base=base[0, 0].tolist(),
        labels=[COLORS_LIST.index(o["color"]) for o in objs],
    )
    if gap:
        rad = np.deg2rad(ANGLES)
        coords = np.stack([np.cos(rad), np.sin(rad)], 1) * sign
    return r, states, q, row, torch.tensor(coords, dtype=torch.float32, device="cuda")


def unit_edits(coords, v):
    return (coords @ v) / (coords @ v).norm(dim=1, keepdim=True)


def calibrate(exp, axes):
    import torch

    rows = []
    for i in range(24, 36):
        r, states, _, row, c = setup(exp, i, 0)
        for name, axis in axes.items():
            edit = torch.cat([scale * unit_edits(c[:2], axis) for scale in SCALES])
            row[name] = l21(r, states["res", 20], edit).reshape(-1, 2, 6).tolist()
        rows.append(row)
    results = []
    for name in axes:
        for j, scale in enumerate(SCALES):
            y = np.array([r[name][j] for r in rows]).reshape(-1, 6)
            t = np.array([r["labels"][1:3] for r in rows]).flatten()
            best = y[np.arange(len(t)), t]
            hits = int((y.argmax(1) == t).sum())
            y[np.arange(len(t)), t] = -np.inf
            results.append((hits, float((best - y.max(1)).mean()), name, scale))
    return rows, results, max(results)


def test(exp, i, gap, v, scale, axes, random):
    import torch

    r, st, q, row, c = setup(exp, i, gap)
    # Equal lengths within the quadrant. Grid evaluation retains the original scale and diagonal sum.
    delta = unit_edits(c, v) * scale if gap else c @ v * scale
    edits = (
        unit_edits(c, axes) * float(axes.norm() / 2**0.5) * 2 if gap else 2 * c @ axes
    )
    ref = torch.zeros_like(delta[:1])
    row["single"] = l21(r, st["res", 20], torch.cat([ref, delta])).tolist()
    row["random"] = l21(
        r, st["res", 20], unit_edits(c, random) * delta.norm(dim=1, keepdim=True)
    ).tolist()
    donor = q + torch.cat([torch.zeros_like(edits[:1]), edits]).reshape(-1, 12, 28, 128)
    handles = []
    try:
        for j, l in enumerate(exp.layers):
            apply_query(
                r.blocks[l].self_attn, slice(r.start, r.end), donor[:, j], handles
            )
        row["multi"] = r.run(edits=[[] for _ in donor], prefix=(15, st["res", 15]))[0][
            :, 0
        ].tolist()
    finally:
        for handle in handles:
            handle.remove()
    return row


@app.function(**{**gpu_options, "gpu": ["L40S", "A100", "H100"]})
def run(frozen):
    import torch

    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    exp.backend.model.requires_grad_(False)
    axes = torch.tensor(frozen.T, device="cuda", dtype=torch.float32)
    vs = fit(exp)
    rows, results, (_, _, name, scale) = calibrate(exp, vs)
    yield dict(
        stage="fit",
        axes={k: v.tolist() for k, v in vs.items()},
        dev=rows,
        results=results,
        name=name,
        scale=scale,
        env=environment(start),
    )
    rng = np.random.default_rng(SEED)
    rnd = torch.tensor(rng.normal(size=(2, 3584)), device="cuda", dtype=torch.float32)
    for gap in [0, 30, 20]:
        records = []
        for i in range(36, 60):
            records.append(test(exp, i, gap, vs[name], scale, axes, rnd))
        yield dict(stage=f"gap{gap}", rows=records, env=environment(start))


@app.local_entrypoint()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    frozen = np.load("output/binding_circuit/native-query-translation/axes.npy")
    for data in run.remote_gen(frozen):
        data.update(
            seed=SEED,
            revision=model_args(SEED).revision,
            colors=COLORS_LIST,
            angles=ANGLES,
        )
        (OUT / (data["stage"] + ".json")).write_text(json.dumps(data))
        print(data["stage"], data.get("results"), data["env"], flush=True)


def full_test(exp, i, gap, v, scale, axes, random):
    import torch

    r, _, _, row, c = setup(exp, i, gap)
    delta = unit_edits(c, v) * scale if gap else c @ v * scale
    edits = (
        unit_edits(c, axes) * float(axes.norm() / 2**0.5) * 2 if gap else 2 * c @ axes
    )
    variants = [[] for _ in range(len(c) + 1)]
    logits, states = r.run(edits=variants, record={("q", l) for l in exp.layers})
    row["base"] = logits[0, 0].tolist()
    q = (
        torch.stack([states["q", l][:, -1] for l in exp.layers], 1)
        .reshape(len(variants), 12, 28, 128)
        .float()
    )
    handles = []
    donor = q + torch.cat([torch.zeros_like(edits[:1]), edits]).reshape(-1, 12, 28, 128)
    try:
        for j, l in enumerate(exp.layers):
            apply_query(
                r.blocks[l].self_attn, slice(r.start, r.end), donor[:, j], handles
            )
        row["multi"] = r.run(edits=variants)[0][:, 0].tolist()
    finally:
        for handle in handles:
            handle.remove()
    for name, d in [
        ("single", delta),
        ("random", unit_edits(c, random) * delta.norm(dim=1, keepdim=True)),
    ]:

        def inject(m, args, out):
            t = out[0].clone()
            t[1:, -1] = t[1:, -1].float() + d
            return (t, *out[1:])

        h = r.blocks[21].register_forward_hook(inject)
        try:
            result = r.run(edits=variants)[0][:, 0]
            assert torch.equal(result[0], logits[0, 0])
            row[name] = result[int(name == "random") :].tolist()
        finally:
            h.remove()
    return row


@app.function(**{**gpu_options, "gpu": ["A100", "L40S", "H100"]})
def verify(frozen, v, scale):
    import torch

    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    axes = torch.tensor(frozen.T, device="cuda", dtype=torch.float32)
    v = torch.tensor(v, device="cuda", dtype=torch.float32)
    rnd = torch.tensor(
        np.random.default_rng(SEED).normal(size=(2, 3584)),
        device="cuda",
        dtype=torch.float32,
    )
    for begin in [36, 60]:
        for gap in [0, 30, 20]:
            rows = [
                full_test(exp, i, gap, v, scale, axes, rnd)
                for i in range(begin, begin + 24)
            ]
            yield dict(stage=f"full{begin}_gap{gap}", rows=rows, env=environment(start))


@app.local_entrypoint()
def check():
    fit_data = json.loads((OUT / "fit.json").read_text())
    frozen = np.load("output/binding_circuit/native-query-translation/axes.npy")
    for data in verify.remote_gen(
        frozen, fit_data["axes"][fit_data["name"]], fit_data["scale"]
    ):
        data.update(
            seed=SEED,
            revision=model_args(SEED).revision,
            colors=COLORS_LIST,
            angles=ANGLES,
        )
        (OUT / (data["stage"] + ".json")).write_text(json.dumps(data))
        print(data["stage"], data["env"], flush=True)
