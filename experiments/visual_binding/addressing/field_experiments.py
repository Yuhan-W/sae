"""Fresh paired layouts for frozen L21 scans and visual score interventions."""

import json
from pathlib import Path
from time import perf_counter
import modal
import numpy as np
from experiments.visual_binding.addressing.angular_control import (
    OUT as ANGULAR,
    QueryExperiment,
    model_args,
    gpu_options,
    COLORS_LIST,
    receiver_scene,
    render_grid,
    questions,
    object_mask,
    COLORS,
    environment,
    l21,
)

SEED = 2026121604
OUT = ANGULAR.parent / "2026-12-16-field-experiments"
app = modal.App("visual-field-tests")
opts = {**gpu_options, "gpu": ["H100", "A100", "L40S"]}
TICKS = np.arange(-7, 8) / 4
SCAN = np.array([(x, y) for y in TICKS for x in TICKS])
LAYOUTS = ["grid", "angle", "ray", "inside", "outside"]


def scene(i, kind, mirror=False):
    from PIL import Image

    slots, objects, bg = receiver_scene(i, SEED)
    if mirror:
        slots = tuple((-x, -y) for x, y in slots)
    if kind == "grid":
        image = render_grid(slots, objects, bg)[0]
        pos = np.rint(np.array(slots) * 448 / 3).astype(int)
    else:
        if kind == "angle":
            rad = np.deg2rad([25, 45, 65])
            offsets = np.rint(
                164 * np.stack([np.cos(rad), np.sin(rad)], 1) * slots[-1]
            ).astype(int)
        else:
            if kind == "ray":
                offsets = [[60, 0], [120, 0], [180, 0]]
            else:
                x = {"inside": 165, "outside": 50}[kind]
                offsets = [[x, -96], [96, 0], [x, 96]]
            offsets = np.rint(
                np.array(offsets)
                @ np.linalg.matrix_power(np.array([[0, 1], [-1, 0]]), i % 4)
            ).astype(int)
        pos = np.vstack([[0, 0], offsets])
        image = Image.new("RGB", (448, 448), bg)
        seen = np.zeros((448, 448), bool)
        for o, (x, y) in zip(objects, pos):
            mask = Image.new("L", (448, 448))
            mask.paste(object_mask(o["shape"], 0, 448, 0.047), (112 + int(x), int(y)))
            occupied = np.asarray(mask) > 0
            assert not (seen & occupied).any()
            seen |= occupied
            image.paste(COLORS[o["color"]], mask=mask)
    return (
        image,
        questions(slots, objects, "shape"),
        dict(
            i=i,
            kind=kind,
            pos=pos.tolist(),
            objects=objects,
            labels=[COLORS_LIST.index(o["color"]) for o in objects],
        ),
    )


def save(record):
    path = OUT / f"{record['stage']}.json"
    record.update(seed=SEED, revision=model_args(SEED).revision, colors=COLORS_LIST)
    path.write_text(json.dumps(record))


@app.function(**opts)
def scan_gpu(axes, scale):
    import torch

    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    v = torch.tensor(axes, device="cuda", dtype=torch.float32)
    # 225 edits plus padding. Every batch has identical input shape.
    dx = (
        torch.tensor(
            np.vstack([SCAN, np.zeros((15, 2))]), device="cuda", dtype=torch.float32
        )
        @ v
        * scale
    )
    for kind in LAYOUTS:
        rows = []
        for i in range(24):
            im, ps, row = scene(i, kind)
            row["native"] = exp.runner(im, ps).run()[0][0].tolist()
            r = exp.runner(im, ps[:1])
            variants = [[] for _ in range(16)]
            base, states = r.run(edits=variants, record={("res", 20)})
            h = states["res", 20][:1]
            y = torch.cat([l21(r, h, d) for d in dx.split(16)])
            assert torch.equal(y[112], base[0, 0]) and (y[225:] == base[0, 0]).all()
            indices = [
                0,
                7,
                14,
                56,
                60,
                64,
                105,
                108,
                112,
                116,
                119,
                160,
                164,
                168,
                210,
                224,
            ]

            def add(m, args, out):
                t = out[0].clone()
                t[:, -1] = t[:, -1].float() + dx[indices]
                return (t, *out[1:])

            handle = r.blocks[21].register_forward_hook(add)
            try:
                ref = r.run(edits=variants)[0][:, 0]
            finally:
                handle.remove()
            torch.testing.assert_close(y[indices], ref, atol=0, rtol=0)
            row["scores"] = y[:225].tolist()
            rows.append(row)
        yield dict(
            stage="scan_" + kind,
            rows=rows,
            ticks=TICKS.tolist(),
            scale=scale,
            env=environment(start),
        )


@app.local_entrypoint()
def scan():
    OUT.mkdir(exist_ok=True, parents=True)
    fit = json.loads((ANGULAR / "fit.json").read_text())
    for record in scan_gpu.remote_gen(fit["axes"][fit["name"]], fit["scale"]):
        save(record)
        print(record["stage"], record["env"], flush=True)


def solve():
    from experiments.visual_binding.key_fields.shared_key_fields import ROOT
    import hashlib

    sources = [ROOT / f"channels{i}.npz" for i in range(2)]
    data = [np.load(p) for p in sources]
    mean, cov = [np.mean([z[k] for z in data], axis=0) for k in ["mean", "channel"]]
    c, s = data[0]["tables"].astype(float)
    np.testing.assert_array_equal(data[0]["tables"], data[1]["tables"])

    def turn(x):
        return np.concatenate([-x[..., 64:], x[..., :64]], axis=-1)

    def inverse(x):
        return (c * x - s * turn(x)) / (c * c + s * s)

    y, x = np.mgrid[-15:16:2, -15:16:2] / 15.0
    target = np.stack([x.flatten(), y.flatten()], 1)
    rhs = mean.transpose(0, 2, 1) @ target
    ridge = np.trace(cov, axis1=1, axis2=2)[:, None, None] / 128 * 0.1
    weights = {
        "transpose": rhs,
        "pinv": np.linalg.pinv(mean, rcond=1e-6) @ target,
        "ridge": np.linalg.solve(cov + ridge * np.eye(128), rhs),
    }

    def raw(w):
        u = inverse(w.transpose(2, 0, 1))
        return np.repeat(u[:, :, None], 7, axis=2).reshape(2, -1)

    axes = {k: raw(w) for k, w in weights.items()}
    path = ROOT.parent / "native-query-translation/axes.npy"
    sources.append(path)
    axes["original"] = np.load(path).T.astype(float)
    rng = np.random.default_rng(SEED)
    r = rng.normal(size=(2, 336, 128))
    axes["random"] = (
        r
        / np.linalg.norm(r, axis=-1, keepdims=True)
        * np.linalg.norm(axes["ridge"].reshape(r.shape), axis=-1, keepdims=True)
    ).reshape(2, -1)

    def unit(u):
        return u / np.linalg.norm(u, axis=1, keepdims=True)

    def field(a):
        v = a.reshape(2, 48, 7, 128)
        return (v * c + turn(v) * s) @ mean.transpose(0, 2, 1)

    ref = field(axes["original"])
    metrics = {}

    def cos(a, b):
        return (unit(a.reshape(2, -1)) * unit(b.reshape(2, -1))).sum(1).tolist()

    diagnostics = axes.copy()
    if (OUT / "contrast.npy").exists():
        diagnostics["contrast"] = np.load(OUT / "contrast.npy").astype(float)
        sources.append(OUT / "contrast.npy")
    for k, a in diagnostics.items():
        f = field(a)
        metrics[k] = dict(
            q_cos=cos(a, axes["original"]),
            field_cos=cos(f, ref),
            xy_cos=cos(f.mean((1, 2)), target.T),
        )
    (OUT / "geometry.json").write_text(
        json.dumps(
            dict(
                metrics=metrics,
                hashes={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
                },
            ),
            indent=2,
        )
    )
    np.savez_compressed(OUT / "axes.npz", **axes)
    return (
        {k: a.astype("float32") for k, a in axes.items()},
        ref.reshape(2, 12, 28, 256).astype("float32"),
        np.stack([c, s]),
    )


def replay(r, state, changes, anchor_text=False):
    """Clamp the visual logits to native scores plus each proposed field. Keep text logits live."""
    import torch
    from experiments.visual_binding.circuits.key_write import rotate

    handles = []
    cache = {}

    def pre(m, args, kw):
        cache["tables"] = []
        for t in kw["position_embeddings"]:
            parts = t[:, 0].split([16, 24, 24] * 2, -1)
            cache["tables"].append(
                torch.cat([a[j % 3] for j, a in enumerate(parts)], -1)
            )

    def save_tensor(k):
        def capture(m, args, out):
            cache[k] = out

        return capture

    def edit(l):
        def hook(m, args):
            out = args[0]
            n, t, _ = out.shape
            q = rotate(
                cache["q"][:, -1].reshape(n, 28, 128), [a[-1] for a in cache["tables"]]
            )
            k = cache["k"].reshape(n, t, 4, 128).transpose(1, 2)
            k = rotate(k, cache["tables"]).float()
            v = cache["v"].reshape(n, t, 4, 128).transpose(1, 2).float()
            live = (q.float().reshape(n, 4, 7, 128) @ k.mT).reshape(n, 28, t) / 128**0.5
            new = live.clone()
            # The first variant always has a zero intervention.
            new[..., r.start : r.end] = live[:1, :, r.start : r.end] + changes[:, l]
            if anchor_text:
                # Keep the live conditional text distribution, fixing its partition sum.
                for_text = torch.cat(
                    [live[..., : r.start], live[..., r.end :]], -1
                ).logsumexp(-1, keepdim=True)
                new[..., r.start : r.end] += for_text - for_text[:1]
            dp = (new.softmax(-1) - live.softmax(-1)).reshape(n, 4, 7, t)
            y = out.clone()
            y[:, -1] = out[:, -1].float() + (dp @ v).reshape(n, -1)
            return (y,)

        return hook

    try:
        for j, l in enumerate(range(16, 28)):
            a = r.blocks[l].self_attn
            handles.append(a.register_forward_pre_hook(pre, with_kwargs=True))
            for k in "qkv":
                handles.append(
                    getattr(a, k + "_proj").register_forward_hook(save_tensor(k))
                )
            handles.append(a.o_proj.register_forward_pre_hook(edit(j)))
        scores = r.run(edits=[[] for _ in changes], prefix=(15, state))[0][:, 0]
    finally:
        for h in handles:
            h.remove()
    return scores


def prepare(exp, i, kind, tables, mirror=False):
    import torch
    from experiments.visual_binding.circuits.key_write import rotate

    im, prompts, row = scene(i, kind, mirror)
    r = exp.runner(im, prompts[:1])
    buf = []

    def get(m, args, kw):
        for t in kw["position_embeddings"]:
            parts = t[:, 0].split([16, 24, 24] * 2, -1)
            buf.append(torch.cat([a[j % 3] for j, a in enumerate(parts)], -1))

    hooks = [r.blocks[16].self_attn.register_forward_pre_hook(get, with_kwargs=True)]
    keys = []
    for l in exp.layers:
        hooks.append(
            r.blocks[l].self_attn.k_proj.register_forward_hook(
                lambda m, args, y: keys.append(y[0, r.start : r.end].clone())
            )
        )
    try:
        base, states = r.run(
            edits=[[] for _ in range(16)],
            record={("res", 15)} | {("q", l) for l in exp.layers},
        )
    finally:
        for h in hooks:
            h.remove()
    qt = [a[-1] for a in buf]
    torch.testing.assert_close(torch.stack(qt).float(), tables, atol=0, rtol=0)
    k = rotate(
        torch.stack(keys).reshape(12, 256, 4, 128).transpose(1, 2),
        [a[r.start : r.end] for a in buf],
    ).float()
    q = torch.stack([states["q", l][0, -1] for l in exp.layers]).reshape(12, 4, 7, 128)

    def project(v):
        return (rotate(v, qt) @ k.mT / 128**0.5).reshape(-1, 12, 28, 256)

    z = (rotate(q, qt).float() @ k.mT / 128**0.5).reshape(12, 28, 256)
    row["base"] = base[0, 0].tolist()
    return r, states["res", 15][:1], row, project, z, k


def execute(prepared, methods, anchor_text=False):
    import torch

    r, state, row, _, _, _ = prepared
    names = list(methods)
    for j in range(0, len(names), 5):
        group = names[j : j + 5]
        batch = torch.cat([methods[k] for k in group])
        dx = torch.cat(
            [
                torch.zeros_like(batch[:1]),
                batch,
                torch.zeros_like(batch[:1]).expand(15 - len(batch), -1, -1, -1),
            ]
        )
        y = replay(r, state, dx, anchor_text)
        torch.testing.assert_close(y[0], torch.tensor(row["base"]), atol=0, rtol=0)
        row.update(
            zip(group, y[1 : 1 + len(batch)].reshape(len(group), -1, 6).tolist())
        )
    return row


SCALES = [50, 100, 150, 225, 325, 475]


@app.function(**opts)
def fields_gpu(axes, shared, tables):
    import torch

    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))

    def tensor(x):
        return torch.as_tensor(x, device="cuda", dtype=torch.float32)

    tables = tensor(tables)
    axes = {k: tensor(v) for k, v in axes.items()}
    shared = tensor(shared)

    def directions(c, axis):
        return torch.nn.functional.normalize(c @ axis, dim=1)

    keys = ["transpose", "pinv", "ridge"]
    dev = []
    for i in range(24, 36):
        prep = prepare(exp, i, "grid", tables)
        c = tensor(prep[2]["pos"][1:3]) / 149
        methods = {}
        for name in keys:
            f = prep[3](directions(c, axes[name]).reshape(-1, 12, 4, 7, 128))
            for scale in SCALES:
                methods[f"{name}{scale}"] = f * scale
        # Two targets per arm.
        dev.append(execute(prep, methods))

    def rank(name, scale):
        scores = np.array([r[f"{name}{scale}"] for r in dev]).reshape(-1, 6)
        targets = np.array([r["labels"][1:3] for r in dev]).flatten()
        a = scores[np.arange(len(scores)), targets].copy()
        hits = int((scores.argmax(1) == targets).sum())
        scores[np.arange(len(scores)), targets] = -np.inf
        return hits, float((a - scores.max(1)).mean()), scale

    scales = {name: max(rank(name, s) for s in SCALES) for name in keys}
    yield dict(stage="calibration", rows=dev, scales=scales, env=environment(start))
    for kind in ["grid", "angle", "ray", "inside", "outside"]:
        rows = []
        donor = None
        for i in [23] + list(range(24)):
            prep = prepare(exp, i, kind, tables)
            _, _, row, project, z, _ = prep
            orig = project(axes["original"].reshape(-1, 12, 4, 7, 128))
            if donor is not None:
                c = tensor(row["pos"][1:])
                if kind == "grid":
                    b = c / 149 * 2
                else:
                    b = c / ((c @ axes["original"]).norm(dim=1, keepdim=True)) * 150

                def combine(f):
                    return (b @ f.flatten(1)).reshape(3, 12, 28, 256)

                def center(f):
                    return f - f.mean(-1, keepdim=True)

                def mass(f):
                    return (z + f).logsumexp(-1, keepdim=True) - z.logsumexp(
                        -1, keepdim=True
                    )

                def profile(f):
                    return f - mass(f)

                full = combine(orig)
                stable = combine(shared)
                residual = center(full) - stable
                perm = torch.tensor(
                    np.random.default_rng([SEED, i]).permutation(256), device="cuda"
                )
                torch.testing.assert_close(
                    profile(full) + mass(full), full, atol=1e-5, rtol=1e-5
                )
                methods = dict(
                    full=full,
                    centered=center(full),
                    shared=stable,
                    residual=residual,
                    other=center(combine(donor)),
                    shuffle=stable + residual[..., perm],
                    profile=profile(full),
                    mass=mass(full).expand_as(full),
                    shared_profile=profile(stable),
                    residual_profile=profile(residual),
                )
                for name, axis in axes.items():
                    f = project(directions(c, axis).reshape(-1, 12, 4, 7, 128))
                    methods[name] = 150 * f
                    if name in scales:
                        methods[name + "_tuned"] = scales[name][-1] * f
                rows.append(execute(prep, methods))
            donor = orig
        yield dict(
            stage="fields_" + kind, rows=rows, scales=scales, env=environment(start)
        )


@app.local_entrypoint()
def fields():
    OUT.mkdir(exist_ok=True, parents=True)
    axes, shared, tables = solve()
    for record in fields_gpu.remote_gen(axes, shared, tables):
        save(record)
        print(record["stage"], record["scales"], record["env"], flush=True)


@app.function(**opts)
def followup_gpu(axes, shared, tables):
    import torch
    from experiments.visual_binding.circuits.key_write import rotate

    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))

    def tensor(x):
        return torch.as_tensor(x, device="cuda", dtype=torch.float32)

    axes = {name: tensor(a) for name, a in axes.items()}
    shared = tensor(shared)
    tables = tensor(tables)

    def center(x):
        return x - x.mean(-1, keepdim=True)

    def norm(x):
        return x.flatten(1).norm(dim=1)[:, None, None, None]

    def project(prep, d):
        return prep[3](d.reshape(-1, 12, 4, 7, 128))

    donors = {}
    contrast = []
    for kind in ["grid", "angle"]:
        donors[kind] = []
        for i in range(24, 48):
            prep = prepare(exp, i, kind, tables)
            donors[kind].append(center(project(prep, axes["original"])))
            if kind == "grid":
                slots, obj, bg = receiver_scene(i, SEED)
                masks = tensor(render_grid(slots, obj, bg)[1][:3])
                pooled = torch.einsum(
                    "tn,lgnd->tlgd", masks / masks.sum(1, keepdim=True), prep[-1]
                )
                sign = tensor(slots[-1])[:, None, None, None]
                a = rotate((pooled[1:] - pooled[0]) * sign, tables, True)
                contrast.append(a.repeat_interleave(7, 2).flatten(1))
        donors[kind] = torch.stack(donors[kind])
    axes["contrast"] = torch.stack(contrast).mean(0)
    candidates = ["transpose", "pinv", "ridge", "contrast"]
    # Select scales on cardinal labels alone in a fresh block.
    scales = [75, 150, 300, 475, 700, 1050, 1600, 2400]
    dev = []
    for i in range(48, 60):
        prep = prepare(exp, i, "grid", tables)
        c = tensor(prep[2]["pos"][1:3])
        arms = {}
        for name in candidates:
            f = project(prep, torch.nn.functional.normalize(c @ axes[name], dim=1))
            arms.update({f"{name}{s}": s * f for s in scales})
        dev.append(execute(prep, arms))

    def rank(name, scale):
        y = np.array([r[f"{name}{scale}"] for r in dev]).reshape(-1, 6)
        t = np.array([r["labels"][1:3] for r in dev]).flatten()
        hits = int((y.argmax(1) == t).sum())
        correct = y[np.arange(len(t)), t].copy()
        y[np.arange(len(t)), t] = -np.inf
        return hits, float((correct - y.max(1)).mean()), scale

    chosen = {name: max(rank(name, s) for s in scales) for name in candidates}
    yield dict(
        stage="extended_dev",
        rows=dev,
        scales=chosen,
        contrast=axes["contrast"].cpu().numpy(),
        env=environment(start),
    )
    for kind in ["grid", "angle"]:
        rows = []
        for i in range(60, 84):
            prep = prepare(exp, i, kind, tables)
            _, _, row, _, z, _ = prep
            c = tensor(row["pos"][1:])
            b = (
                c / 149 * 2
                if kind == "grid"
                else c / ((c @ axes["original"]).norm(dim=1, keepdim=True)) * 150
            )

            def combine(f):
                return (b @ f.flatten(1)).reshape(3, 12, 28, 256)

            def profile(f):
                return f - (
                    (z + f).logsumexp(-1, keepdim=True) - z.logsumexp(-1, keepdim=True)
                )

            full = center(project(prep, b @ axes["original"]))
            stable = combine(shared)
            same = combine(donors[kind][i - 60])
            different = combine(donors[kind][(i - 59) % 24])
            mean = combine(donors[kind].mean(0))
            arms = dict(
                centered=full,
                shared=stable,
                residual=full - stable,
                matched=stable * (norm(full) / norm(stable)),
                same=same,
                different=different,
                layout_mean=mean,
                layout_residual=full - mean,
                same_profile=profile(same),
                profile=profile(full),
            )
            for name in candidates + ["original", "random"]:
                f = project(prep, torch.nn.functional.normalize(c @ axes[name], dim=1))
                arms[name] = 150 * f
                if name in chosen:
                    arms[name + "_tuned"] = chosen[name][-1] * f
            rows.append(execute(prep, arms))
        yield dict(
            stage="extended_" + kind, rows=rows, scales=chosen, env=environment(start)
        )


@app.local_entrypoint()
def followup():
    for record in followup_gpu.remote_gen(*solve()):
        if "contrast" in record:
            np.save(OUT / "contrast.npy", record.pop("contrast"))
        save(record)
        print(record["stage"], record["scales"], flush=True)


@app.function(**opts)
def radial_gpu(axes, scale):
    import torch

    exp = QueryExperiment(model_args(SEED))
    start = perf_counter()
    v = torch.tensor(axes, device="cuda", dtype=torch.float32)
    rows = []
    for i in range(24):
        im, ps, row = scene(i, "ray")
        r = exp.runner(im, ps[:1])
        base, states = r.run(edits=[[] for _ in range(16)], record={("res", 20)})
        direction = torch.tensor(row["pos"][1], device="cuda", dtype=torch.float32) / 60
        edits = torch.arange(64, device="cuda")[:, None] / 32 * (direction @ v) * scale
        y = torch.cat([l21(r, states["res", 20][:1], d) for d in edits.split(16)])
        torch.testing.assert_close(y[0], base[0, 0], atol=0, rtol=0)
        row["scores"] = y.tolist()
        rows.append(row)
    return dict(
        stage="dense_ray",
        rows=rows,
        scale=scale,
        radii=(np.arange(64) / 32).tolist(),
        env=environment(start),
    )


@app.local_entrypoint()
def radial():
    fit = json.loads((ANGULAR / "fit.json").read_text())
    save(radial_gpu.remote(fit["axes"][fit["name"]], fit["scale"]))


@app.function(**opts)
def paired_gpu(axes, shared, tables, contrast):
    import torch

    exp = QueryExperiment(model_args(SEED))
    start = perf_counter()

    def tensor(x):
        return torch.as_tensor(x, device="cuda", dtype=torch.float32)

    v = tensor(axes["original"])
    shared = tensor(shared)
    tables = tensor(tables)
    u = tensor(contrast)
    rng = np.random.default_rng(SEED + 1)
    noise = tensor(rng.normal(size=(2, 336, 128)))
    random = (
        torch.nn.functional.normalize(noise, dim=-1)
        * u.reshape(2, 336, 128).norm(dim=-1, keepdim=True)
    ).flatten(1)
    for kind in ["grid", "angle"]:
        rows = []
        for i in range(84, 108):
            prep = prepare(exp, i, kind, tables)
            _, _, row, project, z, _ = prep
            c = tensor(row["pos"][1:])
            b = (
                c / 149 * 2
                if kind == "grid"
                else c / ((c @ v).norm(dim=1, keepdim=True)) * 150
            )

            def field(f):
                return f((b @ v).reshape(3, 12, 4, 7, 128))

            def donor(mirror):
                other = prepare(exp, i - 60, kind, tables, mirror)
                assert np.array_equal(
                    np.array(other[2]["pos"]) * (-1 if mirror else 1), row["pos"]
                )
                return field(other[3])

            def center(x):
                return x - x.mean(-1, keepdim=True)

            def mass(x):
                return (z + x).logsumexp(-1, keepdim=True) - z.logsumexp(
                    -1, keepdim=True
                )

            def profile(x):
                return x - mass(x)

            full = field(project)
            same = donor(False)
            opposite = donor(True)
            stable = (b @ shared.flatten(1)).reshape_as(full)
            arms = dict(
                full=full,
                profile=profile(full),
                mass=mass(full).expand_as(full),
                shared_profile=profile(stable),
                residual_profile=profile(center(full) - stable),
                same=profile(same),
                opposite=profile(opposite),
            )
            execute(prep, arms, True)
            comp = {}
            for name, axis in [("original", v), ("contrast", u), ("random", random)]:
                f = project(
                    torch.nn.functional.normalize(c @ axis, dim=1).reshape(
                        3, 12, 4, 7, 128
                    )
                )
                for scale in (150, 300):
                    comp[name + str(scale)] = f * scale
            rows.append(execute(prep, comp))
        yield dict(stage="paired_" + kind, rows=rows, env=environment(start))


@app.local_entrypoint()
def paired():
    for record in paired_gpu.remote_gen(*solve(), np.load(OUT / "contrast.npy")):
        save(record)
        print(record["stage"], record["env"], flush=True)
