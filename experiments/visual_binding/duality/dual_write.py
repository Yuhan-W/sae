"""Tests of spatial transport and frozen residual writes from key movement."""

from time import perf_counter
import json
import modal
import numpy as np
from experiments.visual_binding.addressing import address_space as ad
from experiments.visual_binding.addressing import field_experiments as f
from experiments.visual_binding.addressing import angular_control as ac
from experiments.visual_binding.circuits.key_write import capture, pullback

app = modal.App("dual-transport")
OUT = ad.OUT.parent / "dual-write"
SEED = 2026121606
POINTS = [
    (x, y) for y in range(-6, 7, 2) for x in range(-6, 7, 2) if abs(x) + abs(y) < 12
]
D = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
SCALES = [24, 36, 48, 64, 80, 112, 160]


def image(i, x, y, context):
    from PIL import Image

    slots, objs, bg = f.receiver_scene(i, SEED)
    corners = np.random.default_rng([i, SEED]).permutation(
        [(a, b) for a in [-196, 196] for b in [-196, 196]]
    )[:3]
    im = Image.new("RGB", (448, 448), bg)
    for j, (a, b) in enumerate([(x * 28, y * 28), *corners]):
        if j and not context:
            break
        m = Image.new("L", im.size)
        m.paste(f.object_mask(objs[j]["shape"], 0, 448, 0.047), (112 + int(a), int(b)))
        if not j:
            w = np.asarray(m).reshape(16, 28, 16, 28).sum((1, 3)).ravel()
        else:
            assert max(abs(a - x * 28), abs(b - y * 28)) > 43
        im.paste(f.COLORS[objs[j]["color"]], mask=m)
    return im, f.questions(slots, objs, "shape")[:1], w / w.sum()


@app.function(**f.opts)
def geometry_gpu(t):
    import torch

    exp = f.QueryExperiment(f.model_args(SEED))
    start = perf_counter()
    tab = torch.as_tensor(t, device="cuda").float()
    for i in range(8):
        for context in [0, 1]:
            cache = {}
            for x, y in np.unique(
                (np.array(POINTS)[:, None] + D).reshape(-1, 2), axis=0
            ):
                im, ps, w = image(i, x, y, context)
                r = exp.runner(im, ps)
                hooks, keys, _ = ad.watch(r, tab)
                raw = []
                for l in exp.layers:
                    hooks.append(
                        r.blocks[l].self_attn.k_proj.register_forward_hook(
                            lambda m, a, z: raw.append(z[0, r.start : r.end].clone())
                        )
                    )
                try:
                    r.run()
                finally:
                    for h in hooks:
                        h.remove()
                weight = torch.as_tensor(w, device="cuda").float()
                k = torch.cat(keys)[:, :, r.start : r.end].float()
                pre = torch.stack(raw).reshape(12, 256, 4, 128).transpose(1, 2).float()
                cache[x, y] = (
                    torch.stack([weight @ pre, weight @ k]).reshape(2, 48, 128)
                    / 128**0.5
                )
            z = torch.stack(
                [torch.stack([cache[x + a, y + b] for a, b in D]) for x, y in POINTS]
            )
            yield i, context, (
                (z[:, 1::2] - z[:, ::2]) / 2
            ).cpu().numpy(), f.environment(start)


@app.local_entrypoint()
def geometry():
    OUT.mkdir(exist_ok=True)
    for i, c, j, env in geometry_gpu.remote_gen(ad.tables()):
        np.savez_compressed(
            OUT / f"motion{i}_{c}.npz",
            j=j,
            env=json.dumps(env),
            seed=SEED,
            points=POINTS,
        )
        print(i, c, env, flush=True)


def directions():
    j = ad.derivatives()[:48]
    a = ad.solve(j)
    axes = {k: a[k] for k in ["dual", "tangent", "random"]}
    axes["left"] = ad.solve(j[np.arange(48) % 4 < 2])["dual"]
    return axes


def tensor(x):
    import torch

    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def unit(x):
    import torch

    return torch.nn.functional.normalize(x, dim=-1)


def single(r, dx, record=False):
    """One residual update only. Optional read-only observations of the resulting Q."""
    import torch

    def add(m, args, out):
        y = out[0].clone()
        y[:, -1] = y[:, -1].float() + dx
        return (y, *out[1:])

    hooks = [r.blocks[21].register_forward_hook(add)]
    q = []
    if record:
        for l in range(22, 28):
            hooks.append(
                r.blocks[l].self_attn.q_proj.register_forward_hook(
                    lambda m, a, z: q.append(z[:, -1].clone())
                )
            )
    try:
        y = r.run(edits=[[] for _ in dx])[0][:, 0]
    finally:
        for h in hooks:
            h.remove()
    return y, torch.stack(q, 1).float() if record else None


def train(exp, axes):
    import torch

    blocks = exp.backend.model.model.language_model.layers
    u = {k: tensor(v).reshape(2, 12, 3584) for k, v in axes.items()}
    # Static adjoint assumes identity transport along skip connections.
    vs = {}
    for name, v in u.items():
        terms = []
        for l in range(22, 28):
            block = blocks[l]
            terms.append(
                (v[:, l - 16] @ block.self_attn.q_proj.weight.float())
                * block.input_layernorm.weight.float()
            )
        vs["static_" + name] = unit(sum(terms))
        if name == "dual":
            vs["next"] = unit(terms[0])
    stacks = {k: [] for k in u}
    errs = []
    for i in range(16):
        im, ps, _ = ad.movement(i, 0)
        r = exp.runner(im, ps)
        base = capture(exp, r, -1, True)
        vec = {k: torch.cat([v, v[:1]]).reshape(3, 12, 28, 128) for k, v in u.items()}
        b, _, err = pullback(exp, base, -1, vec)
        errs.append(err)
        for k in stacks:
            stacks[k].append(unit(b[k][:2]))
    for k, a in stacks.items():
        vs["jac_" + k] = unit(torch.stack(a).mean(0))
    return vs, errs


@app.function(**f.opts)
def fit_gpu(axes, prior):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    exp.backend.model.requires_grad_(False)
    vs, errs = train(exp, axes)
    vs["prior"] = tensor(prior)
    dev = []
    for i in range(228, 244):
        im, ps, row = f.scene(i, "grid")
        r = exp.runner(im, ps[:1])
        c = tensor(row["pos"][1:3])
        base, h = r.run(edits=[[] for _ in range(16)], record={("res", 20)})
        row["base"] = base[0, 0].tolist()
        for name, v in vs.items():
            dx = torch.cat([unit(c @ v) * s for s in [0] + SCALES])
            y = ac.l21(r, h["res", 20][:1], dx)
            assert (y[:2] == base[0, 0]).all()
            row[name] = y[2:].reshape(-1, 2, 6).tolist()
        dev.append(row)
    return dict(
        dev=dev,
        errors=errs,
        axes={k: v.cpu().tolist() for k, v in vs.items()},
        env=f.environment(start),
        revision=f.model_args(SEED).revision,
    )


@app.local_entrypoint()
def fit():
    prior = json.loads((ac.OUT / "fit.json").read_text())["axes"]["gradient"]
    result = fit_gpu.remote(directions(), prior)
    vs = result.pop("axes")
    np.savez(OUT / "writes.npz", **vs)
    result.update(scales=SCALES, selected={}, curve={})
    for name in vs:
        y = np.array([row[name] for row in result["dev"]])
        lab = np.array([r["labels"][1:3] for r in result["dev"]])[:, None, :]
        hit = (y.argmax(-1) == lab).sum((0, 2))
        margin = np.take_along_axis(y, lab[..., None], -1)[..., 0] - np.where(
            np.arange(6) == lab[..., None], -np.inf, y
        ).max(-1)
        best = max(range(len(SCALES)), key=lambda j: (hit[j], margin[:, j].mean(), -j))
        result["curve"][name] = hit.tolist()
        result["selected"][name] = SCALES[best] if name != "prior" else 48
        print(name, hit, result["selected"][name])
    (OUT / "dev.json").write_text(json.dumps(result))


def scene(i, kind):
    im, ps, row = f.scene(i, "grid" if kind == "transfer" else kind)
    if kind == "transfer":
        slots, objects, bg = f.receiver_scene(i, f.SEED)
        objects[1]["shape"] = "hexagon"
        objects[3]["shape"] = "pentagon"
        im = f.render_grid(slots, objects, bg, grid=False)[0]
        ps = f.questions(slots, objects, "shape")
        row.update(kind=kind, objects=objects)
    return im, ps, row


@app.function(**f.opts)
def eval_gpu(vectors, selected):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    vs = {k: tensor(v) for k, v in vectors.items()}
    for kind in ["grid", "transfer", "angle"]:
        rows = []
        for i in range(244, 292):
            im, ps, row = scene(i, kind)
            r = exp.runner(im, ps[:1])
            c = tensor(row["pos"][1:])
            methods = {name: unit(c @ v) * selected[name] for name, v in vs.items()}
            for name in ["static_dual", "jac_dual", "static_tangent", "jac_tangent"]:
                methods[name + "48"] = unit(c @ vs[name]) * 48
            for name in ["static_dual", "jac_dual"]:
                methods[name + "_swap"] = unit(c.flip(1) @ vs[name]) * selected[name]
                methods[name + "_neg"] = -methods[name]
                if kind != "angle":
                    methods[name + "_sum"] = c / 149 @ vs[name] * selected[name]
            base = None
            names = list(methods)
            for j in range(0, len(names), 5):
                group = names[j : j + 5]
                dx = torch.zeros((16, 3584), device="cuda")
                dx[1 : 1 + 3 * len(group)] = torch.cat([methods[k] for k in group])
                y, _ = single(r, dx)
                if base is None:
                    base = y[0]
                assert (base == y[0]).all()
                row.update(
                    zip(group, y[1 : 1 + 3 * len(group)].reshape(-1, 3, 6).tolist())
                )
            row["base"] = base.tolist()
            rows.append(row)
        yield kind, dict(rows=rows, env=f.environment(start))


@app.local_entrypoint()
def evaluate():
    dev = json.loads((OUT / "dev.json").read_text())
    for kind, data in eval_gpu.remote_gen(
        dict(np.load(OUT / "writes.npz")), dev["selected"]
    ):
        (OUT / f"test_{kind}.json").write_text(json.dumps(data))
        print(kind, data["env"], flush=True)


def axis_sets():
    j = ad.derivatives()[:48]
    return {
        k: ad.solve(j[mask])["dual"]
        for k, mask in {
            "all": np.arange(48) < 48,
            "span": np.arange(48) < 24,
            "left": np.arange(48) % 4 < 2,
            "right": np.arange(48) % 4 >= 2,
            "top": np.arange(48) % 16 < 8,
        }.items()
    }


@app.function(**f.opts)
def diagnostic_gpu(t, axes, vectors):
    import torch
    from experiments.visual_binding.circuits.key_write import rotate

    exp = f.QueryExperiment(f.model_args(SEED))
    start = perf_counter()
    tab = tensor(t)
    stats = []
    for i in range(244, 292):
        prep = f.prepare(exp, i, "grid", tab)
        r, _, row, project, _, keys = prep
        c = tensor(row["pos"][1:]) / 149
        methods = {
            name: 450 * project(unit(c @ tensor(v)).reshape(3, 12, 4, 7, 128))
            for name, v in axes.items()
        }
        f.execute(prep, methods)
        dx = [tensor(np.zeros((1, 3584)))]
        for name in vectors:
            v = tensor(vectors[name])
            z = c @ v
            for strength in [16, 64]:
                dx.append(z * strength / z[2].norm())
        y, q = single(r, torch.cat(dx), True)
        torch.testing.assert_close(y[0], torch.tensor(row["base"]), atol=0, rtol=0)
        dq = (q[1:] - q[:1]).reshape(-1, 6, 4, 7, 128)
        field = (rotate(dq, tab) @ keys[6:].mT / 128**0.5).flatten(2, 3)
        field -= field.mean(-1, keepdim=True)
        target = methods["all"][2, 6:]
        target -= target.mean(-1, keepdim=True)
        row["probes"] = y[1:].reshape(-1, 2, 3, 6).tolist()
        row["metrics"] = {}
        for name, values in [("field", field), ("q", dq)]:
            x = values.reshape(len(vectors), 2, 3, -1)
            diag = x[:, :, 2]
            pred = x[:, :, 0] + x[:, :, 1]
            row["metrics"][name] = dict(
                cos=torch.nn.functional.cosine_similarity(pred, diag, dim=-1).tolist(),
                rel=((diag - pred).norm(dim=-1) / diag.norm(dim=-1)).tolist(),
            )
            if name == "field":
                row["metrics"]["alignment"] = torch.nn.functional.cosine_similarity(
                    diag, target.flatten(), dim=-1
                ).tolist()
        stats.append(row)
    return dict(rows=stats, env=f.environment(start), names=list(vectors))


@app.local_entrypoint()
def diagnostic():
    vs = np.load(OUT / "writes.npz")
    results = diagnostic_gpu.remote(
        ad.tables(),
        axis_sets(),
        {k: vs[k] for k in ["static_dual", "jac_dual", "next", "prior"]},
    )
    (OUT / "diagnostic.json").write_text(json.dumps(results))
    print(results["env"])


def spatial_indices():
    x = np.array(POINTS)[:, 0]
    return dict(
        left=np.flatnonzero(x < 0),
        right=np.flatnonzero(x > 0),
        span=np.linspace(0, 44, 18).round().astype(int),
    )


def broader():
    x = np.stack([np.load(OUT / f"motion{i}_1.npz")["j"] for i in range(4)])
    axes = {"original": directions()["dual"], "random": directions()["random"]}
    for side, ids in spatial_indices().items():
        for n, label in enumerate(["pre", "post"]):
            a = ad.solve(x[:, ids, :, n].reshape(-1, 2, 48, 128))["dual"]
            axes[label + "_" + side] = a
    return axes


@app.function(**f.opts)
def confirm_gpu(t, axes, ref):
    import torch

    exp = f.QueryExperiment(f.model_args(SEED))
    start = perf_counter()
    blocks = exp.backend.model.model.language_model.layers
    vs = {}
    for name, v in axes.items():
        u = tensor(v).reshape(2, 12, 3584)
        vs[name] = unit(
            sum(
                (u[:, l - 16] @ blocks[l].self_attn.q_proj.weight.float())
                * blocks[l].input_layernorm.weight.float()
                for l in range(22, 28)
            )
        )
    torch.testing.assert_close(vs["original"], tensor(ref), atol=1e-6, rtol=1e-5)
    for kind in ["grid", "angle"]:
        rows = []
        for i in range(292, 340):
            prep = f.prepare(exp, i, kind, tensor(t))
            r, _, row, project, _, _ = prep
            c = tensor(row["pos"][1:])
            multi = {
                "multi_"
                + k: 450 * project(unit(c @ tensor(u)).reshape(3, 12, 4, 7, 128))
                for k, u in axes.items()
            }
            f.execute(prep, multi)
            control = unit(c)
            single_edits = {name: 64 * (control @ v) for name, v in vs.items()}
            if kind == "grid":
                for s in [32, 48, 56, 72, 80, 90.51]:
                    single_edits["gain" + str(s)] = s * (control @ vs["original"])
                single_edits["sum"] = 64 * (c / 149 @ vs["original"])
            names = list(single_edits)
            for j in range(0, len(names), 5):
                group = names[j : j + 5]
                dx = torch.zeros(16, 3584, device="cuda")
                dx[1 : 1 + 3 * len(group)] = torch.cat([single_edits[k] for k in group])
                y, _ = single(r, dx)
                torch.testing.assert_close(
                    y[0], torch.tensor(row["base"]), atol=0, rtol=0
                )
                row.update(
                    zip(group, y[1 : 1 + 3 * len(group)].reshape(-1, 3, 6).tolist())
                )
            rows.append(row)
        yield kind, dict(rows=rows, env=f.environment(start))


@app.local_entrypoint()
def confirm():
    for kind, data in confirm_gpu.remote_gen(
        ad.tables(), broader(), np.load(OUT / "writes.npz")["static_dual"]
    ):
        (OUT / f"confirm_{kind}.json").write_text(json.dumps(data))
        print(kind, data["env"], flush=True)


@app.function(**f.opts)
def diagonal_gpu(t):
    import torch

    exp = f.QueryExperiment(f.model_args(SEED))
    start = perf_counter()
    steps = np.array([[-1, -1], [1, 1], [-1, 1], [1, -1]])
    for i in range(4, 8):
        for ctx in [0, 1]:
            cache = {}
            for x, y in np.unique(
                (np.array(POINTS)[:, None] + steps).reshape(-1, 2), axis=0
            ):
                im, ps, w = image(i, x, y, ctx)
                r = exp.runner(im, ps)
                hooks, keys, _ = ad.watch(r, tensor(t))
                try:
                    r.run()
                finally:
                    for h in hooks:
                        h.remove()
                k = torch.cat(keys)[:, :, r.start : r.end].float()
                cache[x, y] = (tensor(w) @ k).reshape(48, 128) / 128**0.5
            z = torch.stack(
                [
                    torch.stack([cache[x + a, y + b] for a, b in steps])
                    for x, y in POINTS
                ]
            )
            yield i, ctx, (
                (z[:, 1::2] - z[:, ::2]) / (2 * 2**0.5)
            ).cpu().numpy(), f.environment(start)


@app.local_entrypoint()
def diagonal():
    for i, c, j, env in diagonal_gpu.remote_gen(ad.tables()):
        np.savez_compressed(OUT / f"diag{i}_{c}.npz", j=j, env=json.dumps(env))
        print(i, c, env, flush=True)


@app.function(**f.opts)
def corners_gpu(vectors):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    rows = []
    for i in range(340, 388):
        im, ps, row = five(i, True)
        r = exp.runner(im, ps)
        c = tensor(row["pos"][1:])
        for name, v in vectors.items():
            z = c @ tensor(v)
            scale = 48 if name == "prior" else 64
            edits = torch.cat([z * 0, z * scale / 2**0.5, z * scale, unit(z) * scale])
            y, _ = single(r, edits)
            assert (y[:4] == y[0]).all()
            row["base"] = y[0].tolist()
            row[name] = y[4:8].tolist()
            row[name + "_sum"] = y[8:12].tolist()
            row[name + "_unit"] = y[12:].tolist()
        rows.append(row)
    return dict(rows=rows, env=f.environment(start))


@app.local_entrypoint()
def corners():
    vs = np.load(OUT / "writes.npz")
    results = corners_gpu.remote(
        {
            k: vs[k]
            for k in [
                "static_dual",
                "jac_dual",
                "prior",
                "static_left",
                "static_random",
                "next",
            ]
        }
    )
    (OUT / "corners.json").write_text(json.dumps(results))
    print(results["env"])


def five(i, diagonal):
    slots = [(0, 0)] + (
        [(-1, -1), (1, -1), (-1, 1), (1, 1)]
        if diagonal
        else [(-1, 0), (1, 0), (0, -1), (0, 1)]
    )
    _, objects, bg = f.receiver_scene(i, f.SEED)
    objects.append(
        dict(
            color=next(
                color
                for color in f.COLORS_LIST
                if color not in [a["color"] for a in objects]
            ),
            shape="pentagon",
        )
    )
    rng = np.random.default_rng([i, SEED])
    objects = [objects[0]] + [objects[idx] for idx in rng.permutation([1, 2, 3, 4])]
    return (
        f.render_grid(slots, objects, bg)[0],
        f.questions(slots, objects, "shape")[:1],
        dict(
            i=i,
            objects=objects,
            labels=[f.COLORS_LIST.index(o["color"]) for o in objects],
            pos=slots,
        ),
    )


@app.function(**f.opts)
def gain_gpu(vectors, t, axis):
    import torch
    from experiments.visual_binding.circuits.key_write import rotate

    exp = f.QueryExperiment(f.model_args(SEED))
    start = perf_counter()
    strengths = [48, 64, 80, 90.51, 104, 120, 144]
    choice = {}
    for stage, ids in [("cal", range(388, 404)), ("val", range(404, 452))]:
        rows = []
        for i in ids:
            im, ps, row = five(i, stage == "val")
            r = exp.runner(im, ps)
            c = unit(tensor(row["pos"][1:]))
            base, h = r.run(edits=[[] for _ in range(16)], record={("res", 20)})
            row["base"] = base[0, 0].tolist()
            if stage == "cal":
                for name, v in vectors.items():
                    for j in [0, 3, 6]:
                        scales = strengths[j : j + 3]
                        dx = torch.zeros((16, 3584), device="cuda")
                        dx[4 : 4 + 4 * len(scales)] = torch.cat(
                            [s * (c @ tensor(v)) for s in scales]
                        )
                        y = ac.l21(r, h["res", 20][:1], dx)
                        assert (y[:4] == base[0, 0]).all()
                        row.update(
                            zip(
                                [name + str(s) for s in scales],
                                y[4 : 4 + 4 * len(scales)].reshape(-1, 4, 6).tolist(),
                            )
                        )
            else:
                variants = {k: choice[k] * (c @ tensor(v)) for k, v in vectors.items()}
                variants["next90"] = 90.51 * (c @ tensor(vectors["next"]))
                variants["static64"] = 64 * (c @ tensor(vectors["static_dual"]))
                names = list(variants)
                for j in range(0, len(names), 3):
                    batch = names[j : j + 3]
                    dx = torch.zeros((16, 3584), device="cuda")
                    dx[4 : 4 + 4 * len(batch)] = torch.cat([variants[k] for k in batch])
                    y, _ = single(r, dx)
                    assert (y[:4] == base[0, 0]).all()
                    row.update(
                        zip(batch, y[4 : 4 + 4 * len(batch)].reshape(-1, 4, 6).tolist())
                    )
                tab = tensor(t)
                hooks, keys, _ = ad.watch(r, tab)
                try:
                    _, states = r.run(
                        edits=[[] for _ in range(16)], record={("res", 15)}
                    )
                finally:
                    for hook in hooks:
                        hook.remove()
                k = torch.cat(keys)[:, :, r.start : r.end].float()
                delta = (
                    rotate(unit(c @ tensor(axis)).reshape(4, 12, 4, 7, 128), tab)
                    @ k.mT
                    / 128**0.5
                )
                changes = torch.zeros((16, 12, 28, 256), device="cuda")
                for n, s in enumerate([300, 450, 600]):
                    changes[4 + 4 * n : 8 + 4 * n] = s * delta.flatten(2, 3)
                y = f.replay(r, states["res", 15][:1], changes)
                assert (y[:4] == base[0, 0]).all()
                row.update(
                    zip(
                        ["multi300", "multi450", "multi600"],
                        y[4:].reshape(-1, 4, 6).tolist(),
                    )
                )
            rows.append(row)
        if stage == "cal":
            for k in vectors:

                def score(s):
                    logits = np.array([r[k + str(s)] for r in rows])
                    lab = np.array([r["labels"][1:] for r in rows])
                    m = np.take_along_axis(logits, lab[..., None], -1)[
                        ..., 0
                    ] - np.where(np.arange(6) == lab[..., None], -np.inf, logits).max(
                        -1
                    )
                    return (int((logits.argmax(-1) == lab).sum()), float(m.mean()), -s)

                choice[k] = max(strengths, key=score)
        yield stage, dict(rows=rows, choice=choice, env=f.environment(start))


@app.local_entrypoint()
def gain():
    vs = np.load(OUT / "writes.npz")
    for stage, data in gain_gpu.remote_gen(
        {
            k: vs[k]
            for k in ["static_dual", "jac_dual", "prior", "next", "static_random"]
        },
        ad.tables(),
        directions()["dual"],
    ):
        (OUT / f"gain_{stage}.json").write_text(json.dumps(data))
        print(stage, data["choice"], data["env"], flush=True)
