"""Third-axis experiments for frozen visual queries and one residual addition."""

import json
from time import perf_counter
import modal
import numpy as np
from experiments.visual_binding.duality import dual_write as dw
from experiments.visual_binding.duality.dual_write import ad, f, ac, tensor, unit
from experiments.visual_binding.circuits.key_write import capture, pullback, rotate

app = modal.App("binding-radial")
OUT = dw.OUT.parent / "radial-control"
CACHE = ad.ROOT.parent / "radial-control"
SEED = 2026121801
POS = np.array(
    [[0, 0]]
    + [list(p * r) for r in [2, 4, 6] for p in dw.D]
    + [[x, y] for r in [2, 4] for x in [-r, r] for y in [-r, r]]
)


@app.function(**f.opts)
def collect_gpu(t):
    import torch

    exp = f.QueryExperiment(f.model_args(SEED))
    start = perf_counter()
    for i in range(16, 40):
        rows = []
        for x, y in POS:
            im, ps, w = dw.image(i, x, y, 1)
            r = exp.runner(im, ps)
            hooks, keys, _ = ad.watch(r, tensor(t))
            try:
                scores, states = r.run(
                    record={("res", 21)} | {("q", l) for l in exp.layers}
                )
            finally:
                for h in hooks:
                    h.remove()
            k = torch.cat(keys)[:, :, r.start : r.end].float()
            q = (
                torch.stack([states["q", l][0, -1] for l in exp.layers])
                .float()
                .flatten()
            )
            rows.append(
                (
                    tensor(w) @ k / 128**0.5,
                    q,
                    states["res", 21][0, -1].float(),
                    scores[0, 0],
                )
            )
        yield i, [torch.stack(a).cpu().numpy() for a in zip(*rows)], f.environment(
            start
        )


@app.local_entrypoint()
def collect():
    CACHE.mkdir(exist_ok=True, parents=True)
    for i, arrays, env in collect_gpu.remote_gen(ad.tables()):
        np.savez_compressed(
            CACHE / f"scene{i}.npz",
            **dict(zip(["k", "q", "h", "logits"], arrays)),
            env=json.dumps(env),
        )
        print(i, env, flush=True)


def norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def rot(x, inverse=False):
    c, s = ad.tables().astype(float)
    y = np.concatenate([-x[..., 64:], x[..., :64]], -1) * s
    return (x * c - y) / (c * c + s * s) if inverse else x * c + y


def ridge(x, y):
    x = x.reshape(-1, 48, 128).transpose(1, 0, 2)
    y = y.reshape(-1)
    gram = x.transpose(0, 2, 1) @ x
    w = np.linalg.solve(
        gram + np.eye(128) * (gram.trace(axis1=1, axis2=2) / len(y))[:, None, None],
        (x.transpose(0, 2, 1) @ y)[..., None],
    )
    return w[..., 0]


def raw(x):
    return np.repeat(rot(x, True)[:, None], 7, 1).ravel()


def load(k):
    return np.stack(
        [np.load(CACHE / f"scene{i}.npz")[k] for i in range(16, 40)]
    ).astype(float)


def fit():
    j = np.array(
        [np.load(dw.OUT / f"motion{i}_1.npz")["j"][:, :, 1] for i in range(4)]
    ).astype(float)
    grad = 2 * np.array(dw.POINTS) / 36
    dual = raw(ridge(j, np.broadcast_to(grad, j.shape[:3])))
    k = load("k").reshape(24, len(POS), 48, 128)
    t = (POS**2).sum(1) / 36
    x = k[:16, :13]
    position = raw(
        ridge(x - x.mean(1, keepdims=True), np.tile(t[:13] - t[:13].mean(), (16, 1)))
    )
    contrast = raw((x[:, 9:13].mean(1) - x[:, 0]).mean(0))

    def natural(key):
        a = load(key)
        dif = a[:, 1:13].reshape(24, 3, 4, -1).mean(2) - a[:, 0:1]
        return dif[:16].mean((0, 1))

    xy = norm(dw.directions()["dual"])
    rng = np.random.default_rng(SEED)
    names = dict(
        radial=dual,
        position=position,
        outer=contrast,
        native=natural("q"),
        sv3=np.load(CACHE.parent / "query-function/basis.npy")[2],
        noise=rng.normal(size=dual.size),
    )
    cov = np.mean(
        [
            np.load(CACHE.parent / f"balanced-key-fields/channels{i}.npz")["channel"]
            for i in range(2)
        ],
        0,
    )

    def metric(a, b):
        u, v = [rot(z.reshape(-1, 48, 7, 128)) for z in [a, b]]
        return (u @ cov).reshape(len(u), -1) @ v.reshape(len(v), -1).T

    axes = {}
    gram = metric(xy, xy)
    stats = {}
    for name, u in names.items():
        u = norm(u)
        v = u - np.linalg.solve(gram, metric(xy, u)).ravel() @ xy
        assert abs(metric(xy, v)).max() < 1e-8
        axes[name] = norm(v)
        stats[name] = float((metric(v, v) / metric(u, u)).item())
    vals = np.stack(list(axes.values()))
    g = metric(vals, vals)
    fields = np.einsum("ipgd,agd->aip", k, rot(vals.reshape(-1, 48, 7, 128)).sum(2))
    fields -= fields[:, :, :1].copy()
    stats.update(
        names=list(axes),
        cos=(g / np.sqrt(np.outer(g.diagonal(), g.diagonal()))).tolist(),
        held_corr=[
            float(np.corrcoef(a[16:].flatten(), np.tile(t, 8))[0, 1]) for a in fields
        ],
        diag_corr=[
            float(np.corrcoef(a[16:, 13:].flatten(), np.tile(t[13:], 8))[0, 1])
            for a in fields
        ],
    )
    stats["native_hits"] = int(
        sum(
            (
                np.argmax(a, 1)
                == f.COLORS_LIST.index(f.receiver_scene(i, dw.SEED)[1][0]["color"])
            ).sum()
            for i, a in enumerate(load("logits"), 16)
        )
    )
    (OUT / "geometry.json").write_text(json.dumps(stats, indent=2))
    np.savez(OUT / "fit.npz", xy=xy, fields=fields, h=norm(natural("h")), **axes)
    return axes, xy, norm(natural("h"))


@app.local_entrypoint()
def solve():
    fit()
    print((OUT / "geometry.json").read_text())


GAMMA = [-2, -1.25, -0.75, -0.4, -0.2, 0.2, 0.4, 0.75, 1.25, 2]
BUDGET = {"q": 450, "h": 80}


def writes(exp, axes, h):
    import torch

    exp.backend.model.requires_grad_(False)
    blocks = exp.backend.model.model.language_model.layers
    v = {}
    for k, u in axes.items():
        terms = []
        for l in range(22, 28):
            b = blocks[l]
            terms.append(
                (tensor(u).reshape(12, -1)[l - 16] @ b.self_attn.q_proj.weight.float())
                * b.input_layernorm.weight.float()
            )
        v[k] = unit(terms[0])
        if k == "radial":
            v["static"] = unit(sum(terms))
    us = tensor(axes["radial"]).reshape(1, 12, 28, 128).expand(3, -1, -1, -1)
    stack = []
    for i in range(16, 24):
        im, ps, _ = dw.image(i, 0, 0, 1)
        base = capture(exp, exp.runner(im, ps), -1, True)
        b, _, _ = pullback(exp, base, -1, {"r": us})
        stack.append(unit(b["r"][0]))
    v["jac"] = unit(torch.stack(stack).mean(0))
    v["residual"] = tensor(h)
    return v


def prepare(exp, im, ps):
    import torch

    r = exp.runner(im, ps)
    keys = []
    tables = []

    def pre(m, args, kw):
        for t in kw["position_embeddings"]:
            parts = t[:, 0].split([16, 24, 24] * 2, -1)
            tables.append(torch.cat([a[j % 3] for j, a in enumerate(parts)], -1))

    hooks = [r.blocks[16].self_attn.register_forward_pre_hook(pre, with_kwargs=True)]
    for l in exp.layers:
        hooks.append(
            r.blocks[l].self_attn.k_proj.register_forward_hook(
                lambda m, a, y: keys.append(y[0, r.start : r.end].clone())
            )
        )
    try:
        y, states = r.run(
            edits=[[] for _ in range(16)], record={("res", 15), ("res", 20)}
        )
    finally:
        for h in hooks:
            h.remove()
    k = rotate(
        torch.stack(keys).reshape(12, 256, 4, 128).transpose(1, 2),
        [a[r.start : r.end] for a in tables],
    ).float()

    def project(v):
        return (
            rotate(v.reshape(-1, 12, 4, 7, 128), [a[-1] for a in tables])
            @ k.mT
            / 128**0.5
        ).flatten(2, 3)

    return r, states, y[0, 0], project


def replay(prep, mode, edits):
    import torch

    r, states, base, project = prep
    ans = []
    for batch in edits.split(15):
        dx = torch.zeros(16, batch.shape[1], device="cuda")
        dx[1 : len(batch) + 1] = batch
        if mode == "q":
            y = f.replay(r, states["res", 15][:1], project(dx))
        else:
            y = ac.l21(r, states["res", 20][:1], dx)
        torch.testing.assert_close(y[0], base, atol=0, rtol=0)
        ans.append(y[1 : 1 + len(batch)])
    return torch.cat(ans).numpy()


def commands(a, v):
    import torch

    names = {"base": a}
    for gain in [0.25, 0.5, 0.75, 1.25, 1.5, 2, 2.5]:
        names[f"xy/{gain}"] = gain * a
    for name, b in v.items():
        for g in GAMMA:
            names[f"{name}/{g}"] = a + g * b
    return names


@app.function(**dw.f.opts)
def dev_gpu(axes, xy, h, hxy):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    vec = writes(exp, axes, h)
    yield "vectors", {k: u.tolist() for k, u in vec.items()}
    for kind in ["ray", "corners"]:
        rows = []
        for i in range(452, 468):
            im, ps, row = f.scene(i, "ray") if kind == "ray" else dw.five(i, True)
            prep = prepare(exp, im, ps[:1])
            idx = 1 if kind == "ray" else 1 + i % 4
            row.update(idx=idx, base=prep[2].tolist())
            for mode, w, v in [
                ("q", xy, {k: tensor(u) for k, u in axes.items()}),
                ("h", hxy, vec),
            ]:
                a = unit(tensor(row["pos"][idx]) @ tensor(w))
                cmds = commands(a, v)
                y = replay(prep, mode, BUDGET[mode] * torch.stack(list(cmds.values())))
                row[mode] = dict(zip(cmds, y.tolist()))
            rows.append(row)
        yield kind, dict(
            rows=rows, env=f.environment(start), revision=f.model_args(SEED).revision
        )


@app.local_entrypoint()
def dev():
    axes, xy, h = fit()
    for name, data in dev_gpu.remote_gen(
        axes, xy, h, np.load(dw.OUT / "writes.npz")["next"]
    ):
        (OUT / f"dev_{name}.json").write_text(json.dumps(data))
        print(name, data.get("env"), flush=True)


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def vectors():
    a = dict(np.load(OUT / "fit.npz"))
    return {
        "q": {k: a[k] for k in read("geometry")["names"]},
        "h": {k: np.array(v) for k, v in read("dev_vectors").items()},
    }


@app.function(**f.opts)
def prompt_gpu(vs, t):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    rows = []
    for i in range(520, 544):
        im, ps, row = f.scene(i, "grid")
        masks = tensor(f.render_grid(*f.receiver_scene(i, f.SEED))[1])
        for j, p in enumerate(ps):
            prep = prepare(exp, im, [p])
            r, states, base, project = prep
            rec = dict(i=i, j=j, labels=row["labels"])
            for mode in vs:
                edits = [torch.zeros_like(tensor(vs[mode]["radial"]))]
                keys = ["base"]
                for name, u in vs[mode].items():
                    if name in ["sv3", "noise"]:
                        continue
                    for sign in [-1, 1]:
                        keys.append(name + str(sign))
                        edits.append(tensor(u) * BUDGET[mode] * sign * 0.75)
                dx = torch.stack(edits + [edits[0]] * (16 - len(edits)))
                hooks, _, scores = ad.watch(r, tensor(t), True)
                try:
                    if mode == "q":
                        delta = project(dx)
                        y = f.replay(r, states["res", 15][:1], delta)
                    else:
                        y, _ = dw.single(r, dx)
                finally:
                    for hook in hooks:
                        hook.remove()
                torch.testing.assert_close(y[0], base, atol=0, rtol=0)
                s = torch.stack(scores, 1)
                vis = s[..., r.start : r.end]
                if mode == "q":
                    vis[:] = vis[:1].clone() + delta[:, 6:]
                a = s.softmax(-1)[..., r.start : r.end]
                mass = a.mean((1, 2))
                field = vis.mean((1, 2))
                rec[mode] = {
                    name: dict(
                        y=y[n].tolist(),
                        mass=float(mass[n].sum()),
                        objects=(masks @ mass[n]).tolist(),
                        score=((masks @ field[n]) / masks.sum(1)).tolist(),
                    )
                    for n, name in enumerate(keys)
                }
            rows.append(rec)
    return dict(rows=rows, env=f.environment(start))


@app.local_entrypoint()
def prompts():
    data = prompt_gpu.remote(vectors(), ad.tables())
    (OUT / "prompts.json").write_text(json.dumps(data))
    print(data["env"])


def calibrate():
    config = {}
    candidates = vectors()
    for kind in ["ray", "corners"]:
        rows = read("dev_" + kind)["rows"]
        for mode in BUDGET:
            config[kind + mode] = {}
            for name in ["xy", *candidates[mode]]:
                keys = ["base"] + [k for k in rows[0][mode] if k.startswith(name + "/")]
                out = []
                for slot in [1, 2, 3] if kind == "ray" else [None]:
                    lab = np.array([r["labels"][slot or r["idx"]] for r in rows])

                    def score(key):
                        y = np.array([r[mode][key] for r in rows])
                        margin = y[np.arange(len(y)), lab] - np.where(
                            np.arange(6) == lab[:, None], -np.inf, y
                        ).max(1)
                        return int((y.argmax(1) == lab).sum()), float(margin.mean())

                    best = max(keys, key=score)
                    out.append((best, *score(best)))
                config[kind + mode][name] = out
                print(kind, mode, name, [k[:2] for k in out])
    (OUT / "selection.json").write_text(json.dumps(config, indent=2))
    return config


def plane():
    return dict(
        q=np.load(OUT / "fit.npz")["xy"], h=np.load(dw.OUT / "writes.npz")["next"]
    )


def geometric_gain():
    k = load("k")[:16, :13].reshape(16, 13, 48, 128)
    a = np.load(OUT / "fit.npz")
    u = np.vstack([a["xy"], a["radial"]])
    scores = np.einsum(
        "ipgd,agd->ipa", k - k[:, :1], rot(u.reshape(-1, 48, 7, 128)).sum(2)
    ).mean(0)
    pos = POS[:13] / 6
    t = (pos**2).sum(1)
    ax = (scores[:, :2] * pos).sum() / t.sum()
    ar = (scores[:, 2] @ t) / (t @ t)
    return (-ax / (2 * ar * np.array([60, 120, 180]) / 168)).tolist()


@app.function(**f.opts)
def test_gpu(vs, xy, config, geo):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    for kind in ["corners", "ray"]:
        rows = []
        for i in range(468, 500):
            im, ps, row = f.scene(i, "ray") if kind == "ray" else dw.five(i, True)
            prep = prepare(exp, im, ps[:1])
            row["base"] = prep[2].tolist()
            for mode in vs:
                v = {k: tensor(u) for k, u in vs[mode].items()}
                bank = {}
                for idx in range(1, 2 if kind == "ray" else 5):
                    a = unit(tensor(row["pos"][idx]) @ tensor(xy[mode]))
                    cmds = commands(a, v)
                    keys = (
                        list(cmds)
                        if kind == "ray"
                        else ["base"] + [o[0][0] for o in config[kind + mode].values()]
                    )
                    keys += ["radial/" + str(g) for g in GAMMA]
                    targets = ["radial"] + (["jac", "static"] if mode == "h" else [])
                    for name in targets:
                        for key, _, _ in config[kind + mode][name]:
                            keys.append(key)
                            if key == "base":
                                continue
                            u = cmds[key]
                            for tag, dx in [("unit", unit(u)), ("match", a * u.norm())]:
                                cmds[tag + key] = dx
                                keys.append(tag + key)
                    if kind == "ray":
                        for z, g in enumerate(geo):
                            cmds["geo" + str(z)] = a + g * v["radial"]
                            keys.append("geo" + str(z))
                    for key in keys:
                        bank[str(idx) + ":" + key] = cmds[key]
                y = replay(prep, mode, BUDGET[mode] * torch.stack(list(bank.values())))
                row[mode] = dict(zip(bank, y.tolist()))
            rows.append(row)
        yield kind, dict(rows=rows, env=f.environment(start), geo=geo)


@app.local_entrypoint()
def test():
    for name, data in test_gpu.remote_gen(
        vectors(), plane(), calibrate(), geometric_gain()
    ):
        (OUT / f"test_{name}.json").write_text(json.dumps(data))
        print(name, data["env"], flush=True)


RAY_LEVELS = [0.5, 1, 1.5, 2, 2.5]
RAY_G = np.linspace(-2.5, 1, 15)


@app.function(**f.opts)
def scan_gpu(vs, xy, t):
    import torch
    from PIL import ImageColor

    exp = f.QueryExperiment(f.model_args(SEED))
    start = perf_counter()
    for stage, ids in [("dev", range(452, 468)), ("test", range(468, 500))]:
        rows = []
        examples = []
        for i in ids:
            im, ps, row = f.scene(i, "ray")
            prep = prepare(exp, im, ps[:1])
            r, states, base, project = prep
            masks = tensor(
                np.array(
                    [
                        (np.asarray(im) == ImageColor.getrgb(f.COLORS[o["color"]]))
                        .all(-1)
                        .reshape(16, 28, 16, 28)
                        .any((1, 3))
                        .ravel()
                        for o in row["objects"]
                    ]
                )
            )
            for mode in vs:
                a = unit(tensor(row["pos"][1]) @ tensor(xy[mode]))
                b = tensor(vs[mode]["radial"])
                trials = []
                for l in RAY_LEVELS:
                    dx = (
                        torch.cat(
                            [
                                torch.zeros_like(a)[None],
                                tensor(RAY_G)[:, None] * b + l * a,
                            ]
                        )
                        * BUDGET[mode]
                    )
                    observe = l == 1
                    if observe:
                        hooks, _, scores = ad.watch(r, tensor(t), True)
                    try:
                        if mode == "q":
                            delta = project(dx)
                            y = f.replay(r, states["res", 15][:1], delta)
                        elif observe:
                            y, _ = dw.single(r, dx)
                        else:
                            y = ac.l21(r, states["res", 20][:1], dx)
                    finally:
                        if observe:
                            for h in hooks:
                                h.remove()
                    assert (y[0] == base).all()
                    trials.append(y[1:].tolist())
                    if observe:
                        s = torch.stack(scores, 1)
                        z = s[..., r.start : r.end]
                        if mode == "q":
                            z[:] = z[:1].clone() + delta[:, 6:]
                        p = s.softmax(-1)[..., r.start : r.end].mean((1, 2))
                        row[mode + "_mass"] = (p[1:] @ masks.T).tolist()
                        row[mode + "_total"] = p[1:].sum(1).tolist()
                        examples.append(p[1:].cpu().numpy())
                row[mode] = trials
            rows.append(row)
        yield stage, dict(
            rows=rows, env=f.environment(start), levels=RAY_LEVELS, g=RAY_G.tolist()
        ), np.stack(examples)


@app.local_entrypoint()
def scan():
    for stage, data, maps in scan_gpu.remote_gen(vectors(), plane(), ad.tables()):
        (OUT / f"scan_{stage}.json").write_text(json.dumps(data))
        np.savez_compressed(
            OUT / f"attention_{stage}.npz", p=maps.reshape(-1, 2, 15, 16, 16)
        )
        print(stage, data["env"], flush=True)


@app.function(**f.opts)
def confirm_gpu(xy, v, noise):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    exp.backend.model.requires_grad_(False)
    w = tensor(xy)
    b = tensor(v["jac"])
    orth = unit(b - w.T @ torch.linalg.solve(w @ w.T, w @ b))
    rnd = []
    for i in range(16, 24):
        im, ps, _ = dw.image(i, 0, 0, 1)
        base = capture(exp, exp.runner(im, ps), -1, True)
        r, _, _ = pullback(
            exp, base, -1, {"noise": tensor(noise).reshape(3, 12, 28, 128)}
        )
        rnd.append(unit(r["noise"]))
    random = unit(torch.stack(rnd).mean(0))
    for kind in ["grid", "plain", "angle"]:
        rows = []
        for i in range(544, 592):
            if kind == "angle":
                im, ps, row = f.scene(i, "angle")
            else:
                im, ps, row = dw.five(i, True)
                if kind == "plain":
                    im = f.render_grid(
                        row["pos"],
                        row["objects"],
                        f.receiver_scene(i, f.SEED)[2],
                        grid=False,
                    )[0]
            r = exp.runner(im, ps[:1])
            a = unit(tensor(row["pos"][1:]) @ w)
            cmds = dict(
                xy=a,
                jac=unit(a + 0.75 * b),
                orth=unit(a + 0.75 * orth),
                negative=unit(a - 0.75 * b),
                raw=a + 0.75 * b,
                match=a * (a + 0.75 * b).norm(dim=1, keepdim=True),
                static=unit(a + 0.4 * tensor(v["radial"])),
                **{f"random{j}": unit(a + 0.75 * u) for j, u in enumerate(random)},
            )
            names = list(cmds)
            for j in range(0, len(names), 3):
                keys = names[j : j + 3]
                dx = torch.zeros(16, 3584, device="cuda")
                n = len(a) * len(keys)
                dx[1 : 1 + n] = 80 * torch.cat([cmds[k] for k in keys])
                y, _ = dw.single(r, dx)
                if "base" not in row:
                    row["base"] = y[0].tolist()
                assert y[0].tolist() == row["base"]
                row.update(
                    zip(keys, y[1 : 1 + n].reshape(len(keys), len(a), 6).tolist())
                )
            rows.append(row)
        yield kind, dict(rows=rows, env=f.environment(start), dots=(w @ b).tolist())


@app.local_entrypoint()
def confirm():
    rng = np.random.default_rng(SEED + 11)
    u = vectors()["q"]["radial"].reshape(336, 128)
    noise = (
        norm(rng.normal(size=(3, 336, 128))) * np.linalg.norm(u, axis=1)[None, :, None]
    )
    for kind, data in confirm_gpu.remote_gen(plane()["h"], vectors()["h"], noise):
        (OUT / f"confirm_{kind}.json").write_text(json.dumps(data))
        print(kind, data["env"], flush=True)


@app.function(**f.opts)
def controls_gpu(vs, xy):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    rows = []
    for i in range(468, 500):
        im, ps, row = f.scene(i, "ray")
        prep = prepare(exp, im, ps[:1])
        for mode in vs:
            a = unit(tensor(row["pos"][1]) @ tensor(xy[mode]))
            v = tensor(vs[mode]["radial"])
            edits = a + tensor(RAY_G)[:, None] * v
            controls = dict(
                xy=tensor(np.linspace(0.25, 2.75, 15))[:, None] * a,
                matched=edits.norm(dim=1, keepdim=True) * a,
                unit=unit(edits),
            )
            for k in ["noise", "sv3", "native"] + (["jac"] if mode == "h" else []):
                controls[k] = a + tensor(RAY_G)[:, None] * tensor(vs[mode][k])
            y = replay(prep, mode, BUDGET[mode] * torch.cat(list(controls.values())))
            row[mode] = dict(zip(controls, y.reshape(-1, 15, 6).tolist()))
        rows.append(row)
    return dict(rows=rows, env=f.environment(start))


@app.local_entrypoint()
def controls():
    d = controls_gpu.remote(vectors(), plane())
    (OUT / "controls.json").write_text(json.dumps(d))
    print(d["env"])
