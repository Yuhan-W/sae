"""Frozen addressing probes. All positions are offsets in pixels, positive y down."""

import json
from time import perf_counter
from pathlib import Path
import modal
import numpy as np
from experiments.visual_binding.addressing import field_experiments as f
from experiments.visual_binding.addressing import angular_control as ac

app = modal.App("binding-address")
OUT = f.OUT.parent / "address-space"
ROOT = Path("output/binding_circuit/address-space")
SEED = 2026121605


def tables():
    return np.load(ROOT.parent / "balanced-key-fields/channels0.npz")["tables"]


def movement(i, d):
    from PIL import Image

    slots, objects, bg = f.receiver_scene(i, SEED)
    p = np.array([(i % 4) * 56 - 84, ((i // 4) % 4) * 56 - 84])
    x, y = p + np.array([[-28, 0], [28, 0], [0, -28], [0, 28]])[d]
    im = Image.new("RGB", (448, 448), bg)
    corners = np.random.default_rng([i, SEED]).permutation(
        [[a, b] for a in [-168, 168] for b in [-168, 168]]
    )[:3]
    for j, (a, b) in enumerate([(x, y), *corners]):
        mask = Image.new("L", im.size)
        mask.paste(
            f.object_mask(objects[j]["shape"], 0, 448, 0.047), (112 + int(a), int(b))
        )
        im.paste(f.COLORS[objects[j]["color"]], mask=mask)
        if not j:
            weights = np.asarray(mask).reshape(16, 28, 16, 28).sum((1, 3)).flatten()
    return im, f.questions(slots, objects, "shape")[:1], weights / weights.sum()


def watch(r, tab, record=False):
    import torch
    from experiments.visual_binding.circuits.key_write import rotate

    hooks = []
    keys = []
    scores = []
    rot = []

    def pre(m, args, kw):
        for t in kw["position_embeddings"]:
            parts = t[:, 0].split([16, 24, 24] * 2, -1)
            rot.append(torch.cat([a[j % 3] for j, a in enumerate(parts)], -1))
        torch.testing.assert_close(
            torch.stack([a[-1] for a in rot]).float(), tab, atol=0, rtol=0
        )

    def key(m, args, y):
        z = y[:1] if not record else y
        keys.append(rotate(z.reshape(len(z), -1, 4, 128).transpose(1, 2), rot))

    def query(m, args, y):
        nonlocal q
        q = rotate(y[:, -1].reshape(-1, 4, 7, 128), [a[-1] for a in rot])

    def capture(m, args):
        k = keys[-1]
        assert (k[:, :, r.start : r.end] == k[:1, :, r.start : r.end]).all()
        scores.append((q.float() @ k.float().mT / 128**0.5).flatten(1, 2))
        keys[-1] = k[:1].clone()

    q = None
    hooks.append(
        r.blocks[16].self_attn.register_forward_pre_hook(pre, with_kwargs=True)
    )
    for l in range(16, 28):
        a = r.blocks[l].self_attn
        hooks.append(a.k_proj.register_forward_hook(key))
        if record and l >= 22:
            hooks.extend(
                [
                    a.q_proj.register_forward_hook(query),
                    a.o_proj.register_forward_pre_hook(capture),
                ]
            )
    return hooks, keys, scores


@app.function(**f.opts)
def move_gpu(t):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    tab = torch.tensor(t, device="cuda").float()
    for b in range(6):
        rows = []
        for i in range(16 * b, 16 * b + 16):
            for d in range(4):
                im, ps, w = movement(i, d)
                r = exp.runner(im, ps)
                hooks, keys, _ = watch(r, tab)
                try:
                    r.run()
                finally:
                    for h in hooks:
                        h.remove()
                k = torch.cat([a[:1] for a in keys])[:, :, r.start : r.end].float()
                rows.append(torch.tensor(w, device="cuda").float() @ k / 128**0.5)
        yield torch.stack(rows).reshape(16, 4, 48, 128).cpu().numpy(), f.environment(
            start
        )


@app.local_entrypoint()
def move():
    OUT.mkdir(exist_ok=True)
    for b, (x, env) in enumerate(move_gpu.remote_gen(tables())):
        np.savez_compressed(OUT / f"move{b}.npz", x=x, env=json.dumps(env), seed=SEED)
        print(b, env, flush=True)


EXTRA = ["x70", "x96", "x120", "x140", "swap", "surround"]


def extra(i, kind):
    from PIL import Image

    slots, objects, bg = f.receiver_scene(i, SEED + 1)
    if kind == "swap":
        objects[1], objects[2] = objects[2], objects[1]
    x = 120 if kind in ("swap", "surround") else int(kind[1:])
    pos = [[0, 0], [x, -96], [96, 0], [x, 96]]
    if kind == "surround":
        pos = [[0, 0], [96, -96], [96, 0], [96, 96], [192, 0]]
    pos = np.array(pos) @ np.linalg.matrix_power(np.array([[0, 1], [-1, 0]]), i % 4)
    if len(pos) == 5:
        objects.append(
            dict(
                color=next(
                    c for c in f.COLORS_LIST if c not in [o["color"] for o in objects]
                ),
                shape="pentagon",
            )
        )
    im = Image.new("RGB", (448, 448), bg)
    for (a, b), o in zip(pos, objects):
        m = Image.new("L", im.size)
        m.paste(f.object_mask(o["shape"], 0, 448, 0.047), (112 + int(a), int(b)))
        im.paste(f.COLORS[o["color"]], mask=m)
    return (
        im,
        f.questions(slots, objects, "shape"),
        dict(
            pos=pos.tolist(),
            objects=objects,
            labels=[f.COLORS_LIST.index(o["color"]) for o in objects],
        ),
    )


def source(i, kind):
    if kind in EXTRA:
        return extra(i, kind)
    if kind.startswith("case"):
        im, ps, obj, c, _, sign = ac.build(i, int(kind[4:]))
        return (
            im,
            ps,
            dict(
                pos=np.vstack([[0, 0], np.rint(c * 164)]).tolist(),
                objects=obj,
                labels=[f.COLORS_LIST.index(o["color"]) for o in obj],
            ),
        )
    return f.scene(i, kind)


@app.function(**f.opts)
def trace_gpu(t, axes, original, extend=False):
    import torch
    from experiments.visual_binding.circuits.key_write import rotate

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    tensor = lambda x: torch.as_tensor(x, device="cuda", dtype=torch.float32)
    tab = tensor(t)
    u = rotate(tensor(original).reshape(2, 12, 4, 7, 128), tab)
    v = tensor(axes)
    for kind, ids in (
        [(k, range(12)) for k in EXTRA]
        if extend
        else [("case20", [44]), ("case30", [45])] + [(k, range(24)) for k in f.LAYOUTS]
    ):
        for i in ids:
            im, ps, row = source(i, kind)
            r = exp.runner(im, ps[:1])
            c = tensor(row["pos"][1:4])
            a = torch.tensor([[1, 0], [-1, 0], [0, 1], [0, -1]], device="cuda").float()
            z = torch.cat(
                [a[:1] * 0, a / 4, a, a * 1.75, c / (c @ v).norm(dim=1, keepdim=True)]
            )
            dx = z @ v * 48

            def add(m, args, out):
                y = out[0].clone()
                y[:, -1] = y[:, -1].float() + dx
                return (y, *out[1:])

            hooks, keys, scores = watch(r, tab, True)
            hooks.append(r.blocks[21].register_forward_hook(add))
            try:
                y = r.run(edits=[[] for _ in z])[0][:, 0].numpy()
            finally:
                for h in hooks:
                    h.remove()
            s = torch.stack(scores, 1)
            vis = s[..., r.start : r.end]
            # Log odds relative to the entire nonvisual partition.
            b = vis - torch.cat([s[..., : r.start], s[..., r.end :]], -1).logsumexp(
                -1, keepdim=True
            )
            k = torch.cat([a[:1] for a in keys])[:, :, r.start : r.end].float()
            multi = (u @ k.mT / 128**0.5).flatten(2, 3)
            diff = torch.stack(
                [
                    (b[j : j + 4 : 2] - b[j + 1 : j + 4 : 2]) / (2 * h)
                    for j, h in [(1, 0.25), (5, 1), (9, 1.75)]
                ]
            )
            prob = s.softmax(-1)[..., r.start : r.end]
            err = []
            for h in [1, 1.75]:
                act = vis[5:9] if h == 1 else vis[9:13]
                e = act - vis[:1]
                pred = (
                    torch.stack([diff[0, 0], -diff[0, 0], diff[0, 1], -diff[0, 1]]) * h
                )
                center = lambda x: x - x.mean(-1, keepdim=True)
                err.append(
                    torch.stack(
                        [
                            center(e - pred).square().sum((0, 3)),
                            center(e).square().sum((0, 3)),
                        ]
                    )
                )
            arrays = dict(
                z=z, b=b[0], diff=diff, multi=multi, p=prob[-3:], err=torch.stack(err)
            )
            scan = None
            if extend:
                base, states = r.run(
                    edits=[[] for _ in range(16)], record={("res", 20)}
                )
                dx = tensor(np.vstack([f.SCAN, np.zeros((15, 2))])) @ v * 48
                scan = torch.cat(
                    [f.l21(r, states["res", 20][:1], a) for a in dx.split(16)]
                )[:225].numpy()
                np.testing.assert_array_equal(y[0], scan[112])
            yield kind, i, dict(
                y=y,
                scan=scan if extend else [],
                env=json.dumps(f.environment(start)),
                **{name: a.cpu().numpy() for name, a in arrays.items()},
            )


@app.local_entrypoint()
def trace(extend: bool = False):
    ROOT.mkdir(parents=True, exist_ok=True)
    fit = json.loads((ac.OUT / "fit.json").read_text())
    assert fit["scale"] == 48
    for kind, i, data in trace_gpu.remote_gen(
        tables(),
        fit["axes"][fit["name"]],
        np.load(f.OUT / "axes.npz")["original"],
        extend,
    ):
        np.savez_compressed(ROOT / f"{kind}{i}.npz", **data)
        if i % 6 == 0 or kind.startswith("case"):
            print(kind, i, data["env"], flush=True)


def derivatives():
    x = np.concatenate([np.load(OUT / f"move{b}.npz")["x"] for b in range(6)]).astype(
        float
    )
    return (x[:, 1::2] - x[:, ::2]) / 2


def solve(train=None):
    j = derivatives()[:48] if train is None else train
    x = j.transpose(2, 0, 1, 3).reshape(48, 2 * len(j), 128)
    y = np.tile(np.eye(2), (len(j), 1))
    gram = x @ x.transpose(0, 2, 1)
    w = x.transpose(0, 2, 1) @ np.linalg.solve(
        gram
        + gram.trace(axis1=1, axis2=2)[:, None, None]
        / (2 * len(j))
        * np.eye(2 * len(j)),
        np.broadcast_to(y, (48, 2 * len(j), 2)),
    )
    c, s = tables().astype(float)

    def raw(v):
        a = (c * v - s * np.concatenate([-v[..., 64:], v[..., :64]], -1)) / (
            c * c + s * s
        )
        return np.repeat(a[:, :, None], 7, 2).reshape(2, -1)

    dual = raw(w.transpose(2, 0, 1))
    rng = np.random.default_rng(SEED)
    noise = rng.normal(size=(2, 48, 128))
    return dict(
        dual=dual,
        tangent=raw(j.mean(0)),
        random=raw(
            noise
            / np.linalg.norm(noise, axis=-1, keepdims=True)
            * np.linalg.norm(w, axis=1).T[..., None]
        ),
        native=np.load(f.OUT / "axes.npz")["original"],
        contrast=np.load(f.OUT / "contrast.npy"),
    )


@app.function(**f.opts)
def test_gpu(t, axes):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    tensor = lambda a: torch.as_tensor(a, device="cuda", dtype=torch.float32)
    for kind in ["grid", "angle"]:
        rows = []
        for i in range(108, 156):
            prep = f.prepare(exp, i, kind, tensor(t))
            c = tensor(prep[2]["pos"][1:])
            methods = {}
            for name, u in axes.items():
                field = prep[3](
                    torch.nn.functional.normalize(c @ tensor(u), dim=1).reshape(
                        3, 12, 4, 7, 128
                    )
                )
                for scale in [150, 300]:
                    methods[name + str(scale)] = field * scale
            rows.append(f.execute(prep, methods))
        yield kind, dict(
            rows=rows,
            env=f.environment(start),
            revision=f.model_args(SEED).revision,
            seed=f.SEED,
        )


@app.local_entrypoint()
def test():
    axes = solve()
    np.savez_compressed(OUT / "axes.npz", **axes)
    for name, data in test_gpu.remote_gen(tables(), axes):
        (OUT / f"{name}.json").write_text(json.dumps(data))
        print(name, data["env"], flush=True)


@app.function(**f.opts)
def strength_gpu(t, axes):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    tensor = lambda a: torch.as_tensor(a, device="cuda", dtype=torch.float32)
    for kind in ["grid", "angle"]:
        rows = []
        for i in range(156, 180):
            prep = f.prepare(exp, i, kind, tensor(t))
            c = tensor(prep[2]["pos"][1:])
            methods = {}
            for name in ["native", "dual", "tangent", "random"]:
                field = prep[3](
                    torch.nn.functional.normalize(
                        c @ tensor(axes[name]), dim=1
                    ).reshape(3, 12, 4, 7, 128)
                )
                for scale in [150, 300, 450, 600, 900]:
                    methods[name + str(scale)] = field * scale
            rows.append(f.execute(prep, methods))
        yield kind, dict(
            rows=rows,
            env=f.environment(start),
            revision=f.model_args(SEED).revision,
            seed=f.SEED,
        )


@app.local_entrypoint()
def strength():
    for name, data in strength_gpu.remote_gen(tables(), solve()):
        (OUT / f"strength_{name}.json").write_text(json.dumps(data))
        print(name, data["env"], flush=True)


@app.function(**f.opts)
def confirm_gpu(t, axes, v):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    tensor = lambda a: torch.as_tensor(a, device="cuda", dtype=torch.float32)
    for i, gap in [(44, 20), (45, 30)]:
        im, ps, _, _, _, sign = ac.build(i, gap)
        r = exp.runner(im, ps[:1])
        base, states = r.run(edits=[[] for _ in range(16)], record={("res", 20)})
        dx = tensor(np.vstack([f.SCAN, np.zeros((15, 2))])) @ tensor(v) * 48
        scan = torch.cat([f.l21(r, states["res", 20][:1], a) for a in dx.split(16)])[
            :225
        ].numpy()
        np.testing.assert_array_equal(base[0, 0].numpy(), scan[112])
        yield f"case{i}", dict(scores=scan.tolist(), env=f.environment(start))
    for kind in ["grid", "angle"]:
        rows = []
        for i in range(180, 228):
            prep = f.prepare(exp, i, kind, tensor(t))
            c = tensor(prep[2]["pos"][1:])
            methods = {}
            for name in ["native", "dual", "tangent", "random", "contrast"]:
                field = prep[3](
                    torch.nn.functional.normalize(
                        c @ tensor(axes[name]), dim=1
                    ).reshape(3, 12, 4, 7, 128)
                )
                methods[name] = field * (150 if name == "native" else 450)
            rows.append(f.execute(prep, methods))
        yield "confirm_" + kind, dict(
            rows=rows,
            env=f.environment(start),
            revision=f.model_args(SEED).revision,
            seed=f.SEED,
        )


@app.local_entrypoint()
def confirm():
    fit = json.loads((ac.OUT / "fit.json").read_text())
    for name, data in confirm_gpu.remote_gen(
        tables(), solve(), fit["axes"][fit["name"]]
    ):
        (OUT / f"{name}.json").write_text(json.dumps(data))
        print(name, data["env"], flush=True)
