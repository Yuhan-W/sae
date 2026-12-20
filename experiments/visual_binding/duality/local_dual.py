"""Local frames learned on frozen key motion. Serialized matrices stack axes by row."""

import json
from time import perf_counter
import modal
import numpy as np
from experiments.visual_binding.duality import native_duality as nd
from experiments.visual_binding.duality.native_duality import rc, dw, ad, f, tensor, unit

OUT = nd.OUT.parent / "local-dual"
CACHE = nd.CACHE.parent / "local-dual"
P = np.array(dw.POINTS, float)
S = ["0", "1", "2", "3", "4", "6", "global"]
SEED = 2026122001
app = modal.App("local-dual")
R = 448 / 3 / 28


def fit_bank(j, mask):
    # Weighted ridge per KV group. Normalize total mass before applying fixed penalty.
    j = j[:, mask]
    pts = P[mask]
    x = j.transpose(3, 0, 1, 2, 4).reshape(48, -1, 128)
    reg = (x * x).sum((1, 2)) / x.shape[1] * 0.01

    def solve(w, y):
        wx = x * (
            np.broadcast_to(w[None, :, None], j.shape[:3]).reshape(1, -1, 1)
            / (2 * len(j) * w.sum())
        )
        b = wx.transpose(0, 2, 1)
        rhs = np.broadcast_to(y, (len(j), *y.shape)).reshape(x.shape[1], -1)
        return np.linalg.solve(
            b @ x + reg[:, None, None] * np.eye(128), b @ rhs
        ).transpose(2, 0, 1)

    d2 = ((P[:, None] - pts) ** 2).sum(-1)
    eye = np.broadcast_to(np.eye(2), (len(pts), 2, 2))
    bank = []
    for s in S:
        if s == "global":
            u = solve(np.ones(len(pts)), eye)
            bank.append(np.tile(u[None], (len(P), 1, 1, 1)))
        else:
            w = (
                d2 == d2.min(1, keepdims=True)
                if s == "0"
                else np.exp(-d2 / (2 * float(s) ** 2))
            )
            bank.append(np.stack([solve(a, eye) for a in w]))
        print("Fit", s, flush=True)
    return np.stack(bank), reg


def fit():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    j = np.array(
        [np.load(dw.OUT / f"motion{i}_1.npz")["j"][:, :, 1] for i in range(8)], float
    )
    for name, mask in [
        ("all", P[:, 0] < 10),
        ("sparse", ((P.sum(1) / 2) % 2 == 0)),
        ("left", P[:, 0] <= 0),
    ]:
        u, reg = fit_bank(j, mask)
        np.savez_compressed(CACHE / f"{name}.npz", u=u.astype("f"), reg=reg, mask=mask)
    # Directly fit score bumps on the same movement secants.
    pts = np.array([(x, y) for x in [-R, 0, R] for y in [-R, 0, R]])
    x = j.transpose(3, 0, 1, 2, 4).reshape(48, -1, 128)
    delta = P[:, None] - pts
    width = 3.0
    slope = (
        -delta / width**2 * np.exp(-(delta**2).sum(-1, keepdims=True) / (2 * width**2))
    )
    y = np.tile(slope.transpose(0, 2, 1).reshape(-1, len(pts)), (8, 1))
    b = x.transpose(0, 2, 1)
    ker = np.linalg.solve(
        b @ x + 0.01 * (x * x).sum((1, 2))[:, None, None] * np.eye(128), b @ y
    ).transpose(2, 0, 1)
    np.savez(CACHE / "kernel.npz", pts=pts, u=ker)


if __name__ == "__main__":
    fit()


def weights(points):
    # Piecewise linear interpolation on the training grid, projected to its octagonal hull.
    from scipy.spatial import Delaunay

    t = Delaunay(P)
    a = np.clip(np.atleast_2d(points).astype(float), -6, 6)
    a -= np.sign(a) * np.maximum(abs(a).sum(-1, keepdims=True) - 10, 0) / 2
    ind = t.find_simplex(a)
    assert (ind >= 0).all()
    uv = np.einsum("nab,nb->na", t.transform[ind, :2], a - t.transform[ind, 2])
    w = np.zeros((len(a), len(P)))
    w[np.arange(len(a))[:, None], t.simplices[ind]] = np.c_[uv, 1 - uv.sum(-1)]
    return w


def frames(u, p, method="path"):
    if method == "end":
        w = weights(p)[0]
    else:
        w = weights(np.linspace(0, 1, 65)[:, None] * p).mean(0)
    return np.einsum("p,spagd->sagd", w, u, optimize=True)


def raw(u):
    return np.repeat(rc.rot(u, True)[..., None, :], 7, -2).reshape(*u.shape[:-2], -1)


def key(p):
    return ",".join(str(round(float(x), 4)) for x in p)


def scene(i, kind):
    if kind == "corners":
        im, ps, row = dw.five(i, True)
        row["pos"] = (np.array(row["pos"]) * R).tolist()
    else:
        im, ps, row = f.scene(i, kind)
        row["pos"] = (np.array(row["pos"]) / 28).tolist()
    row["kind"] = kind
    return im, ps, row


def commands():
    u = np.load(CACHE / "all.npz")["u"]
    bank = {}
    for i in range(800, 804):
        for kind in ["corners", "ray", "angle"]:
            for pt in scene(i, kind)[2]["pos"][1:]:
                p = np.array(pt)
                if key(p) in bank:
                    continue
                v = {}
                for method in ["path", "end"]:
                    for s, a in zip(S, frames(u, p, method)):
                        if s == "global" and method == "end":
                            continue
                        v[method + s] = np.einsum("a,agd->gd", p, a)
                for method, point in [("opposite", -p), ("origin", 0 * p)]:
                    v[method] = np.einsum("a,agd->gd", p, frames(u, point)[2])
                bank[key(p)] = {k: np.asarray(a, "f") for k, a in v.items()}
    return bank


@app.function(**f.opts)
def single_gpu(bank, tab, xy, rad):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    exp.backend.model.requires_grad_(False)
    b = exp.backend.model.model.language_model.layers[22]
    c, s = tensor(tab)

    def write(x):
        a = tensor(x).reshape(12, 4, 128)[6]
        q = (a * c - torch.cat([-a[..., 64:], a[..., :64]], -1) * s) / (c * c + s * s)
        return unit(
            (q.repeat_interleave(7, 0).flatten() @ b.self_attn.q_proj.weight.float())
            * b.input_layernorm.weight.float()
        )

    vectors = {k: {m: write(v) for m, v in row.items()} for k, row in bank.items()}
    for i in range(800, 848):
        for kind in ["corners", "angle", "ray"]:
            im, ps, row = scene(i, kind)
            prep = rc.prepare(exp, im, ps[:1])
            row["base"] = prep[2].tolist()
            edits = []
            for p in row["pos"][1:]:
                a = unit(tensor(p) @ tensor(xy))
                vs = {
                    **vectors[key(p)],
                    "priorXY": a,
                    "priorR": unit(a + 0.75 * tensor(rad)),
                }
                edits.extend(vs.values())
            # Test every prespecified gain as well, for frozen dev selection.
            gains = [48, 80, 112]
            dx = torch.stack(edits)[:, None, :] * tensor(gains)[None, :, None]
            y = rc.replay(prep, "h", dx.flatten(0, 1))
            row.update(
                methods=list(vs),
                gains=gains,
                y=y.reshape(len(row["pos"]) - 1, len(vs), len(gains), 6).tolist(),
                env=f.environment(start),
            )
            if i in [812, 844]:
                sample = dx[:: len(vs), 1]
                check = dw.single(prep[0], sample)[0].numpy()
                row["check"] = check.tolist()
            yield row


def save_run(name, stream):
    rows = []
    for row in stream:
        rows.append(row)
        print(name, row["i"], row.get("kind"), row["env"]["seconds"], flush=True)
    (OUT / f"{name}.json").write_text(json.dumps(rows))


@app.local_entrypoint()
def single():
    save_run(
        "single",
        single_gpu.remote_gen(
            commands(), ad.tables(), rc.plane()["h"], rc.vectors()["h"]["jac"]
        ),
    )


def motion():
    def sec(k):
        x = np.stack([np.load(nd.CACHE / f"move{i}.npz")[k] for i in nd.assignments()])
        return (x[:, nd.INDEX[:, 1::2]] - x[:, nd.INDEX[:, ::2]]) / 2

    q = sec("q")
    return rc.rot(q.reshape(24, 25, 2, 48, 7, 128).mean(-2)), sec("k").reshape(
        24, 25, 2, 48, 128
    )


def calibrated(u):
    q, k = motion()
    g = np.einsum("ipagd,ipbgd->pab", q[:8], k[:8]) / (48 * 8)
    d2 = ((P[:, None] - nd.ANCHORS) ** 2).sum(-1)
    w = np.exp(-d2 / 8)
    g = np.einsum("pi,iab->pab", w / w.sum(-1, keepdims=True), g)
    return np.einsum("pab,pbgd->pagd", g, u)


def ablation_bank():
    u = np.load(CACHE / "all.npz")["u"]
    cal = calibrated(u[2])
    kern = np.load(CACHE / "kernel.npz")
    bank = {}
    for p in kern["pts"]:
        if not np.any(p):
            continue
        rows = {}
        for m in ["path", "end"]:
            for s, a in zip(S, frames(u, p, m)):
                if s == "global" and m == "end":
                    continue
                rows[m + s] = a
        rows["wrong"] = frames(u, -p)[2]
        rows["cal2"] = frames(cal[None], p)[0]
        rows["kernel"] = kern["u"][[np.argmin(((kern["pts"] - p) ** 2).sum(-1)), 4]]
        # Integrate along each coordinate segment, retaining exactly two directions.
        mid = p * [1, 0]
        a = frames(u, mid)[2, 0]
        b = weights(np.linspace(mid, p, 65)).mean(0) @ u[2, :, 1].reshape(45, -1)
        rows["elbow"] = np.stack([a, b.reshape(48, 128)])
        bank[key(p)] = {k: v.astype("f") for k, v in rows.items()}
    return bank


@app.function(**f.opts)
def ablation_gpu(bank, cov, tab, old):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    exp.backend.model.requires_grad_(False)
    c, s = tensor(tab)

    def unrot(z, inverse):
        y = z * c - torch.cat([-z[..., 64:], z[..., :64]], -1) * s
        if inverse:
            y = y / (c * c + s * s)
        return y.repeat_interleave(7, -2).flatten(1)

    def projectors(rows):
        vs = tensor(np.stack(list(rows.values()))).reshape(-1, 48, 128)
        # Flatten KV groups after repeating each one for its seven query heads.
        a = unrot(vs, True).reshape(-1, 2, 43008)
        b = unrot(torch.einsum("ngd,gde->nge", vs, tensor(cov)), False).reshape(
            -1, 2, 43008
        )
        a = torch.cat([a, tensor(old[0])[None, :2]])
        b = torch.cat([b, tensor(old[1])[None, :2]])
        return a, torch.linalg.solve(b @ a.mT, b)

    pr = {k: projectors(v) for k, v in bank.items()}
    names = list(next(iter(bank.values()))) + ["prior"]
    for i in range(48):
        im, ps, _, row = nd.grid(i)
        y, states = exp.runner(im, ps).run(record={("q", l) for l in range(16, 28)})
        q = (
            torch.stack([states["q", l][:, -1] for l in range(16, 28)], 1)
            .flatten(1)
            .float()
        )
        center = rc.prepare(exp, im, ps[:1])
        row.update(i=i, base=y[0].tolist(), methods=names, items=[])
        for j in range(1, 4):
            target = rc.prepare(exp, im, [ps[j]])
            assert torch.equal(y[0, j], target[2]) and torch.equal(y[0, 0], center[2])
            p = np.array(row["slots"][j]) * R
            a, w = pr[key(p)]
            d = q[j] - q[0]
            coeff = w @ d
            part = torch.einsum("na,nad->nd", coeff, a)
            v = tensor(p).expand(len(a), -1).clone()
            v[names.index("kernel")] = tensor([1, -1])
            direct = unit(torch.einsum("na,nad->nd", v, a))
            torch.manual_seed(SEED + 4 * i + j)
            z = torch.randn_like(part)
            z = unit(
                z - torch.einsum("na,nad->nd", torch.einsum("nad,nd->na", w, z), a)
            )

            def mag(x):
                field = target[3](x)
                return (field - field.mean(-1, keepdim=True)).flatten(1).norm(dim=1)

            size = mag(part)
            norm = part.norm(dim=1, keepdim=True)
            remain = d - part
            dsize = mag(d[None])
            field = unit(direct) * (dsize / mag(direct))[:, None]
            edits = {
                "remove": -part,
                "restore": part - d,
                "orth": -unit(remain) * norm,
                "random": z * norm,
                "fieldrandom": z * (size / mag(z))[:, None],
                "normremove": -unit(part) * 64,
                "fieldremove": -unit(part) * (dsize * 0.5 / mag(unit(part)))[:, None],
            }
            cmd = {
                "native": part,
                "scale150": direct * 150,
                "scale300": direct * 300,
                "scale450": direct * 450,
                "scale600": direct * 600,
                "field": field,
            }

            def run(prep, choices):
                scores = rc.replay(
                    prep, "q", torch.cat(list(choices.values()))
                ).reshape(len(choices), len(a), 6)
                return {k: v.tolist() for k, v in zip(choices, scores)}

            out = run(target, edits)
            out.update(run(center, cmd))
            checks = rc.replay(target, "q", torch.stack([-d, -part[0] + part[0]]))
            assert np.array_equal(checks[1], target[2].numpy())
            row["items"].append(
                dict(
                    y=out,
                    full=checks[0].tolist(),
                    norm=norm.flatten().tolist(),
                    size=size.tolist(),
                    dsize=dsize.item(),
                    energy=(1 - (mag(remain) / dsize) ** 2).tolist(),
                    cos=(unit(part) @ unit(d)).tolist(),
                    fieldnorm=field.norm(dim=1).tolist(),
                )
            )
        row["env"] = f.environment(start)
        yield row


@app.local_entrypoint()
def ablation():
    u, w, cov = nd.basis()
    save_run(
        "ablation", ablation_gpu.remote_gen(ablation_bank(), cov, ad.tables(), (u, w))
    )


@app.function(**f.opts)
def residual_gpu(bank, cov, tab):
    """Test the same spans pulled back by the late, static readout."""
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    exp.backend.model.requires_grad_(False)
    c, s = tensor(tab)
    blocks = exp.backend.model.model.language_model.layers

    def pull(rows):
        a = tensor(np.stack(list(rows.values()))).reshape(-1, 48, 128)
        b = torch.einsum("ngd,gde->nge", a, tensor(cov))
        b = b * c - torch.cat([-b[..., 64:], b[..., :64]], -1) * s
        w = b.repeat_interleave(7, -2).reshape(len(b), 12, 3584)
        v = sum(
            (w[:, l - 16] @ blocks[l].self_attn.q_proj.weight.float())
            * blocks[l].input_layernorm.weight.float()
            for l in range(22, 28)
        )
        return torch.linalg.qr(v.reshape(-1, 2, 3584).mT).Q.mT

    pr = {k: pull(v) for k, v in bank.items()}
    names = list(next(iter(bank.values())))
    for i in range(48):
        im, ps, _, row = nd.grid(i)
        y, states = exp.runner(im, ps).run(record={("res", 21)})
        h = states["res", 21][:, -1].float()
        center = rc.prepare(exp, im, ps[:1])
        row.update(i=i, base=y[0].tolist(), methods=names, items=[])
        for j in range(1, 4):
            target = rc.prepare(exp, im, [ps[j]])
            assert torch.equal(y[0, j], target[2]) and torch.equal(y[0, 0], center[2])
            p = np.array(row["slots"][j]) * R
            a = pr[key(p)]
            d = h[j] - h[0]

            def project(x):
                return torch.einsum("na,nad->nd", torch.einsum("nad,nd->na", a, x), a)

            part = project(d.expand(len(a), -1))
            torch.manual_seed(SEED + 4 * i + j)
            z = torch.randn_like(part)
            z = unit(z - project(z))
            n = part.norm(dim=1, keepdim=True)
            edits = {
                "remove": -part,
                "restore": part - d,
                "orth": -unit(d - part) * n,
                "random": z * n,
                "normremove": -unit(part) * 20,
            }
            dx = torch.cat([*edits.values(), -d[None]])
            scores = rc.replay(target, "h", dx)
            out = {
                k: v.tolist()
                for k, v in zip(edits, scores[:-1].reshape(len(edits), len(a), 6))
            }
            out["native"] = rc.replay(center, "h", part).tolist()
            row["items"].append(
                dict(
                    y=out,
                    full=scores[-1].tolist(),
                    norm=n.flatten().tolist(),
                    energy=(n.flatten() / d.norm()).square().tolist(),
                )
            )
        row["env"] = f.environment(start)
        yield row


@app.local_entrypoint()
def residual():
    save_run(
        "residual", residual_gpu.remote_gen(ablation_bank(), nd.basis()[2], ad.tables())
    )


def shifted(i, kind):
    from PIL import Image

    im, ps, row = scene(i, kind)
    if kind == "corners":
        # Remove the grid and move all corners inward.
        slots = np.array(row["pos"]) / R
        off = np.rint(slots * 126).astype(int)
    else:
        if kind == "angle":
            theta = np.deg2rad([20, 40, 60])
            off = np.rint(
                153
                * np.stack([np.cos(theta), np.sin(theta)], 1)
                * np.sign(row["pos"][-1])
            ).astype(int)
        else:
            off = (np.array([55, 110, 165])[:, None] * np.sign(row["pos"][-1])).astype(
                int
            )
        off = np.vstack([[0, 0], off])
    im = Image.new("RGB", (448, 448), f.receiver_scene(i, f.SEED)[2])
    occupied = np.zeros((448, 448), bool)
    for obj, (x, y) in zip(row["objects"], off):
        mask = Image.new("L", im.size)
        mask.paste(
            f.object_mask(obj["shape"], 0, 448, 0.09 if kind == "corners" else 0.047),
            (112 + int(x), int(y)),
        )
        assert not np.any(occupied & (np.asarray(mask) > 0))
        occupied |= np.asarray(mask) > 0
        im.paste(f.COLORS[obj["color"]], mask=mask)
    row["pos"] = (off / 28).tolist()
    return im, ps, row


def confirm_bank():
    u = np.load(CACHE / "all.npz")["u"]
    bank = {}
    for i in range(848, 852):
        for kind in ["corners", "ray", "angle"]:
            old = np.array(scene(i, kind)[2]["pos"])
            for p, orig in zip(shifted(i, kind)[2]["pos"][1:], old[1:]):
                p = np.array(p)
                if key(p) in bank:
                    continue
                path = frames(u, p)
                rows = [
                    (path[1], p),
                    (path[-1], p),
                    (frames(u, orig)[1], orig),
                    (frames(u, p, "end")[1], p),
                ]
                bank[key(p)] = np.stack(
                    [np.einsum("a,agd->gd", v, b) for b, v in rows]
                ).astype("f")
    return bank


@app.function(**f.opts)
def confirm_gpu(bank, tab, xy, rad):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    exp.backend.model.requires_grad_(False)
    b = exp.backend.model.model.language_model.layers[22]
    c, s = tensor(tab)

    def write(arr):
        a = tensor(arr).reshape(-1, 12, 4, 128)[:, 6]
        q = (a * c - torch.cat([-a[..., 64:], a[..., :64]], -1) * s) / (c * c + s * s)
        return unit(
            (q.repeat_interleave(7, 1).flatten(1) @ b.self_attn.q_proj.weight.float())
            * b.input_layernorm.weight.float()
        )

    vs = {k: write(v) for k, v in bank.items()}
    for i in range(848, 896):
        for kind in ["corners", "ray", "angle"]:
            im, ps, row = shifted(i, kind)
            r = exp.runner(im, ps[:1])
            edits = [torch.zeros(3584, device="cuda")]
            for p in row["pos"][1:]:
                a = unit(tensor(p) @ tensor(xy))
                edits.extend([*vs[key(p)], a, unit(a + 0.75 * tensor(rad))])
            y = dw.single(r, 80 * torch.stack(edits))[0]
            row.update(
                base=y[0].tolist(),
                methods=["path1", "pathglobal", "reuse", "end1", "priorXY", "priorR"],
                y=y[1:].reshape(-1, 6, 6).tolist(),
                env=f.environment(start),
            )
            yield row


@app.local_entrypoint()
def confirm():
    save_run(
        "confirm",
        confirm_gpu.remote_gen(
            confirm_bank(), ad.tables(), rc.plane()["h"], rc.vectors()["h"]["jac"]
        ),
    )
