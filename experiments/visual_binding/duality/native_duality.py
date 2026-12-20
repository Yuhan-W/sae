"""Natural spatial query pairing and target-relative causal tests."""

import json
from time import perf_counter
import modal
import numpy as np
from experiments.visual_binding.duality import radial_control as rc
from experiments.visual_binding.duality.radial_control import dw, ad, f, tensor, unit

app = modal.App("binding-natural-duality")
OUT = rc.OUT.parent / "native-duality"
CACHE = rc.CACHE.parent / "native-duality"
SEED = 2026121901
ANCHORS = np.array([(x, y) for y in range(-4, 5, 2) for x in range(-4, 5, 2)])
POINTS, INDEX = np.unique(
    (ANCHORS[:, None] + dw.D).reshape(-1, 2), axis=0, return_inverse=True
)
INDEX = INDEX.reshape(-1, 4)
SHAPES = ["triangle", "circle", "square", "star"]


def assignments():
    ids = {}
    for i in range(600, 3000):
        o = f.receiver_scene(i, dw.SEED)[1][0]
        ids.setdefault((str(o["shape"]), o["color"]), i)
    return [ids[s, c] for s in SHAPES for c in f.COLORS_LIST]


def basis():
    u = np.vstack([rc.plane()["q"], rc.vectors()["q"]["radial"]]).astype(float)
    cov = np.mean(
        [
            np.load(CACHE.parent / f"balanced-key-fields/channels{i}.npz")["channel"]
            for i in range(2)
        ],
        0,
    )
    z = rc.rot(u.reshape(3, 48, 7, 128)) @ cov
    c, s = ad.tables().astype(float)
    w = (z * c - np.concatenate([-z[..., 64:], z[..., :64]], -1) * s).reshape(3, -1)
    return u, np.linalg.solve(w @ u.T, w), cov


def probe(exp, w):
    """Fixed frozen downstream readout under identity skip transport."""
    import torch

    blocks = exp.backend.model.model.language_model.layers
    return sum(
        (
            tensor(w).reshape(3, 12, -1)[:, l - 16]
            @ blocks[l].self_attn.q_proj.weight.float()
        )
        * blocks[l].input_layernorm.weight.float()
        for l in range(22, 28)
    )


def observe(r, t, read):
    import torch

    trace = []

    def save(m, args, out):
        trace.append(out[0][:, r.end :].clone())

    hooks, keys, _ = ad.watch(r, t)
    hooks.extend(b.register_forward_hook(save) for b in r.blocks)
    try:
        y, st = r.run(record={("q", l) for l in range(16, 28)})
    finally:
        for h in hooks:
            h.remove()
    h = torch.stack(trace, 1).float()
    coeff = (h @ read.T) / (h.square().mean(-1, keepdim=True) + 1e-6).sqrt()
    q = torch.stack([st["q", l][:, -1] for l in range(16, 28)], 1).flatten(1).float()
    k = torch.cat(keys)[:, :, r.start : r.end].float() / 128**0.5
    return q, k, coeff, y[0], h[:, 21, -1]


@app.function(**f.opts)
def movement_gpu(ids, t, w):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    exp.backend.model.requires_grad_(False)
    read = probe(exp, w)
    tab = tensor(t)
    for i in ids:
        rows = []
        for x, y in POINTS:
            im, ps, mask = dw.image(i, x, y, 1)
            r = exp.runner(im, ps)
            q, k, tr, logits, _ = observe(r, tab, read)
            rows.append((q[0], tensor(mask) @ k, tr[0], logits[0]))
        yield i, [torch.stack(a).cpu().numpy() for a in zip(*rows)], r.inputs_base[
            "input_ids"
        ][0, r.end :].tolist(), f.environment(start)


@app.local_entrypoint()
def movement():
    CACHE.mkdir(exist_ok=True, parents=True)
    ids = [i for i in assignments() if not (CACHE / f"move{i}.npz").exists()]
    for i, arr, tokens, env in movement_gpu.remote_gen(ids, ad.tables(), basis()[1]):
        np.savez_compressed(
            CACHE / f"move{i}.npz",
            **dict(zip(["q", "k", "trace", "y"], arr)),
            tokens=tokens,
            env=json.dumps(env),
        )
        print(i, env, flush=True)


def grid(i):
    # Within each quadrant every slot sees each shape three times and each color twice.
    slots, _, bg = f.receiver_scene(i, SEED)
    j = i // 4
    rng = np.random.default_rng([SEED, i % 4])
    s = rng.permutation(SHAPES)
    c = rng.permutation(f.COLORS_LIST)
    a = rng.permutation(4)
    b = rng.permutation(6)[:4]
    shift = rng.permutation(12)[j]
    obj = [
        dict(shape=str(s[(j + x) % 4]), color=str(c[(shift + y) % 6]))
        for x, y in zip(a, b)
    ]
    im, m = f.render_grid(slots, obj, bg)
    return (
        im,
        f.questions(slots, obj, "shape"),
        m,
        dict(
            slots=slots,
            objects=obj,
            labels=[f.COLORS_LIST.index(o["color"]) for o in obj],
            bg=bg,
        ),
    )


def projectors(u, w, steer, read):
    import torch

    return dict(
        q=(u, w),
        h=(steer, torch.linalg.pinv(steer).T),
        probe=(torch.linalg.pinv(read).T, read),
    )


def ablate(r, base, proj, dq, dh, projectors, seed):
    import torch

    torch.manual_seed(seed)

    def magnitude(z):
        z = proj(z)[:, 6:]
        return (z - z.mean(-1, keepdim=True)).flatten(1).norm(dim=1)

    # Single writes with measured downstream changes, using identical batch sizes.
    def runh(dx):
        y, q = dw.single(r, dx, True)
        change = q.flatten(1) - q[:1].flatten(1)
        return (
            y,
            magnitude(torch.nn.functional.pad(change, (21504, 0))),
            change @ projectors["q"][1][:, 21504:].T,
        )

    ans = {}
    for mode, (u, w) in projectors.items():
        qmode = mode == "q"
        d = dq if qmode else dh
        c = w @ d
        xy = c[:2] @ u[:2]
        rad = c[2] * u[2]
        both = xy + rad
        residual = d - both
        rnd = torch.randn(3, len(d), device="cuda")
        rnd = unit(rnd - (rnd @ w.T) @ u) * both.norm()
        eu = (d @ torch.linalg.pinv(u)) @ u
        edits = dict(
            zero=0 * d,
            xy=-xy,
            radial=-rad,
            both=-both,
            orth=-unit(residual) * both.norm(),
            euclidean=-eu,
            full=-d,
            restore=-d + both,
            reset=-both + xy + rad,
        )
        for n, v in enumerate(rnd):
            edits[f"random{n}"] = v
        dx = torch.stack(list(edits.values()) + list(rnd) + [0 * d])
        if qmode:

            def size(z):
                field = proj(z)
                return (field - field.mean(-1, keepdim=True)).flatten(1).norm(dim=1)

            sizes = size(dx)
            dx[12:15] *= (sizes[3] / sizes[12:15])[:, None]
            y = f.replay(r, base["res", 15][:1], proj(dx))
            sizes = size(dx)
            dc = dx @ w.T
        else:
            for _ in range(2):
                _, sizes, _ = runh(dx)
                dx[12:15] *= (sizes[3] / sizes[12:15].clamp_min(1e-6))[:, None]
            y, sizes, dc = runh(dx)
        names = list(edits) + [f"field{n}" for n in range(3)] + ["copy"]
        torch.testing.assert_close(y[0], y[8], rtol=0, atol=0)
        ans[mode] = dict(
            names=names,
            y=y.tolist(),
            size=sizes.tolist(),
            norm=dx.norm(dim=1).tolist(),
            c=c.tolist(),
            change=dc.tolist(),
        )
    return ans


@app.function(**f.opts)
def prompts_gpu(u, w, steer, t):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    exp.backend.model.requires_grad_(False)
    read = probe(exp, w)
    projs = projectors(tensor(u), tensor(w), tensor(steer), read)
    for i in range(48):
        im, ps, m, row = grid(i)
        r = exp.runner(im, ps)
        q, k, tr, y, h = observe(r, tensor(t), read)
        tokens = r.inputs_base["input_ids"][:, r.end :]
        row["tokens"] = exp.backend.processor.tokenizer.convert_ids_to_tokens(
            tokens[0].tolist()
        )
        word = int((tokens != tokens[:1]).any(0).nonzero().item())
        assert word == 5 and len(row["tokens"]) == 17
        row["word"] = word
        row["edits"] = []
        for j in range(1, 4):
            rr, st, ref, proj = rc.prepare(exp, im, [ps[j]])
            outcomes = ablate(
                rr, st, proj, q[j] - q[0], h[j] - h[0], projs, SEED + 4 * i + j
            )
            for rec in outcomes.values():
                assert rec["y"][0] == ref.tolist()
            row["edits"].append(outcomes)
        row["env"] = f.environment(start)
        masks = tensor(m)
        keys = (masks / masks.sum(1, keepdim=True)) @ k
        yield i, row, [a.cpu().numpy() for a in (q, keys, tr, y, h, read)]


@app.local_entrypoint()
def prompts():
    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    u, w, _ = basis()
    steer = np.vstack((rc.plane()["h"], rc.vectors()["h"]["jac"]))
    for i, row, arrays in prompts_gpu.remote_gen(u, w, steer, ad.tables()):
        np.savez_compressed(
            CACHE / f"grid{i}.npz",
            **dict(zip(["q", "k", "trace", "y", "h", "read"], arrays)),
        )
        (CACHE / f"grid{i}.json").write_text(json.dumps(row))
        print(i, row["env"], flush=True)


SITES = [(15, 5), (19, 6), (18, 16), (21, 16)]


@app.function(**f.opts)
def check_gpu(w):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(SEED))
    exp.backend.model.requires_grad_(False)
    read = probe(exp, w)
    right = torch.linalg.pinv(read)
    for i in range(48):
        im, ps, m, row = grid(i)
        r = exp.runner(im, ps)
        y, st = r.run(
            record={("res", l) for l, _ in SITES} | {("q", l) for l in range(16, 28)}
        )

        def late(states):
            z = (
                torch.stack([states["q", l][:, -1] for l in range(22, 28)], 1)
                .flatten(1)
                .float()
            )
            return z @ tensor(w)[:, 21504:].T

        native = late(st)
        scores = []
        co = []
        for l, t in SITES:
            h = st["res", l][:, r.end + t].float()
            d = h - h[:1]
            part = (d @ read.T) @ right.T
            ortho = unit(d - part) * part.norm(dim=-1, keepdim=True)
            edits = [
                [],
                *[
                    [
                        (
                            "res",
                            l,
                            slice(r.end + t, r.end + t + 1),
                            (h - x).to(torch.bfloat16)[:, None],
                            None,
                        )
                    ]
                    for x in (part, ortho, d, d - part)
                ],
            ]
            yt, s = r.run(edits=edits, record={("q", a) for a in range(22, 28)})
            scores.append(yt.numpy())
            co.append(late(s).reshape(5, 4, 3).cpu().numpy())
        yield i, y[0].numpy(), native.cpu().numpy(), np.stack(scores), np.stack(
            co
        ), f.environment(start)


@app.local_entrypoint()
def check():
    OUT.mkdir(exist_ok=True, parents=True)
    rows = []
    for i, *arr, env in check_gpu.remote_gen(basis()[1]):
        rows.append(arr)
        print(i, env, flush=True)
    np.savez_compressed(
        OUT / "checks.npz",
        **dict(zip(["base", "late", "y", "coeff"], map(np.stack, zip(*rows)))),
        env=json.dumps(env),
    )
