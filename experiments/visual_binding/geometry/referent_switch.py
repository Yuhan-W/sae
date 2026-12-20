"""Hold image keys fixed and switch one referring noun across four questions."""

import json
from time import perf_counter
import modal
import numpy as np
from experiments.visual_binding.geometry.functional_geometry import (
    f,
    nd,
    ad,
    rotate,
    P,
    OUT,
    CACHE,
    app,
)
from experiments.visual_binding.geometry.address_alignment import build

SWITCH_SEED = 2026122401


def layouts():
    rng = np.random.default_rng(SWITCH_SEED)
    for attempt in range(500):
        pool = list(rng.permutation(81)) + list(rng.choice(81, 15, replace=False))
        rows = []
        for j in range(24):
            row = []
            for _ in range(4):
                possible = [
                    i for i in pool if all(np.max(abs(P[i] - P[k])) >= 3 for k in row)
                ]
                if not possible:
                    break
                i = int(rng.choice(possible))
                pool.remove(i)
                row.append(i)
            if len(row) != 4:
                break
            rows.append(P[row])
        if len(rows) == 24:
            return np.array(rows)
    raise ValueError("No separated layout")


def scenes():
    from PIL import Image

    for j, points in enumerate(layouts()):
        _, objects, bg = f.receiver_scene(j, SWITCH_SEED)
        for shift in range(4):
            objs = objects[shift:] + objects[:shift]
            im = Image.new("RGB", (448, 448), bg)
            masks = []
            for (x, y), o in zip(points, objs):
                m = Image.new("L", im.size)
                m.paste(
                    f.object_mask(o["shape"], 0, 448, 0.047),
                    (112 + int(28 * x), int(28 * y)),
                )
                im.paste(f.COLORS[o["color"]], mask=m)
                masks.append(
                    np.asarray(m).reshape(16, 28, 16, 28).sum((1, 3)).ravel() > 0
                )
            yield im, f.questions(points, objs, "shape"), np.array(masks), points, objs
    for i in range(48):
        im, ps, m, row = nd.grid(i)
        yield im, ps, m, np.round(np.array(row["slots"]) * 448 / 3) / 28, row["objects"]


@app.function(**{**f.opts, "gpu": "H100", "memory": 49152})
def collect_switch(t):
    import torch

    start = perf_counter()
    backend, audit = build("trained")
    blocks = backend.model.model.language_model.layers
    proc = backend.processor
    ids = [a[0] for a in backend.candidate_ids(list(f.COLORS_LIST))]
    cache = {}

    def tables(m, args, kw):
        cache["rot"] = [
            torch.cat(
                [v[i % 3] for i, v in enumerate(a.split([16, 24, 24] * 2, -1))], -1
            )
            for a in kw["position_embeddings"]
        ]

    def key(m, args, y):
        cache["k"].append(
            rotate(
                y.reshape(4, -1, 4, 128).transpose(1, 2),
                [a[:, None] for a in cache["rot"]],
            )
        )

    def query(m, args, y):
        cache["q"].append(
            rotate(
                y[:, -1].reshape(4, 4, 7, 128),
                [a[:, None, None, -1] for a in cache["rot"]],
            )
        )

    hooks = [blocks[16].self_attn.register_forward_pre_hook(tables, with_kwargs=True)]
    for b in blocks[16:]:
        hooks.extend(
            [
                b.self_attn.k_proj.register_forward_hook(key),
                b.self_attn.q_proj.register_forward_hook(query),
            ]
        )
    rows = []
    with torch.inference_mode():
        for i, (im, ps, m, p, objs) in enumerate(scenes()):
            text = [
                proc.apply_chat_template(
                    [
                        dict(
                            role="user",
                            content=[dict(type="image"), dict(type="text", text=s)],
                        )
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for s in ps
            ]
            inp = proc(
                text=text, images=[im] * 4, padding=True, return_tensors="pt"
            ).to("cuda")
            tokens = inp["input_ids"]
            assert inp["attention_mask"].all()
            assert (tokens != tokens[:1]).any(0).nonzero().flatten().tolist() == [
                tokens.shape[1] - 12
            ]
            assert [proc.tokenizer.decode(x[-12:-11]).strip() for x in tokens] == [
                o["shape"] for o in objs
            ]
            vis = tokens == backend.model.config.image_token_id
            first = int(vis[0].nonzero()[0])
            assert vis[:, first : first + 256].all() and vis.sum() == 1024
            cache.update(q=[], k=[])
            y = backend.forward(inp, logit_start=-1)[0][:, -1, ids].float()
            torch.testing.assert_close(
                torch.stack([a[:, -1] for a in cache["rot"]], 1).float(),
                nd.tensor(t)[None].expand(4, -1, -1),
                rtol=0,
                atol=0,
            )
            k = torch.cat(cache["k"], 1)
            q = torch.cat(cache["q"], 1)
            visual = k[:, :, first : first + 256]
            assert torch.equal(visual, visual[:1].expand_as(visual))
            scores = q.float() @ k.float().mT / 128**0.5
            text_lse = torch.cat(
                [scores[..., :first], scores[..., first + 256 :]], -1
            ).logsumexp(-1)
            mass = scores.softmax(-1)[..., first : first + 256].sum(-1)
            assert q.dtype == k.dtype == torch.bfloat16
            rows.append(
                dict(
                    q=q.view(torch.int16).cpu().numpy(),
                    k=visual[0].contiguous().view(torch.int16).cpu().numpy(),
                    mass=mass.cpu().numpy(),
                    text_lse=text_lse.cpu().numpy(),
                    tokens=tokens.cpu().numpy(),
                    logits=y.cpu().numpy(),
                    labels=[f.COLORS_LIST.index(o["color"]) for o in objs],
                    masks=m,
                    points=p,
                )
            )
            if i % 16 == 0:
                print(i, f.environment(start), flush=True)
    for h in hooks:
        h.remove()
    return {n: np.stack([r[n] for r in rows]) for n in rows[0]}, dict(
        env=f.environment(start),
        revision=f.model_args(nd.SEED).revision,
        seed=SWITCH_SEED,
        audit=audit,
    )


@app.local_entrypoint()
def switch():
    data, meta = collect_switch.remote(ad.tables())
    np.savez(CACHE / "switch.npz", **data, meta=json.dumps(meta))
    print(meta)


def analyze():
    import torch
    from experiments.visual_binding.geometry.matched_qk import phi, FIT, interval

    torch.set_num_threads(4)
    t = torch.as_tensor

    def unpack(v):
        return torch.from_numpy(v).view(torch.bfloat16).float()

    def features(x):
        u = np.c_[P, P**2]
        return t(
            (np.concatenate((x, x**2), axis=-1) - u.mean(0)) / u.std(0),
            dtype=torch.float32,
        )

    def center(x):
        return x - x.mean(-1, keepdim=True)

    def field(q, k):
        return torch.einsum("aghc,grc->aghr", q, k).reshape(len(q), 336, -1)

    def estimate(v):
        return torch.einsum("pi,np...->ni...", t(phi).float() / 81, v)

    z = np.load(CACHE / "switch.npz")
    ref = np.load(CACHE / "paired-trained.npz")
    meta = json.loads(str(z["meta"]))
    assert meta["revision"] == json.loads(str(ref["meta"]))["revision"]
    bqs = estimate(unpack(ref["q"][FIT]))
    bks = estimate(t(ref["object_k"][FIT]))
    # Average the per-donor 4 x 4 matrices, retaining the original GQA pairing.
    M = torch.einsum("nighd,njgd->ghij", bqs, bks).reshape(336, 4, 4) / len(FIT)
    bq = bqs.mean(0)
    q = unpack(z["q"])
    ks = t(z["k"])
    mass = t(z["mass"]).reshape(144, 4, 336)
    text = t(z["text_lse"]).reshape_as(mass)
    points = features(z["points"])
    # In-domain comparison. Exclude all permutations of each evaluated layout.
    dx = points - points.mean(1, keepdim=True)
    dq = q - q.mean(1, keepdim=True)
    src, dst = torch.where(~torch.eye(4, dtype=torch.bool))
    donor_masks = t(ref["mask"][FIT].mean(0))
    cv = {}
    controls = {}

    # Calibrate the original basis on other layouts using Q differences alone.
    def calibrate(x, y):
        base = bq.flatten(1).double()
        X = x.double()
        Y = y.flatten(1).double()
        scale = (X.T @ Y * base).sum(1) / ((X**2).sum(0) * (base**2).sum(1))
        gain = (X.T @ Y * base).sum() / torch.trace(X.T @ X @ base @ base.T)
        return dict(
            gain=gain.float() * bq,
            scales=scale.float()[:, None, None, None] * bq,
            same_xy=torch.einsum("in,nghd->ighd", torch.linalg.pinv(x[:, :2]), y),
        ), [gain.item(), *scale.tolist()]

    scales = []
    controls[24], g = calibrate(dx[:96].flatten(0, 1), dq[:96].flatten(0, 1))
    for l in range(24):
        use = torch.arange(96) // 4 != l
        X = dx[:96][use].flatten(0, 1)
        Y = dq[:96][use].flatten(0, 1)
        controls[l], s = calibrate(X, Y)
        scales.append(s)
        cv[l] = torch.einsum("in,nghd->ighd", torch.linalg.pinv(X), Y)
    grid_basis = torch.einsum(
        "in,nghd->ighd", torch.linalg.pinv(dx[:96].flatten(0, 1)), dq[:96].flatten(0, 1)
    )

    def compare(a, b):
        # Per-head SSE and baseline, summed over all source-target pairs and sites.
        return torch.stack(
            [(a - b).square().sum((0, 2)), b.square().sum((0, 2))]
        ).double()

    acc = {}

    def record(key, x, y):
        acc.setdefault(key, []).append(compare(x, y).numpy())

    def delta(x):
        return x[dst] - x[src]

    def prob(x, nonvisual):
        m = torch.sigmoid(x.logsumexp(-1) - nonvisual)
        return x.softmax(-1), m

    for i in range(len(q)):
        k = unpack(ks[i].numpy()) / 128**0.5
        S = field(q[i], k)
        T = text[i]
        A, L = prob(S, T)
        torch.testing.assert_close(L, mass[i], rtol=1.0e-3, atol=3.0e-5)
        W = A * L[..., None]
        ds = delta(S)
        d = dx[i]
        # Direction fields of the moving-object Q basis on the unchanged image.
        B = field(bq, k)

        def apply(x, b):
            return torch.einsum("pi,ihr->phr", x, b)

        trained = field(cv[i // 4] if i < 96 else grid_basis, k)
        pred = {
            "xy": apply(d[:, :2], B[:2]),
            "four": apply(d, B),
            "samefit": apply(d, trained),
            "swap": apply(d[:, [1, 0, 3, 2]], B),
            "full": S,
        }
        for n, b in controls[min(i // 4, 24)].items():
            pred[n] = apply(d[:, : len(b)], field(b, k))
        # Diagnostic only. Use the observed target score to fit the best common
        # coefficient vector, then the best independent coefficients per head.
        G = center(B).double().permute(1, 2, 0)
        Y = center(S - S.mean(0, keepdim=True)).double().permute(1, 2, 0)
        gram = G.mT @ G
        rhs = G.mT @ Y
        fit = torch.linalg.pinv(gram.sum(0)) @ rhs.sum(0)
        fit2 = torch.linalg.pinv(gram.sum(0)[:2, :2]) @ rhs.sum(0)[:2]
        pred["oracle_xy"] = apply(fit2.T.float(), B[:2])
        pred["oracle_shared"] = apply(fit.T.float(), B)
        pred["oracle_heads"] = torch.einsum(
            "hij,ihr->jhr", (torch.linalg.pinv(gram) @ rhs).float(), B
        )
        for name, v in pred.items():
            inc = delta(v)
            new = S[src] + inc
            a, m = prob(new, T[src])
            record(name + "/score", center(inc), center(ds))
            record(name + "/conditional", a - A[src], delta(A))
            record(
                name + "/weighted",
                (a - A[src]) * L[dst, :, None],
                delta(A) * L[dst, :, None],
            )
            record(name + "/mass", (m - L[src])[..., None], delta(L)[..., None])
            record(name + "/raw_fixed_mass", (a - A[src]) * L[src, :, None], delta(W))
            record(name + "/raw_true_mass", a * L[dst, :, None] - W[src], delta(W))
            record(name + "/raw", a * m[..., None] - W[src], delta(W))
            record(
                name + "/pooled",
                (a - A[src]).mean(1, keepdim=True),
                delta(A).mean(1, keepdim=True),
            )
            record(
                name + "/raw_pooled",
                (a * m[..., None] - W[src]).mean(1, keepdim=True),
                delta(W).mean(1, keepdim=True),
            )
            record(
                name + "/sampled",
                center(inc @ donor_masks.T),
                center(ds @ donor_masks.T),
            )
        for name, u in [
            ("diag2", torch.diag_embed(M.diagonal(dim1=1, dim2=2) * t([1, 1, 0, 0]))),
            ("diag4", torch.diag_embed(M.diagonal(dim1=1, dim2=2))),
            ("matrix", M),
        ]:
            predicted = torch.einsum("pi,hij,rj->phr", d, u, t(phi).float())
            record(name + "/sampled", delta(predicted), center(ds @ donor_masks.T))
        if i % 24 == 0:
            print(i, flush=True)
    out = {"meta": meta, "fit": FIT.tolist(), "points": z["points"].tolist()}
    out.update(gains=scales, legacy_gain=g)
    hit = z["logits"].argmax(-1) == z["labels"]
    for group, sl, rep in [
        ("matched", slice(0, 96), 4),
        ("legacy", slice(96, None), 1),
    ]:
        vals = {}
        for n, a in acc.items():
            u, v = np.stack(a)[sl].transpose(1, 0, 2)
            score = 1 - u.sum(1) / v.sum(1)
            head = 1 - u.sum(0) / v.sum(0)
            vals[n] = dict(
                score=interval(score.reshape(-1, rep).mean(1)),
                per_image=score,
                median_head=np.median(head),
                per_head=head,
            )
        for metric in [
            "score",
            "conditional",
            "weighted",
            "raw",
            "mass",
            "pooled",
            "sampled",
        ]:
            diff = (
                vals["four/" + metric]["per_image"] - vals["xy/" + metric]["per_image"]
            )
            vals["four_minus_xy/" + metric] = interval(diff.reshape(-1, rep).mean(1))
        assert abs(vals["full/conditional"]["score"][0] - 1) < 1e-7
        assert abs(vals["full/raw_true_mass"]["score"][0] - 1) < 1e-7
        assert np.all(
            vals["oracle_heads/score"]["per_image"]
            >= vals["oracle_shared/score"]["per_image"] - 1e-6
        )
        assert np.all(
            vals["oracle_shared/score"]["per_image"]
            >= vals["oracle_xy/score"]["per_image"] - 1e-6
        )
        assert np.all(
            vals["oracle_shared/score"]["per_image"]
            >= vals["four/score"]["per_image"] - 1e-6
        )
        out[group] = dict(hits=int(hit[sl].sum()), metrics=vals)
        print(group, hit[sl].sum())
        for n in [
            "xy",
            "four",
            "gain",
            "scales",
            "same_xy",
            "samefit",
            "swap",
            "oracle_xy",
            "oracle_shared",
            "oracle_heads",
            "full",
            "diag2",
            "diag4",
            "matrix",
        ]:
            print(
                n,
                np.round(
                    [
                        vals[n + "/" + k]["score"][0]
                        for k in [
                            "score",
                            "conditional",
                            "weighted",
                            "raw",
                            "mass",
                            "pooled",
                            "raw_pooled",
                            "sampled",
                        ]
                        if n + "/" + k in vals
                    ],
                    4,
                ),
            )
    (OUT / "switch.json").write_text(
        json.dumps(out, default=lambda x: x.tolist(), allow_nan=False)
    )


if __name__ == "__main__":
    analyze()
