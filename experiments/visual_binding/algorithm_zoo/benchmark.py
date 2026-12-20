"""Fixed controls on observed forwards, with no training or answer-based tuning."""

from pathlib import Path
import math, json
import numpy as np
import torch
from .model import (
    Binding,
    scenes,
    analytic,
    P,
    KEY,
    CENTER,
    SITES,
    N,
    LENGTH,
    A,
    DT,
    ROUTES,
    MIX,
    BETA,
)

OUT = Path(__file__).resolve().parents[1] / "results" / "algorithm-zoo"
SEEDS = [2026122101, 2026122102, 2026122103]
CORNERS = torch.tensor([10, 16, 64, 70])
AXES = torch.tensor([37, 43, 13, 67])
INNER = torch.arange(81).reshape(9, 9)[1:-1, 1:-1].flatten()


def positions(seed, count=128):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(count, SITES, generator=g).argsort(1)[:, :N].contiguous()


def corner_positions(seed, count=64):
    g = torch.Generator().manual_seed(seed)
    extra = AXES[torch.randint(4, (count, 1), generator=g)]
    return torch.cat([torch.tensor([CENTER, *CORNERS]).expand(count, -1), extra], 1)


def measure(y, label):
    margin = y.gather(-1, label[..., None]).squeeze(-1) - y.masked_fill(
        torch.nn.functional.one_hot(label, N).bool(), -torch.inf
    ).amax(-1)
    return dict(
        n=margin.numel(),
        correct=int((margin > 1e-10).sum()),
        ties=int((margin.abs() <= 1e-10).sum()),
        margin=float(margin.mean()),
        min_margin=float(margin.min()),
    )


def centered(x):
    return x - x.mean(-1, keepdim=True)


def rank(x):
    s = torch.linalg.svdvals(x)
    return (
        int((s > 1e-8 * s[0]).sum()),
        int((s.square().cumsum(0) < 0.9 * s.square().sum()).sum()) + 1,
    )


def sites(model):
    # 16 disjoint sets of five distractors exhaust all 80 other sites per target.
    rows = torch.arange(SITES)[:, None]
    shifts = torch.arange(1, SITES).reshape(16, 5)
    bank = []
    for i, t in enumerate(shifts):
        p = torch.cat([rows, (rows + t) % SITES], 1)
        x, lab, _ = scenes(p, 3100 + i)
        y, _, z = model(x)
        assert measure(y, lab)["correct"] == len(lab) * N
        bank.append(z["q"][:, 0])
    return torch.stack(bank).mean(0)


def sec(x):
    return torch.stack([(x[INNER + step] - x[INNER - step]) / 2 for step in (1, 9)], 1)


def geometry(k, q):
    f = k / math.sqrt(LENGTH)
    s = centered(q @ f.T)
    s = s - s.mean(0)
    dq, dk = sec(q), sec(f)
    g = dq[:, None] @ dk[None].mT
    ev = torch.linalg.eigvalsh((g + g.mT) / 2)
    d = torch.cdist(P[INNER], P[INNER])
    bins = [(0, 0), (0.1, 2), (2.01, 4), (4.01, 6), (6.01, 9)]
    dist = []
    for lo, hi in bins:
        mask = (d >= lo) & (d <= hi)
        a = g[mask]
        dist.append(
            dict(
                count=len(a),
                gain=float(a.diagonal(dim1=-2, dim2=-1).mean()),
                positive=float((ev[mask][:, 0] > 1e-9).double().mean()),
            )
        )
    # Learn XY from only the four natural cardinal contrasts.
    axes = (q[AXES[1::2]] - q[AXES[::2]]) / 6
    pred = q[CENTER] + P @ axes
    natural = centered(q @ f.T)
    errors = centered((pred - q) @ f.T)
    held = torch.ones(SITES, dtype=torch.bool)
    held[torch.tensor([CENTER, *AXES])] = False
    dtrue = natural[held] - natural[CENTER]
    proj = P @ torch.linalg.pinv(P)
    return (
        dict(
            score_rank=rank(s),
            q_rank=rank(q - q.mean(0)),
            key_rank=rank(k - k.mean(0)),
            distance=dist,
            cardinal_relative_error=float(errors[held].norm() / dtrue.norm()),
            natural_xy_share=float((s @ proj).square().sum() / s.square().sum()),
            natural_composed_global_peaks=int(
                (centered(pred @ f.T)[CORNERS].argmax(1) == CORNERS).sum()
            ),
        ),
        s,
        g,
    )


def directions(k, train=None):
    # Minimum norm commands for two ramps and a radial field on the whole lattice.
    f = (k - k.mean(0)) / math.sqrt(LENGTH)
    desired = torch.cat([2 * P, -P.square().sum(-1, keepdim=True)], 1) * BETA
    if train is not None:
        f = f[train] - f[train].mean(0)
        desired = desired[train]
    desired = desired - desired.mean(0)
    u = torch.linalg.pinv(f, rtol=1e-10) @ desired
    return u, float((f @ u - desired).norm() / desired.norm())


def branch_edits(model, x, label, q):
    out = {}
    for name, sl in ROUTES.items():
        part = torch.zeros_like(q)
        part[..., sl] = q[..., sl]
        for condition, r in [("delete", q - part), ("only", part)]:
            y = model(x, r)[0]
            out[name + "_" + condition] = measure(y, label)
    return out


def random_run(name, model, seed, u):
    p = positions(seed)
    x, label, order = scenes(p, seed + 100)
    y, _, z = model(x)
    q = z["q"]
    true = analytic(name, p, order)
    torch.testing.assert_close(z["score"], true, atol=1e-10, rtol=1e-12)
    site_color = (
        order[:, :, None] == p[:, None, :]
    ).double() @ torch.nn.functional.one_hot(label, N).double()
    expected = true.softmax(-1) @ site_color
    torch.testing.assert_close(y, expected, atol=1e-11, rtol=1e-11)
    # Permute the two memories again without changing labels.
    xx, _, _ = scenes(p, seed + 100)
    yy = model((xx[0], xx[1].flip(1), xx[2].roll(2, 1)))[0]
    torch.testing.assert_close(y, yy)
    rep = P[p] @ u[:, :2].T + u[:, 2]
    return dict(
        natural=measure(y, label),
        replacement=measure(model(x, rep)[0], label),
        controls=branch_edits(model, x, label, q),
        max_error=float((z["score"] - true).abs().max()),
    )


def corner_run(model, seed, u, qmean, held):
    p = corner_positions(seed)
    x, lab, _ = scenes(p, seed + 200)
    _, _, z = model(x)
    q = z["q"]
    dest = lab[:, 1:5]

    # Score on the center prompt, or on the four real target prompts.
    def evaluate(v, center=False):
        prompts = x[0][:, :1].expand(-1, 4, -1) if center else x[0][:, 1:5]
        return measure(model((prompts, *x[1:]), v)[0], dest)

    base = q[:, :1].expand(-1, 4, -1)
    a = q[:, 1:5]
    diff = a - base
    xy = u[:, :2]
    # Functional projection onto the two ramps in the 81-site score metric.
    f = centered((model.read.k.weight[:, A] @ KEY.T)) / math.sqrt(LENGTH)
    projection = (diff @ f @ torch.linalg.pinv(xy.T @ f)) @ xy.T
    eu = diff @ xy @ torch.linalg.pinv(xy)
    axes = (qmean[AXES[1::2]] - qmean[AXES[::2]]) / 6
    cmd = P[CORNERS] @ xy.T
    composed = P[CORNERS] @ axes

    def equalize(e):
        return e / e.norm(dim=-1, keepdim=True) * diff.norm(dim=-1, keepdim=True)

    keep = torch.zeros(LENGTH, dtype=DT)
    keep[:2] = 1
    remove_block = a.clone()
    remove_block[..., :3] = 0
    zero_slope = a.clone()
    zero_slope[..., :2] = 0
    out = dict(
        delete_coordinate=evaluate(remove_block),
        zero_slope=evaluate(zero_slope),
        held_add=evaluate(base + P[CORNERS] @ held[:, :2].T, True),
        exact_xy_remove=evaluate(a - diff * keep),
        exact_xy_only=evaluate(base + diff * keep, True),
        natural=evaluate(a),
        k_add=evaluate(base + cmd, True),
        k_natural_budget=evaluate(base + equalize(cmd), True),
        cardinal_add=evaluate(base + composed, True),
        remove=evaluate(a - projection),
        restore=evaluate(base + projection, True),
        eu_remove=evaluate(a - eu),
        eu_restore=evaluate(base + eu, True),
        full_remove=evaluate(base),
        edit_norm=float(cmd.norm(dim=-1).mean()),
        natural_norm=float(diff.norm(dim=-1).mean()),
        projected_norm=float(projection.norm(dim=-1).mean()),
    )
    return out


def aggregate(rows):
    a = rows[0]
    if isinstance(a, dict):
        return {
            k: (
                min(r[k] for r in rows)
                if k == "min_margin"
                else aggregate([r[k] for r in rows])
            )
            for k in a
        }
    if isinstance(a, int):
        return sum(rows)
    return float(np.mean(rows))


def frame_checks(k, q, held):
    f = k / math.sqrt(LENGTH)
    frame = torch.linalg.pinv(sec(f), rtol=1e-10)
    assert torch.allclose(
        sec(f) @ frame, torch.eye(2, dtype=DT).expand(49, -1, -1), atol=1e-8
    )

    def fetch(i):
        return frame[(INNER == i).nonzero().item()]

    def integral(i, steps):
        z = torch.zeros(LENGTH, dtype=DT)
        for step in steps:
            z += (fetch(i) + fetch(i + step)) / 2 @ (P[i + step] - P[i])
            i += step
        return z

    def cos(x, y):
        return float(torch.nn.functional.cosine_similarity(x, y, dim=0))

    results = []
    for end in CORNERS:
        x, y = map(int, P[end] / 3)
        straight = integral(CENTER, [x + 9 * y] * 3)
        elbow = integral(CENTER, [x] * 3 + [9 * y] * 3)
        delta = q[end] - q[CENTER]
        results.append(
            [
                cos(straight, delta),
                cos(straight, elbow),
                cos(fetch(end) @ P[end], delta),
            ]
        )
    ramp = f @ held[:, :2]
    unseen = (P != 0).all(-1)
    relative = (ramp[unseen] - 2 * BETA * P[unseen]).norm() / (
        2 * BETA * P[unseen]
    ).norm()
    return dict(
        held_ramp_error=float(relative), path_cos=np.mean(results, axis=0).tolist()
    )


def occupancy(k):
    # Same address vectors under 81 cyclic translations of a six-site layout.
    idx = (torch.arange(SITES)[:, None] + torch.tensor([0, 1, 10, 20, 35, 65])) % SITES
    mask = torch.zeros(SITES, SITES, dtype=DT).scatter_(1, idx, 1)
    fields = mask[:, :, None] * k[None]
    fields = fields - fields.mean(1, keepdim=True)
    return float(fields.mean(0).square().sum() / fields.square().sum((1, 2)).mean())


def sweep():
    # Change only the natural write, keeping all downstream matrices fixed.
    p = corner_positions(SEEDS[0])
    x, label, _ = scenes(p, SEEDS[0] + 200)
    result = []
    for w in [0, 0.001, 0.003, 0.01, 0.03, 0.1, 1 / 3, 0.5, 1]:
        model = Binding("hybrid")
        model.select.o.weight.copy_(
            sum(
                v * Binding(n).select.o.weight
                for n, v in zip(
                    ["coordinate", "fourier", "id"], [w, (1 - w) / 2, (1 - w) / 2]
                )
            )
        )
        y, _, z = model(x)
        u, _ = directions(KEY)
        q = sites(model)
        cr = corner_run(model, SEEDS[0], u, q, directions(KEY, (P == 0).any(-1))[0])
        controls = branch_edits(model, x, label, z["q"])
        geom = geometry(KEY, q)[0]
        result.append(
            dict(
                w=w,
                xy_share=geom["natural_xy_share"],
                natural=measure(y, label),
                delete=controls["xy_delete"],
                corners=cr,
            )
        )
    return result


def run():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEEDS[0])
    summary = {}
    raw = {}
    arrays = {}
    states = {}
    for restricted in (False, True):
        for name in MIX:
            key = ("restricted_" if restricted else "") + name
            m = Binding(name, restricted)
            states[key] = m.state_dict()
            k = KEY @ m.read.k.weight[:, A].T
            u, err = directions(k)
            train = (P == 0).any(-1)
            held, _ = directions(k, train)
            q = sites(m)
            geom, s, g = geometry(k, q)
            geom.update(frame_checks(k, q, held))
            geom["masked_share"] = occupancy(k)
            rows = [random_run(name, m, seed, u) for seed in SEEDS]
            tests = [corner_run(m, seed, u, q, held) for seed in SEEDS]
            raw[key] = dict(random=rows, corners=tests)
            result = dict(
                geometry=geom,
                fit_error=err,
                random=aggregate(rows),
                corners=aggregate(tests),
            )
            result["random"]["max_error"] = max(z["max_error"] for z in rows)
            result["random"]["natural"]["min_margin"] = min(
                z["natural"]["min_margin"] for z in rows
            )
            summary[key] = result
            arrays.update(
                {
                    key + "_" + n: x.numpy()
                    for n, x in dict(k=k, q=q, score=s, g=g, u=u).items()
                }
            )
            print(
                key,
                geom["score_rank"],
                [round(d["gain"], 2) for d in geom["distance"]],
                round(err, 3),
                {
                    n: z["correct"]
                    for n, z in result["corners"].items()
                    if isinstance(z, dict)
                },
            )
    for n in MIX:
        np.testing.assert_allclose(
            arrays[n + "_score"], arrays["restricted_" + n + "_score"], atol=1e-9
        )
        np.testing.assert_allclose(arrays[n + "_k"], arrays["id_k"])
    torch.save(states, OUT / "weights.pt")
    np.savez_compressed(OUT / "geometry.npz", **arrays)
    for k, v in [("summary", summary), ("runs", raw), ("mixture", sweep())]:
        (OUT / (k + ".json")).write_text(json.dumps(v, indent=2))


if __name__ == "__main__":
    run()
