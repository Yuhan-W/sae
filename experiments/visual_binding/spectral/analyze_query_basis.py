"""RQ2. Spatial score components of archived Q edits at fixed receiver keys."""

import hashlib
import json
import numpy as np
import torch

from experiments.visual_binding.key_fields.analyze_key_geometry import RESULTS
from experiments.visual_binding.steering.competition_audit import ROOT, DEV, TOTAL, SEED

OUT = RESULTS / "2026-12-14-query-basis"
PAIRS = ["radial", "angular", "square"]
EDITS = ["native", "plane", "rank8", "residual", "svd2", "rank4", "band5_8", "random8", "absolute"]
PARTS = ["constant", "linear", "squares", "xy", "higher_axis", "higher_mixed", "object_masks", "rest"]


def load_basis():
    prior = json.loads((RESULTS / "2026-12-14-query-function/metrics.json").read_text())
    hashes = {}

    def get(path, expected):
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert hashes[path.name] == expected
        return torch.tensor(np.load(path), dtype=torch.double)

    plane = get(ROOT.parent / "native-query-translation/axes.npy", prior["manifest"]["source"]["axes.npy"])
    sv = get(ROOT.parent / "query-function/basis.npy", prior["interventions"]["sha256"])[:8]
    p = torch.linalg.qr(plane).Q.T
    s = torch.linalg.qr(sv.T).Q.T
    rng = np.random.default_rng(SEED)
    random = s[:, rng.permutation(s.shape[1])] * torch.tensor(rng.choice([-1.0, 1.0], s.shape[1]))
    return (p, s, random), hashes


def edits(q, r, d, bases):
    p, s, random = bases
    delta = q[d] - q[r]

    def proj(v):
        return (delta @ v.T) @ v

    plane = proj(p)
    rank8 = proj(s)
    noise = proj(random)
    noise = noise * (rank8.norm(dim=1) / noise.norm(dim=1))[:, None]
    return torch.stack(
        [delta, plane, rank8, delta - plane, proj(s[:2]), proj(s[:4]), proj(s[4:]), noise, q[r]], 1
    )


def spatial(masks, reverse=False):
    axis = torch.linspace(-1, 1, 16, dtype=torch.double)
    y, x = (t.flatten() for t in torch.meshgrid(axis, axis, indexing="ij"))
    high = [v**i for i in range(3, 7) for v in (x, y)]
    mixed = [x**i * y ** (n - i) for n in range(3, 7) for i in range(1, n)]
    cols = [torch.ones_like(x), x, y, x * x, y * y, x * y] + (mixed + high if reverse else high + mixed)
    poly = torch.stack(cols, 1).expand(len(masks), -1, -1)
    return torch.cat([poly, masks.transpose(1, 2)], 2)


def decompose(u, a, design, weighted, reverse=False):
    """Batch x heads x patches x edits. Return energies and squared errors to native."""
    m = a.sum(-1, keepdim=True)
    assert ((m > 0) & (m < 1)).all()
    w = a if weighted else torch.ones_like(a) / a.shape[-1]
    root = w.sqrt().unsqueeze(-1)
    if weighted:
        basis, tri = torch.linalg.qr((w / m).sqrt().unsqueeze(-1) * design[:, None])
    else:
        basis, tri = torch.linalg.qr(design[:, None])
    assert tri.diagonal(dim1=-2, dim2=-1).abs().min() > 1e-14
    coeff = basis.mT @ (root * u)
    sizes = [1, 2, 2, 1] + ([14, 8] if reverse else [8, 14]) + [3]

    def parts(c, v):
        e = torch.stack([block.square().sum(-2) for block in c.split(sizes, -2)], -1)
        if reverse:
            e = e[..., [0, 1, 2, 3, 5, 4, 6]]
        total = (w.unsqueeze(-1) * v.square()).sum(-2)
        rest = total - e.sum(-1)
        assert rest.min() > -1e-9
        if weighted:
            e[..., 0] *= 1 - m
            total -= ((w.unsqueeze(-1) * v).sum(-2)) ** 2
        ans = torch.cat([e, rest.clamp_min(0).unsqueeze(-1)], -1)
        torch.testing.assert_close(ans.sum(-1), total, rtol=1e-8, atol=1e-10)
        return ans

    return torch.stack([parts(coeff, u), parts(coeff - coeff[..., :1], u - u[..., :1])], -1)


def group(z, bases):
    meta = json.loads(str(z["meta"]))
    pair = torch.tensor([[3, meta["near"]], [1, 2], [5, 7]])
    r, d = pair.flatten(), pair.flip(1).flatten()
    sl = slice(meta["start"], meta["end"])

    def rotate(t, pos):
        def table(name):
            chunks = torch.from_numpy(z[name])[:, 0, pos].split([16, 24, 24] * 2, -1)
            return torch.cat([c[i % 3] for i, c in enumerate(chunks)], -1).to(t.dtype)

        return t * table("cos") + torch.cat([-t[..., 64:], t[..., :64]], -1) * table("sin")

    q = torch.from_numpy(z["q"]).view(torch.bfloat16).double().flatten(1)
    change = edits(q, r, d, bases)
    k = torch.from_numpy(z["k"]).view(torch.bfloat16)[r, :, sl].reshape(6, 12, 256, 4, 128).transpose(2, 3)
    k = rotate(k, sl).double()
    # Rotate increments in double precision to preserve additivity.
    v = rotate(change.reshape(6, len(EDITS), 12, 4, 7, 128), slice(-1, None))
    u = ((v @ k[:, None].mT) / 128**0.5).reshape(6, len(EDITS), 336, 256).permute(0, 2, 3, 1)
    torch.testing.assert_close(u[..., 1] + u[..., 3], u[..., 0])
    torch.testing.assert_close(u[..., 5] + u[..., 6], u[..., 2])
    native = rotate(q.reshape(8, 12, 4, 7, 128).bfloat16(), slice(-1, None)).double()

    def score(ix):
        return ((native[ix] @ k.mT) / 128**0.5).reshape(6, 336, 256)

    sr = score(r)
    torch.testing.assert_close(
        sr, torch.tensor(z["scores"])[r].double().reshape_as(sr), atol=0.002, rtol=0.0003
    )
    rounded = score(d) - sr
    a = torch.tensor(z["weights"])[r].double().reshape_as(sr)
    masks = torch.tensor(z["masks"])[r].double()
    main = spatial(masks)
    uniform = decompose(u, a, main, False)
    fisher = decompose(u, a, main, True)
    sensitivity = decompose(u[..., :4], a, spatial(masks, True), True, True)

    def fisher_total(x):
        return (a * x.square()).sum(-1) - (a * x).sum(-1) ** 2

    checks = torch.stack([fisher_total(rounded), fisher_total(rounded - u[..., 0])], -1)
    # Keep scores and attention together and randomize their link to the grid.
    rng = torch.Generator().manual_seed(SEED + meta["group"])
    perm = torch.rand(6, 256, generator=rng).argsort(1)
    null = main[torch.arange(6)[:, None], perm]
    shuffled = decompose(u[..., :4], a, null, True)
    uniform_null = decompose(u[..., :4], a, null, False)
    return uniform, fisher, sensitivity, checks, change.square().sum(-1), shuffled, uniform_null


def collect():
    bases, hashes = load_basis()
    prior = json.loads((RESULTS / "2026-12-14-competition-audit/metrics.json").read_text())
    rows = []
    for i in range(DEV, TOTAL):
        path = ROOT / f"group-{i}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == prior["hashes"][path.name]
        with np.load(path) as z:
            rows.append(group(z, bases))
        if i % 6 == 5:
            print("Completed group", i, flush=True)
    cache = ROOT.parent / "query-basis"
    cache.mkdir(exist_ok=True)
    np.savez_compressed(
        cache / "energies.npz",
        **{
            k: torch.stack(v).numpy()
            for k, v in zip(
                ["uniform", "fisher", "reverse", "checks", "qenergy", "shuffle", "uniform_shuffle"],
                zip(*rows),
            )
        },
    )
    return hashes


def metrics(x):
    e, err = x[..., 0], x[..., 1]
    prof = e[:, 1:].sum(1)
    return dict(
        energy=e.tolist(),
        share=(e[:, 1:] / prof[:, None]).tolist(),
        mass_share=(e[:, 0] / e.sum(1)).tolist(),
        profile_recovery=(1 - err[:, 1:].sum(1) / prof[0]).tolist(),
        part_recovery=(1 - err / e[0]).tolist(),
        profile_ratio=(prof / prof[0]).tolist(),
    )


def analyze():
    _, hashes = load_basis()
    prior = json.loads((RESULTS / "2026-12-14-competition-audit/metrics.json").read_text())
    chosen = np.array(prior["heads"]["selection"]["chosen"]).flatten()
    pools = {"all": np.ones(336, bool), "selected": chosen, "without_last": np.arange(336) < 308}
    out = dict(
        seed=SEED,
        hashes=hashes,
        pairs=PAIRS,
        edits=EDITS,
        parts=PARTS,
        groups=list(range(DEV, TOTAL)),
        selected=np.where(chosen)[0].tolist(),
    )
    data = {}
    draws = np.random.default_rng(SEED).multinomial(
        TOTAL - DEV, np.ones(TOTAL - DEV) / (TOTAL - DEV), size=5000
    )
    with np.load(ROOT.parent / "query-basis/energies.npz") as z:
        q = z["qenergy"].reshape(TOTAL - DEV, 3, 2, -1).mean((0, 2))
        out["q_ratio"] = (q / q[:, :1]).tolist()
        checks = z["checks"]
        prior_f = np.load(ROOT.parent / "query-fisher/components.npz")["values"][:, [2, 8, 3], ..., :2].sum(
            -1
        )
        np.testing.assert_allclose(checks[..., 0], prior_f.reshape(checks.shape[:-1]), rtol=0.002, atol=1e-7)
        for method in ["uniform", "fisher", "reverse", "shuffle", "uniform_shuffle"]:
            out[method] = {}
            raw = z[method]
            for pool, mask in pools.items():
                summary = out[method][pool] = {}
                x = raw[:, :, mask].mean(2).reshape(TOTAL - DEV, 3, 2, *raw.shape[3:]).mean(2)
                data[method + "_" + pool] = x
                for i, name in enumerate(PAIRS):
                    row = summary[name] = metrics(x[:, i].mean(0))
                    loss = x[:, i, :, 1:, 1].sum(-1)
                    denom = x[:, i, 0, 1:, 0].sum(-1)
                    improvement = (draws @ (loss[:, 1] - loss[:, 2])) / (draws @ denom)
                    row["rank8_minus_plane_ci"] = np.quantile(improvement, [0.025, 0.975]).tolist()
                    contribution = x[:, i, 1, 1:, 1] - x[:, i, 2, 1:, 1]
                    row["gain_by_part"] = (contribution.sum(0) / denom.sum()).tolist()
                    row["gain_by_part_ci"] = np.quantile(
                        (draws @ contribution) / (draws @ denom)[:, None], [0.025, 0.975], axis=0
                    ).tolist()
                    row["rank8_wins"] = int((loss[:, 1] > loss[:, 2]).sum())
                    c = checks[:, 2 * i : 2 * i + 2, mask].sum((0, 1, 2))
                    row["rotation_relative_error"] = float(c[1] / c[0])
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "metrics.json").write_text(json.dumps(out, allow_nan=False, indent=2) + "\n")
    np.savez_compressed(OUT / "groups.npz", **data)


if __name__ == "__main__":
    torch.set_num_threads(3)
    collect()
    analyze()
