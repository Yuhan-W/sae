"""Revisit localization using cached balanced field moments and natural grid contrasts."""

import json
import numpy as np
from experiments.visual_binding.key_fields import shared_key_fields as sk
from experiments.visual_binding.duality import native_duality as nd

OUT = sk.OUT.parent / "shared-key-locality"


def diag(x):
    return np.diagonal(x, axis1=-2, axis2=-1)


def corr(g):
    d = np.sqrt(diag(g))
    return g / d[..., None, :] / d[..., :, None]


def contrast(g):
    return (diag(g)[..., None, :] + diag(g)[..., :, None]) / 2 - g


def fields():
    blocks = [np.load(sk.ROOT / f"block{i}.npz") for i in range(2)]
    for i, b in enumerate(blocks):
        np.testing.assert_array_equal(sk.design(i), b["slots"])
    a, b = [x["mean"] for x in blocks]
    mean = (a + b) / 2
    total = sum(x["second"] for x in blocks) / 2
    shared = mean @ mean.transpose(0, 2, 1)
    cross = a @ b.transpose(0, 2, 1)
    cross = (cross + cross.transpose(0, 2, 1)) / 2
    varying = total - shared
    ratio = diag(shared).sum(1) / diag(total).sum(1)
    np.testing.assert_allclose(
        ratio.mean(),
        json.loads((sk.OUT / "summary.json").read_text())["shared"]["share"],
    )
    coords = np.indices((16, 16)).reshape(2, -1).T
    d2 = ((coords[:, None] - coords) ** 2).sum(-1)
    offsets = np.arange(1, 16)

    def profile(g):
        return np.stack(
            [
                (
                    g[:, d2 == d * d].mean(1)
                    if d < 5
                    else g[
                        :, (d2 == d * d) & ((coords[:, None] == coords).any(-1))
                    ].mean(1)
                )
                for d in offsets
            ],
            1,
        )

    summary = {}
    norms = []
    for k, g in [
        ("shared", shared),
        ("varying", varying),
        ("total", total),
        ("split", cross),
    ]:
        c = corr(g)
        norms.append(c.mean(0))
        y = profile(c)
        frac = profile(contrast(g)) / profile(contrast(total))
        summary[k] = dict(
            correlation=y.mean(0),
            fraction=frac.mean(0),
            neighbor_corr_p10_p90=np.percentile(y[:, 0], [10, 90]),
            neighbor_fraction_by_layer=frac[:, 0].reshape(12, 4).mean(1),
            trace_fraction=(diag(g).sum(1) / diag(total).sum(1)).mean(),
        )
    # Off-diagonal correlation avoids using the diagonal peak of a Gram matrix as evidence of smoothness.
    np.savez_compressed(OUT / "kernels.npz", corr=norms, offset=offsets)
    return summary, mean


def native(mean):
    qs = []
    ks = []
    masks = []
    for i in range(48):
        f = np.load(nd.CACHE / f"grid{i}.npz")
        q = nd.rc.rot(f["q"].reshape(4, 48, 7, 128).mean(2))
        qs.append(q.reshape(4, -1))
        ks.append(f["k"].transpose(2, 0, 1, 3).reshape(4, -1))
        mask = nd.grid(i)[2]
        masks.append(mask / mask.sum(1, keepdims=True))
    q = np.stack(qs)
    k = np.stack(ks)
    ref = np.stack(masks) @ mean.transpose(1, 0, 2).reshape(256, -1)

    def center(x):
        return x - x.mean(1, keepdims=True)

    def score(q, k):
        return q @ k.transpose(0, 2, 1) / 48

    def gap(s):
        return (diag(s) - s.sum(2) / 4) * 4 / 3

    def by_layout(x):
        return np.tile(x.reshape(12, 4, 4, -1).mean(0), (12, 1, 1))

    qc, kc = map(center, [q, k])
    qm, km = map(by_layout, [qc, kc])
    actual = score(qc, kc)
    # Within each quadrant the other eleven assignments use the same four slots.
    swap = score(qc, (12 * km - kc) / 11)
    refscore = score(qc, center(ref))
    terms = [
        score(qm, km),
        score(qm, kc - km),
        score(qc - qm, km),
        score(qc - qm, kc - km),
    ]
    np.testing.assert_allclose(sum(terms), actual, atol=1e-7)
    # Pool natural queries against all old mean-field tokens to check exact peak location.
    field = qc @ mean.transpose(1, 0, 2).reshape(256, -1).T / 48
    inside = (
        np.take_along_axis(np.stack(masks), field.argmax(-1)[..., None], 2)[..., 0] > 0
    )
    np.savez_compressed(
        OUT / "natural.npz",
        actual=actual,
        swap=swap,
        ref=refscore,
        terms=terms,
        field=field,
        masks=masks,
    )
    out = dict(inside=inside.sum(), n=inside.size)
    for name, s in zip(
        ["actual", "swap", "old_mean", "difference", "SS", "SV", "VS", "VV"],
        [actual, swap, refscore, actual - refscore, *terms],
    ):
        out[name] = dict(
            gap=gap(s).mean(),
            per_slot=gap(s).mean(0),
            winner=(s.argmax(2) == np.arange(4)).sum(),
            matrix=s.mean(0),
        )
    return out


def full(mean):
    from experiments.visual_binding.key_fields.grid_key_fields import CACHE

    q = []
    m = []
    ks = []
    for i in range(48):
        saved = np.load(nd.CACHE / f"grid{i}.npz")
        k = np.load(CACHE / f"k{i}.npz")["k"].reshape(48, 256, 128).astype(
            "f"
        ) / np.sqrt(128.0)
        mask = nd.grid(i)[2]
        mask = mask / mask.sum(1, keepdims=True)
        np.testing.assert_allclose(
            mask @ k, saved["k"].reshape(48, 4, 128), atol=3e-6, rtol=1e-6
        )
        ks.append(
            (k - k.mean(1, keepdims=True))
            .transpose(1, 0, 2)
            .reshape(256, -1)
            .astype("f")
        )
        m.append(mask)
        q.append(nd.rc.rot(saved["q"].reshape(4, 48, 7, 128).mean(2)).reshape(4, -1))
    q = np.stack(q)
    m = np.stack(m)
    ks = np.stack(ks)
    idx = np.arange(48)
    other = np.array([idx[(idx % 4 == i % 4) & (idx != i)] for i in idx])
    opp = np.array([idx[idx % 4 == (i + 2) % 4] for i in idx])
    grid = np.indices((16, 16)).reshape(2, -1).T
    centers = m @ grid

    def stats(s):
        peak = s.argmax(-1)
        obj = s @ m.transpose(0, 2, 1)
        advantage = (diag(obj) - obj.mean(2)) * 4 / 3
        inside = np.take_along_axis(m, peak[..., None], axis=2)[..., 0] > 0
        return dict(
            n=peak.size,
            inside=inside.sum(),
            by_slot=inside.sum(0),
            mean_gap=advantage.mean(),
            object_hits=(obj.argmax(-1) == np.arange(4)).sum(),
            distance=np.linalg.norm(grid[peak] - centers, axis=-1).mean(),
        )

    store = dict(masks=m)
    out = {}
    for key, z in [("contrast", q - q.mean(1, keepdims=True)), ("raw", q)]:
        s = (z.reshape(-1, 6144).astype("f") @ ks.reshape(-1, 6144).T).reshape(
            48, 4, 48, 256
        ).transpose(0, 2, 1, 3) / 48
        same = s[idx[:, None], other]
        different = s[idx[:, None], opp]
        a = s[idx, idx]
        b = same.mean(1)
        c = different.mean(1)
        d = z @ mean.transpose(1, 0, 2).reshape(256, -1).T / 48
        ids = np.array(
            [[[o["shape"], o["color"]] for o in nd.grid(i)[3]["objects"]] for i in idx]
        )
        change = (ids[:, None] != ids[other]).all(-1)
        assert change.sum(1).min() > 0
        swapped = (same * change[..., None]).sum(1) / change.sum(1)[..., None]
        # Weight the four layouts equally, omitting the current image from its layout.
        pooled = (s.sum(1) - a + b) / 48
        parts = dict(
            gridmean=pooled,
            changed=swapped,
            actual=a,
            same=b,
            opposite=c,
            balanced=d,
            actual_minus_same=a - b,
            same_minus_opposite=b - c,
        )
        out[key] = {name: stats(v) for name, v in parts.items()}
        for name, v in parts.items():
            store[key + "_" + name] = v - v.mean(-1, keepdims=True)
        # Of the two adjacent quadrants, exactly one retains each axial target.
        slots = np.array([nd.grid(i)[3]["slots"] for i in range(48)])
        adjacent = (idx[:, None] - idx[None, :]) % 2 == 1
        for present in [True, False]:
            hits = []
            advantages = []
            for j in [1, 2]:
                matches = (slots[:, None, j] == slots[None, :, j]).all(-1)
                donors = np.where(adjacent & (matches == present))[1].reshape(48, 12)
                scores = s[idx[:, None], donors, j]
                hits.append(np.take_along_axis(m[:, j], scores.argmax(-1), axis=1) > 0)
                advantages.append((scores * (m[:, None, j] - m[:, None, 0])).sum(-1))
            out[key]["axial_" + str(present)] = dict(
                inside=np.sum(hits), n=np.size(hits), target_center=np.mean(advantages)
            )
        for name, arr in [("each_same", same), ("each_opposite", different)]:
            hits = (
                np.take_along_axis(m[:, None], arr.argmax(-1)[..., None], axis=-1)[
                    ..., 0
                ]
                > 0
            )
            out[key][name] = dict(inside=hits.sum(), n=hits.size)
    np.savez_compressed(OUT / "grid_fields.npz", **store)
    return out


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    stats, mean = fields()
    result = dict(fields=stats, native=native(mean), full=full(mean))
    (OUT / "summary.json").write_text(
        json.dumps(result, default=lambda x: x.tolist(), indent=2)
    )
    for k, r in stats.items():
        print(k, r["trace_fraction"], r["correlation"][:8], r["fraction"][:8])
    for k, r in result["native"].items():
        print(k, (r["gap"], r["winner"], r["per_slot"]) if isinstance(r, dict) else r)
