"""Matched trajectories, crossed predictions and local pairing on the motion lattice."""

import json

import numpy as np

from experiments.visual_binding.geometry.matched_qk import (
    ADD,
    centered,
    even,
    predictions,
)

from .common import FIT, META, TEST, P, baseline, decode, interval, load, phi, write


def geometry(a):
    def measure(x):
        z = x.astype(float)
        z -= z.mean(0)
        g = z @ z.T
        r = np.diag(phi.T @ g @ phi) / (81 * np.trace(g))
        return np.r_[r, r[:2].sum(), r.sum(), (g * ADD).sum() / np.trace(g)]

    rows = np.stack([measure(x) for x in a])
    donor = a[FIT].mean(0, dtype=float)
    donor -= donor.mean(0)
    pred = {
        "lookup": donor,
        "additive": ADD @ donor,
        "quadratic": phi @ (phi.T @ donor / 81),
    }
    transfer = {
        n: interval(
            [
                1 - ((x - x.mean(0) - v) ** 2).sum() / ((x - x.mean(0)) ** 2).sum()
                for x in a[TEST]
            ]
        )
        for n, v in pred.items()
    }
    return dict(
        columns=["x", "y", "x2", "y2", "linear", "quadratic", "additive"],
        mean=rows.mean(0),
        per_assignment=rows,
        transfer=transfer,
    )


def crossed(q, k):
    def cross(i):
        x, y = [v[i].reshape(81, -1, 128).transpose(1, 0, 2) for v in (q, k)]
        return x.astype(float) @ y.transpose(0, 2, 1).astype(float)

    donor = sum(cross(i).astype(float) for i in FIT) / len(FIT)
    pred = predictions(donor, True)
    errors = {n: [] for n in pred}
    terms = []
    signed = []
    total = []
    bylayer = []
    for i in TEST:
        z = centered(cross(i).astype(float), True)
        m = (phi.T @ z @ phi) / 81
        bq, bk = [
            phi.T @ v[i].reshape(81, -1, 128).transpose(1, 0, 2) / 9 for v in (q, k)
        ]
        np.testing.assert_allclose(m, bq @ bk.transpose(0, 2, 1), rtol=1e-7, atol=1e-10)
        signed.append(m.mean(0) / 81)
        energy = (m * m).sum(0)
        terms.append(energy)
        total.append((z * z).sum())
        target = centered(z[:, ~even], True)
        layers = lambda v: (v**2).reshape(12, -1).sum(1)
        bylayer.append(
            {n: layers(target - v) for n, v in pred.items()} | {"total": layers(target)}
        )
        for n, v in pred.items():
            errors[n].append(1 - ((target - v) ** 2).sum() / (target**2).sum())
    fractions = np.sum(terms, 0) / sum(total)
    sumsq = lambda n: sum(v[n] for v in bylayer)
    return dict(
        signed=np.mean(signed, 0),
        energy=fractions,
        diagonal=fractions.trace(),
        full=fractions.sum(),
        cv={n: interval(v) for n, v in errors.items()},
        per_assignment=errors,
        layer_pooled={n: 1 - sumsq(n) / sumsq("total") for n in errors},
    )


def local(q, k):
    # All pairs of interior central differences. Avoid inferring independence from pair counts.
    centers = np.flatnonzero(np.max(abs(P), axis=1) < 4)
    xy = P[centers]

    def secants(a):
        u = np.stack(
            [(a[:, centers + d] - a[:, centers - d]) * 0.5 for d in [1, 9]], axis=2
        )
        return u.reshape(-1, a.shape[-1])

    A, B = secants(q), secants(k)
    matches = (A @ B.T).reshape(24, 49, 2, 24, 49, 2).transpose(0, 3, 1, 4, 2, 5) / 384
    w = np.linalg.eigvalsh((matches + matches.swapaxes(-1, -2)) * 0.5)[..., 0]
    r = np.arange(24)
    pairs = [(i, j) for i in r for j in r if i // 6 != j // 6 and i % 6 != j % 6]
    d = np.linalg.norm(xy[:, None] - xy[None], axis=-1)

    def stats(a):
        return dict(n=a.size, positive=(a > 0).mean(), median=np.median(a))

    diff = w[tuple(np.array(pairs).T)]
    cyclic = w[r, ((r // 6 + 1) % 4) * 6 + (r % 6 + 1) % 6]
    diag = np.arange(len(xy))
    perm = np.random.default_rng(2026122301).permutation(len(xy))
    out = dict(
        within=stats(w[r, r].diagonal(axis1=1, axis2=2)),
        cyclic=stats(cyclic[:, diag, diag]),
        permuted=stats(cyclic[:, diag, perm]),
        bins={},
    )
    for a, b in zip([-1, 0, 2, 4, 6, 8], [0, 2, 4, 6, 8, 9]):
        out["bins"][str(b)] = stats(diff[:, (d > a) & (d <= b)])
    return out


def main():
    q, k = [np.empty((24, 81, 384 * 128), dtype="f") for _ in range(2)]
    labels = []
    logits = []
    for i in range(24):
        z = load(f"A{i:02d}")
        q[i] = decode(z["q"]).reshape(81, -1)
        k[i] = z["obj"].reshape(81, -1)
        logits.append(z["logits"])
        labels.append([META["rows"][f"A{i}_{j}"]["labels"][0] for j in range(81)])
    out = dict(
        run=json.loads(str(z["run"])),
        assignments=META["assignments"],
        fit=FIT,
        test=TEST,
        baseline=baseline(np.stack(logits), np.array(labels)),
    )
    for n, a in zip(["q", "k"], [q, k]):
        out[n] = geometry(a)
        print(n, out[n]["mean"], flush=True)
    out["crossed"] = crossed(q, k)
    print(out["crossed"]["cv"], flush=True)
    out["local"] = local(q, k)
    print(out["local"])
    write("motion.json", out)


if __name__ == "__main__":
    main()
