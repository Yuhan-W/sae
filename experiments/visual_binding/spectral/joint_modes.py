"""Coordinate-free QK spectrum of centered natural motion queries."""

import json
from pathlib import Path

import numpy as np

from experiments.visual_binding.llava import common as ll

from . import qwen_laplace as qw

OUT = Path("experiments/visual_binding/results/joint-modes")
MODELS = ["Qwen2-VL", "LLaVA-1.5"]
CUTS = [1, 2, 3, 4, 5, 6, 8, 12, 16, 32]
D = CUTS[-1]


def inputs(model):
    if model == MODELS[0]:
        a = np.load(qw.CACHE / "paired-trained.npz")
        q = qw.decode(a["q"])
        obj = a["object_k"]
        g = np.load(qw.CACHE / "smooth-trained-fit.npz")["G"]
        test = np.load(qw.CACHE / "smooth-trained-test.npz")
        return q, obj, g, test["G"], test["mean"]
    rows = [ll.load(f"A{i:02d}") for i in range(24)]
    q = ll.decode(np.stack([a["q"] for a in rows]))
    obj = np.stack([a["obj"] for a in rows])
    del rows
    g = ll.load("moments0")["G"].astype(float)
    a, b = ll.load("moments1"), ll.load("moments2")
    return q, obj, g, *[(a[n].astype(float) + b[n]) / 2 for n in ("G", "mean")]


def referent(model):
    if model == MODELS[0]:
        sw = np.load(qw.CACHE / "switch.npz")
        p = sw["points"][:96]
        x = ll.phi[(p.astype(int) + 4) @ [1, 9]]
        q = qw.decode(sw["q"][:96]).reshape(96, 4, -1)
    else:
        sw = ll.switches()
        x, q = sw["x"], sw["q"].astype(float)
    return ll.center(q).reshape(384, -1), ll.center(x)


def apply_g(x, g):
    # Row vectors in storage. Shared keys operate on each query head separately.
    v = x.reshape(len(x), len(g), -1, 128).transpose(1, 0, 2, 3)
    u = v.reshape(len(g), -1, 128) @ g
    return u.reshape(v.shape).transpose(1, 0, 2, 3).reshape(x.shape)


def fit(x, g):
    # x has one centered query per row. No position labels or grid operators.
    gx = apply_g(x, g)
    gram = x @ gx.T / len(x)
    np.testing.assert_allclose(gram, gram.T, atol=1e-8)
    lam, v = np.linalg.eigh((gram + gram.T) * 0.5)
    lam, v = lam[::-1], v[:, ::-1]
    assert lam[D - 1] > 0 and lam[-1] > -1e-10 * lam[0]
    weights = v[:, :D].T / np.sqrt(len(x) * lam[:D, None])
    u = weights @ x
    gu = weights @ gx
    # Orient by the largest absolute donor coefficient only.
    signs = np.sign(v[np.abs(v[:, :D]).argmax(0), np.arange(D)])
    u *= signs[:, None]
    gu *= signs[:, None]
    np.testing.assert_allclose(u @ gu.T, np.eye(D), atol=1e-8)
    np.testing.assert_allclose(
        x @ gu.T, v[:, :D] * signs * np.sqrt(len(x) * lam[:D]), atol=1e-7
    )
    np.testing.assert_allclose(lam.sum(), (x * gx).sum() / len(x))
    return lam, u, gu


def cosines(a, b):
    return (a @ b.T) / np.linalg.norm(a, axis=1)[:, None] / np.linalg.norm(b, axis=1)


def span(u, b, g):
    gu = apply_g(u, g)
    gb = apply_g(b, g)
    d = u @ gb.T
    uu = u @ gu.T
    bb = b @ gb.T
    proj = []
    for k in CUTS:
        proj.append((d[:k] * np.linalg.solve(uu[:k, :k], d[:k])).sum(0) / np.diag(bb))

    def angles(k):
        white = np.linalg.solve(np.linalg.cholesky(uu[:k, :k]), d[:k])
        cc = np.linalg.svd(
            np.linalg.solve(np.linalg.cholesky(bb), white.T), compute_uv=False
        )
        assert max(cc) < 1 + 1e-8
        return cc

    assert np.min(np.diff(proj, axis=0)) > -1e-8 and np.max(proj) < 1 + 1e-8
    return {
        "cosine": d / np.sqrt(np.outer(np.diag(uu), np.diag(bb))),
        "coverage": np.array(proj),
        "canonical_cosines": angles(4),
        "canonical_top5": angles(5),
    }


def evaluate(model):
    q, obj, g, gt, mt = inputs(model)
    q = q.reshape(24, 81, -1).astype(float, copy=False)
    q -= q.mean(1, keepdims=True)
    x = q[ll.FIT].reshape(648, -1)
    lam, u, gu = fit(x, g)
    # Everything below is evaluation with the frozen axes.
    t = q[ll.TEST].reshape(-1, q.shape[-1])
    z = t @ gu.T
    gx = apply_g(t, gt)
    energy = (gx * t).sum()
    cross = z.T @ (gx @ u.T)
    uu = u @ apply_g(u, gt).T
    pred = (z.T @ z) * uu
    held = np.array(
        [(2 * np.trace(cross[:k, :k]) - pred[:k, :k].sum()) / energy for k in CUTS]
    )
    del gx
    residual = t - z[:, :4] @ u[:4]
    np.testing.assert_allclose(
        1 - (residual * apply_g(residual, gt)).sum() / energy, held[3], atol=1e-9
    )
    del residual
    traj = z.reshape(16, 81, D)
    mean = traj.mean(0).T
    directions = u.reshape(D, len(g), -1, 128).sum(2).transpose(1, 2, 0)
    maps = (mt @ directions).sum(0).T
    side = int(np.sqrt(maps.shape[1]))
    grid = np.indices((side, side))[::-1].reshape(2, -1).T - (side - 1) / 2
    grid = np.c_[grid, grid**2]
    grid -= grid.mean(0)
    k = ll.center(obj[ll.TEST].astype(float)).reshape(16, 81, -1)
    orbit = (k @ directions.reshape(-1, D)).mean(0).T
    motion = ll.phi.T @ x.reshape(8, 81, -1).mean(0) / 81
    switches, design = referent(model)
    lam_sw, us, gs = fit(switches, g)
    ref = ll.fit(design, switches.reshape(96, 4, -1))
    # Independent change of prompt with the visual input fixed. No coordinate fit for these modes.
    coeff = (t @ gs.T).reshape(16, 81, D)
    sw_on_motion = cosines(coeff.mean(0).T, ll.phi.T)
    zs = switches @ gu.T
    direct = apply_g(switches, gt)
    sw_cross = zs.T @ (direct @ u.T)
    sw_pred = (zs.T @ zs) * uu
    sw_held = [
        (2 * np.trace(sw_cross[:k, :k]) - sw_pred[:k, :k].sum())
        / (direct * switches).sum()
        for k in CUTS
    ]
    switch = {
        "energy": lam_sw / lam_sw.sum(),
        "on_motion_corr": sw_on_motion,
        "aligned": span(u, us[:4], gt),
        "motion_on_switch": sw_held,
        "motion_basis": span(us, motion, gt),
        "referent_basis": span(us, ref, gt),
    }
    print(
        model,
        "switch first",
        switch["energy"][:6].round(3),
        sw_on_motion[:5].round(2),
        "transfer",
        np.round(sw_held, 3),
    )
    corr = cosines(mean, ll.phi.T)
    four = (corr**2).sum(1)
    stable = (mean**2).sum(1) / ((traj**2).sum(1).mean(0))
    # Sensitivity analysis with donor and test assignments exchanged, evaluated in the original donor metric.
    rev_lam, rev_u, rev_gu = fit(t, gt)
    rev_motion = ll.phi.T @ t.reshape(16, 81, -1).mean(0) / 81
    rev_traj = (x @ rev_gu.T).reshape(8, 81, D)
    reverse = {
        "motion": span(rev_u, rev_motion, g),
        "energy": rev_lam / rev_lam.sum(),
        "query_corr": cosines(rev_traj.mean(0).T, ll.phi.T),
        "repeatable": (rev_traj.mean(0) ** 2).sum(0) / (rev_traj**2).sum(1).mean(0),
    }
    summary = {
        "reverse": reverse,
        "switch": switch,
        "cutoffs": CUTS,
        "energy": lam / lam.sum(),
        "held": held,
        "query_corr": corr,
        "query_four": four,
        "repeatable": stable,
        "object_corr": cosines(orbit, ll.phi.T),
        "grid_corr": cosines(maps, grid.T),
        "motion": span(u, motion, gt),
        "referent": span(u, ref, gt),
    }
    OUT.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        OUT / f"{model}.npz",
        directions=u,
        switch_directions=us,
        switch_on_motion=coeff,
        query=traj,
        object=orbit,
        grid=maps.reshape(D, side, side),
        eigenvalues=lam,
    )
    (OUT / f"{model}.json").write_text(
        json.dumps(summary, default=lambda a: a.tolist(), allow_nan=False, indent=2)
        + "\n"
    )
    print(model, "energy", summary["energy"][:10].round(4), "held", held.round(3))
    print(np.c_[corr, four, stable, summary["object_corr"]][:8].round(2))
    for name in ["motion", "referent"]:
        print(
            name,
            summary[name]["canonical_cosines"].round(3),
            summary[name]["coverage"][[1, 3, 6]].round(3),
        )


if __name__ == "__main__":
    for name in MODELS:
        evaluate(name)
