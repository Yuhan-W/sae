"""Separate changing the subspace from changing how its coefficients are read."""

import json

import numpy as np
import torch

from .joint_modes import CUTS, MODELS, OUT, apply_g, cosines, fit, inputs, ll, qw, span

KS = [1, 2, 3, 4, 5, 8]
METHODS = ["PCA", "PCA-G", "Joint"]


def motion(model):
    q, _, g, gt, _ = inputs(model)
    q = ll.center(q.reshape(24, 81, -1).astype(float, copy=False))
    x = q[ll.FIT].reshape(648, -1)
    t = q[ll.TEST].reshape(1296, -1)
    _, p, _ = fit(x, np.eye(128)[None])
    _, j, _ = fit(x, g)
    test = apply_g(t, gt)
    baseline = np.array([(t * t).sum(), (test * t).sum()])
    old = ll.phi.T @ x.reshape(8, 81, -1).mean(0) / 81
    stats = {}
    projections = []
    for name, u in zip(METHODS, [p, p, j]):
        gu = u if name == "PCA" else apply_g(u, g)
        pred = []
        for k in KS:
            dual = np.linalg.solve(u[:k] @ gu[:k].T, gu[:k])
            np.testing.assert_allclose(dual @ u[:k].T, np.eye(k), atol=1e-8)
            projections.append((dual, u[:k]))
            a = t @ dual.T

            def retained(y, uy, a=a, u=u[:k], k=k):
                return (
                    2 * (a * (y @ u[:k].T)).sum()
                    - ((a.T @ a) * (u[:k] @ uy[:k].T)).sum()
                )

            pred.append(
                np.array([retained(t, u), retained(test, apply_g(u[:k], gt))])
                / baseline
            )
        maps = (t @ dual.T).reshape(16, 81, -1).mean(0).T
        stats[name] = {
            "motion": np.array(pred),
            "overlap": span(u, old, gt),
            "query_corr": cosines(maps, ll.phi.T),
        }
        print(model, name, np.round(pred, 4), flush=True)
    saved = json.loads((OUT / f"{model}.json").read_text())
    np.testing.assert_allclose(
        stats["Joint"]["motion"][:, 1], [saved["held"][CUTS.index(k)] for k in KS]
    )
    np.savez(
        OUT / f"{model}-pca.npz", raw_map=(t @ p[:6].T).reshape(16, 81, 6).mean(0).T
    )
    return stats, projections


def switches(model, projections):
    if model == MODELS[0]:
        sw = np.load(qw.CACHE / "switch.npz")
        q = qw.decode(sw["q"][:96]).reshape(96, 4, -1)
        keys = sw["k"][:96]

        def get(i):
            return qw.decode(keys[i])
    else:
        q = ll.switches()["q"].astype(float)

        def get(i):
            return ll.decode(ll.load(f"K{i:02d}")["k"])

    x = ll.center(q).reshape(384, -1)
    # Precompute coefficients, then project each direction through the actual image keys.
    co = [(x @ d.T).reshape(96, 4, -1) for d, _ in projections]
    src, dst = torch.where(~torch.eye(4, dtype=torch.bool))
    err = []
    for l in range(24):
        keys4 = get(slice(l * 4, l * 4 + 4)) if model == MODELS[0] else get(l)
        for h in range(4):
            i = l * 4 + h
            k = torch.from_numpy(keys4[h]).float() / 128**0.5

            def field(v, k=k):
                return (
                    (
                        torch.from_numpy(v)
                        .float()
                        .reshape(len(v), len(k), -1, 128)
                        .transpose(0, 1)
                        .reshape(len(k), -1, 128)
                        @ k.mT
                    )
                    .reshape(len(k), len(v), -1, k.shape[1])
                    .transpose(0, 1)
                    .flatten(1, 2)
                )

            s = field(q[i])
            a = s.softmax(-1)

            def energy(v):
                return v.square().sum().item()

            def center(v):
                return v - v.mean(-1, keepdim=True)

            ds = s[dst] - s[src]
            row = [[energy(center(ds)), energy(a[dst] - a[src])]]
            bases = [
                field(projections[ix][1]) for ix in (len(KS) - 1, len(projections) - 1)
            ]
            for ix, coeff in enumerate(co):
                v = bases[int(ix >= len(KS) * 2)]
                b = torch.from_numpy(coeff[i]).float()
                delta = ((b[dst] - b[src]) @ v[: b.shape[1]].flatten(1)).reshape_as(ds)
                row.append(
                    [
                        energy(center(delta - ds)),
                        energy((s[src] + delta).softmax(-1) - a[dst]),
                    ]
                )
            err.append(row)
        if l % 8 == 7:
            print(model, l + 1, flush=True)
    pooled = np.array(err).reshape(24, 4, -1, 2).sum(1)

    def evaluate(rows):
        return (1 - rows[..., 1:, :] / rows[..., :1, :]).reshape(
            *rows.shape[:-2], 3, len(KS), 2
        )

    est = evaluate(pooled.sum(0))
    boot = np.random.default_rng(20261230).integers(24, size=(3000, 24))
    reps = evaluate(pooled[boot].sum(1))
    ci = np.percentile(reps[:, 2:3] - reps[:, :2], [2.5, 97.5], axis=0)
    print(model, est.round(4), flush=True)
    return {"layout_errors": pooled, "estimate": est, "joint_minus_controls_ci": ci}


def plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib_backend import apply_theme

    apply_theme()
    fig = plt.figure(figsize=(14.6, 10))
    ink = "#172e43"
    fig.text(
        0.032,
        0.944,
        "What changes when the key metric enters PCA?",
        color=ink,
        fontsize=21,
        weight="bold",
    )
    fig.text(
        0.032,
        0.902,
        "Both bases use the same motion queries. Maps show mean coefficients on 16 held-out trajectories. Tile signs and scales are arbitrary.",
        color=ink,
        fontsize=12,
    )
    for i, m in enumerate(MODELS):
        z = json.loads((OUT / f"{m}-pca.json").read_text())
        p = np.load(OUT / f"{m}-pca.npz")["raw_map"]
        joint = np.load(OUT / f"{m}.npz")["query"].mean(0).T
        x = 0.037 + 0.493 * i
        fig.text(x, 0.836, m, color=ink, fontsize=15, weight="bold")
        for j in range(5):
            left = x + 0.093 + 0.073 * j
            fig.text(
                left + 0.032,
                0.805,
                f"Mode {j + 1}",
                ha="center",
                color=ink,
                fontsize=11,
            )
            for l, (n, a) in enumerate([("Q PCA", p), ("Joint QK", joint)]):
                y = 0.698 - l * 0.107
                if not j:
                    fig.text(x, y + 0.036, n, fontsize=12, weight="bold", color=ink)
                ax = fig.add_axes([left, y, 0.064, 0.09344])
                lim = abs(a[j]).max()
                ax.imshow(
                    a[j].reshape(9, 9),
                    vmin=-lim,
                    vmax=lim,
                    cmap="RdBu_r",
                    interpolation="nearest",
                )
                ax.set_axis_off()
        for h, label in enumerate(["Motion scores", "Switch attention"]):
            ax = fig.add_axes([x + 0.036 + h * 0.233, 0.178, 0.181, 0.293])
            for k, n in enumerate(METHODS):
                v = (
                    np.array(z["stats"][n]["motion"])[:, 1]
                    if not h
                    else np.array(z["switch"]["estimate"])[k, :, 1]
                )
                ax.plot(
                    KS,
                    v * 100,
                    color=["#265b92", "#bb6a12", "#007567"][k],
                    label=["Q PCA", "PCA span, G projection", "Joint QK"][k],
                    ls=["-", "--", "-"][k],
                    marker="os^"[k],
                    ms=5,
                    lw=1.8,
                )
            ax.set_title(label, fontsize=13, weight="bold", pad=10)
            ax.set(
                xticks=KS,
                ylim=(0, 100),
                yticks=range(0, 101, 20),
                yticklabels=[f"{n}%" for n in range(0, 101, 20)],
                xlabel="Rank",
            )
            ax.grid(False)
            ax.grid(axis="y", color="#dae2e6")
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.052),
        ncol=3,
        frameon=False,
        fontsize=12,
    )
    fig.text(
        0.032,
        0.025,
        "Reconstruction relative to zero change. Motion uses the test key Gram. Switches use observed query changes and per-head visual softmax on each image.",
        color=ink,
        fontsize=11,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"pca.{ext}", dpi=310, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for model in MODELS:
        stats, projections = motion(model)
        result = {
            "methods": METHODS,
            "ranks": KS,
            "stats": stats,
            "switch": switches(model, projections),
        }
        (OUT / f"{model}-pca.json").write_text(
            json.dumps(result, default=lambda x: x.tolist(), allow_nan=False, indent=2)
            + "\n"
        )
    plot()
