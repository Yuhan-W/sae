"""Spectral analysis of archived natural Q and K. No new model calls."""

import json
from pathlib import Path
import numpy as np
import modal
from experiments.visual_binding.geometry.functional_geometry import (
    CACHE,
    OUT as PRIOR,
    IDS,
    FIT,
    TEST,
    P,
    f,
)
from experiments.visual_binding.geometry.address_alignment import NAMES

app = modal.App("binding-functional-spectrum")
OUT = PRIOR.parent / "spectral-filter"
SEED = 2026122501


@app.function(**{**f.opts, "gpu": "H100", "memory": 16384, "max_containers": 4})
def moments(name, ids):
    import torch

    torch.set_num_threads(4)
    sums = {}
    for i in ids:
        data = torch.load(
            f"/runs/functional-geometry/{name}-{i}.pt",
            map_location="cuda",
            weights_only=True,
        )
        x = data["k"].double() / 128**0.5
        x -= x.mean(-2, keepdim=True)
        pi = data["attention"].double()
        pi /= pi.sum(-1, keepdim=True)
        mu = pi @ x
        # Head-specific Fisher covariance under observed conditional probabilities.
        h = torch.zeros((48, 7, 128, 128), device="cuda", dtype=torch.double)
        for a, b in zip(x.split(9), pi.split(9)):
            h += ((a.mT[:, :, None] * b[..., None, :]) @ a[:, :, None]).sum(0)
        h -= (mu[..., None] * mu[..., None, :]).sum(0)
        for k, v in dict(
            mean=x.mean(0), gram=(x.mT @ x).mean(0), fisher=h / len(x)
        ).items():
            sums[k] = sums.get(k, 0) + v / len(ids)
        print(name, i, flush=True)
        del data, x, pi
    return name, {k: v.float().cpu().numpy() for k, v in sums.items()}


@app.local_entrypoint()
def collect():
    jobs = [
        moments.spawn(n, [IDS[j] for j in TEST])
        for n in NAMES
        if not (CACHE / f"spectrum-{n}.npz").exists()
    ]
    for job in jobs:
        n, d = job.get()
        np.savez(CACHE / f"spectrum-{n}.npz", **d)
        print(n, "saved")


def decode(a):
    return (a.astype(np.uint32) << 16).view("f").astype(float)


def spectrum(name):
    import torch
    from experiments.visual_binding.geometry.matched_qk import phi
    from experiments.visual_binding.duality.native_duality import basis, rc

    z = np.load(CACHE / f"spectrum-{name}.npz")
    t = lambda x: torch.as_tensor(x, dtype=torch.float64)
    G = t(z["gram"])
    H = t(z["fisher"]).flatten(0, 1)
    avg = t(z["mean"])
    S = avg.mT @ avg
    assert torch.linalg.eigvalsh(G - S).min() > -1e-6
    G, S = [x.repeat_interleave(7, 0) for x in [G, S]]

    def eig(g):
        l, v = torch.linalg.eigh(g)
        assert l.min() > 0
        return l.flip(1), v.flip(2)

    l, V = eig(G)
    h, W = eig(H)

    # Simultaneous diagonalization in the G metric.
    inv = V / l.sqrt()[:, None, :]
    lam, R = eig(inv.mT @ S @ inv)
    assert lam.max() < 1 + 1e-5
    lift = (V * l.sqrt()[:, None, :]) @ R

    def cum(a):
        return (a.sum(0).cumsum(0) / a.sum()).numpy()

    results = {
        "operators": dict(
            score=cum(l),
            shared_spectrum=lam.mean(0).numpy(),
            fisher=cum(h),
            share=float(S.diagonal(dim1=-2, dim2=-1).sum() / l.sum()),
            mean_gain=float(l.mean()),
            fisher_gain=float(h.mean()),
        )
    }

    def record(label, x):
        x = t(x).reshape(-1, 336, 128).transpose(0, 1).contiguous()
        raw = (x @ V).square().sum(1)
        score = raw * l
        fisher = (x @ W).square().sum(1) * h
        shared = ((x @ S) * x).sum((1, 2))
        mix = (x @ lift).square().sum(1)
        assert torch.allclose((mix * lam).sum(1), shared, atol=1.0e-9)
        # Wrong KV group in the same layer, retaining query norms.
        wrong = []
        if label in ["motion", "ref", "motion_error", "ref_error"]:
            for shift in [1, 2, 3]:
                swapped = G.reshape(12, 4, 7, 128, 128).roll(shift, 1).reshape_as(G)
                wrong.append(
                    float(
                        ((x @ swapped) * x).sum()
                        / (raw.sum(1) * swapped.diagonal(dim1=1, dim2=2).mean(1)).sum()
                    )
                )
        u = raw.sum(1)
        assert torch.allclose(u, x.square().sum((1, 2)))
        assert torch.allclose(score.sum(1), ((x @ G) * x).sum((1, 2)))
        assert torch.allclose(fisher.sum(1), ((x @ H) * x).sum((1, 2)))

        def stats(b):
            a = score.sum(1)[b]
            f = fisher.sum(1)[b]
            s = shared[b]
            return dict(
                gain=float(a.sum() / u[b].sum()),
                relative=float(a.sum() / (u[b] * l[b].mean(1)).sum()),
                share=float(s.sum() / a.sum()),
                fisher=float(f.sum() / u[b].sum()),
                fisher_relative=float(f.sum() / (u[b] * h[b].mean(1)).sum()),
                median_relative=float((a / u[b] / l[b].mean(1)).median()),
                isotropic_share=float(
                    (u[b] * S[b].diagonal(dim1=-2, dim2=-1).mean(1)).sum()
                    / (u[b] * l[b].mean(1)).sum()
                ),
            )

        results[label] = dict(
            **stats(slice(None)),
            no27=stats(slice(-28)),
            raw=cum(raw),
            wrong_group=wrong,
            shared_curve=cum(mix),
            score=cum(score),
            fisher_curve=cum(fisher),
            random_score=cum(l * u[:, None]),
            random_fisher=cum(h * u[:, None]),
            heads=torch.stack(
                [u, score.sum(1), shared, fisher.sum(1), u * l.mean(1), u * h.mean(1)],
                1,
            ).numpy(),
        )

    q = decode(np.load(CACHE / f"paired-{name}.npz")["q"]).reshape(24, 81, -1)
    q -= q.mean(1, keepdims=True)
    b = phi.T @ q[FIT].mean(0) / 81
    mov = phi @ b
    record("motion", mov)
    record("motion_error", q[TEST] - mov)
    record("motion_total", q[TEST])
    for j, n in enumerate(["x", "y", "xx", "yy"]):
        record("mov_" + n, b[j])
    if name == "trained":
        u = rc.rot(basis()[0].reshape(3, 48, 7, 128)).reshape(3, -1)
        for j, n in enumerate(["x", "y", "r"]):
            record("dual_" + n, u[j])
        sw = np.load(CACHE / "switch.npz")
        original = decode(sw["q"][:96]).reshape(96, 4, -1)
        v = original.copy()
        v -= v.mean(1, keepdims=True)
        p = sw["points"][:96].astype(int)
        x = phi[(p + 4) @ [1, 9]]
        x -= x.mean(1, keepdims=True)

        def fit(a, y):
            return np.linalg.pinv(a.reshape(-1, 4)) @ y.reshape(-1, 43008)

        ref = fit(x, v)
        pred = np.empty_like(v)
        for i in range(24):
            sel = np.arange(96) // 4 == i
            pred[sel] = x[sel] @ fit(x[~sel], v[~sel])
        record("ref", pred)
        record("ref_error", v - pred)
        record("ref_total", v)
        ref_mean = v.reshape(24, 4, 4, -1).mean(1, keepdims=True)
        record("layout_mean", ref_mean)
        record("arrangement", v.reshape(24, 4, 4, -1) - ref_mean)
        scale = (ref * b).sum(1) / (b * b).sum(1)
        for j, n in enumerate(["x", "y", "xx", "yy"]):
            record("ref_" + n, ref[j])
            record("diff_" + n, ref[j] - scale[j] * b[j])
        record("matched", scale[:, None] * b)
        record("diff", ref - scale[:, None] * b)
        results["scale"] = scale
        # Actual per-image K and Fisher under the source query, all ordered switches.
        ks = sw["k"][:96]
        rows = []
        for i in range(96):
            k = t(decode(ks[i])) / 128**0.5
            rawq = t(original[i])

            def field(w):
                return torch.einsum(
                    "pghd,gnd->pghn", w.reshape(4, 48, 7, 128), k
                ).reshape(4, 336, 256)

            pi = field(rawq).softmax(-1)
            a, c = torch.where(~torch.eye(4, dtype=torch.bool))

            def energies(w):
                w = t(w)
                y = field(w)
                d = y[c] - y[a]
                ds = d - d.mean(-1, keepdims=True)
                df = d - (pi[a] * d).sum(-1, keepdims=True)
                return torch.stack(
                    [
                        (w[c] - w[a]).reshape(12, 336, 128).square().sum((0, 2)),
                        ds.square().sum((0, 2)),
                        (pi[a] * df.square()).sum((0, 2)),
                    ]
                ).numpy()

            rows.append([energies(y) for y in (pred[i], v[i] - pred[i], v[i])])
        results["switch_energy"] = np.array(rows)

        def metrics(e):
            pred, err, truth = e
            return np.array(
                [
                    pred / err * err[0] / pred[0],
                    1 - err / truth,
                    (truth - pred - err) / truth,
                ]
            )

        results["switch"] = {}
        for key, end in [("all", 336), ("no27", 308)]:
            a = np.array(rows)[..., :end].sum(-1).reshape(24, 4, 3, 3).sum(1)
            boot = np.random.default_rng(SEED).integers(24, size=(3000, 24))
            vals = np.stack([metrics(z) for z in a[boot].sum(1)])
            results["switch"][key] = dict(
                values=metrics(a.sum(0)),
                interval=np.percentile(vals, [2.5, 97.5], axis=0),
            )
    return results


def main():
    import torch

    torch.set_num_threads(5)
    OUT.mkdir(exist_ok=True, parents=True)
    d = {}
    for n in NAMES:
        d[n] = spectrum(n)
        print(n, flush=True)
    np.savez_compressed(
        CACHE / "switch-spectrum.npz", energy=d["trained"].pop("switch_energy")
    )
    (OUT / "metrics.json").write_text(
        json.dumps(d, default=lambda x: x.tolist(), allow_nan=False)
    )


if __name__ == "__main__":
    main()


def plot():
    from experiments.visual_binding.addressing.plot_address import plt, colors, style, add_notes, export_figure

    data = json.loads((OUT / "metrics.json").read_text())
    r = data["trained"]
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(
        2, 6, left=0.075, right=0.974, top=0.81, bottom=0.12, wspace=0.95, hspace=0.54
    )
    series = ["ref", "ref_error", "motion", "dual_r"]
    titles = [
        "Reference prediction",
        "Reference residual",
        "Motion prediction",
        "Radial dual",
    ]
    for j, (k, title) in enumerate(
        zip(
            ["raw", "score", "fisher_curve"],
            [
                "Q energy by K rank",
                "Score energy by K rank",
                "Fisher energy by Fisher rank",
            ],
        )
    ):
        ax = fig.add_subplot(gs[0, 2 * j : 2 * j + 2])
        for n, label, c in zip(series, titles, colors):
            ax.plot(np.arange(1, 129), r[n][k], label=label, color=c, lw=2)
        null = (
            np.arange(1, 129) / 128
            if j == 0
            else r["ref"][["", "random_score", "random_fisher"][j]]
        )
        ax.plot(
            np.arange(1, 129),
            null,
            ls="--",
            color="#64696f",
            label="Isotropic (ref. norms)",
        )
        ax.set_xscale("log", base=2)
        ax.set(
            ylim=(0, 1.03),
            xlim=(1, 128),
            xticks=[1, 2, 4, 8, 16, 32, 64, 128],
            xticklabels=[1, 2, 4, 8, 16, 32, 64, 128],
            xlabel="Modes per head",
            title=title,
        )
        if j == 0:
            ax.set_ylabel("Cumulative fraction")
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="upper center",
                bbox_to_anchor=(0.5, 0.886),
                ncol=5,
                frameon=False,
            )
    a = fig.add_subplot(gs[1, :3])
    for j, (name, label) in enumerate(
        zip(["mov", "ref", "diff"], ["Motion", "Reference", "Difference after scaling"])
    ):
        a.bar(
            np.arange(4) + 0.25 * (j - 1),
            [r[name + "_" + i]["gain"] for i in ["x", "y", "xx", "yy"]],
            width=0.23,
            color=colors[j],
            label=label,
        )
    a.set(
        xticks=range(4),
        xticklabels=["x", "y", "x²", "y²"],
        ylabel="Score energy / Q energy",
        ylim=(0, 13.6),
        title="Does K attenuate the difference?",
    )
    a.legend(ncol=3, fontsize=9, frameon=False, loc="upper center")
    b = fig.add_subplot(gs[1, 3:])
    for i, (key, label, offset) in enumerate(
        [
            ("ref", "Reference", (6, -3)),
            ("ref_error", "Ref. residual", (7, -2)),
            ("motion", "Motion", (7, -10)),
            ("motion_error", "Motion residual", (7, -3)),
            ("dual_x", "Dual X", (-36, 7)),
            ("dual_y", "Dual Y", (5, 3)),
            ("dual_r", "Dual R", (5, 5)),
        ]
    ):
        v = r[key]
        b.scatter(
            v["relative"],
            v["share"],
            color=colors[i % 3] if i < 4 else "#53585c",
            marker="o" if i < 4 else "s",
            s=36,
        )
        b.annotate(
            label,
            (v["relative"], v["share"]),
            xytext=offset,
            textcoords="offset points",
            fontsize=9,
        )
    for n in NAMES[1:]:
        v = data[n]["motion"]
        b.scatter(v["relative"], v["share"], marker="x", s=35, color="#a95c32")
    b.text(1.15, 0.794, "Random models · motion", fontsize=9)
    b.axvline(1, ls="--", lw=1, color="gray")
    b.set(
        xlim=(0.7, 5),
        ylim=(0.18, 0.88),
        xlabel="Gain relative to isotropic directions",
        ylabel="Shared fraction",
        title="Amplification and sharing",
    )
    add_notes(
        fig,
        title="Spatial query changes align with high-gain key directions",
        subtitle="Per-head spectra from 16 held-out trajectories. The upper panels use the trained model. Both axes below describe score changes before softmax.",
        source="Qwen2-VL-7B   /   L16–27   /   336 query heads",
        caption="Rank is local to each head. Shared fraction measures response to the mean centered field. Random models use three initialization seeds.",
        x=0.04,
        subtitle_y=0.925,
        footer_y=0.022,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / "spectrum", formats=["png"], dpi=480, style=style)
    plt.close(fig)
