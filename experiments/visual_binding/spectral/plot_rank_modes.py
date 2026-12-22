"""Match individual within-group modes to the archived Laplace energy spectra."""

import json
from math import isqrt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.visual_binding.llava import common as ll

from . import qwen_laplace as qw
from .spatial_modes import decompose

OUT = qw.OUT.parent / "rank-modes"
FEATURES = ["x", "y", "x²", "y²"]
N = 16


def qwen():
    z, t, a, sw = [
        np.load(qw.CACHE / (s + ".npz"))
        for s in (
            "smooth-trained-fit",
            "smooth-trained-test",
            "paired-trained",
            "switch",
        )
    ]
    mov = qw.phi.T @ qw.decode(a["q"][qw.FIT]).mean(0).reshape(81, -1) / 81
    x = qw.phi[(sw["points"][:96].astype(int) + 4) @ [1, 9]]
    q = qw.decode(sw["q"][:96]).reshape(96, 4, -1)
    ref = np.linalg.pinv(ll.center(x).reshape(-1, 4), rcond=1e-9) @ ll.center(
        q
    ).reshape(384, -1)
    return compute(qw.OUT, z["G"], z["R"], t["mean"], mov, ref, 16, 4)


def llava():
    z = ll.load("moments0")
    t = (ll.load("moments1")["mean"].astype(float) + ll.load("moments2")["mean"]) / 2
    sw = ll.switches()
    ref = ll.fit(ll.center(sw["x"]), ll.center(sw["q"].astype(float)))
    return compute(
        ll.OUT, z["G"].astype(float), z["R"].astype(float), t, ll.motion(), ref, 20, 32
    )


def compute(path, g, r, t, mov, ref, start, per_layer):
    _, b, _ = decompose(g, r)
    maps = t @ b[:, :, :N]
    side = isqrt(t.shape[1])
    archive = json.loads((path / "laplace.json").read_text())
    bands = np.load(path / "laplace_fields.npz")
    out = {}
    for name, coef in zip(("motion", "referent"), (mov, ref)):
        q = coef.T.reshape(len(g), -1, 128, 4)
        a = (b.transpose(0, 2, 1) @ g)[:, None] @ q
        by_group = (a * a).sum(1)
        energy = by_group.sum(0)
        share = energy / energy.sum(0)
        np.testing.assert_allclose(share, archive[name]["share"], atol=1e-9)
        fields = np.einsum("gnr,grj->rjn", maps, a[:, :, :N].sum(1)).reshape(
            N, 4, side, side
        )
        for band, (lo, hi) in enumerate([(0, 4), (4, 8), (8, N)]):
            np.testing.assert_allclose(
                fields[lo:hi].sum(0), bands[name][band], atol=1e-7
            )
        peaks = []
        for j, k in enumerate(share.argmax(0)):
            print(path.name, name, j, k + 1, round(share[k, j] * 100, 2))
            examples = []
            for i in np.argsort(-by_group[:, k, j])[:4]:
                layer, group = divmod(int(i), per_layer)
                sign = np.sign(a[i, np.argmax(abs(a[i, :, k, j])), k, j])
                examples.append(
                    (
                        sign * maps[i, :, k].reshape(side, side),
                        f"L{start + layer} K{group}",
                        by_group[i, k, j] / energy[k, j],
                    )
                )
            peaks.append((k, examples))
        out[name] = (share, fields, peaks, bands[name].sum(0))
    return out


INK = "#152f46"
ACCENT = "#a5470b"


def tile(fig, left, y, w, arr, lim):
    ax = fig.add_axes([left, y, w, w * fig.get_figwidth() / fig.get_figheight()])
    ax.imshow(arr, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_axis_off()


def draw(data, name):
    fig = plt.figure(figsize=(16, 9))
    raw = plt.figure(figsize=(12, 8))
    for f, title, subtitle in [
        (
            fig,
            "Signed score contribution by Laplace rank",
            "Numbers give % of full score energy before head summation.   Blue  −   /   red  +     ·     Ranks 1–16 share a scale per row. All 128 scaled separately.     ·     Peak in bold.",
        ),
        (
            raw,
            "Individual KV modes at the energy peak",
            "Four leading KV groups per feature.   % below each tile = share of peak energy.   Each tile scaled separately.   K = KV group.",
        ),
    ]:
        f.text(0.025, 0.948, title, fontsize=19, weight="bold", color=INK)
        f.text(
            0.975,
            0.948,
            name.upper(),
            ha="right",
            fontsize=13,
            weight="bold",
            color=ACCENT,
        )
        f.text(0.025, 0.906, subtitle, fontsize=11, color=INK)
    for m, (model, d) in enumerate(zip(["Qwen2-VL", "LLaVA-1.5"], data)):
        p, fields, peaks, total = d[name]
        top = 0.852 - 0.429 * m
        fig.text(0.022, top, model, color=INK, weight="bold", fontsize=12)
        x = 0.025 + 0.49 * m
        raw.text(x, 0.845, model, color=INK, weight="bold", fontsize=14)
        for i in range(N):
            fig.text(
                0.118 + 0.052 * i, top, str(i + 1), ha="center", fontsize=11, color=INK
            )
        fig.text(0.96, top, "All 128", ha="center", fontsize=11, color=INK)
        for j, (k, examples) in enumerate(peaks):
            y = top - 0.089 - j * 0.093
            fig.text(0.069, y + 0.036, FEATURES[j], ha="right", color=INK, fontsize=16)
            lim = abs(fields[:, j]).max()
            tile(fig, 0.94, y, 0.040, total[j], abs(total[j]).max())
            for i in range(N):
                mid = 0.118 + 0.052 * i
                tile(fig, mid - 0.020, y, 0.040, fields[i, j], lim)
                val = 100 * p[i, j]
                fig.text(
                    mid,
                    y - 0.016,
                    f"{val:.1f}" if val >= 0.05 else "<0.1",
                    ha="center",
                    fontsize=10,
                    weight="bold" if i == k else "normal",
                    color=ACCENT if i == k else INK,
                )
            y = 0.678 - 0.193 * j
            raw.text(x, y + 0.097, FEATURES[j], fontsize=17, color=INK, weight="bold")
            raw.text(x, y + 0.056, f"Rank {k + 1}", fontsize=11, color=INK)
            raw.text(
                x,
                y + 0.023,
                f"{100 * p[k, j]:.1f}%",
                fontsize=11,
                color=ACCENT,
                weight="bold",
            )
            for l, (arr, label, v) in enumerate(examples):
                mid = x + 0.127 + 0.096 * l
                tile(raw, mid - 0.045, y, 0.09, arr, abs(arr).max())
                raw.text(mid, y - 0.021, label, ha="center", fontsize=9, color=INK)
                raw.text(
                    mid,
                    y - 0.041,
                    f"{100 * v:.1f}%",
                    ha="center",
                    fontsize=9,
                    color=INK,
                )
    OUT.mkdir(exist_ok=True, parents=True)
    for f, suffix in [(fig, "ranks"), (raw, "groups")]:
        f.savefig(OUT / f"{name}-{suffix}.png", dpi=170)
        plt.close(f)


if __name__ == "__main__":
    data = [qwen(), llava()]
    for name in ("motion", "referent"):
        draw(data, name)
