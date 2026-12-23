"""Summary figures for controlled key-ensemble changes."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

out = Path("experiments/visual_binding/results/kernel-transfer")
names = ["Qwen2-VL", "LLaVA-1.5"]
keys = ["qwen", "llava"]
data = [json.loads((out / f"{k}.json").read_text()) for k in keys]
arrays = [np.load(out / f"{k}.npz") for k in keys]
ink = "#172f46"
blue = "#2866a4"
orange = "#bd521f"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "axes.titlecolor": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "font.size": 10,
    }
)


def save(fig, name):
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def heat(ax, v, rows, cols, lim):
    ax.imshow(v, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set(
        xticks=range(len(cols)),
        xticklabels=cols,
        yticks=range(len(rows)),
        yticklabels=rows,
    )
    ax.tick_params(length=0, pad=5)
    for s in ax.spines.values():
        s.set_visible(False)
    for (i, j), z in np.ndenumerate(v):
        ax.text(
            j,
            i,
            f"{z:.2f}",
            ha="center",
            va="center",
            color="white" if abs(z) > 0.62 * lim else ink,
        )


fig, axes = plt.subplots(
    2,
    3,
    figsize=(13.4, 6.7),
    layout="constrained",
    gridspec_kw={"width_ratios": [1.5, 1, 1]},
)
for j, r in enumerate(data):
    a, b, c = axes[j]
    z = np.mean(r["parts"], 0) * 100
    heat(
        a,
        z,
        ["Query", "Synthetic", "COCO"],
        ["Linear", "Axial quad.", "xy", "Higher\nadditive", "Other\nmixed"],
        78,
    )
    a.set_ylabel(names[j], weight="bold", labelpad=9)
    d, e = arrays[j]["dist"][:, *np.triu_indices(81, 1)]
    b.scatter(d, e, s=4, color=blue, alpha=0.23, lw=0)
    b.plot([0, d.max()], [0, d.max() * r["dist"]["scale"]], color=orange)
    b.set(xlabel="Synthetic distance", ylabel="COCO distance")
    b.text(0.04, 0.91, f"r = {r['dist']['corr']:.3f}", transform=b.transAxes)
    s = np.array(r["stacked"]) * 100
    idx = s[:, 1].argsort()
    for k, label, col in [
        (1, "Per-photo optimum", orange),
        (0, "Frozen synthetic", blue),
    ]:
        c.plot(np.arange(1, 49), s[idx, k], color=col, marker=".", ms=4, label=label)
    c.set(xlabel="Photo rank by optimum", ylabel="Score energy (%)")
    c.legend(fontsize=8, frameon=False)
    if not j:
        for ax, title in zip(
            axes[0],
            [
                "Functional energy by term (%)",
                "Distances between positions",
                "Shared vs. optimal rank four",
            ],
        ):
            ax.set_title(title, weight="bold", pad=14)
save(fig, "transfer")
fig, axs = plt.subplots(2, 2, figsize=(9, 6.4), layout="constrained")
for j, r in enumerate(data):
    for ax, tag in zip(axs[j], ["raw", "response"]):
        v = np.mean(r[tag], (0, 1)) * 1000
        heat(
            ax,
            v,
            ["x", "y", "x²", "y²", "xy"]
            if tag == "raw"
            else ["x", "y", "Var x", "Var y", "Cov xy"],
            ["x", "y", "x²", "y²"],
            max(
                abs(np.mean(r["raw"], (0, 1)) * 1000).max(),
                abs(np.mean(r["response"], (0, 1)) * 1000).max(),
            ),
        )
        ax.set_xlabel("Motion command")
    axs[j, 0].set_ylabel(names[j], weight="bold")
axs[0, 0].set_title("Raw moments", weight="bold")
axs[0, 1].set_title("Centroid and centered moments", weight="bold")
fig.suptitle("Visual attention response per unit command  (× 10⁻³)", weight="bold")
save(fig, "susceptibility")
p = np.indices((9, 9)).reshape(2, -1).T - 4
phi = np.c_[p, p**2].astype(float)
phi -= phi.mean(0)
proj = phi @ np.linalg.pinv(phi)
dist = ((p[:, None] - p) ** 2).sum(-1)
mask = dist > 0
fig, axs = plt.subplots(2, 3, figsize=(10, 6.4), layout="constrained")
stats = {}
for j, z in enumerate(arrays):
    s = z["cross"].mean(0)
    res = s - proj @ s @ proj
    for i, v in enumerate([s, res, s[40].reshape(9, 9)]):
        ax = axs[j, i]
        im = ax.imshow(v, cmap="RdBu_r", vmin=-abs(v).max(), vmax=abs(v).max())
        fig.colorbar(im, ax=ax, shrink=0.73)
        ax.set_xticks([])
        ax.set_yticks([])
        if not j:
            ax.set_title(
                ["Crossed scores", "Outside 4 × 4 fit", "Center query"][i],
                weight="bold",
            )
    axs[j, 0].set_ylabel(names[j], weight="bold")
for label, msk in [
    ("all", dist >= 0),
    ("off", mask),
    ("residual", mask),
    ("within_distance", mask),
]:

    def transform(v, label=label, msk=msk):
        if label == "residual":
            v = v - proj @ v @ proj
        if label == "within_distance":
            counts = np.bincount(dist.ravel())
            v = v - (np.bincount(dist.ravel(), v.ravel()) / np.maximum(1, counts))[dist]
        return v[msk]

    z = [a["cross"] for a in arrays]

    def similarity(s, t, transform=transform):
        return np.corrcoef(transform(s), transform(t))[0, 1]

    stats[label] = {
        "mean_maps": similarity(*[s.mean(0) for s in z]),
        "per_assignment": [similarity(s, t) for s, t in zip(*z)],
    }
    print(label, stats[label]["mean_maps"], np.median(stats[label]["per_assignment"]))
(out / "similarity.json").write_text(json.dumps(stats, indent=2) + "\n")
save(fig, "matching")

fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
for j, r in enumerate(data):
    ev = np.array(r["eigen"])
    ax = axes[j]
    ax.bar(range(4), ev, color=[blue, blue, blue, orange], width=0.65)
    ax.set(
        xticks=range(4),
        xticklabels=["1", "2", "3", "4"],
        ylim=(0, 4),
        xlabel="Generalized eigenvalue rank",
        ylabel="COCO / synthetic energy",
    )
    ax.set_title(names[j] + f"    ·    max / min = {ev[-1] / ev[0]:.2f}", weight="bold")
    ax.axhline(1, color=ink, ls="--", lw=1)
    for i, v in enumerate(ev):
        ax.text(i, max(v, 1.0) + 0.11, f"{v:.2f}", ha="center")
    s = np.array(r["stacked"])
    print(
        names[j],
        s.mean(0),
        np.percentile(s[:, 1] - s[:, 0], [0, 50, 100]),
        np.sum(np.mean(r["response"], 1)[:, :4].diagonal(axis1=1, axis2=2) > 0, 0),
    )
    assert (s[:, 1] >= s[:, 0] - 1e-6).all()
save(fig, "geometry")
