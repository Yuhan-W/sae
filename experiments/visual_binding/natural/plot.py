"""COCO pilot plots. Keep photo previews in local storage."""

import io
import json
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from .analyze import OUT, ROOT, center, decode, delta, rows

ink = "#192e43"
blue = "#2365ad"
red = "#b95a25"
grey = "#687c8a"
plt.rcParams.update(
    {
        "font.family": ["Arial", "DejaVu Sans"],
        "text.color": ink,
        "axes.titlecolor": ink,
        "xtick.color": grey,
        "ytick.color": grey,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "pdf.fonttype": 42,
    }
)
models = {"qwen": "Qwen2-VL", "llava": "LLaVA-1.5"}


def examples():
    z = zipfile.ZipFile(ROOT / "pilot.zip")
    ids = [0, 1, 10, 11]
    cmap = LinearSegmentedColormap.from_list(
        "scores", ["#20528a", "#f8f8f7", "#bc4926"]
    )
    fig, axs = plt.subplots(4, 5, figsize=(9.6, 8.5))
    fig.subplots_adjust(
        top=0.867, bottom=0.073, left=0.174, right=0.989, hspace=0.085, wspace=0.033
    )
    fig.text(0.018, 0.953, "Same nouns, opposite displacements", weight="bold", size=16)
    fig.text(
        0.018,
        0.909,
        "Change in visual scores when the question switches from the first object to the second",
        size=11,
        color=grey,
    )
    for ax, t in zip(
        axs[0],
        [
            "COCO val2017",
            "Qwen · observed",
            "Qwen · predicted",
            "LLaVA · observed",
            "LLaVA · predicted",
        ],
    ):
        ax.set_title(t, size=10, weight="bold")
    for r, i in enumerate(ids):
        im = Image.open(io.BytesIO(z.read(str(i))))
        axs[r, 0].imshow(im)
        p = 28 * np.array(rows[i]["points"]) + 224
        axs[r, 0].scatter(
            *p.T, s=35, c=["#00e6ff", "#ffab23"], edgecolor="black", lw=0.7
        )
        axs[r, 0].text(
            -0.94,
            0.57,
            " → ".join(rows[i]["names"]),
            transform=axs[r, 0].transAxes,
            size=11,
            weight="bold",
        )
        axs[r, 0].text(
            -0.94,
            0.40,
            "ID " + str(rows[i]["id"]),
            transform=axs[r, 0].transAxes,
            size=10,
            color=grey,
        )
        for j, m in enumerate(models):
            raw = np.load(ROOT / m / f"{i}.npz")
            q = decode(raw["q"])
            k = decode(raw["k"]) / 128**0.5
            b = np.load(f"tmp/direct/{m}.npz")["motion/smooth/128"]
            pred = torch.tensor(delta[i] @ b).float().reshape_as(q[0])
            u = torch.stack([q[1] - q[0], pred]).reshape(2, len(k), -1, 128)
            s = center(torch.einsum("dghc,gpc->dghp", u, k)).mean((1, 2)).numpy()
            lim = np.max(abs(s))
            for l, v in enumerate(s):
                ax = axs[r, 1 + 2 * j + l]
                ax.imshow(
                    v.reshape((16, 16) if j == 0 else (24, 24)),
                    cmap=cmap,
                    vmin=-lim,
                    vmax=lim,
                    interpolation="nearest",
                )
        for ax in axs[r]:
            ax.axis("off")
    fig.text(
        0.018,
        0.027,
        "Cyan = source, gold = destination. Blue = decrease, red = increase. Each observed / predicted pair shares a scale.",
        size=10,
        color=grey,
    )
    fig.savefig(ROOT / "examples.png", dpi=135)
    plt.close(fig)


def results():
    summary = json.loads((OUT / "summary.json").read_text())
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.25))
    fig.subplots_adjust(
        top=0.762, bottom=0.165, left=0.145, right=0.976, wspace=0.32, hspace=0.50
    )
    fig.text(
        0.02,
        0.925,
        "Frozen spatial transfer on 48 COCO photographs",
        weight="bold",
        size=17,
    )
    for ax, title in zip(
        axes[0],
        [
            "A   Prediction from displacement",
            "B   Frozen synthetic modes",
            "C   Re-estimated key spectrum",
        ],
    ):
        fig.text(
            ax.get_position().x0 + ax.get_position().width / 2,
            0.86,
            title,
            ha="center",
            size=12,
            weight="bold",
        )
    for i, (model, name) in enumerate(models.items()):
        r = summary[model]
        a, b, c = axes[i]
        fig.text(0.016, 0.62 - 0.35 * i, name, fontsize=11, weight="bold")
        for ax in (a, b, c):
            ax.tick_params(length=0, labelsize=9)
            ax.grid(axis="y", color="#dbe4ec")
            ax.set_axisbelow(True)
        for j, k in enumerate(["four", "xy", "swap", "shuffled"]):
            y = r["metrics"][k]["mean"][2] * 100
            l, h = np.array(r["metrics"][k]["ci"])[:, 2] * 100
            a.bar(j, y, width=0.62, color=[blue, "#99bfdd", "#a5b2bd", "#a5b2bd"][j])
            a.plot([j, j], [l, h], color=ink, lw=1.4)
            a.text(j, h + 1.2, f"{y:.1f}", ha="center", weight="bold", fontsize=10)
        a.axhline(0, color=grey, lw=0.8)
        a.set(
            xticks=range(4),
            xticklabels=["Four", "XY", "Swap", "Shuffle"],
            ylim=(-17, 39),
            yticks=[-10, 0, 10, 20, 30],
        )
        spec = json.loads((OUT / f"{model}-spectrum.json").read_text())
        for j, axis in enumerate("xy"):
            t = r["spectral"][axis]
            color = [blue, red][j]
            b.plot(
                range(6),
                t["cos"],
                "o-",
                color=color,
                label=["Horizontal", "Vertical"][j],
                lw=2,
                ms=4,
            )
            for dist, style in [("synthetic", "--"), ("natural", "-")]:
                v = np.cumsum(np.array(spec[dist]["share"])[:, j])
                c.plot(np.arange(1, 17), v[:16], ls=style, color=color, lw=2)
        b.axvspan(1, 2, color="#e7eff8", zorder=-2)
        b.set(
            xticks=range(6), xticklabels=t["cuts"], ylim=(0, 1.05), yticks=[0, 0.5, 1]
        )
        c.set(xticks=[1, 4, 8, 12, 16], ylim=(0, 1.05), yticks=[0, 0.5, 1])
        if i == 0:
            for ax, title in zip(
                (a, b, c),
                [
                    "Conditional attention explained (%)",
                    "Field cosine with full command",
                    "Cumulative motion score energy",
                ],
            ):
                ax.set_title(title, size=10.5, pad=8)
        else:
            b.set_xlabel("Modes per head")
            c.set_xlabel("Modes per head")
    fig.text(0.02, 0.042, "Lines", weight="bold")
    fig.text(0.064, 0.042, "Horizontal", color=blue, weight="bold")
    fig.text(0.139, 0.042, "Vertical", color=red, weight="bold")
    fig.text(
        0.218,
        0.042,
        "C   Solid = photo basis, dashed = synthetic basis.     A   95% intervals resample category pairs.",
        color=grey,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / ("pilot." + ext), dpi=140)


if __name__ == "__main__":
    torch.set_num_threads(4)
    examples()
    results()
