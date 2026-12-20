"""Address maps and pairing stability for Qwen2-VL-7B."""

import sys, json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.collections import LineCollection
from experiments.visual_binding.addressing.analyze_address import objects, OUT, ROOT, f, ac

sys.path.insert(0, str(Path.home() / ".codex/skills/data-visualization/scripts"))
from dataviz_style import resolve_style
from matplotlib_backend import add_notes, apply_theme, export_figure

style = resolve_style("academic-neutral", "matplotlib")
apply_theme(style)
colors = style["scales"]["categoricalStroke"]
ink = style["ink"]["primary"] if "primary" in style["ink"] else "black"


def save(fig, name, title, subtitle, caption):
    add_notes(
        fig,
        title=title,
        subtitle=subtitle,
        caption=caption,
        source="Qwen2-VL-7B-Instruct   /   Synthetic binding scenes   /   Layer numbers start at zero",
        x=0.052,
        subtitle_y=0.921,
        footer_y=0.023,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / name, formats=["png"], dpi=480, style=style)
    plt.close(fig)


def mesh(ax, d, w, palette, lim, peak=None):
    v = d.mean((1, 2)).T
    v -= v.mean(0)
    lines = v.reshape(16, 16, 2)
    ax.add_collection(
        LineCollection(
            np.vstack([lines, lines.transpose(1, 0, 2)]),
            colors=ink,
            linewidths=0.38,
            alpha=0.18,
        )
    )
    ax.scatter(*v.T, s=4, color=ink, alpha=0.25)
    for j, weight in enumerate(w):
        ax.scatter(
            *v[weight > 0].T,
            s=17,
            facecolors=palette[j],
            edgecolors=ink,
            linewidths=0.35,
        )
        ax.annotate(
            str(j),
            xy=weight @ v,
            xytext=((14 if j in (0, 2) else -14), (10 if j in (0, 1) else -6)),
            textcoords="offset points",
            arrowprops=dict(arrowstyle="-", lw=0.8, color=palette[j]),
            fontsize=9,
            ha="center",
            va="center",
            weight="bold",
            bbox=dict(boxstyle="circle,pad=.18", fc="white", ec=palette[j], lw=1.6),
        )
    if peak is not None:
        ax.scatter(*v[peak], s=115, marker="+", c=ink, linewidths=1.7, zorder=5)
    ax.set(
        xlim=(-lim, lim),
        ylim=(lim, -lim),
        aspect="equal",
        xticks=[-int(lim * 0.72), 0, int(lim * 0.72)],
        yticks=[-int(lim * 0.72), 0, int(lim * 0.72)],
    )
    ax.tick_params(labelsize=8, pad=1)
    ax.grid(False)
    ax.axhline(0, c=ink, lw=0.4, alpha=0.5)
    ax.axvline(0, c=ink, lw=0.4, alpha=0.5)
    assert np.abs(v).max() < lim, (lim, np.abs(v).max())


def atlas():
    fig, axes = plt.subplots(4, 5, figsize=(13, 11))
    fig.subplots_adjust(
        left=0.058, right=0.987, bottom=0.115, top=0.855, hspace=0.29, wspace=0.20
    )
    for row, (i, k) in enumerate(
        [(44, "case20"), (45, "case30"), (16, "inside"), (16, "outside")]
    ):
        im, r, w = objects(i, k)
        a = np.load(ROOT / f"{k}{i}.npz")
        palette = [f.COLORS[o["color"]] for o in r["objects"]]
        p, m, l, b, t = axes[row]
        p.imshow(im)
        for j, (x, y) in enumerate(r["pos"]):
            p.text(
                x + 224 + (-50 if j in (0, 3) else 50),
                y + 224,
                str(j),
                fontsize=9,
                ha="center",
                va="center",
                weight="bold",
                bbox=dict(boxstyle="circle,pad=.16", fc="white", ec=palette[j]),
            )
        p.set_xticks([])
        p.set_yticks([])
        p.set_ylabel(
            ["44  /  65°", "45  /  75°", "16  /  Inside", "16  /  Outside"][row],
            fontsize=10,
            weight="bold",
        )
        if row < 2:
            gap = int(k[4:])
            raw = np.load(ac.OUT / f"attention/{i}-{gap}.npz")
            j = ac.ANGLES.index(45 + gap) + 1
            att = raw["attention"][j].mean((0, 1))
            answer = raw["logits"][j].argmax()
            scores = json.loads((OUT / f"case{i}.json").read_text())["scores"]
            theta = np.deg2rad(45 + gap)
            v = np.array(
                json.loads((ac.OUT / "fit.json").read_text())["axes"]["gradient"]
            )
            z = np.sign(r["pos"][-1]) * [np.cos(theta), np.sin(theta)]
            z /= np.linalg.norm(z @ v)
        else:
            scores = json.loads((f.OUT / f"scan_{k}.json").read_text())["rows"][i][
                "scores"
            ]
            att = a["p"][1].mean((0, 1))
            answer = a["y"][-2].argmax()
            z = a["z"][-2]
        peak = att.argmax()
        mesh(m, a["multi"], w, palette, 3.15, peak)
        mesh(l, a["diff"][0], w, palette, 7.3, peak)
        b.imshow(
            np.argmax(scores, 1).reshape(15, 15),
            extent=(-1.875, 1.875, 1.875, -1.875),
            interpolation="nearest",
            cmap=ListedColormap([f.COLORS[c] for c in f.COLORS_LIST]),
            vmin=0,
            vmax=5,
        )
        b.scatter(*z, s=65, fc="white", ec=ink, lw=1.5)
        b.set(xticks=[-1.5, 0, 1.5], yticks=[-1.5, 0, 1.5])
        b.tick_params(labelsize=8, pad=1)
        b.grid(False)
        t.imshow(
            att.reshape(16, 16) * 100,
            cmap="magma",
            vmin=0,
            vmax=max(att) * 100,
            interpolation="nearest",
        )
        t.set_axis_off()
        t.text(
            0.5,
            -0.10,
            f"Peak {att.max():.2%}   ·   {f.COLORS_LIST[answer].title()}",
            ha="center",
            transform=t.transAxes,
            fontsize=9,
        )
    for a, title in zip(
        axes[0], ["Image", "Frozen Q", "Local L21", "Answer by write", "Attention"]
    ):
        a.set_title(title, fontsize=11, pad=9)
    save(
        fig,
        "atlas",
        "How the same patches move into address space",
        "Lines join neighboring patches. Numbers identify objects and their area-weighted addresses. The cross marks peak attention.",
        "Centered scores, x right and y down. White dot shows the sampled write. Attention averages 168 heads, scaled per panel. Rows 3–4 use a rightward write.",
    )


def pairing():
    from experiments.visual_binding.addressing.address_space import derivatives, solve, tables

    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(
        2,
        4,
        left=0.075,
        right=0.974,
        top=0.83,
        bottom=0.165,
        hspace=0.50,
        wspace=0.34,
        height_ratios=[0.85, 1.15],
    )
    pairs = np.load(OUT / "pairs.npz")
    for col, k in enumerate(["native", "tangent", "dual", "random"]):
        a = fig.add_subplot(gs[0, col])
        x = pairs[k].reshape(48, 4)
        x = x / np.sqrt((x**2).sum() / 96)
        for j, y in enumerate(x.T):
            a.scatter(
                j + np.linspace(-0.16, 0.16, len(y)),
                y,
                s=9,
                c=colors[0 if j in (0, 3) else 1],
                alpha=0.55,
            )
            a.plot([j - 0.21, j + 0.21], [y.mean()] * 2, color=ink, lw=2)
        a.set(
            xticks=range(4),
            xticklabels=["XX", "XY", "YX", "YY"],
            ylim=(-2.15, 2.55),
            yticks=[-2, -1, 0, 1, 2],
        )
        a.set_title(
            ["Native Q", "Mean movement", "Ridge dual", "Random"][col], fontsize=11
        )
        if not col:
            a.set_ylabel("Normalized response")
        a.axhline(0, color=ink, lw=0.6)
        assert abs(x).max() < 2.15, abs(x).max()
    a = fig.add_subplot(gs[1, :2])
    j = derivatives()
    c, s = tables()
    masks = [np.arange(96) % 4 < 2, np.arange(96) % 4 >= 2, np.arange(96) < 48]
    for idx, mask in enumerate(masks):
        u = solve(j[mask])["dual"].reshape(2, 48, 7, 128).mean(2)
        v = u * c + np.concatenate([-u[..., 64:], u[..., :64]], -1) * s
        g = np.einsum("ahd,nbhd->nab", v, j)[:, 0, 0].reshape(6, 4, 4)
        yy = (g[3:] if idx == 2 else g).reshape(-1, 4) / 48
        a.plot(
            [-84, -28, 28, 84],
            yy.mean(0),
            marker=["o", "s", "^"][idx],
            color=colors[idx],
            label=["Left fit", "Right fit", "Full span"][idx],
        )
    a.set(
        xticks=[-84, -28, 28, 84],
        xlabel="Horizontal anchor (px)",
        ylabel="Mean XX per KV group",
        ylim=(-0.8, 1.25),
    )
    a.axhline(0, c=ink, lw=0.7)
    a.legend(loc="lower center", ncol=3, fontsize=8, frameon=False)
    a.set_title("Extrapolation can reverse the sign", fontsize=11)
    a = fig.add_subplot(gs[1, 2:])
    rows = json.loads((OUT / "strength_grid.json").read_text())["rows"]
    for idx, name in enumerate(["native", "tangent", "dual", "random"]):
        scales = [150, 300, 450, 600, 900]
        hits = [
            sum(
                (np.argmax(r[name + str(scale)], 1) == r["labels"][1:]).sum()
                for r in rows
            )
            for scale in scales
        ]
        a.plot(
            scales,
            hits,
            marker=["o", "s", "^", "x"][idx],
            color=colors[idx],
            label=["Native", "Mean", "Dual", "Random"][idx],
        )
    a.set(
        xticks=scales,
        ylim=(-3, 75),
        yticks=[0, 18, 36, 54, 72],
        xlabel="Query edit norm",
        ylabel="Correct grid reads / 72",
    )
    a.set_title("Stable pairing still needs sufficient gain", fontsize=11)
    a.legend(loc="lower right", fontsize=8, ncol=2, frameon=False)
    save(
        fig,
        "pairing",
        "A consistent response to movement depends on spatial coverage",
        "Each dot is one held-out scene. XX pairs the horizontal query with horizontal motion. Bars show means. Each panel uses one RMS scale.",
        "Top uses 48 scenes. Left and right fits use all six repeats on their own half. Full span uses three repeats for training. The norm sweep uses 24 new scenes.",
    )


def heads():
    im, r, w = objects(45, "case30")
    palette = [f.COLORS[o["color"]] for o in r["objects"]]
    a = np.load(ROOT / "case3045.npz")
    b = np.load(ac.OUT / "attention/45-30.npz")["attention"][ac.ANGLES.index(75) + 1, 4]
    fig, axes = plt.subplots(2, 4, figsize=(12, 7))
    fig.subplots_adjust(
        left=0.065, right=0.985, top=0.8, bottom=0.16, hspace=0.3, wspace=0.24
    )
    for row, h in enumerate([3, 19]):
        p = b[h]
        axes[row, 0].set_ylabel(f"L26  /  H{h}", weight="bold")
        for ax, d, lim in zip(
            axes[row],
            [a["multi"][:, 10, h], a["diff"][0, :, 4, h], a["diff"][1, :, 4, h]],
            [4.8, 10.8, 10.8],
        ):
            mesh(ax, d[:, None, None], w, palette, lim, p.argmax())
        ax = axes[row, -1]
        ax.imshow(
            p.reshape(16, 16),
            cmap="magma",
            vmin=0,
            vmax=b[[3, 19]].max(),
            interpolation="nearest",
        )
        ax.set_axis_off()
        green, _, _, blue = p @ (w.T > 0)
        ax.text(
            0.5,
            -0.10,
            f"Green {green:.1%}   /   Blue {blue:.1%}",
            ha="center",
            transform=ax.transAxes,
            fontsize=9,
        )
    for ax, title in zip(
        axes[0], ["Frozen Q", "L21 step 0.25", "L21 step 1.0", "Actual attention"]
    ):
        ax.set_title(title, fontsize=11)
    save(
        fig,
        "heads",
        "Scene 45 at 75°   /   Two heads favor different objects",
        "0 green triangle    1 yellow star    2 red square    3 blue circle. The cross marks the peak of the measured distribution.",
        "L21 maps use symmetric differences. Both heatmaps share a scale. Percentages include text in the denominator. Heads selected from prior inspection.",
    )


if __name__ == "__main__":
    heads()
    atlas()
    pairing()
