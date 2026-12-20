"""Analyze two balanced blocks with a common centered, rotated key frame."""

import json
import sys
from pathlib import Path
import numpy as np
from experiments.visual_binding.key_fields.shared_key_fields import design, scene, ROOT, OUT


def decompose(mean, second):
    stable = mean @ mean.swapaxes(-2, -1)
    gram = np.stack([stable, second - stable])
    vals, vectors = np.linalg.eigh(gram)
    assert vals.min() > -1e-8
    vals = vals[..., ::-1].clip(0)
    modes = vectors[..., ::-1][:, :, :, :8].copy()
    peak = np.abs(modes).argmax(-2, keepdims=True)
    modes *= np.sign(np.take_along_axis(modes, peak, axis=-2))
    np.testing.assert_allclose(
        vals.sum((0, 2)), second.trace(axis1=-2, axis2=-1), rtol=1e-9
    )
    return vals, modes, gram


def analyze():
    blocks = [np.load(ROOT / f"block{i}.npz") for i in range(2)]
    splits = []
    for i, b in enumerate(blocks):
        np.testing.assert_array_equal(b["slots"], design(i))
        np.testing.assert_allclose(b["mean"].mean(1), 0, atol=1e-10)
        splits.append(decompose(b["mean"], b["second"]))
    mean = (blocks[0]["mean"] + blocks[1]["mean"]) / 2
    second = (blocks[0]["second"] + blocks[1]["second"]) / 2
    vals, modes, gram = decompose(mean, second)
    energy = vals.sum(-1)
    shares = energy / energy.sum(0)
    curves = vals.cumsum(-1) / energy[..., None]
    rank = (curves < 0.9).sum(-1) + 1
    cross = []
    held = []
    for source, target in [(0, 1), (1, 0)]:
        v = splits[source][1]
        g = splits[target][2]
        cross.append(
            ((g[1] @ v[0]) * v[0]).sum((-1, -2)) / g[1].trace(axis1=-2, axis2=-1)
        )
        held.append(((g @ v) * v).sum((-1, -2)) / g.trace(axis1=-2, axis2=-1))
    held = np.mean(held, 0)
    splitmeans = [b["mean"] for b in blocks]
    cosine = (splitmeans[0] * splitmeans[1]).sum((1, 2)) / np.prod(
        [np.linalg.norm(x, axis=(1, 2)) for x in splitmeans], axis=0
    )
    sample = blocks[0]["example"] - mean
    np.savez_compressed(
        OUT / "fields.npz",
        singular=np.sqrt(vals),
        modes=modes,
        share=shares,
        held8=held,
        cosine=cosine,
        example_delta_norm=np.linalg.norm(sample, axis=-1),
    )

    def layers(a):
        return a.reshape(12, 4).mean(-1).tolist()

    stats = dict(
        mean_cosine=cosine.mean(), min_cosine=cosine.min(), layer_cosine=layers(cosine)
    )
    for i, key in enumerate(["shared", "varying"]):
        stats[key] = dict(
            share=shares[i].mean(),
            layer_share=layers(shares[i]),
            mean_rank90=rank[i].mean(),
            layer_rank90=layers(rank[i]),
            top8=curves[i, :, 7].mean(),
            held8=held[i].mean(),
            layer_held8=layers(held[i]),
            split_shares=[(e[i].sum(-1) / e.sum((0, 2))).mean() for e, _, _ in splits],
        )
    stats["shared_top8_on_varying"] = np.mean(cross)
    (OUT / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)
    return vals, modes, curves, shares, sample, blocks[0]["slots"][0]


def plot(vals, modes, curves, shares, sample, row):
    sys.path.insert(0, str(Path.home() / ".codex/skills/data-visualization/scripts"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    from dataviz_style import resolve_style
    from matplotlib_backend import add_notes, apply_theme, export_figure

    style = resolve_style("academic-neutral", "matplotlib")
    apply_theme(style)
    ramp = style["scales"]["diverging"]
    cmap = LinearSegmentedColormap.from_list(
        "fields",
        [np.array(to_rgb(ramp[0])) ** 2, *ramp, np.array(to_rgb(ramp[-1])) ** 2],
    )
    colors = style["scales"]["categoricalStroke"]

    def save(fig, name, title, sub, caption):
        add_notes(
            fig,
            title=title,
            subtitle=sub,
            caption=caption,
            source="Qwen2-VL-7B   /   512 balanced layouts   /   Centered post-mRoPE keys   /   Each shape visits every patch twice",
            style=style,
            x=0.055,
            subtitle_y=0.897,
            footer_y=0.035,
            reserve_layout=False,
        )
        export_figure(fig, OUT / name, formats=["png"], dpi=480, style=style)
        plt.close(fig)

    fig, axes = plt.subplots(3, 6, figsize=(12, 7.4))
    fig.subplots_adjust(
        left=0.095, right=0.94, bottom=0.16, top=0.795, hspace=0.35, wspace=0.12
    )
    index = 24
    for i in range(2):
        for j, ax in enumerate(axes[i]):
            field = modes[i, index, :, j].reshape(16, 16)
            im = ax.imshow(
                field,
                cmap=cmap,
                vmin=-abs(field).max(),
                vmax=abs(field).max(),
                interpolation="nearest",
            )
            ax.set_title(
                f"{vals[i,index,j]/vals[i,index].sum():.1%}", fontsize=10, pad=3
            )
            if i == 0:
                ax.text(
                    0.5,
                    1.23,
                    f"Mode {j+1}",
                    transform=ax.transAxes,
                    ha="center",
                    weight="bold",
                )
            if j == 0:
                ax.set_ylabel(["Shared", "Varying"][i], fontsize=11)
    axes[2, 0].imshow(scene(row))
    axes[2, 0].set_title("Example input", fontsize=10)
    norm = np.linalg.norm(sample, axis=-1)
    for ax, l in zip(axes[2, 1:], [16, 19, 22, 25, 27]):
        v = norm[4 * (l - 16)]
        ax.imshow(
            v.reshape(16, 16),
            cmap="magma",
            vmin=0,
            vmax=norm[::4].max(),
            interpolation="nearest",
        )
        ax.set_title(f"L{l}   |ΔK| / √128", fontsize=10)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    save(
        fig,
        "modes",
        "Spatial patterns shared across layouts and patterns that vary",
        "L22, first KV group   /   Percentages within each component   /   Blue positive, red negative, scaled to each mode’s largest absolute entry",
        "Bottom row   /   Departure from the mean at each patch for one input, first KV group. Brighter indicates larger change on a shared scale.",
    )
    fig, axs = plt.subplots(1, 3, figsize=(13, 6))
    fig.subplots_adjust(left=0.06, right=0.975, top=0.77, bottom=0.235, wspace=0.31)
    x = np.arange(1, 257)
    for i, label in enumerate(["Shared", "Varying"]):
        n = [128, 255][i]
        y = (vals[i, :, :n] ** 0.5).mean(0)
        axs[0].plot(x[:n], y, color=colors[i], lw=2, label=label)
        axs[1].plot(x[:n], curves[i, :, :n].mean(0) * 100, color=colors[i], lw=2)
    for ax in axs[:2]:
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 64, 256], [1, 4, 16, 64, 256])
        ax.set_xlabel("Spatial mode rank")
    axs[0].set_yscale("log")
    axs[0].set_title("Mean singular value", loc="left")
    axs[0].legend()
    axs[1].set_title("Within-component energy (%)", loc="left")
    axs[1].set_ylim(0, 103)
    layers = np.arange(16, 28)
    per = shares[0].reshape(12, 4) * 100
    axs[2].plot(layers, per.mean(1), color=colors[0], lw=2)
    axs[2].scatter(
        np.repeat(layers, 4), per.flatten(), color=colors[0], s=14, alpha=0.45
    )
    axs[2].set(xticks=layers, xlabel="Decoder layer", ylim=(0, 101))
    axs[2].set_title("Shared energy (%)", loc="left")
    save(
        fig,
        "spectrum",
        "Singular spectra of the mean field and layout-dependent residuals",
        "Equal weight across 48 layer–KV groups   /   Residuals stacked across images with inverse square-root sample scaling",
        "Left and middle use log-scaled rank. Right shows each KV group and its layer mean. The remaining energy varies with layout.",
    )


if __name__ == "__main__":
    plot(*analyze())
