"""Inspect signed spatial score derivatives for the original axes and SVD 3–8."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.visual_binding.spectral.analyze_query_basis import RESULTS, ROOT, DEV, TOTAL, load_basis

OUT = RESULTS / "2026-12-14-query-fields"
LABELS = ["Q horizontal", "Q vertical"] + [f"SVD {j}" for j in range(3, 9)]


def collect():
    torch.set_num_threads(3)
    _, hashes = load_basis()
    axes = torch.tensor(np.load(ROOT.parent / "native-query-translation/axes.npy").T, dtype=torch.double)
    sv = torch.tensor(np.load(ROOT.parent / "query-function/basis.npy")[2:8], dtype=torch.double)
    raw = torch.cat([axes, sv])
    dirs = raw / raw.norm(dim=1, keepdim=True)
    prior = json.loads((RESULTS / "2026-12-14-competition-audit/metrics.json").read_text())
    chosen = np.array(prior["heads"]["selection"]["chosen"]).flatten()
    dev = torch.zeros(8, 336, dtype=torch.double)
    avg = torch.zeros(8, 336, 256, dtype=torch.double)
    bg = torch.zeros(8, 256, dtype=torch.double)
    counts = torch.zeros(256, dtype=torch.double)
    examples = {}
    scenes = []
    for i in range(TOTAL):
        path = ROOT / f"group-{i}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == prior["hashes"][path.name]
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            sl = slice(meta["start"], meta["end"])

            def rotate(t, pos):
                def table(key):
                    a = torch.from_numpy(z[key])[:, 0, pos].split([16, 24, 24] * 2, -1)
                    return torch.cat([c[j % 3] for j, c in enumerate(a)], -1).to(t.dtype)

                return t * table("cos") + torch.cat([-t[..., 64:], t[..., :64]], -1) * table("sin")

            k = (
                torch.from_numpy(z["k"])
                .view(torch.bfloat16)[:, :, sl]
                .reshape(8, 12, 256, 4, 128)
                .transpose(2, 3)
            )
            k = rotate(k, sl).double()
            q = torch.from_numpy(z["q"]).view(torch.bfloat16).reshape(8, 12, 4, 7, 128)
            scores = rotate(q, slice(-1, None)).double() @ k.mT / 128**0.5
            torch.testing.assert_close(
                scores.reshape(8, 12, 28, 256), torch.tensor(z["scores"]).double(), atol=0.002, rtol=0.0003
            )
            v = rotate(dirs.reshape(8, 12, 4, 7, 128), slice(-1, None))
            fields = ((v[None] @ k[:, None].mT) / 128**0.5).reshape(8, 8, 336, 256)
            fields -= fields.mean(-1, keepdim=True)
            if i < DEV:
                dev += fields.square().sum((0, 3))
                continue
            if i == DEV:
                examples = dict(example=fields.numpy().copy(), masks=z["masks"])
            avg += fields.sum(0)
            pooled = fields.mean(2)
            scenes.append(pooled.numpy())
            empty = torch.tensor(z["masks"].sum(1) == 0)
            counts += empty.sum(0)
            bg += (pooled * empty[:, None]).sum(0)
    avg /= 8 * (TOTAL - DEV)
    assert counts.min() > 0
    background = bg / counts
    background -= background.mean(1, keepdim=True)
    OUT.mkdir(exist_ok=True, parents=True)
    cache = ROOT.parent / "query-fields"
    cache.mkdir(exist_ok=True)
    np.savez_compressed(
        cache / "maps.npz",
        heads=avg.numpy(),
        scenes=np.stack(scenes),
        dev=dev.numpy(),
        background=background.numpy(),
        counts=counts.numpy(),
        chosen=chosen,
        **examples,
    )
    (OUT / "source.json").write_text(
        json.dumps(
            dict(
                hashes=hashes,
                labels=LABELS,
                axis_norms=raw.norm(dim=1).tolist(),
                cosines=(dirs @ dirs.T).tolist(),
            ),
            indent=2,
        )
        + "\n"
    )


def draw():
    import sys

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
        "signed", [np.array(to_rgb(ramp[0])) ** 2, *ramp, np.array(to_rgb(ramp[-1])) ** 2]
    )

    with np.load(ROOT.parent / "query-fields/maps.npz") as z:
        h = z["heads"]
        mean = h.mean(1)
        selected = h[:, z["chosen"]].mean(1)
        idx = z["dev"].argmax(1)
        top = h[np.arange(8), idx]
        single = z["example"][0, np.arange(8), idx]
        bg = z["background"]
        scenes = z["scenes"]
        masks = z["masks"][0]
        count = z["counts"]
    np.testing.assert_allclose(mean, scenes.mean((0, 1)), atol=1e-12)
    np.testing.assert_allclose(mean.mean(1), 0, atol=1e-12)
    y, x = np.mgrid[-7.5:8, -7.5:8]

    def corr(a, b):
        return np.sum(a * b, -1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)

    def stats(a):
        def feature(t):
            return corr(a, (t - t.mean()).flatten()).tolist()

        return dict(
            x=feature(x),
            y=feature(y),
            r2=feature(x * x + y * y),
            xx=feature(x * x),
            yy=feature(y * y),
            peak=np.abs(a).max(1).tolist(),
            cosines=corr(a[:, None], a[None]).tolist(),
        )

    labels = [f"L{16+i//28} H{i%28}" for i in idx]
    gram = np.array(json.loads((OUT / "source.json").read_text())["cosines"])
    weights = np.linalg.solve(gram[:2, :2], gram[:2, 2:])
    result = dict(
        svd_plane_energy=(gram[2:, :2] @ weights).diagonal().tolist(),
        heads=labels,
        mean=stats(mean),
        selected=stats(selected),
        background=stats(bg),
        top=stats(top),
        mean_background=corr(mean, bg).tolist(),
        mean_selected=corr(mean, selected).tolist(),
        mean_single_head=corr(mean, top).tolist(),
        group_cosine_quantiles=np.quantile(corr(scenes.mean(1), mean), [0.1, 0.5, 0.9], axis=0).tolist(),
        example_cosines=corr(top, single).tolist(),
        background_min=int(count.min()),
    )
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        OUT / "fields.npz",
        mean=mean,
        selected=selected,
        background=bg,
        dev_top=top,
        example=single,
        masks=masks,
        counts=count,
        head_means=h,
    )

    def sheet(name, arr, title, subtitle, footer, notes, overlay=False):
        fig = plt.figure(figsize=(11, 7.45))
        add_notes(
            fig,
            title=title,
            subtitle=subtitle,
            x=0.046,
            title_y=0.965,
            subtitle_y=0.904,
            reserve_layout=False,
            style=style,
        )
        limit = float(np.ceil(np.max(np.abs(arr)) * 1000))
        for i, t in enumerate(arr):
            left = 0.047 + (i % 4) * 0.234
            bottom = 0.525 - (i // 4) * 0.367
            fig.text(
                left, bottom + 0.301, LABELS[i], fontsize=12, weight="bold", color=style["ink"]["primary"]
            )
            ax = fig.add_axes([left, bottom, 0.195, 0.288])
            im = ax.imshow(
                t.reshape(16, 16) * 1000, cmap=cmap, interpolation="nearest", vmin=-limit, vmax=limit
            )
            ax.set_axis_off()
            if overlay:
                for m in masks:
                    ax.contour(
                        m.reshape(16, 16), levels=[0.1], colors=[style["ink"]["primary"]], linewidths=0.75
                    )
            fig.text(left, bottom - 0.025, notes[i], fontsize=9, color=style["ink"]["secondary"])
        ax = fig.add_axes([0.05, 0.069, 0.21, 0.016])
        bar = fig.colorbar(im, cax=ax, orientation="horizontal", ticks=[-limit, 0, limit])
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=9, length=0)
        fig.text(
            0.29,
            0.068,
            "Centered score change  × 10⁻³    /    unit Q step     ·     Blue raises the score, red lowers it",
            fontsize=10,
        )
        fig.text(0.29, 0.035, footer, fontsize=9, color=style["ink"]["secondary"])
        export_figure(fig, OUT / name, formats=["png"], style=style, dpi=480)
        plt.close(fig)

    sheet(
        "mean",
        mean,
        "Spatial scores induced by eight query directions",
        "Qwen2-VL-7B    /    288 scenes    /    Mean over 336 heads in L16–27    /    Original 16 × 16 patch grid",
        "Image coordinates increase rightward and downward. SVD signs follow the archived basis.",
        [f"r(x) {a:+.2f}     r(y) {b:+.2f}" for a, b in zip(result["mean"]["x"], result["mean"]["y"])],
    )
    sheet(
        "background",
        bg,
        "Spatial scores on unoccupied patches",
        "Each patch is averaged over the scenes where it contains no object pixels. All 336 heads contribute.",
        "Correlations compare background and full mean maps. Context can still influence empty patches.",
        [f"Full-map correlation  {v:.2f}" for v in result["mean_background"]],
    )
    sheet(
        "heads",
        top,
        "One high-response head per direction",
        "Heads selected by score variation on 12 development groups    /    Maps averaged over 288 held-out scenes",
        "Each label identifies a single head. The scale is shared within this figure.",
        labels,
    )
    sheet(
        "example",
        single,
        "The same heads on one scene",
        "Group 12    /    Diagonal layout    /    Contours show approximate object footprints on the patch grid",
        "Circle near center, square to the left and triangle at lower right. Head selection uses other groups.",
        labels,
        True,
    )


if __name__ == "__main__":
    collect()
    draw()
