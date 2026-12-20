"""Run from repo root with python -m experiments.visual_binding.key_fields.key_field_geometry."""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path("output/binding_circuit/competition-audit")
RESULTS = Path(__file__).parents[1] / "results"
OUT = RESULTS / "2026-12-16-key-field-geometry"
CACHE = ROOT.parent / "key-field-geometry.npz"


def rotate(z, t, pos):
    def table(name):
        parts = torch.from_numpy(z[name])[:, 0, pos].split([16, 24, 24] * 2, -1)
        return torch.cat([part[i % 3] for i, part in enumerate(parts)], -1).to(t.dtype)

    return t * table("cos") + torch.cat([-t[..., 64:], t[..., :64]], -1) * table("sin")


def collect():
    torch.set_num_threads(2)
    hashes = json.loads(
        (RESULTS / "2026-12-14-competition-audit/metrics.json").read_text()
    )["hashes"]
    source = json.loads((RESULTS / "2026-12-14-query-fields/source.json").read_text())
    axes = ROOT.parent / "native-query-translation/axes.npy"
    assert hashlib.sha256(axes.read_bytes()).hexdigest() == source["hashes"]["axes.npy"]
    a = torch.tensor(np.load(axes), dtype=torch.double)
    records = []
    sample = {}
    for i in range(12, 48):
        path = ROOT / f"group-{i}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name]
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        sl = slice(meta["start"], meta["end"])
        k = (
            torch.from_numpy(z["k"])
            .view(torch.bfloat16)[:, :, sl]
            .reshape(8, 12, 256, 4, 128)
        )
        k = rotate(z, k.transpose(2, 3), sl).double() / 128**0.5
        query = torch.from_numpy(z["q"]).view(torch.bfloat16).reshape(8, 12, 4, 7, 128)
        q = rotate(z, query, slice(-1, None)).double()
        scores = q @ k.mT
        torch.testing.assert_close(
            scores,
            torch.from_numpy(z["scores"]).double().reshape_as(scores),
            atol=0.002,
            rtol=0.0003,
        )
        p = torch.from_numpy(z["weights"]).double().reshape_as(scores)
        mass = p.sum(-1, keepdim=True)
        assert ((mass > 0) & (mass < 1)).all()
        p = p / mass
        torch.testing.assert_close(scores.softmax(-1), p, atol=0.002, rtol=0.01)
        f = k - k.mean(-2, keepdim=True)
        vals, u = torch.linalg.eigh(f.mT @ f)
        vals, u = vals.flip(-1), u.flip(-1)
        assert vals.min() > -1e-9
        vals = vals.clamp_min(0)
        native = (q @ u).square().sum(-2) * vals
        torch.testing.assert_close(native.sum(-1), (q @ f.mT).square().sum((-1, -2)))
        v = rotate(z, a.T.reshape(2, 12, 4, 7, 128), slice(-1, None))
        fields = (v[None] @ k[:, None].mT).movedim(1, -1)
        uniform = fields - fields.mean(-2, keepdim=True)
        centered = fields - (p[..., None] * fields).sum(-2, keepdim=True)
        grams = torch.stack(
            [(uniform.mT @ uniform) / 256, centered.mT @ (p[..., None] * centered)], 1
        )
        if i == 12:
            # Fixed example, first KV group in each of three layers.
            op = f[0, [0, 5, 11], 0]
            left, sigma, right = torch.linalg.svd(op, full_matrices=False)
            torch.testing.assert_close((left * sigma[:, None]) @ right, op)
            torch.testing.assert_close(sigma.square(), vals[0, [0, 5, 11], 0])
            signs = left.gather(1, left.abs().argmax(1, keepdim=True)).sign()
            sample = dict(
                modes=(left * signs).numpy(),
                masks=z["masks"][0],
                gram=(a.T @ a).numpy(),
            )
        records.append(
            (vals.numpy(), native.numpy(), grams.sum((3, 4)).numpy(), meta["near"])
        )
        print(i, flush=True)
    np.savez_compressed(
        CACHE,
        **sample,
        **dict(
            zip(["energy", "native", "metrics", "near"], map(np.stack, zip(*records)))
        ),
    )


def draw():
    sys.path.insert(0, str(Path.home() / ".codex/skills/data-visualization/scripts"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    from dataviz_style import resolve_style
    from matplotlib_backend import add_notes, apply_theme, export_figure

    OUT.mkdir(exist_ok=True)
    z = np.load(CACHE)
    style = resolve_style("academic-neutral", "matplotlib")
    apply_theme(style)
    ramp = style["scales"]["diverging"]
    cmap = LinearSegmentedColormap.from_list(
        "fields",
        [np.array(to_rgb(ramp[0])) ** 2, *ramp, np.array(to_rgb(ramp[-1])) ** 2],
    )
    colors = style["scales"]["categoricalStroke"]
    source = "Qwen2-VL-7B   /   Competition audit, groups 12–47   /   36 groups × 8 layouts   /   Post-mRoPE visual keys"

    def finish(fig, name, title, subtitle, caption):
        add_notes(
            fig,
            title=title,
            subtitle=subtitle,
            source=source,
            caption=caption,
            subtitle_y=0.90,
            x=0.055,
            footer_y=0.035,
            style=style,
            reserve_layout=False,
        )
        export_figure(fig, OUT / name, formats=["png"], dpi=480, style=style)
        plt.close(fig)

    e = z["energy"]
    fractions = e / e.sum(-1, keepdims=True)
    modes = z["modes"][:, :, :6]
    limit = abs(modes).max()
    fig, axes = plt.subplots(3, 6, figsize=(12, 7.4))
    fig.subplots_adjust(
        left=0.075, right=0.92, top=0.81, bottom=0.15, wspace=0.09, hspace=0.27
    )
    for i, layer in enumerate([16, 21, 27]):
        for j, ax in enumerate(axes[i]):
            im = ax.imshow(
                modes[i, :, j].reshape(16, 16),
                vmin=-limit,
                vmax=limit,
                cmap=cmap,
                interpolation="nearest",
            )
            ax.contour(
                z["masks"].sum(0).reshape(16, 16),
                levels=[0.12],
                linewidths=0.6,
                colors="0.25",
            )
            ax.set_title(f"{fractions[0,0,layer-16,0,j]:.1%}", fontsize=10, pad=3)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"L{layer}", fontsize=12)
            if i == 0:
                ax.text(
                    0.5,
                    1.22,
                    f"Mode {j+1}",
                    ha="center",
                    transform=ax.transAxes,
                    weight="bold",
                )
    fig.colorbar(im, cax=fig.add_axes([0.935, 0.21, 0.011, 0.54]))
    finish(
        fig,
        "atlas",
        "Spatial modes of the visual keys",
        "Group 12, diagonal layout   /   First KV group in each layer   /   Percentages give each mode’s share of centered key energy",
        "Unit spatial modes with the largest absolute entry oriented positive. Contours mark object footprints. Each row has its own SVD.",
    )
    rng = np.random.default_rng(20261216)
    draws = rng.integers(36, size=(4000, 36))

    def interval(values):
        return np.quantile(values[draws].mean(1), [0.025, 0.975], axis=0)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 6.1))
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.23, top=0.77, wspace=0.28)
    summary = {}
    ranks = []
    for j, (key, label) in enumerate(
        [("energy", "Key operator"), ("native", "Native scores")]
    ):
        raw = z[key]
        cum = raw.cumsum(-1) / raw.sum(-1, keepdims=True)
        rank = ((cum < 0.9).sum(-1) + 1).mean((1, 3))
        ranks.append(rank)
        curves = cum.mean((1, 2, 3))
        x = np.arange(1, 129)
        left.plot(x, 100 * curves.mean(0), label=label, color=colors[j], lw=2)
        left.fill_between(x, *interval(curves) * 100, alpha=0.23, color=colors[j])
        layers = np.arange(16, 28)
        right.errorbar(
            layers + (j - 0.5) * 0.19,
            rank.mean(0),
            yerr=abs(interval(rank) - rank.mean(0)),
            color=colors[j],
            fmt="o-",
            capsize=2,
        )
        summary[key] = dict(
            cumulative=curves.mean(0).tolist(),
            rank90=rank.mean(0).tolist(),
            mean_rank90=rank.mean(),
            rank_ci=interval(rank).tolist(),
        )
    left.set_xscale("log", base=2)
    left.set_xticks(2 ** np.arange(8), 2 ** np.arange(8))
    left.set(
        xlabel="Leading key modes retained",
        ylabel="Cumulative energy (%)",
        ylim=(0, 103),
    )
    left.legend(loc="lower right")
    right.set(xticks=layers, xlabel="Decoder layer", ylabel="Mean modes to reach 90%")
    left.set_title("All layers and layouts", loc="left")
    right.set_title("Concentration by layer", loc="left")
    delta = ranks[0] - ranks[1]
    summary["paired_rank_difference_ci"] = interval(delta).tolist()
    finish(
        fig,
        "spectrum",
        "Native scores concentrate in fewer key modes in several late layers",
        "Both curves follow the same descending singular-value order. Native energy sums squared projections across seven query heads per KV group.",
        "Equal weight per image and KV group within layer. Bands and bars show pointwise 95% scene-group bootstrap intervals.",
    )
    # Coefficients along fitted horizontal and vertical axes, with area matched once per metric.
    metrics = z["metrics"].sum(3)
    gram = z["gram"]
    matrices = np.stack(
        [
            np.broadcast_to(gram, metrics[:, :, 0].shape),
            metrics[:, :, 0],
            metrics[:, :, 1],
        ],
        2,
    )
    scale = np.linalg.det(matrices.mean((0, 1))) ** 0.5
    theta = np.linspace(0, 2 * np.pi, 401)
    rays = np.array([np.cos(theta), np.sin(theta)])
    fig, axs = plt.subplots(1, 3, figsize=(12, 5.9))
    fig.subplots_adjust(left=0.065, right=0.97, top=0.76, bottom=0.24, wspace=0.24)
    examples = [matrices[0, 3], matrices[0, z["near"][0]], matrices.mean((0, 1))]
    for ax, ms, title in zip(
        axs,
        examples,
        ["Group 12   /   Far", "Group 12   /   Near", "Mean metric   /   All layouts"],
    ):
        for j, label in enumerate(["Query norm", "Score RMS", "Visual Fisher"]):
            radius = np.sqrt(scale[j] / np.einsum("it,ij,jt->t", rays, ms[j], rays))
            pts = rays * radius
            assert np.max(abs(pts)) < 1.95
            ax.plot(*pts, color=colors[j], lw=2, ls=["-", "--", "-."][j], label=label)
        ax.set(
            aspect="equal",
            xlim=(-2, 2),
            ylim=(2, -2),
            xticks=range(-2, 3),
            yticks=range(-2, 3),
            xlabel="Horizontal coefficient",
        )
        ax.set_title(title, fontsize=11)
    axs[0].set_ylabel("Vertical coefficient")
    fig.legend(
        *axs[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.107),
        ncol=3,
    )
    finish(
        fig,
        "ellipses",
        "Equal query lengths can produce different spatial responses",
        "Frozen axes   /   336 heads summed after squaring   /   Fisher uses native attention conditional on the image   /   Positive y points down",
        "Each metric uses one fixed contour level across panels, chosen for equal area in the mean panel. Contours show local geometry.",
    )
    summary["mean_metrics"] = matrices.mean((0, 1)).tolist()
    summary["levels"] = scale.tolist()
    # Largest relative change in response norm over all nonzero plane edits.
    far = metrics[:, 3]
    near = metrics[np.arange(len(metrics)), z["near"]]
    whitener = np.linalg.inv(np.linalg.cholesky(far))

    def peak_change(other):
        ratios = np.linalg.eigvalsh(whitener @ other @ whitener.swapaxes(-2, -1))
        return abs(np.sqrt(ratios) - 1).max(-1)

    paired = peak_change(near)
    off_diagonal = ~np.eye(len(far), dtype=bool)
    across = peak_change(far[:, None])[off_diagonal]
    summary["peak_relative_norm_change"] = dict(
        columns=["score", "conditional_fisher"],
        far_to_near=paired.tolist(),
        paired_median=np.median(paired, axis=0).tolist(),
        all_ordered_distinct_far_groups_median=np.median(across, axis=0).tolist(),
    )

    np.savez_compressed(
        OUT / "geometry.npz",
        singular_values=np.sqrt(e),
        native_energy=z["native"],
        metrics=matrices,
        near=z["near"],
        modes=z["modes"],
        masks=z["masks"],
    )
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        collect()
    draw()
