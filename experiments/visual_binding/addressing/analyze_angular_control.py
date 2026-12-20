"""Summarize balanced fields and paired angular interventions."""

import hashlib, json
import numpy as np
from experiments.visual_binding.addressing.angular_control import OUT, SEED, ANGLES
from experiments.visual_binding.key_fields.shared_key_fields import ROOT


def fields():
    blocks = [np.load(ROOT / f"channels{i}.npz") for i in range(2)]
    np.testing.assert_array_equal(blocks[0]["tables"], blocks[1]["tables"])
    c, s = blocks[0]["tables"].astype(float)
    mean, channel = [np.mean([b[k] for b in blocks], 0) for k in ["mean", "channel"]]
    shared = mean.transpose(0, 2, 1) @ mean
    assert np.linalg.eigvalsh(channel - shared).min() > -1e-7
    prior = json.loads((OUT.parent / "2026-12-14-query-fields/source.json").read_text())
    paths = [
        ROOT.parent / "native-query-translation/axes.npy",
        ROOT.parent / "query-function/basis.npy",
    ]
    for p in paths:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == prior["hashes"][p.name]
    v = (
        np.vstack([np.load(paths[0]).T, np.load(paths[1])])
        .reshape(-1, 48, 7, 128)
        .astype(float)
    )
    v /= np.linalg.norm(v.reshape(len(v), -1), axis=1)[:, None, None, None]

    def score(v):
        q = v * c + np.concatenate([-v[..., 64:], v[..., :64]], -1) * s

        def energy(gram):
            return ((q @ gram) * q).sum((-1, -2))

        return np.stack([energy(shared), energy(channel)], -1)

    rng = np.random.default_rng(SEED)
    q = v[:2] * c + np.concatenate([-v[:2, ..., 64:], v[:2, ..., :64]], -1) * s
    maps = np.array([(q @ b["mean"].transpose(0, 2, 1)).mean((1, 2)) for b in blocks])
    e = score(v)
    rn = []
    for _ in range(32):
        r = rng.normal(size=v.shape)
        rn.append(
            score(
                r
                * np.linalg.norm(v, axis=-1, keepdims=True)
                / np.linalg.norm(r, axis=-1, keepdims=True)
            )
        )
    np.savez_compressed(OUT / "field_energy.npz", energy=e, random=rn, maps=maps)
    result = {}
    for label, ix in zip(
        ["X", "Y", "SV1–2", "SV3–4", "SV5–8", "SV9–16"],
        [
            slice(0, 1),
            slice(1, 2),
            slice(2, 4),
            slice(4, 6),
            slice(6, 10),
            slice(10, 18),
        ],
    ):

        def share(a):
            summed = a[..., ix, :, :].sum((-3, -2))
            return summed[..., 0] / summed[..., 1]

        control = share(np.array(rn))
        result[label] = dict(
            share=share(e),
            random_mean=control.mean(),
            random_range=[control.min(), control.max()],
        )
    result["all_keys"] = (
        np.trace(shared, axis1=-2, axis2=-1).sum()
        / np.trace(channel, axis1=-2, axis2=-1).sum()
    )
    y, x = np.mgrid[0:16, 0:16]
    result["coordinate_correlation"] = np.corrcoef(
        [*maps.mean(0), x.flatten(), y.flatten()]
    )[:2, 2:].tolist()
    result["map_reliability"] = (
        np.corrcoef(maps.reshape(4, -1))[:2, 2:].diagonal().tolist()
    )
    result["environment"] = json.loads((ROOT / "channels1.json").read_text())
    (OUT / "field.json").write_text(json.dumps(result, indent=2))
    print(result)


def summarize(rows, gap):
    targets = np.array([r["labels"] for r in rows])
    native = np.array([r["native"] for r in rows])
    base = np.array([r["base"] for r in rows])
    out = dict(
        native_hits=(native.argmax(-1) == targets).sum(0).tolist(),
        base_hits=int((base.argmax(1) == targets[:, 0]).sum()),
    )
    rng = np.random.default_rng(SEED)
    draws = rng.integers(len(rows), size=(5000, len(rows)))
    ids = [ANGLES.index(a) for a in [45 - gap, 45, 45 + gap]] if gap else [0, 1, 2]

    def paired(x):
        return [
            float(x.mean()),
            *np.quantile(x[draws].mean(1), [0.025, 0.975]).tolist(),
        ]

    for key in ["multi", "single", "random"]:
        y = np.array([r[key] for r in rows])
        d = {}
        if key != "random":
            d.update(
                zero_hits=int((y[:, 0].argmax(1) == targets[:, 0]).sum()),
                zero_max_abs=float(abs(y[:, 0] - base).max()),
            )
            y = y[:, 1:]
        pred = y.argmax(-1)
        hit = pred[:, ids] == targets[:, 1:]
        t = np.take_along_axis(
            y, np.broadcast_to(targets[:, None, :], (*y.shape[:2], 4)), 2
        )
        d.update(
            hits=hit.sum(0).tolist(),
            all_three=int(hit.all(1).sum()),
            rate=paired(hit.mean(1)),
            center=int((pred[:, ids] == targets[:, :1]).sum()),
            correct_by_prompt=(hit & (native.argmax(-1) == targets)[:, 1:])
            .sum(0)
            .tolist(),
        )
        if gap:
            diff = t[:, :, 1] - t[:, :, 3]
            advantage = diff[:, ids[0]] - diff[:, ids[2]]
            fixed = pred[:, [ANGLES.index(a) for a in (5, 40, 85)]] == targets[:, 1:]
            reachable = (pred[:, :, None] == targets[:, None, 1:]).any(1)
            d["oracle_all_three"] = int(reachable.all(1).sum())
            d.update(
                remapped_hits=fixed.sum(0).tolist(),
                remapped_all=int(fixed.all(1).sum()),
                remapped_gain=paired((fixed.mean(1) - hit.mean(1))),
                crossover=paired(advantage),
                positive=int((advantage > 0).sum()),
                both_ends=int(hit[:, [0, 2]].all(1).sum()),
                middle_peak=paired(
                    (t[:, ids[1], 2] - t[:, ids[1], [1, 3]].mean(1))
                    - (
                        t[:, [ids[0], ids[2]], 2]
                        - t[:, [ids[0], ids[2]]][:, :, [1, 3]].mean(2)
                    ).mean(1)
                ),
                counts=(pred[:, :, None] == targets[:, None, :]).sum(0).tolist(),
            )
        out[key] = d
    return out


def evaluate():
    result = {}
    for gap in [0, 30, 20]:
        path = OUT / f"gap{gap}.json"
        if not path.exists():
            continue
        result[gap] = summarize(json.loads(path.read_text())["rows"], gap)
        print(gap, json.dumps(result[gap]["native_hits"]))
        for name in ["multi", "single", "random"]:
            print(name, {k: v for k, v in result[gap][name].items() if k != "counts"})
    (OUT / "behavior.json").write_text(json.dumps(result, indent=2))


def full():
    output = {}
    for gap in [0, 30, 20]:
        groups = []
        for start in [36, 60]:
            f = OUT / f"full{start}_gap{gap}.json"
            if not f.exists():
                continue
            rows = json.loads(f.read_text())["rows"]
            assert [r["i"] for r in rows] == list(range(start, start + 24))
            groups += rows
            output[f"{start}-{gap}"] = summarize(rows, gap)
        if len(groups) == 48:
            output[f"pooled-{gap}"] = summarize(groups, gap)
    (OUT / "full.json").write_text(json.dumps(output, indent=2))
    return output


def plot(data):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path.home() / ".codex/skills/data-visualization/scripts"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from dataviz_style import resolve_style
    from matplotlib_backend import add_notes, apply_theme, export_figure

    style = resolve_style("academic-neutral", "matplotlib")
    apply_theme(style)
    colors = style["scales"]["categoricalStroke"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), sharex=True, sharey=True)
    fig.subplots_adjust(
        top=0.81, bottom=0.2, hspace=0.32, wspace=0.12, left=0.085, right=0.96
    )
    for i, gap in enumerate([30, 20]):
        for j, key in enumerate(["multi", "single"]):
            ax = axes[i, j]
            d = data[f"pooled-{gap}"][key]
            title = ["Multi-layer Q", "Single L21 write"][j]
            ax.set_title(
                f"{title}    /    {gap}° apart    /    {sum(d['hits'])}/144",
                fontsize=11,
                loc="left",
            )
            counts = np.array(d["counts"])
            for k, (y, t) in enumerate(zip(counts.T[1:], [45 - gap, 45, 45 + gap])):
                ax.plot(
                    ANGLES,
                    100 * y / 48,
                    color=colors[k],
                    lw=2,
                    label=["Lower angle", "Middle", "Higher angle"][k],
                )
                ax.scatter(
                    t, 100 * y[ANGLES.index(t)] / 48, s=53, color=colors[k], zorder=5
                )
            ax.plot(
                ANGLES,
                100 * (48 - counts[:, 1:].sum(1)) / 48,
                ls="--",
                color=colors[3],
                label="Center or absent",
            )
            ax.set(
                xlim=(3, 87), ylim=(-2, 103), xticks=[5, 15, 25, 35, 45, 55, 65, 75, 85]
            )
            if not j:
                ax.set_ylabel("Color wins (%)")
            if i:
                ax.set_xlabel("Command angle (degrees)")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, 0.094),
    )
    add_notes(
        fig,
        title="Three competing objects in the same quadrant",
        subtitle="Dots mark commands at the physical target angles. Each curve follows one object’s color as the edit rotates.",
        source="Qwen2-VL-7B   /   Two sets of 24 paired scenes   /   Fixed norm per method   /   Mirrored into the first quadrant",
        caption="Top row targets at 15°, 45°, 75°. Bottom row at 25°, 45°, 65°. Counts use all six candidate colors.",
        x=0.055,
        subtitle_y=0.9,
        footer_y=0.03,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / "angles", formats=["png"], dpi=480, style=style)
    plt.close(fig)
    from matplotlib.colors import LinearSegmentedColormap, to_rgb

    ramp = style["scales"]["diverging"]
    cmap = LinearSegmentedColormap.from_list(
        "fields",
        [np.array(to_rgb(ramp[0])) ** 2, *ramp, np.array(to_rgb(ramp[-1])) ** 2],
    )
    stats = json.loads((OUT / "field.json").read_text())
    maps = np.load(OUT / "field_energy.npz")["maps"].mean(0).reshape(2, 16, 16) * 1000
    fig, axs = plt.subplots(
        1, 3, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1, 1, 1.36]}
    )
    fig.subplots_adjust(left=0.05, right=0.97, top=0.74, bottom=0.24, wspace=0.36)
    for i, ax in enumerate(axs[:2]):
        im = ax.imshow(
            maps[i],
            cmap=cmap,
            vmin=-abs(maps).max(),
            vmax=abs(maps).max(),
            interpolation="nearest",
        )
        ax.set_title(["Horizontal edit", "Vertical edit"][i], loc="left")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=list(axs[:2]), shrink=0.83, pad=0.02)
    ax = axs[2]
    labels = list(stats)[:6]
    for i, label in enumerate(labels):
        row = stats[label]
        ax.plot(
            np.array(row["random_range"]) * 100,
            [i, i],
            color=colors[1],
            lw=3,
            label="Random range" if i == 0 else None,
        )
        ax.scatter(
            row["share"] * 100,
            i,
            color=colors[0],
            s=42,
            label="Observed" if i == 0 else None,
        )
    ax.set(yticks=range(6), yticklabels=labels, xlim=(12, 32), ylim=(5.6, -0.65))
    ax.set_title("Shared energy (%)", loc="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0, -0.32), ncol=2, fontsize=9)
    add_notes(
        fig,
        title="The fitted directions retain a spatial gradient across balanced layouts",
        subtitle="Maps show mean centered scores × 1,000 per unit edit. The energy comparison preserves each head separately.",
        source="Qwen2-VL-7B   /   512 layouts   /   L16–27   /   32 random draws matched to each direction’s per-head norm",
        x=0.05,
        subtitle_y=0.88,
        footer_y=0.045,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / "fields", formats=["png"], dpi=480, style=style)
    plt.close(fig)


if __name__ == "__main__":
    fields()
    evaluate()
    plot(full())
