"""Position and displacement geometry along natural trajectories."""

from experiments.visual_binding.addressing.plot_address import plt, colors, style, add_notes, export_figure
from experiments.visual_binding.geometry.analyze_functional_geometry import (
    TEST,
    np,
    json,
    OUT,
    CACHE,
    SPACES,
    I,
    N,
    P,
    edge,
)

labels = [
    "L15 referent",
    "L21 last token",
    "Natural Q",
    "Fixed K scores",
    "Image K scores",
    "Visual attention",
    "Fixed K · pooled",
    "Image K · pooled",
    "Attention · pooled",
]


def save(fig, name, title, subtitle, caption):
    add_notes(
        fig,
        title=title,
        subtitle=subtitle,
        caption=caption,
        source="Qwen2-VL-7B-Instruct   /   24 scenes × 81 positions   /   L16–27 for Q and visual fields",
        x=0.043,
        subtitle_y=0.914,
        footer_y=0.017,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / name, formats=["png"], dpi=480, style=style)
    plt.close(fig)


def maps(g):
    gs = g.reshape(24, N, 24, N)
    g = gs[np.arange(24), :, np.arange(24), :].astype(float)
    mats = []
    for axis in range(2):
        a, b = edge(axis, 1)
        d = I[b] - I[a]
        w = d @ g @ d.T
        norm = np.sqrt(np.diagonal(w, axis1=1, axis2=2))
        c = (w / norm[:, :, None] / norm[:, None, :]).mean(0)
        np.fill_diagonal(c, np.nan)
        bins = P[a, axis]
        mats.append(
            [
                [np.nanmean(c[np.ix_(bins == i, bins == j)]) for j in range(-4, 4)]
                for i in range(-4, 4)
            ]
        )
    return np.mean(mats, 0)


def aligned():

    raw = np.load(OUT / "pooled.npz")
    stats = json.loads((OUT / "aligned.json").read_text())
    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    fig.subplots_adjust(
        left=0.128, right=0.956, top=0.808, bottom=0.132, hspace=0.22, wspace=0.21
    )
    a, b = edge(0, 1)
    for row, key in enumerate(stats):
        z = raw[key + "_raw"].reshape(24, 81, 16, 16)[TEST].astype(float)
        dz = (z[:, b] - z[:, a]).mean(0)
        maps = []
        for x, y in [(-3, -2), (2, 2)]:
            maps.append(dz[(P[a] == [x, y]).all(1)][0])
        maps.extend(
            [
                dz.mean(0),
                np.mean(
                    [v[4 + y : 12 + y, 4 + x : 12 + x] for v, (x, y) in zip(dz, P[a])],
                    0,
                ),
            ]
        )
        lim = np.max(np.abs(maps[-1]))
        for j, m in enumerate(maps):
            ax = axes[row, j]
            ax.imshow(m, cmap="RdBu", vmin=-lim, vmax=lim, interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if not row:
                ax.set_title(
                    [
                        "Start (−3, −2)",
                        "Start (+2, +2)",
                        "Mean · image frame",
                        "Mean · target frame",
                    ][j],
                    fontsize=11,
                )
            if not j:
                ax.set_ylabel(
                    ["Fixed K scores", "Image K scores", "Visual attention"][row]
                )
            if j == 3:
                ax.set_xlabel(
                    f"Aligned cosine  {stats[key]['aligned'][0]:.3f}", fontsize=9
                )
    save(
        fig,
        "frames",
        "How the field changes for a one-patch move to the right",
        "Blue indicates an increase and red a decrease. Each row shares a scale clipped at the target-frame peak.",
        "Pooled heads, 16 test scenes. The final column shows an 8 × 8 crop around the initial target. Cosines use the full overlap and both axes.",
    )


def main():
    aligned()
    data = json.loads((OUT / "summary.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(13, 7))
    fig.subplots_adjust(left=0.18, right=0.977, top=0.749, bottom=0.18, wspace=0.22)
    for col, (ax, title, keys, names) in enumerate(
        zip(
            axes,
            [
                "Spatial variance explained",
                "One-patch cosine",
                "Held-out increment prediction",
            ],
            [
                ["xy", "additive"],
                ["other_interval", "same_interval"],
                ["constant", "operator"],
            ],
            [
                ["Linear XY", "Row + column"],
                ["Different interval", "Same interval"],
                ["Constant", "Affine operator"],
            ],
        )
    ):
        for j, k in enumerate(keys):
            z = np.array(
                [(data[s]["steps"]["1"] if col else data[s])[k] for s in SPACES]
            )
            ax.errorbar(
                z[:, 0],
                np.arange(9) + 0.13 * (2 * j - 1),
                xerr=np.abs(z[:, 1:] - z[:, :1]).T,
                fmt=["o", "s"][j],
                color=colors[j],
                label=names[j],
                ms=5,
                lw=1.3,
            )
        ax.set(
            ylim=(8.55, -0.55),
            yticks=np.arange(9),
            yticklabels=labels if not col else [],
        )
        ax.axhline(5.5, color="#8293a4", lw=0.8)
        ax.axvline(0, color="#8293a4", lw=0.8)
        ax.set_xlim(min(-0.04, ax.get_xlim()[0]), 1.03)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", alpha=0.25)
        ax.set_title(title, pad=32, fontsize=12)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1),
            frameon=False,
            ncol=2,
            fontsize=9,
            columnspacing=0.7,
            handletextpad=0.3,
        )
    save(
        fig,
        "geometry",
        "Position structure and displacement transfer",
        "Each trajectory moves one target on a 9 × 9 grid. Pooled fields average 336 heads before measuring geometry.",
        "Bars show 95% scene bootstrap intervals. Prediction uses 16 held-out scenes and unseen starts. Zero predicts no change.",
    )
    z = np.load(CACHE / "grams.npz")
    fig, axes = plt.subplots(2, 4, figsize=(12, 7.6))
    fig.subplots_adjust(
        left=0.068, right=0.91, top=0.793, bottom=0.155, hspace=0.4, wspace=0.24
    )
    from matplotlib.colors import TwoSlopeNorm

    for ax, j in zip(axes.flat, [0, 2, 3, 4, 1, 5, 6, 7]):
        m = maps(z[SPACES[j]])
        im = ax.imshow(
            m, cmap="RdBu", norm=TwoSlopeNorm(0, -1, 1), interpolation="nearest"
        )
        ax.grid(False)
        ax.set(
            xticks=range(8),
            yticks=range(8),
            xticklabels=range(-4, 4),
            yticklabels=range(-4, 4),
        )
        ax.set_title(labels[j], fontsize=11)
    fig.colorbar(
        im, cax=fig.add_axes([0.93, 0.2, 0.012, 0.54]), ticks=[-1, -0.5, 0, 0.5, 1]
    )
    save(
        fig,
        "steps",
        "Does the same step point in the same direction?",
        "Both axes index where a one-patch move begins along its direction of travel. Blue indicates positive cosine.",
        "Diagonal cells compare different rows or columns at the same interval. Each cell averages horizontal and vertical moves over 24 scenes.",
    )


if __name__ == "__main__":
    main()


def paired():
    from experiments.visual_binding.geometry.address_alignment import NAMES

    d = json.loads((OUT / "paired.json").read_text())
    fig = plt.figure(figsize=(12, 8.8))
    gs = fig.add_gridspec(
        2,
        6,
        left=0.10,
        right=0.97,
        bottom=0.135,
        top=0.805,
        hspace=0.42,
        wspace=0.96,
        height_ratios=[1.24, 1],
    )
    tick = ["x", "y", "x²", "y²"]
    for i, (title, v) in enumerate(
        [
            ("Mean pairing · logits", d["trained"]["cross"]["matrix"]),
            ("Mean direction cosine", d["trained"]["cross"]["cosine"]),
            (
                "Interaction energy · %",
                np.array(d["trained"]["cross"]["energy_fraction"]) * 100,
            ),
        ]
    ):
        a = fig.add_subplot(gs[0, i * 2 : i * 2 + 2])
        v = np.array(v)
        lim = abs(v).max()
        a.imshow(
            v, cmap="Blues" if i == 2 else "RdBu", vmin=0 if i == 2 else -lim, vmax=lim
        )
        a.grid(False)
        for (x, y), z in np.ndenumerate(v):
            a.text(
                y,
                x,
                format(z, [".3f", ".2f", ".1f"][i]),
                color="white" if abs(z) > 0.61 * lim else "#162c42",
                ha="center",
                va="center",
                fontsize=10,
            )
        a.set(xticks=range(4), yticks=range(4), xticklabels=tick, yticklabels=tick)
        if i == 0:
            a.set_ylabel("Q feature")
        a.set_xlabel("K feature")
        a.set_title(title, fontsize=12)
    for i, key in enumerate(["cross", "same"]):
        ax = fig.add_subplot(gs[1, i * 3 : i * 3 + 3])
        models = ["axes", "quadratic", "relative", "spike"]
        for j, n in enumerate(NAMES):
            z = np.array([d[n][key]["interaction_" + k]["stacked"] for k in models])
            y = np.arange(4) + [0, -0.12, 0, 0.12][j]
            if j == 0:
                ax.errorbar(
                    z[:, 0],
                    y,
                    xerr=abs(z[:, 1:] - z[:, :1]).T,
                    color=colors[0],
                    fmt="o",
                    ms=6,
                    label="Trained",
                )
            else:
                ax.scatter(
                    z[:, 0],
                    y,
                    marker="x",
                    s=26,
                    c="#a35624",
                    label="Random seeds" if j == 1 else None,
                )
        ax.axvline(0, lw=0.8, c="#888888")
        ax.set(
            xlim=(-0.065, 1),
            ylim=(3.45, -0.55),
            yticks=range(4),
            yticklabels=["x·x + y·y", "4 × 4", "Offset", "Coincidence"],
            xlabel="Held-out interaction score",
        )
        ax.grid(axis="y", visible=False)
        ax.set_title(
            ["Crossed Q and object K", "Same-image score field"][i], fontsize=12
        )
        if not i:
            ax.legend(loc="lower right", fontsize=9, frameon=False)
    add_notes(
        fig,
        title="Four spatial features pair across inputs",
        subtitle="Top matrices summarize trained heads on 16 test scenes. Bottom panels also hold out 40 query positions.",
        source="Qwen2-VL-7B   /   L16–27   /   336 heads",
        caption="Interaction removes both position main effects. Bars show 95% scene bootstrap intervals for the trained model.",
        x=0.045,
        subtitle_y=0.91,
        footer_y=0.019,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / "paired", formats=["png"], dpi=480, style=style)
    plt.close(fig)


def switch():
    """Contrast frozen transfer, predictions on other layouts and descriptive fits."""
    d = json.loads((OUT / "switch.json").read_text())
    methods = [
        "xy",
        "four",
        "gain",
        "scales",
        "same_xy",
        "samefit",
        "oracle_xy",
        "oracle_shared",
        "oracle_heads",
    ]
    names = [
        "Transfer · XY",
        "Transfer · four",
        "Fit one gain",
        "Fit four gains",
        "Refit XY",
        "Refit four",
        "Oracle · XY",
        "Oracle · four",
        "Oracle · per head",
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 7.5))
    fig.subplots_adjust(left=0.185, right=0.98, top=0.745, bottom=0.174, wspace=0.16)
    for j, (ax, key, title) in enumerate(
        zip(
            axes,
            ["score", "conditional", "raw"],
            [
                "Centered logits",
                "Within-image attention",
                "Visual attention incl. mass",
            ],
        )
    ):
        for c, panel in enumerate(["matched", "legacy"]):
            vals = (
                np.array([d[panel]["metrics"][m + "/" + key]["score"] for m in methods])
                * 100
            )
            ax.errorbar(
                vals[:, 0],
                np.arange(len(methods)) + 0.12 * (c * 2 - 1),
                xerr=np.abs(vals[:, 1:] - vals[:, :1]).T,
                fmt=["o", "s"][c],
                color=colors[c],
                ms=5,
                lw=1.4,
                label=["New layouts", "Legacy grid"][c],
            )
        for y in [1.5, 5.5]:
            ax.axhline(y, color="#91a1b1", lw=0.8)
        ax.set(
            yticks=np.arange(9),
            yticklabels=names if not j else [],
            ylim=(8.52, -0.52),
            xlim=(0, 90),
            xticks=[0, 20, 40, 60, 80],
            xlabel="Change explained (%)",
        )
        ax.grid(axis="y", visible=False)
        ax.set_title(title, pad=10, fontsize=12)
    axes[1].legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.09), frameon=False, ncol=2
    )
    add_notes(
        fig,
        title="Changing the referent with fixed visual keys",
        subtitle="Transfer uses moving-object directions. Calibration and refits exclude the test layout. Oracle fits see the target score.",
        caption="95% bootstrap intervals. The right panel keeps source text logits fixed. The two panels on the left exclude visual mass.",
        source="Qwen2-VL-7B   /   144 images   /   1,728 ordered switches",
        x=0.04,
        subtitle_y=0.913,
        footer_y=0.017,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / "switch", formats=["png"], dpi=480, style=style)
    plt.close(fig)
