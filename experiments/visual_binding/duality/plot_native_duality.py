"""Spatial pairing, natural coefficient traces and paired intervention summaries."""

from experiments.visual_binding.addressing.plot_address import plt, colors, style, add_notes, export_figure
from experiments.visual_binding.duality.native_duality import OUT, np, json


def save(fig, name, title, subtitle, caption):
    add_notes(
        fig,
        title=title,
        subtitle=subtitle,
        caption=caption,
        source="Qwen2-VL-7B-Instruct   /   Synthetic scenes   /   Zero-based blocks",
        x=0.05,
        subtitle_y=0.91,
        footer_y=0.018,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / name, formats=["png"], dpi=480, style=style)
    plt.close(fig)


def maps():
    v = np.load(OUT / "movement.npz")
    results = json.loads((OUT / "movement.json").read_text())
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(
        2, 4, left=0.075, right=0.978, bottom=0.17, top=0.81, hspace=0.56, wspace=0.36
    )
    x, y = v["anchors"].T
    for j, (key, name) in enumerate(
        zip(
            ["dual", "native", "cross", "cross_remaining"],
            ["Frozen XY", "Natural", "Cross-identity", "Cross, residual"],
        )
    ):
        a = fig.add_subplot(gs[0, j])
        g = v[key].mean(0)
        g = g / np.trace(g, axis1=1, axis2=2).mean() * 1.65
        a.scatter(x, y, c="#8a939a", s=5)
        for k in range(2):
            a.quiver(
                x,
                y,
                g[:, k, 0],
                g[:, k, 1],
                angles="xy",
                scale_units="xy",
                scale=1,
                width=0.009,
                color=colors[k],
            )
        a.set(
            xlim=(-5, 7.5),
            ylim=(7.5, -5),
            xticks=[-4, 0, 4],
            yticks=[-4, 0, 4],
            aspect="equal",
        )
        a.set_title(name, fontsize=11)
        if not j:
            a.set_ylabel("Y (patches)")
    for j in range(2):
        a = fig.add_subplot(gs[1, 2 * j : 2 * j + 2])
        for n, (k, name) in enumerate(
            zip(
                ["native", "xy", "fixed", "remaining"],
                ["Natural", "XY", "XY + radial", "Remaining"],
            )
        ):
            data = results["distance"][k]
            z = [100 * r["rate"] if j == 0 else r["gain"] for r in data]
            a.plot(range(6), z, "o-", label=name, color=colors[n], markersize=4)
        a.set_xticks(range(6), ["0", "≤2", "2–4", "4–6", "6–8", ">8"])
        a.set_xlabel("Source–receiver distance (patches)")
        a.set_title(
            ["Positive symmetric part (%)", "Mean diagonal gain (score / patch²)"][j],
            fontsize=11,
        )
        if j:
            a.axhline(0, lw=0.7, color="#677381")
        else:
            a.legend(
                frameon=False,
                fontsize=8,
                ncol=2,
                loc="lower left",
                bbox_to_anchor=(0.01, 0.16),
            )
    save(
        fig,
        "pairing",
        "Natural matching transfers best at the same location",
        "Top: mean responses to horizontal and vertical motion, blue and green, scaled per panel. Bottom: all cross-identity pairs.",
        "Each source has 15 receivers with different shape and color. The top cross panels use one cyclic receiver. Distance bins exclude their lower edge.",
    )


def trace():
    fig, ax = plt.subplots(2, 3, figsize=(12, 8))
    fig.subplots_adjust(
        left=0.125, right=0.916, bottom=0.164, top=0.805, wspace=0.12, hspace=0.32
    )
    tokens = [
        "vision end",
        "What",
        "color",
        "is",
        "the",
        "shape",
        "?",
        "Answer",
        "with",
        "one",
        "word",
        ".",
        "end",
        "newline",
        "start",
        "assistant",
        "last",
    ]
    for i, key in enumerate(["movement", "grid"]):
        z = np.load(OUT / f"{key}.npz")["trace"]
        for j, name in enumerate(["X", "Y", "Radius squared"]):
            a = ax[i, j]
            im = a.imshow(
                z[:, :, j].T,
                cmap="RdBu_r",
                aspect="auto",
                vmin=-1,
                vmax=1,
                interpolation="nearest",
            )
            a.set_xticks([0, 5, 10, 15, 20, 25, 27])
            a.set_yticks(range(17), tokens if j == 0 else [""] * 17, fontsize=8)
            a.grid(False)
            if not j:
                a.set_ylabel(["Moving object", "Changing referent"][i])
            if not i:
                a.set_title(name)
            else:
                a.set_xlabel("Block output")
    fig.colorbar(
        im, cax=fig.add_axes([0.932, 0.20, 0.012, 0.56]), ticks=[-1, -0.5, 0, 0.5, 1]
    )
    save(
        fig,
        "trace",
        "Location is detectable before the final readout",
        "Within-scene correlation of a fixed L22–27 readout applied to each normalized residual. The probe is held constant across blocks.",
        "Rows above the shape word cannot see the question’s referent. A zero denotes no correlation or no variation. Correlation alone does not measure causal use.",
    )


def causal():
    results = json.loads((OUT / "grid.json").read_text())["behavior"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.2))
    fig.subplots_adjust(left=0.185, right=0.968, top=0.77, bottom=0.207, wspace=0.22)
    for j, (k, name) in enumerate(
        zip(
            ["q", "h", "probe"],
            ["Visual Q scores", "L21 steering span", "L21 readout span"],
        )
    ):
        a = axes[j]
        z = results[k]
        for n, m in enumerate(
            ["xy", "radial", "both", "orth", "random", "field", "full", "restore"]
        ):
            x, l, r = z[m]["loss"]
            a.errorbar(
                x,
                n,
                xerr=[[x - l], [r - x]],
                fmt="o",
                color=colors[0 if n < 3 else 1 if n < 6 else 2],
                capsize=3,
            )
        a.set_yticks(
            range(8),
            (
                [
                    "Remove XY",
                    "Remove radial",
                    "Remove both",
                    "Matched remainder",
                    "Random, norm",
                    "Random, field",
                    "Full difference",
                    "Restore both only",
                ]
                if not j
                else [""] * 8
            ),
            fontsize=10,
        )
        a.set_xlim(-1, 19)
        a.axvline(0, color="#77818a", lw=0.8)
        a.set_title(name, fontsize=11)
        a.invert_yaxis()
        a.set_xlabel("Margin loss (logits)")
    save(
        fig,
        "ablation",
        "Target-relative removal during ordinary binding",
        "Positive values indicate a weaker target answer relative to the center. Bars show 95% scene-bootstrap intervals.",
        "48 images × 3 peripheral prompts. Random controls average three directions. Field matching is approximate for L21 writes.",
    )


if __name__ == "__main__":
    maps()
    trace()
    causal()
