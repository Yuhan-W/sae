"""Visualize held-out third-axis scores and realized attention."""

from experiments.visual_binding.addressing.plot_address import plt, colors, style, add_notes, export_figure
from experiments.visual_binding.duality.radial_control import OUT, read, f, POS, RAY_G, np, load, rot, CACHE


def save(fig, name, title, subtitle, caption):
    add_notes(
        fig,
        title=title,
        subtitle=subtitle,
        caption=caption,
        source="Qwen2-VL-7B   /   Frozen spatial commands",
        x=0.05,
        subtitle_y=0.909,
        footer_y=0.021,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / name, formats=["png"], dpi=480, style=style)
    plt.close(fig)


def ray():
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(
        3,
        6,
        left=0.069,
        right=0.979,
        top=0.8,
        bottom=0.145,
        hspace=0.4,
        wspace=0.28,
        height_ratios=[0.93, 1.1, 1.1],
    )
    r = read("scan_test")["rows"][1]
    assert r["i"] == 469
    image = f.scene(469, "ray")[0]
    a = fig.add_subplot(gs[0, 0])
    a.imshow(image)
    a.axis("off")
    a.set_title("Scene 469", fontsize=10)
    att = np.load(OUT / "attention_test.npz")["p"][1, 0]
    for col, idx in enumerate([1, 4, 7, 9, 13]):
        a = fig.add_subplot(gs[0, col + 1])
        a.imshow(
            att[idx], cmap="magma", vmin=0, vmax=att.max(), interpolation="nearest"
        )
        a.set_title(f"γ = {RAY_G[idx]:g}", fontsize=10)
        a.axis("off")
        label = f.COLORS_LIST[np.argmax(r["q"][1][idx])]
        a.text(
            0.5,
            -0.1,
            label.capitalize(),
            ha="center",
            transform=a.transAxes,
            fontsize=10,
        )
    for i, mode in enumerate(["q", "h"]):
        for j, metric in enumerate(["mass", "logits"]):
            a = fig.add_subplot(gs[i + 1, j * 3 : (j + 1) * 3])
            for n, o in enumerate(r["objects"]):
                vals = (
                    np.array(r[mode + "_mass"])[:, n] * 100
                    if j == 0
                    else np.array(r[mode][1])[:, r["labels"][n]]
                )
                a.plot(
                    RAY_G,
                    vals,
                    color=f.COLORS[o["color"]],
                    marker="os^D"[n],
                    ms=4,
                    label=["Center", "Near", "Middle", "Far"][n],
                )
            a.axvline(0, color="grey", lw=0.8, ls="--")
            a.set_ylabel(["Attention (%)", "Color logit"][j])
            a.set_title(["Multi-Q", "Single L21 write"][i], fontsize=10)
            a.tick_params(labelsize=8)
            if i == 1:
                a.set_xlabel("Third coefficient γ")
            if i == 0 and j == 0:
                a.set_ylim(0, 64)
                a.legend(loc="upper center", ncol=4, fontsize=8, frameon=False)
    save(
        fig,
        "ray",
        "A fixed direction can visit all three distances",
        "Selected multi-query success and single-write failure. Only γ changes. Top panels share a color scale and show the multi-query intervention.",
        "Attention averages L22–27 over touched patches, including text in the denominator. The four curves show present colors. Six colors compete.",
    )


def geometry():
    from matplotlib.colors import LinearSegmentedColormap

    fig = plt.figure(figsize=(12, 6.5))
    gs = fig.add_gridspec(
        1, 3, left=0.065, right=0.98, top=0.79, bottom=0.21, wspace=0.37
    )
    a = fig.add_subplot(gs[0, 0])
    fit = np.load(OUT / "fit.npz")
    basis = np.vstack([fit["xy"], fit["radial"]])
    mean = np.mean(
        [
            np.load(CACHE.parent / f"balanced-key-fields/channels{i}.npz")["mean"]
            for i in [0, 1]
        ],
        0,
    )
    maps = (
        (rot(basis.reshape(-1, 48, 7, 128)) @ mean.transpose(0, 2, 1))
        .sum((1, 2))
        .reshape(3, 16, 16)
    )
    a.imshow(
        maps[2],
        cmap=LinearSegmentedColormap.from_list("r", [colors[0], "white", colors[1]]),
        vmin=-abs(maps[2]).max(),
        vmax=abs(maps[2]).max(),
    )
    a.set_title("Mean patch score", fontsize=11)
    a.grid(False)
    a.set_xticks([])
    a.set_yticks([])
    a.set_xlabel("Blue low   /   Green high", fontsize=9)
    a = fig.add_subplot(gs[0, 1])
    for n, label in enumerate(
        ["K derivative", "K regression", "Outer contrast", "Native Q"]
    ):
        x = (POS**2).sum(1) / 36
        y = fit["fields"][n, 16:]
        xx = np.unique(x)
        a.plot(
            xx,
            [y[:, x == s].mean() for s in xx],
            label=label,
            marker="os^D"[n],
            color=colors[n],
        )
    a.set_xlabel("Squared radius / 168²")
    a.set_ylabel("Score change from center")
    a.set_title("Moving object", fontsize=11)
    a.legend(fontsize=8, frameon=False)
    a = fig.add_subplot(gs[0, 2], projection="3d")
    k = load("k")[16:].reshape(8, len(POS), 48, 128)
    xyz = np.einsum(
        "ipgd,agd->ipa", k - k[:, :1], rot(basis.reshape(3, 48, 7, 128)).sum(2)
    ).mean(0)
    a.scatter(*xyz.T, c=x, cmap="viridis", s=36)
    for i in range(4):
        a.plot(*xyz[[0, 1 + i, 5 + i, 9 + i]].T, color=colors[0], alpha=0.65)
    a.view_init(21, -53)
    a.set_xlabel("X")
    a.set_ylabel("Y")
    a.set_zlabel("R")
    a.set_title("Effective addresses", fontsize=11)
    a.tick_params(labelsize=7)
    save(
        fig,
        "geometry",
        "A radial component survives removal of the XY response",
        "Left uses 512 balanced layouts. Center and right track a moving object across 21 offsets, averaged over eight held-out assignments.",
        "Unit query edits, summed across heads. Lines in 3D connect measured cardinal positions. The other points are diagonal probes.",
    )


def confirm():
    from matplotlib.colors import LinearSegmentedColormap

    rows = read("confirm_grid")["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.7))
    fig.subplots_adjust(left=0.083, right=0.98, top=0.75, bottom=0.235, wspace=0.25)
    for ax, k, title in zip(axes, ["xy", "jac"], ["XY", "XY + radial"]):
        lab = np.array([r["labels"] for r in rows])
        y = np.array([r[k] for r in rows]).argmax(-1)
        m = (y[:, :, None] == lab[:, None, :]).sum(0)
        m = np.column_stack([m, 48 - m.sum(1)])
        ax.imshow(
            m,
            vmin=0,
            vmax=48,
            cmap=LinearSegmentedColormap.from_list("count", ["white", colors[0]]),
        )
        ax.grid(False)
        for (i, j), n in np.ndenumerate(m):
            ax.text(
                j, i, n, ha="center", va="center", color="white" if n > 30 else "black"
            )
        ax.set(
            xticks=range(6),
            xticklabels=["Center", "UL", "UR", "LL", "LR", "Other"],
            yticks=range(4),
            yticklabels=["UL", "UR", "LL", "LR"],
            xlabel="Answer by object",
        )
        ax.tick_params(labelsize=9)
        ax.set_title(f"{title}   ·   {np.trace(m[:,1:5])}/192", fontsize=12)
    axes[0].set_ylabel("Requested corner")
    save(
        fig,
        "corners",
        "The third direction reduces answers at the center",
        "Same 48 held-out images and center questions. Each command adds one vector of norm 80 at the final prompt token after L21.",
        "Rows request upper left through lower right. Other denotes an absent color. The radial term uses the training Jacobian and coefficient +0.75.",
    )


if __name__ == "__main__":
    geometry()
    ray()
    confirm()
