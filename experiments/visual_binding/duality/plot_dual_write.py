"""Visual checks of spatial support and one-site composition."""

from experiments.visual_binding.addressing.plot_address import plt, colors, style, add_notes, export_figure
from experiments.visual_binding.duality.analyze_dual_write import OUT, read, POINTS, np
from matplotlib.colors import LinearSegmentedColormap


def save(fig, name, title, subtitle, caption):
    add_notes(
        fig,
        title=title,
        subtitle=subtitle,
        caption=caption,
        source="Qwen2-VL-7B-Instruct   /   448 px synthetic images",
        x=0.055,
        subtitle_y=0.91,
        footer_y=0.02,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / name, formats=["png"], dpi=480, style=style)
    plt.close(fig)


def transport():
    maps = np.load(OUT / "maps.npz")
    fig, axes = plt.subplots(2, 3, figsize=(11, 7.7))
    fig.subplots_adjust(
        left=0.076, right=0.977, top=0.79, bottom=0.125, hspace=0.23, wspace=0.18
    )
    cmap = LinearSegmentedColormap.from_list("signed", [colors[1], "white", colors[0]])
    for col, k in enumerate(["post_left", "post_right", "post_span"]):
        g = maps[k]
        for row, z in enumerate(
            [g[..., 0, 0], np.linalg.eigvalsh((g + g.swapaxes(-1, -2)) / 2)[..., 0]]
        ):
            a = axes[row, col]
            a.grid(False)
            grid = np.full((7, 7), np.nan)
            for (x, y), value in zip(POINTS, z.mean((0, 1))):
                grid[y // 2 + 3, x // 2 + 3] = value
            a.imshow(grid, vmin=-1, vmax=1, cmap=cmap)
            for y, x in zip(*np.where(np.isfinite(grid))):
                v = grid[y, x]
                a.text(
                    x,
                    y,
                    f"{v:.1f}".replace("-0.0", "0.0"),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if abs(v) > 0.66 else "black",
                )
            a.set(
                xticks=[0, 3, 6],
                xticklabels=[-168, 0, 168],
                yticks=[0, 3, 6],
                yticklabels=[-168, 0, 168],
            )
            a.tick_params(labelsize=8)
            if not col:
                a.set_ylabel(["Horizontal response", "Minimum eigenvalue"][row])
            if not row:
                a.set_title(
                    ["Left fit", "Right fit", "Distributed fit"][col], fontsize=11
                )
    save(
        fig,
        "transport",
        "Where does a horizontal command reverse direction?",
        "Each fit uses 18 anchors and four training scenes. Values average four held-out scenes with and without distractors. Positions in pixels.",
        "Top shows XX. Bottom averages the smaller eigenvalue of the symmetric pairing. Negative values indicate a reversed direction. Four corners omitted.",
    )


def composition():
    data = read("summary")
    grid = data["confirm_grid"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5.8))
    fig.subplots_adjust(left=0.076, right=0.968, top=0.74, bottom=0.21, wspace=0.28)
    scales = [32, 48, 56, 64, 72, 80, 90.51]
    for j, name in enumerate(["Horizontal", "Vertical", "Diagonal"]):
        a.plot(
            scales,
            [grid["gain" + str(s) if s != 64 else "original"]["n"][j] for s in scales],
            label=name,
            marker=["o", "s", "^"][j],
            color=colors[j],
        )
    a.set(
        ylim=(-1, 49),
        yticks=[0, 12, 24, 36, 48],
        xticks=scales,
        xticklabels=["32", "48", "56", "64", "72", "80", "90.5"],
        xlabel="Command scale",
        ylabel="Correct reads / 48",
    )
    a.legend(fontsize=8, loc="upper left", frameon=False)
    a.set_title("One quadrant per image", fontsize=11)
    m = np.array(data["corners"]["static_dual"]["matrix"])
    b.grid(False)
    b.imshow(
        m,
        vmin=0,
        vmax=48,
        cmap=LinearSegmentedColormap.from_list("count", ["white", colors[0]]),
    )
    for (y, x), v in np.ndenumerate(m):
        b.text(x, y, v, ha="center", va="center", color="white" if v > 30 else "black")
    b.set(
        xticks=range(6),
        xticklabels=["Center", "UL", "UR", "LL", "LR", "Other"],
        yticks=range(4),
        yticklabels=["UL", "UR", "LL", "LR"],
        xlabel="Object with predicted color",
        ylabel="Requested corner",
    )
    b.tick_params(labelsize=9)
    b.set_title("Four competing corners per image", fontsize=11)
    save(
        fig,
        "composition",
        "One write scale does not transfer across layouts",
        "Left varies the command scale on the confirmation grid. Right holds it at 64 and flips signs within each of 48 new images.",
        "UL, UR, LL and LR denote upper left to lower right. Other is an absent color. All test directions use the original K dual and fixed model weights.",
    )


def corners():
    data = read("summary")["gain_val"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    fig.subplots_adjust(
        left=0.096, right=0.97, top=0.79, bottom=0.14, hspace=0.45, wspace=0.23
    )
    for j, (k, title) in enumerate(
        [
            ("static64", "Six-layer transpose, 64"),
            ("next", "Next-layer transpose, 80"),
            ("multi450", "Multi-query, 450"),
            ("multi600", "Multi-query, 600"),
        ]
    ):
        a = axes.flat[j]
        m = np.array(data[k]["matrix"])
        a.grid(False)
        a.imshow(
            m,
            vmin=0,
            vmax=48,
            cmap=LinearSegmentedColormap.from_list("count", ["white", colors[0]]),
        )
        for (y, x), v in np.ndenumerate(m):
            a.text(
                x, y, v, ha="center", va="center", color="white" if v > 30 else "black"
            )
        a.set(
            xticks=range(6),
            xticklabels=["Center", "UL", "UR", "LL", "LR", "Other"],
            yticks=range(4),
            yticklabels=["UL", "UR", "LL", "LR"],
        )
        a.tick_params(labelsize=9)
        if not j % 2:
            a.set_ylabel("Requested corner")
        a.set_title(f"{title}   ·   {sum(data[k]['n'])}/192", fontsize=10)
    save(
        fig,
        "corners",
        "Most single-write errors return the center color",
        "Each row requests one corner on the same 48 images. Columns identify the object whose color won. Other denotes an absent color.",
        "Top uses a single L21 addition. Bottom uses visual score replay in L16–27. Strength units differ. UL, UR, LL and LR are the four corners.",
    )


if __name__ == "__main__":
    transport()
    composition()
    corners()
