"""Matched physical and effective address lattices plus transfer controls."""

from experiments.visual_binding.addressing.plot_address import plt, colors, style, add_notes, export_figure, LineCollection
from experiments.visual_binding.geometry.analyze_address_alignment import NAMES, OUT, HELD, P, np, json
from matplotlib.colors import hsv_to_rgb


def save(fig, name, title, subtitle, caption):
    add_notes(
        fig,
        title=title,
        subtitle=subtitle,
        caption=caption,
        source="Qwen2-VL-7B   /   L16–27   /   Last prompt token",
        x=0.042,
        subtitle_y=0.925,
        footer_y=0.021,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / name, formats=["png"], dpi=480, style=style)
    plt.close(fig)


def plot():
    d = json.loads((OUT / "summary.json").read_text())
    maps = np.load(OUT / "maps.npz")
    fig, axes = plt.subplots(4, 6, figsize=(14, 10))
    fig.subplots_adjust(
        left=0.09, right=0.989, top=0.844, bottom=0.102, wspace=0.13, hspace=0.32
    )
    diff = abs(P[:, None] - P[None, :])
    edges = np.array(np.where(np.triu((diff.sum(2) == 2) & (diff.min(2) == 0), 1))).T
    x, y = P.T
    c = hsv_to_rgb(
        np.array(
            [
                (np.arctan2(y, x) / 2 / np.pi + 0.56) % 1,
                0.52 + np.hypot(x, y) * 0.06,
                np.full(len(x), 0.76),
            ]
        ).T
    )
    names = ["physical", "random", "four", "dual", "natural", "same_image"]
    for i, n in enumerate(NAMES):
        for j, method in enumerate(names):
            a = axes[i, j]
            b = P if not j else maps[n + "_" + method].mean(0)
            b = b / np.sqrt((b**2).mean()) * np.sqrt((P**2).mean())
            a.add_collection(
                LineCollection(b[edges], colors="#94a4b3", linewidths=0.65, alpha=0.78)
            )
            a.scatter(*b.T, c=c, s=9, zorder=3, linewidths=0)
            lim = max(6, abs(b).max() * 1.09)
            a.set(
                xlim=(-lim, lim), ylim=(lim, -lim), aspect="equal", xticks=[], yticks=[]
            )
            for spine in a.spines.values():
                spine.set_visible(False)
            a.set_facecolor("#f4f6f7")
            if not i:
                a.set_title(
                    [
                        "Physical grid",
                        "Random axes",
                        "4-point K fit",
                        "K movement dual",
                        "Natural ΔQ",
                        "Same-image ΔQ",
                    ][j],
                    fontsize=11,
                    pad=10,
                )
            if j:
                r = d[n][method]["r"]
                a.set_xlabel(f"{r[0]:+.2f}  /  {r[1]:+.2f}", fontsize=9)
            else:
                a.set_ylabel(
                    ["Trained", "Random 1", "Random 2", "Random 3"][i], fontsize=11
                )
    save(
        fig,
        "addresses",
        "Which query directions recover the physical grid?",
        "Color tracks physical position. Each map averages 16 receiver assignments and uses one positive display scale. No axes are flipped or rotated.",
        "Labels show held-out X / Y correlations before averaging. Maps include axial sites for context. Lines join sites two patches apart along each axis.",
    )


def layers():
    d = json.loads((OUT / "summary.json").read_text())
    fig, ax = plt.subplots(2, 3, figsize=(12, 8))
    fig.subplots_adjust(
        left=0.08, right=0.979, top=0.82, bottom=0.149, wspace=0.16, hspace=0.33
    )
    for j, method in enumerate(["natural", "same_image", "fixed"]):
        for i in range(2):
            a = ax[i, j]
            for l, n in enumerate(NAMES):
                r = np.array(d[n]["layers"][method])[:, i]
                a.plot(
                    np.arange(16, 28),
                    r,
                    "o-",
                    color=colors[l],
                    lw=2 if not l else 1,
                    ms=3,
                    alpha=1 if not l else 0.7,
                    label=["Trained", "Random 1", "Random 2", "Random 3"][l],
                )
            a.axhline(0, color="#aaaaaa", lw=0.7)
            a.set(ylim=(-1.08, 1.08), xticks=range(16, 28, 2))
            if not i:
                a.set_title(
                    [
                        "Ask about moving target",
                        "Change question on fixed grid",
                        "Ask about fixed distractor",
                    ][j],
                    fontsize=11,
                )
            if not j:
                a.set_ylabel(["X correlation", "Y correlation"][i])
            if i:
                a.set_xlabel("Block")
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.893),
        frameon=False,
        ncol=4,
    )
    save(
        fig,
        "layers",
        "Alignment by layer and source of query differences",
        "Same 16 receiver assignments and 48 off-axis positions for all panels. The physical axes are fixed in advance.",
        "Each block uses its own Q and K. A negative value indicates a reversed coordinate. Correlation omits response magnitude.",
    )


if __name__ == "__main__":
    plot()
    layers()
