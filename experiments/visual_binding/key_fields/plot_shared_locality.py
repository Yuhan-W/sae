"""Display identical natural query contrasts on several key fields."""

from experiments.visual_binding.addressing.plot_address import plt, colors, style, add_notes, export_figure
from experiments.visual_binding.key_fields.revisit_shared_fields import np, OUT
from matplotlib.patches import Rectangle


def plot():
    z = np.load(OUT / "grid_fields.npz")
    keys = ["balanced", "opposite", "same", "actual"]
    labels = ["Balanced mean K", "Opposite layout", "Same layout", "Original image"]
    fig, axes = plt.subplots(4, 4, figsize=(10, 9.6))
    fig.subplots_adjust(
        left=0.13, right=0.88, top=0.835, bottom=0.119, hspace=0.12, wspace=0.035
    )
    fields = np.stack(
        [z["contrast_" + k][::4].mean(0).reshape(4, 16, 16) for k in keys]
    )
    vmax = abs(fields).max()
    masks = z["masks"][::4].mean(0).reshape(4, 16, 16)
    for j, row in enumerate(axes):
        for i, a in enumerate(row):
            im = a.imshow(
                fields[i, j],
                cmap="RdBu_r",
                vmin=-vmax,
                vmax=vmax,
                interpolation="nearest",
            )
            a.set_xticks([])
            a.set_yticks([])
            a.grid(False)
            if not j:
                a.set_title(labels[i], fontsize=11)
            if not i:
                a.set_ylabel(["Center", "Right", "Down", "Diagonal"][j], fontsize=10)
            y, x = np.where(masks[j] > 0)
            a.add_patch(
                Rectangle(
                    (x.min() - 0.5, y.min() - 0.5),
                    np.ptp(x) + 1,
                    np.ptp(y) + 1,
                    fill=False,
                    ec="#20252a",
                    lw=1,
                )
            )
    fig.colorbar(im, cax=fig.add_axes([0.895, 0.25, 0.014, 0.45]), label="Score change")
    add_notes(
        fig,
        title="Where does the same query contrast peak?",
        subtitle="Each row fixes the referent and varies the image keys. Boxes mark the original target region.",
        caption="12 lower-right layouts averaged after spatial centering. Other images are averaged within layout, excluding the receiver.",
        source="Qwen2-VL-7B   /   L16–27   /   336 heads",
        x=0.045,
        subtitle_y=0.917,
        footer_y=0.028,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / "locality", formats=["png"], dpi=480, style=style)
    plt.close(fig)


if __name__ == "__main__":
    plot()
