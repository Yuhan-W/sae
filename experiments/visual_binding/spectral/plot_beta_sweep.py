"""Compare test accuracy at each coefficient and at the archived command."""
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from experiments.visual_binding.addressing.plot_address import plt, style, add_notes, export_figure
from experiments.visual_binding.spectral.beta_sweep import OUT, prior, BETAS, json, np


def plot():
    summary = json.loads((OUT / "summary.json").read_text())
    labels = ["0", ".25", ".5", ".75", "1", "2", "4", "Orig."]
    cmap = LinearSegmentedColormap.from_list("accuracy", style["scales"]["sequential"])
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 6.8))
    fig.subplots_adjust(left=.102, right=.98, bottom=.15, top=.77, wspace=.14, hspace=.49)
    for i, mode in enumerate(("h", "q")):
        for j, (layout, table) in enumerate(summary["layouts"].items()):
            ax = axes[i, j]
            names = [f"{mode}/{m}" for m in prior.METHODS]
            values = np.array([[table[k][b]["hits"] / table[k][b]["total"]
                                for b in [*map(str, BETAS), "original"]] for k in names])
            ax.grid(False)
            ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
            for (r, c), value in np.ndenumerate(values):
                ax.text(c, r, f"{value*100:.0f}", ha="center", va="center", fontsize=9,
                        color=style["ink"]["inverse" if value > .86 else "primary"])
            for r, name in enumerate(names):
                c = list(map(str, BETAS)).index(summary["selected"][name])
                ax.add_patch(Rectangle((c-.46, r-.45), .92, .9, fill=False,
                                       edgecolor=style["ink"]["primary"], lw=1.2))
            ax.axvline(6.5, color=style["ink"]["muted"], lw=.8)
            ax.set_xticks(range(8), labels, fontsize=9)
            ax.set_yticks(range(5), [m.title() for m in prior.METHODS] if j == 0 else [])
            ax.tick_params(length=0)
            if i == 0:
                ax.set_title(["Cardinal calibration  ·  96", "Four corners  ·  192",
                              "Equal radius  ·  144"][j], fontsize=11, pad=12)
            for spine in ax.spines.values():
                spine.set_visible(False)
    for y, title in [(.836, "Single L21 write"), (.46, "Direct Q edit")]:
        fig.text(.012, y, title, weight="bold", fontsize=10)
    add_notes(fig, title="Selection accuracy by quadratic weight β",
              subtitle="Cells show requested-color wins (%). Outlines mark the weight chosen on cardinal scenes for each method and site.",
              caption="Orig. repeats the original feature coefficients. Each row keeps its previously calibrated intervention norm.",
              source="Qwen2-VL-7B-Instruct", x=.012, subtitle_y=.902, footer_y=.026,
              reserve_layout=False, style=style)
    export_figure(fig, OUT / "sweep", formats=["png"], dpi=480, style=style)
    plt.close(fig)


if __name__ == "__main__":
    plot()
