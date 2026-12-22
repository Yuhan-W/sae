"""Compare common within-head ranks and physical-grid harmonics."""

import json

from ..llava.plot_laplace import OUT as LLAVA
from ..llava.plot_laplace import np, plt, render
from .qwen_laplace import OUT


def main():
    render(OUT, "Qwen2-VL-7B", 336)
    data = [json.loads((path / "laplace.json").read_text()) for path in [OUT, LLAVA]]
    fig, axs = plt.subplots(3, 4, figsize=(11.6, 7.1), sharey="row")
    fig.subplots_adjust(
        top=0.83, bottom=0.093, left=0.164, right=0.98, wspace=0.15, hspace=0.43
    )
    ink = "#1f3447"
    colors = ["#13786f", "#b04c23"]
    fig.text(
        0.025,
        0.94,
        "Spatial query directions across two key operators",
        fontsize=17,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.025,
        0.887,
        "Motion (solid) and referent (dashed)    /    Cumulative score energy by within-head rank",
        fontsize=10,
        color=ink,
    )
    for i, n in enumerate(["Qwen2-VL", "LLaVA-1.5"]):
        fig.text(0.74 + 0.13 * i, 0.89, "●  " + n, color=colors[i], weight="bold")
    for i, title in enumerate(
        ["Smoothest\nfirst", "Highest gain\nfirst", "Grid harmonic\nenergy"]
    ):
        ax = axs[i, 0]
        fig.text(
            0.026,
            np.mean([ax.get_position().y0, ax.get_position().y1]),
            title,
            va="center",
            color=ink,
            weight="bold",
        )
    for j, label in enumerate(["x", "y", "x²", "y²"]):
        axs[0, j].set_title(label, fontsize=15, weight="bold", color=ink)
        for i, ax in enumerate(axs[:, j]):
            ax.set_ylim(0, 1)
            ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
            ax.grid(axis="y", color="#d8e0e5", lw=0.6)
            ax.set_axisbelow(True)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.tick_params(length=0, labelsize=9, colors=ink)
            for k, d in enumerate(data):
                for m, query in enumerate(["motion", "referent"]):
                    if i < 2:
                        share = np.array(d[query][["share", "gain_share"][i]])[:, j]
                        ax.plot(
                            np.arange(1, 129),
                            share.cumsum(),
                            ls=["-", "--"][m],
                            lw=1.9,
                            c=colors[k],
                        )
                        ax.set_xscale("log", base=2)
                        ax.set_xticks(
                            [1, 4, 16, 64, 128], ["1", "4", "16", "64", "128"]
                        )
                        ax.set_xlim(1, 128)
                    else:
                        grid = d[query]["grid"]
                        key = ["first_x", "first_y", "second_x", "second_y"][j]
                        val = grid[key][j]
                        assert grid["peak"][j] == [[1, 0], [0, 1], [2, 0], [0, 2]][j]
                        pos = m + (k - 0.5) * 0.38
                        ax.bar(pos, val, width=0.35, color=colors[k])
                        ax.text(
                            pos,
                            val + 0.022,
                            f"{val:.0%}",
                            ha="center",
                            fontsize=8.5,
                            color=ink,
                        )
                        ax.set_xticks([0, 1], ["Motion", "Referent"])
                        ax.set_title(
                            ["(1, 0)", "(0, 1)", "(2, 0)", "(0, 2)"][j],
                            fontsize=10,
                            color=ink,
                        )
    fig.text(
        0.025,
        0.022,
        "Grid harmonics use held-out mean fields. Each coordinate pair gives the horizontal and vertical DCT indices.",
        fontsize=9,
        color=ink,
    )
    fig.savefig(OUT / "comparison.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
