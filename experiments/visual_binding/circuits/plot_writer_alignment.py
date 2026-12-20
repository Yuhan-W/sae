"""Plot endpoint projections, local sensitivity and held-out causal checks."""

import sys
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from experiments.visual_binding.circuits.analyze_writer_alignment import OUT

sys.path.insert(0, str(Path.home() / ".codex/skills/data-visualization/scripts"))
from dataviz_style import resolve_style
from matplotlib_backend import apply_theme, add_notes, export_figure


def draw():
    r = json.loads((OUT / "metrics.json").read_text())
    g = r["geometry"]
    style = resolve_style("academic-neutral", "matplotlib")
    apply_theme(style)
    colors = style["scales"]["categoricalStroke"]
    ink = style["ink"]["primary"]
    fig = plt.figure(figsize=(12, 8))
    add_notes(
        fig,
        title="How native writes align with later visual keys",
        subtitle="Qwen2-VL-7B   /   24 held-out scenes   /   3 destinations per scene   /   Visual readers in L22–27",
        x=0.055,
        title_y=0.97,
        subtitle_y=0.91,
        style=style,
        reserve_layout=False,
    )

    def panel(rect, title):
        ax = fig.add_axes(rect)
        ax.set_title(title, loc="left", fontsize=12, pad=11, weight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(False)
        ax.tick_params(labelsize=9, length=0, pad=6)
        return ax

    a = panel([0.075, 0.55, 0.39, 0.26], "A    Last-token alignment to a fixed L21 direction")
    b = panel([0.56, 0.55, 0.39, 0.26], "B    Signed increments along that direction")
    c = panel([0.075, 0.14, 0.39, 0.265], "C    Local effects through later blocks")
    d = panel([0.628, 0.14, 0.322, 0.265], "D    Cost of removing aligned writes")
    for ax in (a, b):
        ax.grid(axis="y", alpha=0.35)
        ax.set_xticks(range(16, 22))
    cum = np.array(g["cumulative"])[:, :, -1]
    for j, (name, marker) in enumerate([("Same scene", "o"), ("Wrong target", "s"), ("Other scene", "^")]):
        m, lo, hi = cum[j].T
        a.errorbar(
            range(16, 22),
            m,
            yerr=[m - lo, hi - m],
            marker=marker,
            capsize=3,
            lw=2,
            color=colors[j],
            label=name,
        )
    a.set_ylim(0.15, 0.59)
    a.set_ylabel("Cosine", fontsize=10)
    a.legend(ncol=3, loc="upper left", fontsize=8, frameon=False, columnspacing=0.8)
    val = np.array(g["fixed"])[0]
    for j, (k, label) in enumerate([(3, "Image OV"), (2, "Word OV"), (1, "MLP")]):
        m, lo, hi = val[:, k].T
        b.bar(
            np.arange(16, 22) + 0.24 * (j - 1),
            m,
            width=0.225,
            yerr=[m - lo, hi - m],
            color=colors[j],
            label=label,
            error_kw=dict(ecolor=ink, lw=0.8, capsize=1.5),
        )
    b.axhline(0, color=ink, lw=0.8)
    b.set_ylim(-0.85, 1.55)
    b.legend(ncol=3, frameon=False, fontsize=9, loc="upper left")
    b.set_ylabel("Projected score units", fontsize=10)
    arr = np.array(g["via"])[:, :, :2, 0].reshape(6, 18)
    mat = np.concatenate([arr[:, ::2], np.zeros((6, 1)), arr[:, 1::2]], 1)
    cmap = LinearSegmentedColormap.from_list("scores", style["scales"]["diverging"])
    lim = np.abs(mat).max()
    im = c.imshow(mat, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    c.set_xticks(range(19), list(range(13, 22)) + [""] + list(range(13, 22)))
    c.set_yticks(range(6), range(22, 28))
    c.tick_params(axis="x", labelsize=8)
    c.set_ylabel("Reader layer", fontsize=10)
    c.set_xlabel("Attention layer                    MLP layer", fontsize=10)
    for offset in (0, 10):
        c.axvline(offset + 2.5, lw=0.8, color=ink, ls=":")
    c.axvspan(8.5, 9.5, color=style["surface"]["figure"] if "figure" in style["surface"] else cmap(0.5))
    cbar = fig.colorbar(im, ax=c, orientation="horizontal", fraction=0.065, pad=0.27, aspect=32)
    cbar.ax.tick_params(labelsize=8, length=0)
    cbar.outline.set_visible(False)
    labels = ["Selected OV", "Word OV", "MLP", "Image OV"]
    for j, k in enumerate(["last_attn", "word", "last_mlp", "vision"]):
        m, lo, hi = r["remove"][k + "_projection_cost"][2]
        d.errorbar(m, 3 - j, xerr=[[m - lo], [hi - m]], fmt="o", color=colors[0], capsize=4, ms=7)
        d.text(max(0, hi) + 0.09, 3 - j, f"{m:+.2f}", va="center", fontsize=9)
    d.set_yticks(range(4), labels[::-1])
    d.axvline(0, color=ink, lw=0.8)
    d.set_xlim(-0.7, 3.95)
    d.set_ylim(-0.55, 3.55)
    d.set_xlabel("Answer margin loss vs. matched control (logits)", fontsize=10)
    fig.text(
        0.055,
        0.046,
        "C uses a separate gradient at each write. Dotted lines separate referring-word layers 13–15 from final-token layers 16–21.",
        fontsize=9,
    )
    fig.text(
        0.055,
        0.022,
        "Intervals resample scenes (95%). B omits other text inputs. D compares overlapping sets separately. Positive cost means a lower target margin.",
        fontsize=9,
    )
    export_figure(fig, OUT / "alignment", formats=["png"], style=style, dpi=480)
    plt.close(fig)


if __name__ == "__main__":
    draw()
