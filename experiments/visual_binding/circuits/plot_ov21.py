"""L21 transformations, activation versus operator rank, and causal transmission."""

import sys
import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from experiments.visual_binding.circuits.analyze_ov21 import OUT

sys.path.insert(0, str(Path.home() / ".codex/skills/data-visualization/scripts"))
from dataviz_style import resolve_style
from matplotlib_backend import apply_theme, add_notes, export_figure


def draw():
    r = json.loads((OUT / "metrics.json").read_text())
    g = r["geometry"]
    style = resolve_style("academic-neutral", "matplotlib")
    apply_theme(style)
    ink = style["ink"]["primary"]
    blue, green, purple = style["scales"]["categoricalStroke"][:3]
    fig = plt.figure(figsize=(12, 8))
    add_notes(
        fig,
        title="How three L21 heads relay the selected object",
        subtitle="Qwen2-VL-7B   /   24 scenes per test set   /   Three destinations per scene   /   95% scene bootstrap intervals",
        x=0.05,
        title_y=0.97,
        subtitle_y=0.91,
        reserve_layout=False,
        style=style,
    )

    def panel(rect, title):
        ax = fig.add_axes(rect)
        ax.set_title(title, loc="left", fontsize=12, pad=12, weight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(False)
        ax.grid(axis="y", alpha=0.4)
        ax.tick_params(labelsize=9, length=0, pad=5)
        return ax

    a = panel([0.075, 0.57, 0.38, 0.24], "A    Same V difference, different output projections")
    b = panel([0.57, 0.57, 0.39, 0.24], "B    Which token carries the aligned write?")
    c = panel([0.075, 0.15, 0.38, 0.26], "C    Reconstruction of the three-head OV change")
    d = panel([0.63, 0.15, 0.33, 0.26], "D    Answer margin after path replacement")
    heads = np.arange(14, 21)
    vals = np.array(g["unit"]["per_head"])
    a.bar(heads, vals[:, 0], color=[style["ink"]["muted"]] * 4 + [blue] * 3)
    a.errorbar(
        heads,
        vals[:, 0],
        yerr=[vals[:, 0] - vals[:, 1], vals[:, 2] - vals[:, 0]],
        fmt="none",
        capsize=3,
        color=ink,
        lw=1,
    )
    a.axhline(0, color=ink, lw=0.7)
    a.set_xticks(heads, [f"H{i}" for i in heads])
    a.set_ylabel("Score projection at unit weight", fontsize=9)
    labels = r["relay"]["labels"]
    for j, (name, tag, color) in enumerate([("[shape]", "Shape word", blue), ("?", "Question mark", green)]):
        v = np.array(r["relay"]["full"])[:, labels.index(name)]
        b.bar(
            np.arange(3) + 0.32 * (j - 0.5),
            v[:, 0],
            width=0.3,
            color=color,
            label=tag,
            yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]],
            error_kw=dict(ecolor=ink, capsize=3, lw=1),
        )
    b.set_xticks(range(3), ["H18", "H19", "H20"])
    b.set_ylabel("Score projection at native weight", fontsize=9)
    b.legend(frameon=False, fontsize=9)
    for key, label, color, mark in [
        ("pc", "Input SVD", blue, "o"),
        ("operator", "OV matrix SVD", purple, "s"),
    ]:
        c.plot(
            np.arange(4),
            [100 * g[f"{key}{rank}"]["output_r2"] for rank in (2, 4, 8, 16)],
            marker=mark,
            label=label,
            color=color,
            lw=2,
        )
    c.set_xticks(range(4), [2, 4, 8, 16])
    c.set_ylim(0, 105)
    c.set_xlabel("Retained rank", fontsize=10)
    c.set_ylabel("Reconstruction R² (%)", fontsize=10)
    c.legend(frameon=False, fontsize=9, loc="lower right")
    d.grid(False)
    d.axvline(0, color=ink, lw=0.8)
    rows = [
        ("native", "Unedited"),
        ("block_path", "Block three heads¹"),
        ("patch", "Replace L15 word"),
        ("restore_path", "Restore three heads²"),
    ]
    for j, (name, _) in enumerate(rows):
        m, lo, hi = r["relay"]["conditions"][name]["means"][1]
        d.errorbar(m, 3 - j, xerr=[[m - lo], [hi - m]], fmt="o", color=blue, capsize=3, ms=6)
        d.text(0.4 if abs(m) < 1 else hi + 0.3, 3 - j, f"{m:+.2f}", va="center", fontsize=9)
    d.set_yticks(range(4), [x[1] for x in rows[::-1]])
    d.set_ylim(-0.42, 3.42)
    d.set_xlim(-7.2, 13.6)
    d.set_xlabel("Target minus center (logits)", fontsize=10)
    fig.text(
        0.05,
        0.055,
        "¹ On the ordinary run, substitute only H18–20 outputs from the L15-patched run.   ² On the L15-patched run, restore their native outputs.",
        fontsize=9,
    )
    fig.text(
        0.05,
        0.027,
        "A and C use test scenes 16–39. B and D use scenes 40–63. A and B show local score derivatives, D shows measured effects.",
        fontsize=9,
    )
    export_figure(fig, OUT / "transport", formats=["png"], style=style, dpi=480)
    plt.close(fig)


if __name__ == "__main__":
    draw()
