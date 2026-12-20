"""Pairing and first-token behavior of local spatial frames."""

from experiments.visual_binding.addressing.plot_address import plt, colors, style, add_notes, export_figure
from experiments.visual_binding.duality.analyze_local_dual import OUT, S, read, np


def save(fig, name, title, subtitle, caption):
    add_notes(
        fig,
        title=title,
        subtitle=subtitle,
        caption=caption,
        source="Qwen2-VL-7B-Instruct   /   Frozen spatial directions",
        x=0.045,
        subtitle_y=0.895,
        footer_y=0.024,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / name, formats=["png"], dpi=480, style=style)
    plt.close(fig)


def axes():
    fig, ax = plt.subplots(1, 3, figsize=(12, 5.8))
    fig.subplots_adjust(left=0.067, right=0.974, top=0.735, bottom=0.225, wspace=0.31)
    for a in ax:
        a.set_xticks(range(7), S[:-1] + ["∞"])
        a.set_xlabel("Bandwidth σ (patches)")
    return fig, ax


def curve(a, y, label, j):
    y = np.asarray(y)
    if y.ndim == 2:
        a.fill_between(
            range(len(y)), y[:, 1], y[:, 2], color=colors[j], alpha=0.12, lw=0
        )
        y = y[:, 0]
    a.plot(range(len(y)), y, "o-", label=label, color=colors[j], markersize=4)


def transfer():
    g = read("geometry")
    fig, (a, b, c) = axes()
    for j, k in enumerate(["train", "test", "novel"]):
        curve(
            a,
            np.array([g["all"][s][k]["gain"] for s in S]) * 1000,
            ["Training", "New scenes", "New shape–color pairs"][j],
            j,
        )
    a.set_title("Matched position gain × 1,000", fontsize=11)
    a.set_ylim(0, 6)
    a.legend(loc="lower left", frameon=False, fontsize=8)
    b.set_title("Fixed frame transfer (%)", fontsize=11)
    for j, i in enumerate([0, 3, 4, 5]):
        curve(
            b,
            np.array([g["all"][s]["distance"][i]["pd"] for s in S]) * 100,
            ["Same position", "4–6 patches", "6–8 patches", ">8 patches"][j],
            j,
        )
    b.set_ylim(-5, 108)
    b.legend(loc="center right", frameon=False, fontsize=8)
    c.set_title("Alignment with natural ΔQ", fontsize=11)
    for j, k in enumerate(["straight", "endpoint", "elbow"]):
        curve(
            c,
            [g["paths"][s][k] for s in S],
            ["Straight path", "Endpoint", "Axis-aligned path"][j],
            j,
        )
    c.set_ylim(0.15, 0.55)
    c.legend(loc="lower right", frameon=False, fontsize=8)
    save(
        fig,
        "transfer",
        "Local frames transfer across scenes at matched positions",
        "Left: gain for unit commands. Center: positive symmetric part when a fixed frame is reused elsewhere. Right: cosine in KV-group means.",
        "Bands resample assignments. A bandwidth of zero uses nearest anchors. The global fit uses uniform weights.",
    )


def interventions():
    fig, (a, b, c) = axes()
    for j, k in enumerate(["ablation", "residual"]):
        z = read(k + "_summary")["methods"]
        for ax, label in [(a, "loss"), (b, "restored"), (c, "normremove")]:
            values = [z["path" + s][label] for s in S]
            if ax == c:
                values = [v["loss"] for v in values]
            curve(ax, values, ["Visual scores", "L21 residual"][j], j)
    for ax, title in zip(
        [a, b, c],
        ["Loss after removal", "Gain after restoration", "Loss at fixed edit norm"],
    ):
        ax.set_title(title, fontsize=11)
        ax.set_ylabel("Logits")
        ax.set_ylim(bottom=0)
    a.legend(loc="lower left", fontsize=9, frameon=False)
    save(
        fig,
        "gap",
        "How much of the natural margin do two axes explain?",
        "Target minus center logits on the same 144 prompts. Restoration adds the projection back after removal of the full natural difference.",
        "Bands show 95% paired scene-bootstrap intervals. The fixed edit norm is 64 in Q space and 20 in the L21 residual.",
    )


def control():
    fig, ax = axes()
    z = read("single_summary")
    for a, k, title in zip(
        ax,
        ["corners", "angle", "ray"],
        ["Four corners", "25°, 45°, 65°", "60, 120, 180 px"],
    ):
        a.set_title(title, fontsize=11)
        for j, m in enumerate(["path", "end"]):
            curve(
                a,
                100
                * np.array(
                    [
                        z[k][("path" if s == "global" else m) + s]["fixed"]["accuracy"]
                        for s in S
                    ]
                ),
                ["Straight path", "Endpoint"][j],
                j,
            )
        a.axhline(
            100 * z[k]["priorR"]["fixed"]["accuracy"][0],
            ls="--",
            color=colors[2],
            label="Prior XY + radial",
        )
        a.set_ylim(0, 105)
    ax[0].set_ylabel("Correct answers (%)")
    ax[2].legend(loc="upper left", frameon=False, fontsize=9)
    save(
        fig,
        "single",
        "Single-write control improves most for corners and angles",
        "One addition of norm 80 after L21. Each panel uses the same 36 held-out assignments. All targets compete with the named center.",
        "Bands show 95% scene-bootstrap intervals. Separate shifted-layout confirmation uses the frozen σ = 1 path.",
    )


if __name__ == "__main__":
    transfer()
    control()
    interventions()
