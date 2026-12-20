"""Paired analysis of the frozen plane and visual field interventions."""

import json
import numpy as np
from experiments.visual_binding.addressing.field_experiments import OUT, SEED, TICKS, SCAN, LAYOUTS, scene


def read(stage):
    data = json.loads((OUT / f"{stage}.json").read_text())
    assert data["seed"] == SEED
    rows = data["rows"]
    assert [r["i"] for r in rows] == list(range(24))
    return rows


def ci(x):
    x = np.asarray(x)
    draws = np.random.default_rng(SEED).integers(len(x), size=(5000, len(x)))
    return [float(x.mean()), *np.quantile(x[draws].mean(1), [0.025, 0.975]).tolist()]


def margins(y, lab):
    target = np.take_along_axis(y, lab[..., None], axis=-1)[..., 0]
    return target - np.where(np.arange(6) == lab[..., None], -np.inf, y).max(-1)


def scan(kind):
    rows = read("scan_" + kind)
    scores = np.array([r["scores"] for r in rows])
    lab = np.array([r["labels"] for r in rows])
    native = np.array([r["native"] for r in rows])
    pos = np.array([r["pos"][1:] for r in rows])
    win = scores.argmax(-1)[:, :, None] == lab[:, None, 1:]
    margin = np.stack([margins(scores, lab[:, j, None]) for j in range(1, 4)], -1)
    hit = win.any(1)
    # Rotate the four cardinal layouts into +x or reflect corners into +x,+y.
    aligned = []
    for i in range(24):
        if kind in ("angle", "grid"):
            coords = SCAN * np.sign(pos[i].sum(0))
        else:
            coords = SCAN @ np.linalg.matrix_power(np.array([[0, 1], [-1, 0]]), i % 4)
        idx = np.rint(coords * 4 + 7).astype(int) @ [1, 15]
        assert len(np.unique(idx)) == 225
        aligned.append(win[i, idx])
    aligned = np.stack(aligned)
    counts = aligned.sum(0)
    reach = aligned[:, (SCAN[:, 1] == 0) & (SCAN[:, 0] > 0)].any(1)
    stats = dict(
        native=(native.argmax(-1) == lab).sum(0).tolist(),
        reachable=hit.sum(0).tolist(),
        strict=(margin.max(1) > 0).sum(0).tolist(),
        all_three=int(hit.all(1).sum()),
        area=win.mean((0, 1)).tolist(),
        ray_only=reach.sum(0).tolist(),
        best_common=counts.max(0).tolist(),
        absent=int((scores.argmax(-1)[:, :, None] != lab[:, None, :]).all(2).sum()),
    )
    return stats, counts, hit, margin


def summarize_fields(stage):
    rows = json.loads((OUT / f"{stage}.json").read_text())["rows"]
    labs = np.array([r["labels"][1:] for r in rows])
    expected = {"extended": 60, "paired": 84, "fields": 0}[stage.split("_")[0]]
    assert [r["i"] for r in rows] == list(range(expected, expected + 24))
    scores = {}
    for key in rows[0]:
        if key in ["i", "kind", "pos", "objects", "labels"]:
            continue
        y = np.array([r[key] for r in rows])
        if key == "base":
            y = np.repeat(y[:, None], 3, axis=1)
        assert y.shape == (24, 3, 6)
        scores[key] = y
    result = {}
    mm = {}
    for key, y in scores.items():
        m = margins(y, labs)
        w = y.argmax(-1) == labs
        mm[key] = m
        result[key] = dict(
            hits=w.sum(0).tolist(),
            strict=(m > 0).sum(0).tolist(),
            all_three=int(w.all(1).sum()),
            rate=ci(w.mean(1)),
            margin=ci(m.mean(1)),
            each=m.mean(0).tolist(),
        )
    for a, b in [
        ("same", "opposite"),
        ("contrast300", "original150"),
        ("contrast300", "random300"),
        ("centered", "residual"),
        ("shared", "base"),
        ("centered", "shared"),
        ("same", "different"),
        ("same", "centered"),
        ("full", "profile"),
        ("profile", "mass"),
        ("centered", "other"),
        ("centered", "shuffle"),
    ]:
        if a in mm and b in mm:
            result[a + " minus " + b] = ci((mm[a] - mm[b]).mean(1))
    return result


def analyze():
    scans = {k: scan(k) for k in LAYOUTS}
    inside, outside = scans["inside"], scans["outside"]
    summary = dict(
        scans={k: s[0] for k, s in scans.items()},
        outside_minus_inside=dict(
            reach=ci(outside[2][:, 1] * 1.0 - inside[2][:, 1]),
            best_margin=ci(outside[-1][:, :, 1].max(1) - inside[-1][:, :, 1].max(1)),
        ),
    )
    for kind in LAYOUTS:
        summary["fields_" + kind] = summarize_fields("fields_" + kind)
    for kind in ["grid", "angle"]:
        summary["paired_" + kind] = summarize_fields("paired_" + kind)
        summary["extended_" + kind] = summarize_fields("extended_" + kind)
    rows = read("dense_ray")
    y = np.array([r["scores"] for r in rows])
    labels = np.array([r["labels"][1:] for r in rows])
    win = y.argmax(2)[:, :, None] == labels[:, None, :]
    coarse = read("scan_ray")
    differences = []
    for j, row in enumerate(coarse):
        direction = np.array(row["pos"][1]) / 60
        idx = np.rint(np.arange(8)[:, None] * direction + 7).astype(int) @ [1, 15]
        differences.append(y[j, :57:8] - np.array(row["scores"])[idx])
    summary["dense_ray"] = dict(
        hits=win[:, 1:57].any(1).sum(0).tolist(),
        all_three=int(win[:, 1:57].any(1).all(1).sum()),
        counts=win.sum(0).tolist(),
        max_replay_error=float(np.abs(differences).max()),
    )
    assert summary["dense_ray"]["max_replay_error"] == 0
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    return scans, summary


def draw(scans, summary):
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path.home() / ".codex/skills/data-visualization/scripts"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from dataviz_style import resolve_style
    from matplotlib_backend import add_notes, apply_theme, export_figure

    style = resolve_style("academic-neutral", "matplotlib")
    apply_theme(style)
    colors = style["scales"]["categoricalStroke"]
    cmap = LinearSegmentedColormap.from_list("wins", ["#fafafa", colors[0]])
    fig, axs = plt.subplots(5, 4, figsize=(9.5, 11.5))
    fig.subplots_adjust(
        left=0.135, right=0.89, bottom=0.10, top=0.86, hspace=0.32, wspace=0.09
    )
    for i, kind in enumerate(LAYOUTS):
        ax = axs[i, 0]
        im, _, row = scene(0, kind)
        ax.imshow(im)
        for j, (x, y) in enumerate(row["pos"][1:]):
            ax.text(
                224 + x,
                224 + y - 30,
                str(j + 1),
                fontsize=9,
                ha="center",
                va="bottom",
                weight="bold",
            )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_ylabel(
            ["Grid", "20° gap", "One ray", "Inside", "Outside"][i], fontsize=11
        )
        stats, count, _, _ = scans[kind]
        for j in range(3):
            ax = axs[i, j + 1]
            m = ax.imshow(
                count[:, j].reshape(15, 15),
                cmap=cmap,
                vmin=0,
                vmax=24,
                interpolation="nearest",
            )
            ax.grid(False)
            ax.set_xticks([0, 7, 14], ["−1.75", "0", "1.75"] if i == 4 else [""] * 3)
            ax.set_yticks([0, 7, 14], ["−1.75", "0", "1.75"] if j == 0 else [""] * 3)
            ax.tick_params(labelsize=8, length=0)
            ax.set_title(f"{stats['reachable'][j]}/24", fontsize=10, pad=3)
            ax.plot(7, 7, "+", color="0.4", markersize=5)
        if i == 0:
            for a, label in zip(
                axs[i], ["Example input", "Object 1", "Object 2", "Object 3"]
            ):
                a.text(
                    0.5, 1.21, label, ha="center", transform=a.transAxes, weight="bold"
                )
    fig.colorbar(
        m, cax=fig.add_axes([0.91, 0.31, 0.015, 0.34]), ticks=[0, 6, 12, 18, 24]
    ).set_label("Scenes won at this edit")
    add_notes(
        fig,
        title="Which objects can a single L21 write reach?",
        subtitle="Each map scans two coefficients. Counts above it give scenes with at least one hit anywhere in the map.",
        source="Qwen2-VL-7B   /   24 paired groups per layout   /   225 edits per image   /   Six candidate colors",
        caption="Axes follow the displayed layout after reflection or rotation. Horizontal increases rightward, vertical downward. The cross marks zero.",
        x=0.05,
        subtitle_y=0.921,
        footer_y=0.026,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / "reach", formats=["png"], dpi=480, style=style)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.8))
    fig.subplots_adjust(top=0.78, bottom=0.23, left=0.175, right=0.97, wspace=0.74)
    for ax, col, title, keys in [
        (
            axes[0],
            "extended",
            "Components of the score edit",
            [
                ("centered", "Complete centered field"),
                ("shared", "Shared field"),
                ("matched", "Shared, matched norm"),
                ("residual", "Residual"),
                ("same", "Same layout donor"),
                ("different", "Other layout donor"),
            ],
        ),
        (
            axes[1],
            "paired",
            "Fixed query directions",
            [
                ("original150", "Original Q   150"),
                ("contrast150", "Key contrast   150"),
                ("random150", "Random   150"),
                ("original300", "Original Q   300"),
                ("contrast300", "Key contrast   300"),
                ("random300", "Random   300"),
            ],
        ),
    ]:
        for i, k in enumerate(["grid", "angle"]):
            dat = summary[col + "_" + k]
            values = np.array([dat[name]["rate"] for name, _ in keys]) * 100
            ax.errorbar(
                values[:, 0],
                np.arange(len(keys)) + (i - 0.5) * 0.24,
                xerr=abs(values[:, 1:].T - values[:, 0]),
                fmt="o",
                capsize=2,
                color=colors[i],
                label=["Grid", "20° spacing"][i],
            )
        ax.set(
            yticks=np.arange(len(keys)),
            yticklabels=[label for _, label in keys],
            xlim=(-3, 103),
            ylim=(5.6, -0.6),
            xlabel="Destination wins (%)",
        )
        ax.set_title(title, loc="left", fontsize=12)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.091),
        ncol=2,
    )
    add_notes(
        fig,
        title="Spatial steering depends on the layout and the query budget",
        subtitle="Left, 24 follow-up groups. Right, 24 new groups at two query norms. Each group contributes three target commands.",
        source="Qwen2-VL-7B   /   Final-token visual scores in L16–27   /   Six candidate colors",
        caption="Bars show 95% paired scene-group bootstrap intervals. The key contrast uses only signed cardinal examples for fitting.",
        x=0.05,
        subtitle_y=0.90,
        footer_y=0.03,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / "effects", formats=["png"], dpi=480, style=style)
    plt.close(fig)


if __name__ == "__main__":
    draw(*analyze())
