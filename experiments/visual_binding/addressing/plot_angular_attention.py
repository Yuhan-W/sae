"""Draw the selected replay cases and package the local per-head viewer."""

import base64, io, json, sys
from pathlib import Path
import numpy as np
from PIL import ImageColor
from contourpy import contour_generator
from experiments.visual_binding.addressing.angular_attention import OUT, DEST, CASES, ANGLES, build
from experiments.visual_binding.dataset import COLORS

sys.path.insert(0, str(Path.home() / ".codex/skills/data-visualization/scripts"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from dataviz_style import resolve_style
from matplotlib_backend import add_notes, apply_theme, export_figure


def load(i, gap):
    z = np.load(DEST / f"{i}-{gap}.npz")
    ref = json.loads((OUT / f"full{36 if i<60 else 60}_gap{gap}.json").read_text())
    orig = next(r for r in ref["rows"] if r["i"] == i)
    np.testing.assert_array_equal(orig["single"], z["logits"])
    assert z["errors"].max() < 0.003
    im, ps, objs, *_ = build(i, gap)
    masks = np.stack(
        [
            (np.asarray(im) == ImageColor.getrgb(COLORS[o["color"]])).all(-1)
            for o in objs
        ]
    )
    area = masks.reshape(4, 16, 28, 16, 28).sum((2, 4)).reshape(4, 256)
    assigned = np.where(area.max(0) > 0, area.argmax(0), -1)
    lines = [contour_generator(z=m.astype(float)).lines(0.5)[0] for m in masks]
    a = z["attention"]
    answers = [ref["colors"][j] for j in z["logits"].argmax(1)]
    targets = [45 - gap, 45, 45 + gap]
    hits = sum(answers[t // 5] == obj["color"] for t, obj in zip(targets, objs[1:]))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return (
        dict(
            i=i,
            gap=gap,
            targets=targets,
            objects=objs,
            question=ps[0],
            answers=answers,
            hits=hits,
            assigned=assigned.tolist(),
            lines=[l.tolist() for l in lines],
            image=base64.b64encode(buf.getvalue()).decode(),
            data=base64.b64encode(a.astype("<f4").tobytes()).decode(),
            scores=z["logits"].tolist(),
            colors=ref["colors"],
            error=float(z["errors"].max()),
        ),
        a.mean((1, 2)) * 100,
        im,
    )


def main():
    cases = [load(*pair) for pair in CASES]
    style = resolve_style("academic-neutral", "matplotlib")
    apply_theme(style)
    fig, axs = plt.subplots(4, 5, figsize=(11, 10.7))
    fig.subplots_adjust(
        left=0.055, right=0.91, top=0.875, bottom=0.095, wspace=0.09, hspace=0.32
    )
    peak = max(a.max() for _, a, _ in cases[:4])
    for row, (case, a, im) in zip(axs, cases[:4]):
        row[0].imshow(im)
        row[0].set_title(
            f"Scene {case['i']}    ·    {case['hits']}/3", fontsize=11, weight="bold"
        )
        for ax, t in zip(row[1:], [0] + case["targets"]):
            m = ax.imshow(
                a[t // 5].reshape(16, 16),
                extent=(-0.5, 447.5, 447.5, -0.5),
                interpolation="nearest",
                cmap="inferno",
                norm=PowerNorm(0.45, vmin=0, vmax=peak),
            )
            for line in case["lines"]:
                for color, lw in [("black", 1.65), ("white", 0.8)]:
                    ax.plot(*np.array(line).T, color=color, lw=lw)
            answer = case["answers"][t // 5]
            correct = (
                case["objects"][([0] + case["targets"]).index(t)]["color"] == answer
            )
            ax.set_title(
                f"{str(t)+'°' if t else 'Base'}   {answer}",
                fontsize=10,
                weight="bold" if correct else "normal",
            )
        for ax in row:
            ax.axis("off")
    cb = fig.colorbar(
        m,
        cax=fig.add_axes([0.929, 0.265, 0.013, 0.46]),
        ticks=[0, 0.05, 0.2, 0.5, 1, 2, 3, 4, 5],
    )
    cb.set_label("Attention per patch (%)")
    add_notes(
        fig,
        title="Where attention moves after a single L21 write",
        subtitle="Each panel names the model’s answer. Bold answers match the target. White contours trace the original objects.",
        source="Qwen2-VL-7B   /   Final prompt token   /   Equal mean over 168 heads in L22–27   /   Selected examples",
        caption="Full-row probabilities on the 16 × 16 image grid. All panels share one power scale (0.45). Angles increase from horizontal toward vertical.",
        x=0.055,
        subtitle_y=0.92,
        footer_y=0.032,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, DEST / "overview", formats=["png"], dpi=480, style=style)
    plt.close(fig)
    for case, a, _ in cases:
        mask = np.array(case["assigned"])
        mass = np.stack([a[:, mask == j].sum(1) for j in range(4)], axis=1)
        print(
            case["i"],
            case["gap"],
            case["hits"],
            mass[np.array(case["targets"]) // 5].round(2),
            case["error"],
        )
    template = Path(__file__).with_name("angular_attention.html").read_text()
    target = Path("output/angular-samples")
    target.mkdir(exist_ok=True, parents=True)
    (target / "attention.html").write_text(
        template.replace("/*DATA*/", json.dumps([c for c, _, _ in cases]))
    )


if __name__ == "__main__":
    main()
