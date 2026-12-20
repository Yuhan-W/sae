"""Animate the measured Qwen2-VL query and attention tracks on the ceramic scene."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
from PIL import Image

from experiments.visual_binding.transfer.render_diagonal_binding_demo import encode
from experiments.visual_binding.steering.spatial_axes import SIZE

ROOT = Path("output/binding_circuit/ceramic-diagonal-demo")
PAPER = "#f6f5f2"
INK = "#222632"
MUTED = "#555969"
EDGE = "#dfdce4"
BLUE = "#234b78"
TEAL = "#106b68"
HEAT_RGB = np.array([26, 60, 105]) / 255
ANSWER_INK = {"red": "#ae302a", "blue": "#245ba2", "green": "#2f722e", "yellow": "#876000",
              "purple": "#754291", "orange": "#a44614"}


def connector(fig, y, label, color, *, toward_image=False):
    ax = fig.add_axes((.458, y, .088, .101))
    ax.set_axis_off()
    left, right = (.08, .36), (.92, .36)
    start, end = (right, left) if toward_image else (left, right)
    ax.annotate("", xy=end, xytext=start, xycoords="axes fraction",
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.6,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 12})
    ax.text(.5, .54, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=13,
            weight="normal", color=color)


def query_plot(fig, low, track, index, limits, color, reference=None):
    ax = fig.add_axes((.577, low + .105, .137, .244))
    ax.set(xlim=limits, ylim=limits[::-1], aspect="equal", xlabel="Horizontal (px equiv.)",
           ylabel="Vertical (px equiv.)")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(4, integer=True))
        axis.label.set_size(10)
        axis.label.set_color(MUTED)
    ax.tick_params(labelsize=9, colors=MUTED, length=2)
    ax.grid(color=EDGE, alpha=.68, linewidth=.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(EDGE)
    if reference is not None:
        ax.plot(*reference.T, color="#8a8598", ls=(0, (4, 3)), lw=1.2)
    shown = track[:index + 1]
    ax.plot(*shown.T, color=color, lw=1.8, marker="o", mfc="white", ms=3.5)
    ax.scatter(*shown[-1], s=58, facecolor=color, edgecolor="white", linewidth=1.15, zorder=4)


def image_panel(fig, low, picture):
    ax = fig.add_axes((.219, low + .007, .233, .414))
    ax.imshow(picture, extent=(0, SIZE, SIZE, 0))
    ax.set(xlim=(0, SIZE), ylim=(SIZE, 0), aspect="equal", xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_color(EDGE)
    return ax


def draw(index, inputs, path, dpi):
    data, images, heat, fraction, meta = inputs
    pixels = SIZE / 3
    actual = data["displacement"] * pixels
    edit = data["applied"] * pixels
    native = data["projected"] * pixels
    all_tracks = np.concatenate([actual, edit, native])
    limits = (min(-20, float(all_tracks.min()) - 20), max(20, float(all_tracks.max()) + 20))
    colors = meta["candidates"]
    upper_result = colors[data["edited_logits"][index].argmax()]
    lower_result = colors[data["native_logits"][index].argmax()]

    fig = plt.figure(figsize=(16, 9), dpi=dpi, facecolor=PAPER)
    fig.text(.031, .948, "Two axes, one diagonal", fontsize=32, weight="bold", color=INK)
    fig.text(.965, .953, "Qwen2-VL-7B  ·  Axes fitted on horizontal and vertical moves", ha="right",
             fontsize=15, color=MUTED)
    fig.text(.219, .889, "Image space", fontsize=22, weight="bold", color=INK)
    fig.text(.555, .889, "Frozen query plane", fontsize=22, weight="bold", color=INK)

    for low, title, note, color in ((.453, "Edit the query", "Fixed scene", BLUE),
                                     (.023, "Move the cube", "Ordinary forward pass", TEAL)):
        fig.add_artist(FancyBboxPatch((.027, low), .942, .423, boxstyle="round,pad=.005,rounding_size=.012",
                                     transform=fig.transFigure, facecolor="white", edgecolor=EDGE,
                                     linewidth=.85, zorder=-1))
        fig.text(.042, low + .335, title, fontsize=22, weight="bold", color=INK)
        fig.text(.043, low + .294, note, fontsize=13, weight="bold", color=color)
        fig.text(.043, low + .220, "“What color is", fontsize=16, color=INK)
        line = fig.text(.043, low + .178, "the ", fontsize=16, color=INK)
        renderer = fig.canvas.get_renderer()
        x = line.get_window_extent(renderer).x1 / fig.bbox.width
        word = fig.text(x, low + .178, "cube", fontsize=16, weight="bold", color=ANSWER_INK["red"])
        close_x = word.get_window_extent(renderer).x1 / fig.bbox.width
        fig.text(close_x, low + .178, "?”", fontsize=16, color=INK)

    upper = image_panel(fig, .453, images[0])
    rgba = np.empty((16, 16, 4))
    rgba[..., :3] = HEAT_RGB
    rgba[..., 3] = .90 * (heat[index].reshape(16, 16) / heat.max()) ** .65
    upper.imshow(rgba, extent=(0, SIZE, SIZE, 0), interpolation="bilinear")
    key = fig.add_axes((.052, .510, .124, .017))
    gradient = np.ones((1, 128, 4))
    gradient[..., :3] = HEAT_RGB
    gradient[0, :, 3] = .9 * np.linspace(0, 1, 128) ** .65
    key.imshow(gradient, origin="lower", aspect="auto", extent=(0, heat.max(), 0, 1))
    key.set(xticks=[0, heat.max()], yticks=[])
    key.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    key.tick_params(axis="x", labelcolor=MUTED, labelsize=12, length=3, pad=2)
    for spine in key.spines.values():
        spine.set_visible(False)
    fig.text(.043, .545, "Attention per patch", fontsize=15, weight="bold", color=BLUE)

    lower = image_panel(fig, .023, images[index + 1])
    positions = SIZE * (.5 + np.asarray(meta["motion_positions"]) / 3)
    lower.plot(*positions.T, color=TEAL, ls=(0, (3, 3)), lw=1.6, alpha=.80)
    lower.scatter(*positions[:index + 1].T, color=TEAL, s=12, edgecolors="white", linewidths=.45)
    lower.scatter(*positions[index], s=80, facecolors="none", edgecolors="white", linewidths=1.65)
    connector(fig, .629, r"Edit $Q$", BLUE, toward_image=True)
    connector(fig, .199, r"Project $\hat{A}^{+}\Delta Q$", TEAL)
    query_plot(fig, .453, edit, index, limits, BLUE)
    query_plot(fig, .023, native, index, limits, TEAL, reference=actual)

    fig.text(.756, .727, "Top color candidate", fontsize=13, color=MUTED)
    fig.text(.756, .676, upper_result.capitalize(), fontsize=25, weight="bold", color=ANSWER_INK[upper_result])
    fig.text(.756, .599, "Image attention\non the pyramid", fontsize=16, color=MUTED, linespacing=1.25)
    fig.text(.756, .543, f"{fraction[index]:.1%}", fontsize=26, weight="bold", color=INK)

    fig.text(.756, .325, "Projected query shift", fontsize=13, color=MUTED)
    x, y = native[index]
    fig.text(.756, .276, f"({x:.0f}, {y:.0f}) px", fontsize=22, weight="bold", color=TEAL)
    fig.text(.756, .214, "Top color candidate", fontsize=12, color=INK)
    fig.text(.888, .214, lower_result.capitalize(), fontsize=12, weight="bold", color=ANSWER_INK[lower_result])
    fig.text(.756, .147, "Dashed line  ·  cube displacement", fontsize=10, color=MUTED)

    fig.text(.04, .002, f"Each point is a measured forward pass. Edit gain {meta['steering_scale']:g}×. "
             "Attention uses one scale throughout.",
             fontsize=10, color=MUTED)
    fig.text(.96, .002, f"{index + 1:02d} / {len(heat)}", ha="right", fontsize=10, color=MUTED)
    fig.savefig(path, dpi=dpi, facecolor=PAPER)
    plt.close(fig)


def attention_overlay(ax, patch, peak, style):
    if style == "turbo":
        field = Image.fromarray(patch.astype(np.float32)).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        normalized = np.clip((np.asarray(field) - .002) / max(peak - .002, 1e-9), 0, 1)
        overlay = matplotlib.colormaps["turbo"](normalized ** .55)
        overlay[..., 3] = .48 * np.clip(normalized / .18, 0, 1) ** .75
        ax.imshow(overlay, extent=(0, SIZE, SIZE, 0), interpolation="bilinear")
        return
    if style in ("soft-amber", "warm-light"):
        field = Image.fromarray(patch.astype(np.float32)).resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        strength = np.clip((np.asarray(field) - .002) / max(peak - .002, 1e-9), 0, 1) ** .58
        source = np.asarray(ax.images[0].get_array(), dtype=float) / 255
        if style == "soft-amber":
            # A color filter retains the original local contrast and shading.
            tinted = source * (1 + strength[..., None] * np.array([.06, -.05, -.29]))
        else:
            light = strength[..., None] * np.array([1.0, .91, .76]) * .86
            tinted = source + (1 - source) * light
        ax.images[0].set_data(tinted.clip(0, 1))
        return
    if style == "spotlight":
        rgba = np.zeros((16, 16, 4))
        rgba[..., 3] = .25 * (1 - np.sqrt(patch / peak))
        ax.imshow(rgba, extent=(0, SIZE, SIZE, 0), interpolation="bilinear")
        return
    from matplotlib import patheffects
    grid = Image.fromarray(patch.astype(np.float32)).resize((256, 256), Image.Resampling.BILINEAR)
    coords = (np.arange(256) + .5) * SIZE / 256
    values = np.asarray(grid)
    levels = [level for level in (.005, .015) if values.min() < level < values.max()]
    if levels:
        lines = ax.contour(coords, coords, values, levels=levels, colors="white", linewidths=.9)
        lines.set_path_effects([patheffects.withStroke(linewidth=2.0, foreground="#45464c")])


def half_query_plane(plane, limits, shown, color, fonts, actual=None):
    from matplotlib.font_manager import FontProperties

    plane.set(xlim=limits, ylim=limits[::-1], aspect="equal")
    plane.set_xticks([0, 100, 200, 300, 400], labels=[])
    plane.set_yticks([0, 100, 200, 300, 400], labels=[])
    plane.tick_params(length=0)
    plane.grid(color="#e8e9eb", lw=.65)
    for spine in plane.spines.values():
        spine.set_visible(False)
    extent = limits[1] - 5
    for end, axis_name, offset in (((extent, 0), "x", (5, 0)), ((0, extent), "y", (0, -7))):
        plane.annotate("", xy=end, xytext=(0, 0),
                       arrowprops=dict(arrowstyle="->", lw=.85, color="#a5afb8", mutation_scale=11,
                                       capstyle="round", joinstyle="round", shrinkA=0, shrinkB=0))
        plane.annotate(axis_name, xy=end, xytext=offset, textcoords="offset points",
                       fontproperties=FontProperties(fname=fonts[False], size=12), color="#75818d",
                       ha="center", va="center")
    if actual is not None:
        plane.plot(*actual.T, ls="--", color=MUTED, lw=1.2)
        plane.annotate("Cube path", xy=actual[-1], xytext=(3, 0), textcoords="offset points",
                       fontproperties=FontProperties(fname=fonts[False], size=9), color=MUTED)
    plane.plot(*shown.T, "o-", color=color, lw=1.6, ms=2.8)
    plane.scatter(*shown[-1], color=color, edgecolor="white", s=42, zorder=4)


def draw_half(index, inputs, path, dpi, fonts, style):
    from matplotlib.font_manager import FontProperties

    data, images, heat, fraction, meta = inputs
    fig = plt.figure(figsize=(16, 4.5), dpi=dpi, facecolor="white")

    def label(x, y, value, size, color=INK, bold=False):
        prop = FontProperties(fname=fonts[bold], size=size)
        return fig.text(x, y, value, color=color, fontproperties=prop, va="center")

    label(.02, .94, "What color is the ", 16)
    prefix = fig.texts[-1]
    right = prefix.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width
    word = label(right, .94, "cube", 16, ANSWER_INK["red"], True)
    label(word.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width, .94, "?", 16)
    label(.224, .94, "Image space", 20, bold=True)
    label(.492, .94, "Frozen query plane", 20, bold=True)
    label(.711, .94, "Model readout", 20, bold=True)
    scale = SIZE / 3
    tracks = [data["applied"] * scale, data["projected"] * scale]
    actual = data["displacement"] * scale
    limit = np.concatenate([*tracks, actual])
    limits = (min(-20, limit.min() - 18), limit.max() + 18)
    for row, (bottom, title, color) in enumerate(((.46, "Edit the query", BLUE), (.015, "Move the cube", TEAL))):
        label(.025, bottom+.30, title, 22, bold=True)
        label(.025, bottom+.19, "Fixed scene" if row == 0 else "Ordinary forward pass", 15, color)
        if row == 0 and style == "turbo":
            label(.025, bottom+.105, "Attention per patch", 13, MUTED)
            key = fig.add_axes((.025, bottom+.047, .159, .025))
            key.imshow(np.linspace(0, 1, 256)[None, :], cmap="turbo", vmin=0, vmax=1, aspect="auto")
            key.axis("off")
            label(.025, bottom+.025, "0.2%", 10, MUTED)
            peak_label = label(.184, bottom+.025, f"{heat.max():.1%}", 10, MUTED)
            peak_label.set_ha("right")
        elif row == 0:
            hint = {"spotlight": "Brighter = more attention", "contour": "Contours = higher attention",
                    "warm-light": "Warm light = attention", "soft-amber": "Amber tint = attention"}[style]
            label(.025, bottom+.085, hint, 13, MUTED)
        else:
            label(.025, bottom+.085, "Qwen2-VL-7B", 13, MUTED)
        ax = fig.add_axes((.224, bottom, .121, .43))
        ax.imshow(images[0 if row == 0 else index+1], extent=(0, SIZE, SIZE, 0))
        ax.axis("off")
        if row == 0:
            attention_overlay(ax, heat[index].reshape(16, 16), heat.max(), style)
        arrow = fig.add_axes((.373, bottom+.15, .086, .125))
        arrow.axis("off")
        ends = ((.02, .2), (.98, .2))
        end, start = ends if row == 0 else ends[::-1]
        arrow.annotate("", xy=end, xytext=start, xycoords="axes fraction",
                       arrowprops=dict(arrowstyle="-|>", lw=1.7, color=color))
        label(.388 if row == 0 else .370, bottom+.25,
              "Edit Q" if row == 0 else "Project ΔQ", 16, color)
        plane = fig.add_axes((.492, bottom+.032, .110, .391))
        shown = tracks[row][:index+1]
        half_query_plane(plane, limits, shown, color, fonts, actual if row else None)
        label(.607, bottom+.09, "100 px / grid", 11, MUTED)
        answer = meta["candidates"][data["native_logits" if row else "edited_logits"][index].argmax()]
        label(.711, bottom+.31, "Top answer", 16)
        label(.84, bottom+.31, answer.capitalize(), 23, ANSWER_INK[answer], True)
        if row:
            x, y = shown[-1]
            label(.711, bottom+.14, f"Projected ΔQ   ({x:.0f}, {y:.0f}) px equiv.", 15, TEAL)
        else:
            label(.711, bottom+.18, f"Attention on pyramid   {fraction[index]:.1%}", 16, BLUE, True)
            bar = fig.add_axes((.711, bottom+.075, .235, .032))
            bar.barh(0, 1, color=EDGE, height=1)
            bar.barh(0, fraction[index], color=BLUE, height=1)
            bar.set(xlim=(0, 1), ylim=(-.5, .5))
            bar.axis("off")
    fig.add_artist(plt.Line2D([.023, .975], [.451, .451], transform=fig.transFigure, color=EDGE, lw=.8))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def draw_cards(index, inputs, path, dpi, fonts, style):
    from matplotlib.font_manager import FontProperties

    data, images, heat, fraction, meta = inputs
    fig = plt.figure(figsize=(16, 4.5), dpi=dpi, facecolor="white")
    actual = data["displacement"] * (SIZE / 3)
    tracks = [data[key] * (SIZE / 3) for key in ("applied", "projected")]
    coordinates = np.concatenate([actual, *tracks])
    limits = (min(-20, coordinates.min() - 18), coordinates.max() + 18)

    def prompt_text(x, value, size, color, bold=False):
        part = fig.text(x, .943, value, va="center", color=color,
                        fontproperties=FontProperties(fname=fonts[bold], size=size))
        return part.get_window_extent(fig.canvas.get_renderer()).x1 / fig.bbox.width

    prefix, cube, suffix = meta["prompt"].partition("cube")
    x = prompt_text(.021, prefix, 19, INK)
    x = prompt_text(x, cube, 19, ANSWER_INK["red"], True)
    question_end, separator, instruction = suffix.partition(" ")
    x = prompt_text(x, question_end, 19, INK)
    prompt_text(x + .010, instruction if separator else "", 13, MUTED)
    gain = meta["steering_scale"]

    for row, (title, color) in enumerate((
        ("Steer attention via Q", BLUE),
        ("Move the object", TEAL),
    )):
        left = row * .5

        def label(x, y, value, size, ink=INK, bold=False):
            return fig.text(left + x, y, value, va="center", color=ink,
                            fontproperties=FontProperties(fname=fonts[bold], size=size))

        label(.021, .814, title, 22, bold=True)
        scene = fig.add_axes((left + .021, .044, .200, .711))
        scene.imshow(images[index + 1 if row else 0], extent=(0, SIZE, SIZE, 0))
        scene.axis("off")
        if not row:
            attention_overlay(scene, heat[index].reshape(16, 16), heat.max(), style)

        label(.342, .714, "Query plane", 14, bold=True)
        plane = fig.add_axes((left + .342, .305, .101, .359))
        shown = tracks[row][:index + 1]
        half_query_plane(plane, limits, shown, color, fonts, actual if row else None)
        label(.458, .373, "100 px", 9, MUTED)
        label(.458, .341, "/ grid", 9, MUTED)
        link = fig.add_axes((left + .229, .391, .105, .146))
        link.axis("off")
        endpoints = ((.05, .15), (.95, .15))
        end, start = endpoints[::-1] if row else endpoints
        link.annotate("", xy=end, xytext=start, xycoords="axes fraction",
                      arrowprops=dict(arrowstyle="-|>", lw=1.5, color=color, mutation_scale=12))
        equation = r"$z = \hat{A}^{+}(Q_t-Q_0)$" if row else rf"$Q_{{\mathrm{{edit}}}} = Q_0 + {gain:g}\hat{{A}}\,\Delta p$"
        link.text(.5, .73, equation, ha="center", va="center", color=color, fontsize=13)

        answer_key = "native_logits" if row else "edited_logits"
        answer = meta["candidates"][data[answer_key][index].argmax()]
        label(.322, .224, "Top color", 13, MUTED)
        label(.416, .224, answer.capitalize(), 22, ANSWER_INK[answer], True)
        if row:
            x, y = shown[-1]
            label(.322, .12, rf"$z = ({x:.0f}, {y:.0f})$ px equiv.", 12, color)
        else:
            label(.322, .129, f"Attention on pyramid  {fraction[index]:.1%}", 13, BLUE, True)
            bar = fig.add_axes((left + .322, .074, .154, .021))
            bar.barh(0, 1, color=EDGE, height=1)
            bar.barh(0, fraction[index], color=BLUE, height=1)
            bar.set(xlim=(0, 1), ylim=(-.5, .5))
            bar.axis("off")
            if style == "turbo":
                key = fig.add_axes((left + .391, .035, .051, .013))
                key.imshow(np.linspace(0, 1, 256)[None, :], cmap="turbo", vmin=0, vmax=1, aspect="auto")
                key.axis("off")
                label(.322, .041, "Per patch", 9, MUTED)
                label(.447, .041, f"{heat.max():.1%} max", 8, MUTED)

    fig.add_artist(plt.Line2D([.5, .5], [.042, .868], transform=fig.transFigure, color=EDGE, lw=.8))
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT)
    layout = parser.add_mutually_exclusive_group()
    layout.add_argument("--half-slide", action="store_true")
    layout.add_argument("--cards", action="store_true")
    parser.add_argument("--attention-style", choices=("spotlight", "contour", "warm-light", "soft-amber", "turbo"),
                        default="soft-amber")
    args = parser.parse_args()
    root = args.output.resolve()
    stem = f"ceramic-diagonal-half-slide-{args.attention_style}" if args.half_slide else "ceramic-diagonal"
    if args.cards:
        stem = f"ceramic-diagonal-cards-{args.attention_style}"
    meta = json.loads((root / "manifest.json").read_text())
    with np.load(root / "forwards.npz") as archive:
        data = dict(archive)
    coverage = np.load(root / "patch_coverage.npy")[0, -1].reshape(-1)
    heat = data["edited_attention"].mean(axis=1)
    if heat.shape != (13, 256) or np.any(heat < 0) or not np.isfinite(heat).all():
        raise ValueError("Expected 13 measured attention maps of 16 by 16 patches.")
    fraction = (heat @ coverage) / heat.sum(axis=1)
    images = [Image.open(root / "renders" / f"{name}.png").convert("RGB") for name in meta["frames"]]
    inputs = data, images, heat, fraction, meta
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        render = draw
        if args.half_slide or args.cards:
            from functools import partial
            from fontTools.ttLib import TTFont
            from fontTools.varLib.instancer import instantiateVariableFont

            fonts = {}
            for bold, weight in ((False, 400), (True, 700)):
                with TTFont("/System/Library/Fonts/SFNS.ttf") as variable:
                    axes = {a.axisTag: a.defaultValue for a in variable["fvar"].axes}
                    axes["wght"] = weight
                    instance = instantiateVariableFont(variable, axes, inplace=False)
                    font_path = Path(temporary) / f"sf-{weight}.ttf"
                    instance.save(font_path)
                    instance.close()
                    fonts[bold] = str(font_path)
            render = partial(draw_cards if args.cards else draw_half, fonts=fonts, style=args.attention_style)
        previews = []
        for i in range(len(heat)):
            path = Path(temporary) / f"sample-{i:02d}.png"
            render(i, inputs, path, 120)
            previews.append((path, 1.2 if i == 0 else 1.9 if i == len(heat) - 1 else .36))
        video = root / f"{stem}-demo.mp4"
        encode(previews, video, repeats=2)
        single = Path(temporary) / "single.mp4"
        encode(previews, single, repeats=1)
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(single),
                        "-vf", "fps=10,scale=960:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
                        "-loop", "0", str(root / f"{stem}-loop.gif")], check=True)
        render(len(heat) - 1, inputs, root / f"{stem}-poster.png", 240 if args.half_slide or args.cards else 480)
    print("Edited answers:", [meta["candidates"][i] for i in data["edited_logits"].argmax(1)])
    print("Native answers:", [meta["candidates"][i] for i in data["native_logits"].argmax(1)])
    print("Pyramid attention:", np.round(fraction, 4).tolist())
    print("Native projection in pixels:", np.round(data["projected"] * (SIZE / 3), 1).tolist())


if __name__ == "__main__":
    main()
