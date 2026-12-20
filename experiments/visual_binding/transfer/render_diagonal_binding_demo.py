"""Build a slide-ready diagonal binding animation from saved forward passes."""

import argparse
from pathlib import Path
import json
import subprocess
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
import numpy as np

from experiments.visual_binding.steering.spatial_axes import COLORS_LIST, SIZE, render_grid

ROOT = Path("output/binding_circuit")
INK = "#152a3e"
MUTED = "#50647a"
BLUE = "#1760a3"
TEAL = "#157665"
GOLD = "#b86414"
EDGE = "#d7e3ee"
PAPER = "#f3f7fb"
HEAT = np.array([8, 51, 119]) / 255
STATES = (
    (0, 0, False, 2.0),
    (0, 0, True, 1.4),
    (1, 0, True, 1.0),
    (2, 1, True, 1.6),
    (3, 1, True, 1.0),
    (4, 2, True, 3.5),
)


def image_point(coords):
    return SIZE * (0.5 + np.asarray(coords) / 3)


def load_data(response, translation):
    response_meta = json.loads((response / "manifest.json").read_text())
    native_meta = json.loads((translation / "manifest.json").read_text())
    for key in ("fit_sha256", "revision", "layers"):
        if response_meta[key] != native_meta[key]:
            raise ValueError(f"Different frozen fit between runs: {key}")
    upper = response_meta["scenes"]["reference"][0]
    lower = native_meta["scenes"]["irregular"][0]
    native_steps = [0, 4, 8]
    if upper["diagonal"] != [1, 1]:
        raise ValueError("The planned upper scene must move down and right.")
    with np.load(response / "reference.npz") as data:
        factors = np.arange(5) / 4
        indices = [np.flatnonzero(np.all(data["grid"] == step, axis=1)).item() for step in factors]
        attention = data["attention"][0, indices].astype(float).mean(axis=1)
        masks = data["object_mask"][0]
        answer_ids = data["logits"][0, indices].argmax(axis=-1)
    with np.load(translation / "irregular-00.npz") as data:
        native_q = data["q"][native_steps, 0].reshape(3, -1).astype(float)
        native_answers = data["logits"][native_steps, 0].argmax(axis=-1)
    axes = np.load(translation / "axes.npy").astype(float)
    native_xy = (native_q - native_q[0]) @ np.linalg.pinv(axes).T
    native_positions = np.asarray(native_meta["positions"])[native_steps]
    native_move = native_positions - native_positions[0]
    if not np.all(native_move[:, 0] == native_move[:, 1]):
        raise ValueError("The selected original images are not diagonal samples.")

    fixed_image = render_grid(upper["slots"], upper["objects"], upper["background"])[0]
    moving_images = [
        render_grid((position, *lower["fixed"]), lower["objects"], lower["background"])[0]
        for position in native_positions
    ]
    patch_xy = (np.indices((16, 16))[::-1].reshape(2, -1).T + 0.5) * (SIZE / 16)
    centroid = attention @ patch_xy / attention.sum(axis=1, keepdims=True)
    return {
        "fixed_image": fixed_image, "moving_images": moving_images, "attention": attention.reshape(5, 16, 16),
        "centroid": centroid, "footprint": attention[:, masks[3]].sum(axis=1),
        "upper_destination": image_point(upper["slots"][3]),
        "upper_prompt": upper["objects"][0]["shape"], "lower_prompt": lower["objects"][0]["shape"],
        "upper_answers": [COLORS_LIST[i] for i in answer_ids], "native_answers": [COLORS_LIST[i] for i in native_answers],
        "applied_xy": response_meta["scale"] * np.repeat(factors[:, None], 2, axis=1),
        "native_xy": native_xy, "native_positions": image_point(native_positions),
        "native_move": native_move,
    }


def card(fig, low):
    fig.add_artist(FancyBboxPatch((0.044, low), 0.912, 0.345, boxstyle="round,pad=0.008,rounding_size=0.017",
                                  transform=fig.transFigure, facecolor="white", edgecolor=EDGE,
                                  linewidth=1.1, zorder=-1))


def image_axis(fig, low, image):
    ax = fig.add_axes((0.253, low + 0.039, 0.168, 0.2987))
    ax.imshow(image, extent=(0, SIZE, SIZE, 0), interpolation="nearest", zorder=1)
    ax.set(xlim=(0, SIZE), ylim=(SIZE, 0), aspect="equal", xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_edgecolor(EDGE)
    return ax


def query_axis(fig, low):
    ax = fig.add_axes((0.522, low + 0.065, 0.151, 0.2684))
    ax.set(xlim=(-0.22, 2.18), ylim=(2.18, -0.22), aspect="equal", xticks=[0, 1, 2], yticks=[0, 1, 2],
           xlabel="Horizontal coefficient", ylabel="Vertical coefficient")
    ax.grid(color=EDGE, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, length=2, labelsize=9, pad=2)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    for spine in ax.spines.values():
        spine.set_color(EDGE)
    return ax


def draw_frame(data, upper, lower, show_axes, path):
    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=PAPER)
    fig.text(0.048, 0.936, "Two axes, one diagonal", color=INK, fontsize=34, fontweight="bold")
    fig.text(0.049, 0.887, "Fit on horizontal and vertical moves. Test on a held-out diagonal.",
             color=MUTED, fontsize=17)
    fig.text(0.253, 0.84, "IMAGE SPACE", color=MUTED, fontsize=11, fontweight="bold")
    fig.text(0.522, 0.84, "FROZEN QUERY PLANE", color=MUTED, fontsize=11, fontweight="bold")
    for low, number, title, note, color, shape in (
        (0.466, "01", "Edit the\nquery", "Fixed image", BLUE, data["upper_prompt"]),
        (0.088, "02", "Move the\nobject", "Native query", TEAL, data["lower_prompt"]),
    ):
        card(fig, low)
        fig.text(0.065, low + 0.281, number, fontsize=12, fontweight="bold", color=color)
        fig.text(0.065, low + 0.160, title, fontsize=25, fontweight="bold", color=INK, linespacing=1.0)
        fig.text(0.067, low + 0.121, note, fontsize=13, color=color, fontweight="bold")
        fig.text(0.067, low + 0.045, f'"What color is\nthe {shape}?"', fontsize=12, color=MUTED, linespacing=1.2)

    ax = image_axis(fig, 0.466, data["fixed_image"])
    heat = data["attention"][upper]
    rgba = np.empty((16, 16, 4))
    rgba[..., :3] = HEAT
    rgba[..., 3] = 0.82 * (heat / data["attention"].max()) ** 0.64
    ax.imshow(rgba, extent=(0, SIZE, SIZE, 0), interpolation="bilinear", zorder=2)
    ax.add_patch(Circle(data["upper_destination"], 47, fill=False, edgecolor=GOLD,
                        linestyle=(0, (3, 2)), linewidth=2.0, zorder=3))
    track = data["centroid"][:upper+1]
    ax.plot(*track.T, color="white", lw=1.8, zorder=4)
    ax.scatter(*track[-1], facecolor="white", edgecolor=INK, linewidth=1.1, s=45, zorder=5)

    ax = image_axis(fig, 0.088, data["moving_images"][lower])
    pos = data["native_positions"][:lower+1]
    ax.plot(*pos.T, color=GOLD, lw=2.0, linestyle=(0, (3, 2)), zorder=2)
    if lower:
        ax.scatter(*pos[:-1].T, facecolor="white", edgecolor=GOLD, linewidth=1.1, s=26, zorder=3)
    ax.add_patch(Circle(pos[-1], 48, fill=False, edgecolor=GOLD, linewidth=2.5, zorder=4))

    ax = query_axis(fig, 0.466)
    applied = data["applied_xy"][:upper+1]
    if show_axes:
        ax.plot([0, 2], [0, 2], color="#87a8c8", ls="--", lw=1.3, zorder=2)
        for end, start in (((2, 0), (0, 0)), ((2, 2), (2, 0))):
            ax.annotate("", xy=end, xytext=start,
                        arrowprops={"arrowstyle": "->", "ls": ":", "color": MUTED, "lw": 1.2})
    ax.plot(*applied.T, color=BLUE, lw=2.4, marker="o", ms=4.5, mfc="white", zorder=3)
    ax.scatter(*applied[-1], facecolor="white", edgecolor=BLUE, linewidth=2.0, s=85, zorder=4)

    ax = query_axis(fig, 0.088)
    measured = data["native_xy"][:lower+1]
    if show_axes:
        ax.plot(*data["native_move"].T, color="#7d8999", ls="--", lw=1.3, zorder=2)
    ax.plot(*measured.T, color=TEAL, lw=2.3, marker="o", ms=4.7, zorder=3)
    ax.scatter(*measured[-1], facecolor=TEAL, edgecolor="white", linewidth=1.3, s=95, zorder=4)

    applied_x, applied_y = applied[-1]
    native_x, native_y = measured[-1]
    fig.text(0.716, 0.727, "Applied query edit", color=BLUE, fontsize=14, fontweight="bold")
    fig.text(0.716, 0.674, f"({applied_x:.2f}, {applied_y:.2f})", color=INK, fontsize=24)
    fig.text(0.716, 0.598, f"Top color answer  {data['upper_answers'][upper].upper()}",
             color=INK, fontsize=13, fontweight="bold")
    fig.text(0.716, 0.550, f"Attention at destination  {data['footprint'][upper]:.1%}", color=MUTED, fontsize=11)
    fig.text(0.716, 0.349, "Measured query shift", color=TEAL, fontsize=14, fontweight="bold")
    fig.text(0.716, 0.296, f"({native_x:.2f}, {native_y:.2f})", color=INK, fontsize=24)
    fig.text(0.716, 0.220, f"Top color answer  {data['native_answers'][lower].upper()}",
             color=INK, fontsize=13, fontweight="bold")
    if show_axes:
        fig.text(0.716, 0.172, "Dashed line shows the unit-gain prediction.", color=MUTED, fontsize=10)
    fig.text(0.049, 0.035, "Two measured scenes with a shared coefficient scale. Each point is a saved forward pass.",
             color=MUTED, fontsize=11)
    fig.savefig(path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def encode(frames, target, repeats, extra=0):
    fps = 20
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp)
        index = 0
        for frame, seconds in frames * repeats + [(frames[-1][0], extra)]:
            # Hard links avoid writing copies of repeated hold frames.
            for _ in range(round(seconds * fps)):
                (path / f"{index:05d}.png").hardlink_to(frame)
                index += 1
        subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-framerate", str(fps),
                        "-i", str(path / "%05d.png"), "-c:v", "libx264", "-crf", "17",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "diagonal-binding-demo")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = load_data(ROOT / "spatial-axes-response", ROOT / "native-query-translation")
    with tempfile.TemporaryDirectory(dir=output) as temp:
        frames = []
        for index, (upper, lower, axes, duration) in enumerate(STATES):
            frame = Path(temp) / f"state-{index}.png"
            draw_frame(data, upper, lower, axes, frame)
            frames.append((frame, duration))
        frames[-1][0].replace(output / "diagonal-binding-poster.png")
        frames[-1] = (output / "diagonal-binding-poster.png", frames[-1][1])
        encode(frames, output / "diagonal-binding-demo.mp4", repeats=2, extra=1.5)
        preview = Path(temp) / "loop.mp4"
        encode(frames, preview, repeats=1)
        subprocess.run([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(preview),
            "-vf", "fps=10,scale=960:-2:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
            "-loop", "0", str(output / "diagonal-binding-loop.gif"),
        ], check=True)


if __name__ == "__main__":
    main()
