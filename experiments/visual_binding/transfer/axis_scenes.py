"""Render five-object cross scenes in the style of the overview figure (Blender background script).

blender -b --python-exit-code 1 -P experiments/visual_binding/transfer/axis_scenes.py -- \
    output/binding_circuit/axis-scenes [--tilt 46] [p00 p01 ... 00 01 ...]

One object sits at the image center and one at each cardinal position, 448/3 pixels away, as in
the flat axis panels of results/direct-spectrum. Projected bounding-box centers define position.
Scenes p00-p07 are for piloting only. Scenes 00-47 are reserved for the test. Every block of six
scenes shows each color once per position, and every block of five shows each shape once per position.
"""

import json
import math
from pathlib import Path
import random
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overview_scenes as studio  # noqa: E402

SHAPES = ("cube", "sphere", "cylinder", "cone", "pyramid")
PLACES = ("center", "left", "right", "up", "down")
SLOTS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))  # y increases downward
studio.PALETTE.update(purple="#8C68AE", orange="#E3843B")
COLORS = tuple(studio.PALETTE)
SEED = 20261221
studio.SCALE = 1.0  # five objects need more room than the four of the overview scenes
CONE_HEIGHT = .8
make_block = studio.base.make_block


def shorter_cone(shape, mat):
    obj = make_block(shape, mat)
    if shape == "cone":
        obj.scale.z *= CONE_HEIGHT
        obj.location.z *= CONE_HEIGHT
    return obj


studio.base.make_block = shorter_cone


def cycled(rng, items, count):
    """Rotate a fresh shuffle so each item visits each position once per block."""
    rows = []
    while len(rows) < count:
        order = rng.sample(items, len(items))
        block = [order[i:] + order[:i] for i in range(len(items))]
        rows += rng.sample(block, len(block))  # keeps shape and color from rotating in step
    return rows[:count]


def design():
    scenes = []
    for prefix, count, seed in (("p", 8, SEED + 1), ("", 48, SEED)):
        rng = random.Random(seed)
        shapes, colors = cycled(rng, SHAPES, count), cycled(rng, COLORS, count)
        for i in range(count):
            scenes.append(dict(name=f"{prefix}{i:02d}", objects=[
                dict(place=p, slot=list(xy), shape=s, color=c)
                for p, xy, s, c in zip(PLACES, SLOTS, shapes[i], colors[i])]))
    return scenes


def main():
    directory, *only = sys.argv[sys.argv.index("--") + 1:]
    tilt = 46
    if "--tilt" in only:
        i = only.index("--tilt")
        tilt = float(only[i + 1])
        del only[i:i + 2]
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for spec in design():
        if only and spec["name"] not in only:
            continue
        scene, camera = studio.studio()
        angle = math.radians(tilt)
        camera.location = (0, -8 * math.sin(angle), 8 * math.cos(angle) + .25)
        studio.base.aim(camera, (0, 0, .25))
        bpy.context.view_layer.update()
        up = camera.rotation_euler.to_matrix() @ Vector((0, 1, 0))
        for item in spec["objects"]:
            item["silhouette"] = studio.place(scene, camera, up, item)
        spec.update(tilt=tilt, seed=SEED)
        (directory / f"{spec['name']}.json").write_text(json.dumps(spec) + "\n")
        scene.render.filepath = str(directory / f"{spec['name']}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
