"""Render the block scenes for the overview figure (Blender background script).

blender -b --python-exit-code 1 -P experiments/visual_binding/transfer/overview_scenes.py -- \
    output/binding_circuit/overview-scenes [00 01 ...]

The question names the cube and the edit targets the pyramid. The 12 scenes use every ordered
pair of distinct cube and pyramid colors once and each of four mirrored layouts three times.
Scene 00 is the approved composition. Each JSON holds the silhouettes in 448-pixel coordinates.
"""

import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector
from mathutils.geometry import convex_hull_2d

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spatial_render_3d as base  # noqa: E402

SHAPES = ("cube", "sphere", "cylinder", "pyramid")
SLOTS = ((-.74, -.52), (.40, -.80), (-.40, .66), (.76, .50))
MIRRORS = ((1, 1), (-1, 1), (1, -1), (-1, -1))
COLORS = ("red", "blue", "yellow", "green")
PALETTE = {"red": "#CE4539", "blue": "#5F8BB3", "yellow": "#DDB764", "green": "#58A05C"}
FLOOR = "#E1E2E3"
SCALE = 1.16
PIXELS = 896


def design():
    """Return the scene specifications, with the approved red-to-green scene first."""
    scenes = []
    for step in (3, 1, 2):
        for source in range(4):
            target = (source + step) % 4
            rest = [c for i, c in enumerate(COLORS) if i not in (source, target)]
            if source % 2:
                rest.reverse()
            mirror = MIRRORS[(source + 3 - step) % 4]
            scenes.append(dict(
                name=f"{len(scenes):02d}", mirror=mirror,
                objects=[dict(shape=shape, color=color, slot=[x * mirror[0], y * mirror[1]])
                         for shape, color, (x, y) in zip(
                             SHAPES, (COLORS[source], *rest, COLORS[target]), SLOTS)]))
    return scenes


def rgb(code):
    return tuple(base.linear(code[i:i + 2]) for i in (1, 3, 5))


def satin(color):
    material = base.material(color, rgb(PALETTE[color]))
    shader = material.node_tree.nodes["Principled BSDF"].inputs
    shader["Roughness"].default_value = .42
    shader["Specular IOR Level"].default_value = .5
    shader["Coat Weight"].default_value = .30
    shader["Coat Roughness"].default_value = .34
    return material


def studio():
    scene, camera = base.setup()
    tilt = math.radians(46)
    camera.location = (0, -8 * math.sin(tilt), 8 * math.cos(tilt) + .25)
    base.aim(camera, (0, 0, .25))
    for light in [o for o in bpy.data.objects if o.type == "LIGHT"]:
        bpy.data.objects.remove(light, do_unlink=True)
    lights = [base.area("Window", (-2.6, 1.9, 8.6), 980, 5.2, (1, .975, .94)),
              base.area("Form", (-5.2, -3.2, 3.4), 210, 2.4, (1, .985, .96)),
              base.area("Softbox", (-3.4, -1.0, 5.6), 190, 2.6, (1, .99, .97)),
              base.area("Fill", (3.5, -4.5, 5), 260, 7, (.95, .97, 1))]
    for light, height in ((lights[0], 5.2), (lights[2], 2.0)):
        light.data.shape = "RECTANGLE"
        light.data.size_y = height
    for light in lights:  # one reflected light gives a single highlight
        light.visible_glossy = light.name == "Softbox"
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = .52
    floor = bpy.data.materials["Pale matte desktop"].node_tree.nodes["Principled BSDF"].inputs
    floor["Base Color"].default_value = (*rgb(FLOOR), 1)
    floor["Roughness"].default_value = .8
    scene.view_settings.exposure = -.66
    scene.cycles.samples = 64
    scene.render.resolution_x = scene.render.resolution_y = PIXELS
    return scene, camera


def place(scene, camera, up, item):
    obj = base.make_block(item["shape"], satin(item["color"]))
    if item["shape"] == "sphere":  # the shared 48-segment mesh has a visibly faceted outline
        smooth = obj.modifiers.new("Round", "SUBSURF")
        smooth.levels = smooth.render_levels = 2
    for modifier in obj.modifiers:
        if modifier.type == "BEVEL":
            modifier.width, modifier.segments = .026, 8
    base.match_block_area(scene, camera, obj)
    obj.location.z *= SCALE
    obj.scale *= SCALE
    base.align_group(scene, camera, [obj], None, *item["slot"], up, match_extent=False)
    bpy.context.view_layer.update()
    points = [Vector(p) for face in base.projected_faces(scene, camera, obj) for p in face]
    return [list(points[i]) for i in convex_hull_2d(points)]


def main():
    directory, *only = sys.argv[sys.argv.index("--") + 1:]
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    for spec in design():
        if only and spec["name"] not in only:
            continue
        scene, camera = studio()
        up = camera.rotation_euler.to_matrix() @ Vector((0, 1, 0))
        for item in spec["objects"]:
            item["silhouette"] = place(scene, camera, up, item)
        (directory / f"{spec['name']}.json").write_text(json.dumps(spec) + "\n")
        scene.render.filepath = str(directory / f"{spec['name']}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
