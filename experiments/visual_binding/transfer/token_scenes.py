"""Render the star of the method figure at the four corners of the motion grid, seen from above.

blender -b --python-exit-code 1 -P experiments/visual_binding/transfer/token_scenes.py -- OUTPUT.png [PIXELS]

A drawing for the figure, not a model input: the archived scenes are flat, have three more shapes
and one star at a time. Positions are to scale (4 steps of 28 of 448 pixels from the center); the
star is enlarged. Studio, material and field of view are those of overview_scenes.py.
"""

import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overview_scenes as overview  # noqa: E402

overview.PALETTE["token"] = "#2A66B4"
OFFSET = 4 * 28 / 448 * 3  # the frame is 3 units wide
RADIUS, HEIGHT = .215, .085
INNER, ROUND = .56, .36


def outline(steps=12):
    """A five-pointed star whose corners are replaced by quadratic arcs."""
    corners = [Vector((r * math.cos(a), r * math.sin(a))) for k in range(10)
               for r, a in [((1, INNER)[k % 2], math.pi / 2 + k * math.pi / 5)]]
    points = []
    for k, corner in enumerate(corners):
        cut = ROUND if k % 2 == 0 else ROUND * .7
        start, end = corner.lerp(corners[k - 1], cut), corner.lerp(corners[(k + 1) % 10], cut)
        points += [(1 - t)**2 * start + 2 * t * (1 - t) * corner + t**2 * end
                   for t in (i / steps for i in range(steps + 1))]
    return points


def star(x, y, material):
    ring = [p * RADIUS for p in outline()]
    n = len(ring)
    faces = [tuple(reversed(range(n))), tuple(range(n, 2 * n))]
    faces += [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    mesh = bpy.data.meshes.new("Star")
    mesh.from_pydata([(*p, z) for z in (0, HEIGHT) for p in ring], [], faces)
    mesh.materials.append(material)
    for face in mesh.polygons:
        face.use_smooth = True
    obj = bpy.data.objects.new("Star", mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = (x, y, 0)
    bevel = obj.modifiers.new("Bevel", "BEVEL")
    bevel.width, bevel.segments, bevel.harden_normals = .026, 10, True
    bevel.limit_method, bevel.angle_limit = "ANGLE", math.radians(50)


def main():
    output, *pixels = sys.argv[sys.argv.index("--") + 1:]
    if pixels:
        overview.PIXELS = int(pixels[0])
    scene, camera = overview.studio()
    camera.location, camera.rotation_euler = (0, 0, 8 + HEIGHT), (0, 0, 0)
    material = overview.satin("token")
    for x in (-OFFSET, OFFSET):
        for y in (-OFFSET, OFFSET):
            star(x, y, material)
    scene.render.filepath = str(Path(output).resolve())
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
