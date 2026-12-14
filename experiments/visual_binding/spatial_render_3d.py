"""Blender background renderer for the matched visual binding scenes."""

import json
import math
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from mathutils.geometry import convex_hull_2d

SIZE = 448
HALF_WIDTH = 1.5
RADIUS = 0.265
THICKNESS = 0.34
TILT = 39
BLOCKS = {"sphere", "cube", "cone", "cylinder", "pyramid", "torus"}


def linear(component):
    value = int(component, 16) / 255
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def material(label, rgb):
    mat = bpy.data.materials.new(label)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*rgb, 1)
    shader.inputs["Roughness"].default_value = 0.31
    return mat


def aim(obj, point):
    obj.rotation_euler = (Vector(point) - obj.location).to_track_quat("-Z", "Y").to_euler()


def area(label, location, power, size, color):
    bpy.ops.object.light_add(type="AREA", location=location)
    light = bpy.context.object
    light.name = label
    light.data.energy = power
    light.data.shape = "DISK"
    light.data.size = size
    light.data.color = color
    aim(light, (0, 0, 0))
    return light


def setup():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.resolution_x = SIZE
    scene.render.resolution_y = SIZE
    scene.render.resolution_percentage = 100
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 8

    tilt = math.radians(TILT)
    bpy.ops.object.camera_add(location=(0, -8 * math.sin(tilt), 8 * math.cos(tilt) + 0.25))
    camera = bpy.context.object
    aim(camera, (0, 0, 0.25))
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = 2 * HALF_WIDTH
    scene.camera = camera

    bpy.ops.mesh.primitive_plane_add(size=200)
    table = bpy.context.object
    desk = material("Pale matte desktop", (0.57, 0.55, 0.51))
    desk.node_tree.nodes.get("Principled BSDF").inputs["Roughness"].default_value = 0.72
    table.data.materials.append(desk)
    world = bpy.data.worlds.new("Neutral ambient light")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0.19
    area("Warm key", (-2.7, -3.5, 5.2), 420, 2.6, (1.0, 0.92, 0.82))
    area("Cool fill", (2.1, 1.2, 4.0), 190, 3.0, (0.85, 0.92, 1.0))
    return scene, camera


def make_object(shape, mat):
    if shape == "circle":
        bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=RADIUS)
        obj = bpy.context.object
        for polygon in obj.data.polygons:
            polygon.use_smooth = True
        center_z = RADIUS
    else:
        if shape == "square":
            outline = [(-RADIUS, -RADIUS), (RADIUS, -RADIUS), (RADIUS, RADIUS), (-RADIUS, RADIUS)]
        else:
            count = 3 if shape == "triangle" else 10
            outline = []
            for i in range(count):
                angle = i * 2 * math.pi / count + math.pi / 2
                radius = RADIUS * (0.48 if shape == "star" and i % 2 else 1)
                outline.append((math.cos(angle)*radius, math.sin(angle)*radius))
        n = len(outline)
        center_z = THICKNESS / 2
        vertices = [(x, y, z) for z in (-center_z, center_z) for x, y in outline]
        faces = [tuple(reversed(range(n))), tuple(range(n, 2*n))]
        faces.extend((i, (i+1) % n, (i+1) % n+n, i+n) for i in range(n))
        mesh = bpy.data.meshes.new(shape)
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(shape, mesh)
        bpy.context.collection.objects.link(obj)
        bevel = obj.modifiers.new("Rounded edges", "BEVEL")
        bevel.width = 0.023
        bevel.segments = 4
        bevel.affect = "EDGES"
        obj.modifiers.new("Weighted face normals", "WEIGHTED_NORMAL")
    obj.data.materials.append(mat)
    return obj, center_z


def projected_faces(scene, camera, obj):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    screen = [world_to_camera_view(scene, camera, evaluated.matrix_world @ v.co) for v in mesh.vertices]
    polygons = [[(screen[i].x * SIZE, (1 - screen[i].y)*SIZE) for i in face.vertices]
                for face in mesh.polygons]
    evaluated.to_mesh_clear()
    return polygons


def make_block(shape, mat):
    if shape == "sphere":
        obj, z = make_object("circle", mat)
    elif shape == "cube":
        bpy.ops.mesh.primitive_cube_add(size=0.50, rotation=(0, 0, math.radians(17)))
        obj, z = bpy.context.object, 0.25
    elif shape == "cone":
        bpy.ops.mesh.primitive_cone_add(vertices=96, radius1=0.28, depth=0.90)
        obj, z = bpy.context.object, 0.45
    elif shape == "pyramid":
        bpy.ops.mesh.primitive_cone_add(vertices=4, radius1=0.40, depth=0.56,
                                        rotation=(0, 0, math.radians(20)))
        obj, z = bpy.context.object, 0.28
    elif shape == "torus":
        bpy.ops.mesh.primitive_torus_add(major_segments=96, minor_segments=32,
                                         major_radius=0.23, minor_radius=0.082)
        obj, z = bpy.context.object, 0.082
    else:
        bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=0.23, depth=0.70)
        obj, z = bpy.context.object, 0.35
    obj.name = shape.title()
    obj.location.z = z
    if shape != "sphere":
        obj.data.materials.append(mat)
        for face in obj.data.polygons:
            face.use_smooth = shape not in {"cube", "pyramid"} and len(face.vertices) <= 4
    if shape not in {"sphere", "torus"}:
        bevel = obj.modifiers.new("Fine bevel", "BEVEL")
        bevel.width = 0.020
        bevel.segments = 6
        bevel.harden_normals = True
        obj.modifiers.new("Weighted face normals", "WEIGHTED_NORMAL")
    return obj


def light_ceramic_blocks(scene, camera, materials):
    tilt = math.radians(49)
    camera.location = (0, -8 * math.sin(tilt), 8 * math.cos(tilt) + 0.25)
    aim(camera, (0, 0, 0.25))
    scene.cycles.samples = 64
    scene.view_settings.exposure = 0.02
    desk = bpy.data.materials["Pale matte desktop"].node_tree.nodes.get("Principled BSDF")
    desk.inputs["Base Color"].default_value = (0.537, 0.522, 0.497, 1)

    key = bpy.data.objects["Warm key"]
    key.location = (-3.0, -3.5, 5.0)
    aim(key, (0, 0, 0))
    key.data.size = 2.55
    key.data.energy = 495
    key.data.color = (1.0, 0.98, 0.95)
    fill = bpy.data.objects["Cool fill"]
    fill.location = (3.5, -1.2, 4.5)
    aim(fill, (0, 0, 0))
    fill.data.size = 5.0
    fill.data.energy = 135
    fill.data.color = (0.97, 0.98, 1.0)
    rim = area("Rear strip", (1.8, 3.0, 3.0), 110, 2.8, (1.0, 0.99, 0.97))
    rim.data.shape = "RECTANGLE"
    rim.data.size_y = 0.80
    scene.world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0.26

    for mat in materials.values():
        shader = mat.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Roughness"].default_value = 0.35
        shader.inputs["Specular IOR Level"].default_value = 0.38


def match_block_area(scene, camera, obj):
    bpy.context.view_layer.update()
    points = [Vector(pixel) for face in projected_faces(scene, camera, obj) for pixel in face]
    hull = [points[i] for i in convex_hull_2d(points)]
    area = abs(sum(p.cross(q) for p, q in zip(hull, hull[1:] + hull[:1]))) / 2
    scale = math.sqrt(4400 / area)
    obj.location.z *= scale
    obj.scale *= scale


def build_group(shape, mat, accents):
    if shape in {"circle", "square", "triangle", "star"}:
        obj, z = make_object(shape, mat)
        return [obj], z
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from blender_tabletop_objects import MAKERS

    parts = MAKERS[shape](mat, accents)
    # Center laterally in the camera and match each prop's projected extent.
    return parts, None


def align_group(scene, camera, parts, z, x, y, up, *, match_extent=True):
    if z is not None:
        parts[0].location = (x, (-y - up.z * (z - 0.25))/up.y, z)
        bpy.context.view_layer.update()
        projected = world_to_camera_view(scene, camera, parts[0].location)
        if abs(projected.x - (0.5 + x/3)) > 1e-5 or abs(projected.y - (0.5 - y/3)) > 1e-5:
            raise ValueError("An object center does not match the reference screen coordinate.")
        return
    bpy.context.view_layer.update()
    pixels = [pixel for part in parts for face in projected_faces(scene, camera, part) for pixel in face]
    if match_extent:
        lo_x, hi_x = min(p[0] for p in pixels), max(p[0] for p in pixels)
        lo_y, hi_y = min(p[1] for p in pixels), max(p[1] for p in pixels)
        scale = 82 / max(hi_x-lo_x, hi_y-lo_y)
        for part in parts:
            part.location *= scale
            part.scale *= scale
        bpy.context.view_layer.update()
        pixels = [pixel for part in parts for face in projected_faces(scene, camera, part) for pixel in face]
    center_x = (min(p[0] for p in pixels) + max(p[0] for p in pixels)) / 2
    center_y = (min(p[1] for p in pixels) + max(p[1] for p in pixels)) / 2
    shift = Vector((x - (center_x/SIZE-.5)*3, -(y-(center_y/SIZE-.5)*3)/up.y, 0))
    for part in parts:
        part.location += shift


def main():
    args = sys.argv[sys.argv.index("--")+1:]
    request_path, directory = map(Path, args)
    request = json.loads(request_path.read_text())
    scene, camera = setup()
    materials = {name: material(name, tuple(linear(code[i:i+2]) for i in (1, 3, 5)))
                 for name, code in request["palette"].items()}
    if request.get("ceramic"):
        light_ceramic_blocks(scene, camera, materials)
    up = camera.rotation_euler.to_matrix() @ Vector((0, 1, 0))
    accents = (material("Rubber", (.018, .022, .031)), material("Neutral trim", (.62, .65, .68)),
               material("Neutral glass", (.045, .052, .065)))
    for spec in request["frames"]:
        name = spec["name"]
        objects = []
        for (x, y), item in zip(spec["slots"], spec["objects"]):
            shape, mat = item["shape"], materials[item["color"]]
            if shape in BLOCKS:
                obj = make_block(shape, mat)
                match_block_area(scene, camera, obj)
                align_group(scene, camera, [obj], None, x, y, up, match_extent=False)
                parts = [obj]
            else:
                parts, z = build_group(shape, mat, accents)
                align_group(scene, camera, parts, z, x, y, up)
            objects.append(parts)
        bpy.context.view_layer.update()
        annotations = [[face for part in parts for face in projected_faces(scene, camera, part)]
                       for parts in objects]
        if spec.get("save_scene"):
            bpy.ops.wm.save_as_mainfile(filepath=str(directory / (name + ".blend")))
        scene.render.filepath = str(directory / (name + ".png"))
        bpy.ops.render.render(write_still=True)
        (directory / (name + ".json")).write_text(json.dumps(annotations))
        for parts in objects:
            for obj in parts:
                mesh = obj.data
                bpy.data.objects.remove(obj, do_unlink=True)
                bpy.data.meshes.remove(mesh)


if __name__ == "__main__":
    main()
