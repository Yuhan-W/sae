"""Procedural tabletop props for the Blender visual-binding renderer."""

import math

import bpy


def finish(mat, bevel=0):
    obj = bpy.context.object
    obj.data.materials.append(mat)
    if bevel:
        mod = obj.modifiers.new("Rounded edges", "BEVEL")
        mod.width, mod.segments = bevel, 3
        obj.modifiers.new("Weighted normals", "WEIGHTED_NORMAL")
    return obj


def cube(pos, size, mat, bevel=0.025):
    bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
    bpy.context.object.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    return finish(mat, bevel)


def cylinder(pos, radius, height, mat, rotation=(0, 0, 0), top_radius=None):
    if top_radius is None:
        bpy.ops.mesh.primitive_cylinder_add(vertices=40, radius=radius, depth=height,
                                           location=pos, rotation=rotation)
    else:
        bpy.ops.mesh.primitive_cone_add(vertices=40, radius1=radius, radius2=top_radius,
                                       depth=height, location=pos, rotation=rotation)
    return finish(mat, 0.012)


def tube(points, radius, mat):
    curve = bpy.data.curves.new("Rounded tube", "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = radius
    curve.bevel_resolution = 4
    spline = curve.splines.new("BEZIER")
    spline.bezier_points.add(len(points)-1)
    for point, coords in zip(spline.bezier_points, points):
        point.co = coords
        point.handle_left_type = point.handle_right_type = "AUTO"
    obj = bpy.data.objects.new("Rounded tube", curve)
    bpy.context.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    return finish(mat)


def mug(mat, accents):
    profile = [(0, 0), (.159, 0), (.177, .022), (.19, .285), (.188, .304),
               (.168, .305), (.158, .284), (.145, .04), (0, .04)]
    n = 56
    vertices = [(r*math.cos(i*2*math.pi/n), r*math.sin(i*2*math.pi/n), z)
                for r, z in profile for i in range(n)]
    faces = [(a*n+i, a*n+(i+1)%n, (a+1)*n+(i+1)%n, (a+1)*n+i)
             for a in range(len(profile)-1) for i in range(n)]
    mesh = bpy.data.meshes.new("Ceramic mug")
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    body = bpy.data.objects.new("Ceramic mug", mesh)
    bpy.context.collection.objects.link(body)
    body.data.materials.append(mat)
    for polygon in mesh.polygons:
        polygon.use_smooth = True
    handle = tube([(.174, 0, .248), (.275, 0, .24), (.276, 0, .145), (.169, 0, .095)], .026, mat)
    return [body, handle]


def car(mat, accents):
    rubber, metal, glass = accents
    parts = [cube((0, 0, .126), (.55, .245, .135), mat, .045),
             cube((-.025, 0, .216), (.29, .205, .122), mat, .037),
             cube((.097, 0, .218), (.038, .171, .072), glass, .010),
             cube((-.146, 0, .214), (.030, .166, .062), glass, .009)]
    for x in (-.169, .166):
        for side in (-1, 1):
            parts.append(cylinder((x, side*.118, .064), .065, .050, rubber, (math.pi/2, 0, 0)))
            parts.append(cylinder((x, side*.147, .064), .028, .012, metal, (math.pi/2, 0, 0)))
    for y in (-.079, .079):
        parts.append(cube((.268, y, .133), (.018, .043, .028), metal, .007))
    return parts


def watering_can(mat, accents):
    rubber, metal, glass = accents
    return [cylinder((-.045, 0, .125), .142, .25, mat, top_radius=.128),
            cylinder((-.066, 0, .249), .067, .012, mat),
            cylinder((-.066, 0, .256), .046, .012, rubber),
            tube([(-.15, .004, .192), (-.256, .004, .258), (-.282, .004, .136),
                  (-.158, .004, .096)], .022, mat),
            tube([(.047, 0, .085), (.141, 0, .13), (.244, 0, .238)], .034, mat),
            cylinder((.252, 0, .250), .062, .034, mat, (0, math.pi/4, 0)),
            cylinder((.267, 0, .266), .046, .007, metal, (0, math.pi/4, 0))]


def camera(mat, accents):
    rubber, metal, glass = accents
    face = (math.pi/2, 0, 0)
    return [cube((0, .038, .124), (.47, .206, .243), mat, .031),
            cube((-.096, .052, .255), (.169, .149, .046), mat, .016),
            cube((.129, .04, .251), (.056, .061, .018), metal, .006),
            cylinder((.01, -.079, .132), .096, .049, mat, face),
            cylinder((.01, -.116, .132), .077, .046, rubber, face),
            cylinder((.01, -.141, .132), .058, .009, glass, face),
            cube((-.144, -.07, .193), (.071, .015, .042), metal, .006)]


MAKERS = {"mug": mug, "car": car, "watering can": watering_can, "camera": camera}
