"""Render triangle meshes with Blender's Workbench engine, through an orthographic camera.

On a Mac, Blender draws through Metal, so this is a real GPU render with a real camera. It
runs under Blender's Python:

    blender -b --factory-startup --python blender_render.py -- jobs.npz out_folder azimuth elevation [perspective]

Add the word perspective to render with the camera TripoSR assumes for its input picture: a
40 degree field of view from a distance of 1.9, with a clear background. The mesh should then
fit in a box of size 1, and its scale_i is ignored.

jobs.npz holds, for each job i, verts_i (N by 3), faces_i (M by 3) and scale_i, which is the
width of the view in the mesh's own units. Job i is written to out_folder/i.png. Meshes are
z-up and are expected to be centered on the origin.
"""
import math
import sys

import bpy
import numpy as np
from mathutils import Vector

jobs_path, out, azimuth, elevation, *mode = sys.argv[sys.argv.index("--") + 1:]
perspective = mode == ["perspective"]
jobs = np.load(jobs_path)
a, e = math.radians(float(azimuth)), math.radians(float(elevation))
view = Vector((math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)))  # Toward the camera.

scene = bpy.context.scene
for obj in list(bpy.data.objects):
    bpy.data.objects.remove(obj)
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = scene.render.resolution_y = 600
scene.render.image_settings.file_format = "PNG"
scene.display.shading.light = "STUDIO"
scene.display.shading.color_type = "SINGLE"
scene.display.shading.single_color = (0.8, 0.8, 0.8)
scene.display.shading.show_cavity = True  # Darkens creases a little, which makes steps readable.
scene.world = bpy.data.worlds.new("paper")
scene.world.color = (0.9, 0.9, 0.9)

camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
camera.data.type = "PERSP" if perspective else "ORTHO"
camera.data.angle = math.radians(40)
camera.data.clip_start = 0.1
camera.location = view * (1.9 if perspective else 10)
scene.render.film_transparent = perspective
if perspective:
    scene.render.resolution_x = scene.render.resolution_y = 1024
    scene.render.image_settings.color_mode = "RGBA"
camera.rotation_euler = (-view).to_track_quat("-Z", "Y").to_euler()
scene.collection.objects.link(camera)
scene.camera = camera

for i in range(len(jobs.files) // 3):
    verts, faces = jobs[f"verts_{i}"], jobs[f"faces_{i}"]
    mesh = bpy.data.meshes.new("mesh")
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set("loop_start", np.arange(0, faces.size, 3, dtype=np.int32))
    mesh.polygons.foreach_set("loop_total", np.full(len(faces), 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    mesh.shade_flat()  # Each face gets its own normal. Smooth shading would blur the corners of a box.
    obj = bpy.data.objects.new("mesh", mesh)
    scene.collection.objects.link(obj)
    camera.data.ortho_scale = float(jobs[f"scale_{i}"])
    scene.render.filepath = f"{out}/{i}.png"
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(obj)
    bpy.data.meshes.remove(mesh)
