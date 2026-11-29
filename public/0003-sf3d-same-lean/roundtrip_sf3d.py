"""Run SF3D on the six perspective pictures from FromThinAir journal entry 0003-3.

    SF3D_USE_CPU=1 .venv/bin/python roundtrip_sf3d.py [depth]

This is a copy kept with post 0003. It runs from a clone of Stability AI's stable-fast-3d that sits
next to the TripoSR clone, and the paths below are relative to that clone.

With the word depth it reads the depth pictures that depth_inputs.py wrote, which already have a
clear background. The MPS backend crashes after the remesh step on this machine, hence the CPU.

It reads ../TripoSR/roundtrip/in_persp/{n}.png and writes roundtrip/out_persp/{n}/mesh.obj here,
which is the layout the roundtrip command of triposr_spike.py expects.
run.py is not used because it always cuts the background out with rembg. These pictures have an
even gray background, and the cut is made here by filling in from the corners.
"""

import os
import shutil
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageDraw

from sf3d.system import SF3D
from sf3d.utils import get_device

SET = sys.argv[1] if len(sys.argv) > 1 else "persp"
SOURCE = "../TripoSR/roundtrip/in_persp" if SET == "persp" else f"roundtrip/in_{SET}"
CLEAR = f"roundtrip/in_{SET}_rgba"
MARK = (255, 0, 255)


def cut_out(path):
    """Return the picture as RGBA with the gray background made clear."""
    rgb = Image.open(path).convert("RGB")
    filled = rgb.copy()
    w, h = rgb.size
    for corner in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        ImageDraw.floodfill(filled, corner, MARK, thresh=6)
    alpha = (np.array(filled) != MARK).any(axis=2)
    assert 0.1 < alpha.mean() < 0.9, f"the cut of {path} kept {alpha.mean():.0%} of the picture"
    return Image.fromarray(np.dstack([np.array(rgb), alpha.astype(np.uint8) * 255]), "RGBA")


device = get_device()
print("device", device)
start = time.perf_counter()
model = SF3D.from_pretrained("stabilityai/stable-fast-3d", config_name="config.yaml", weight_name="model.safetensors")
model.to(device)
model.eval()
print(f"model loaded in {time.perf_counter() - start:.1f} s")

os.makedirs(f"roundtrip/in_{SET}", exist_ok=True)
for n in range(6):
    if SET == "persp":
        shutil.copy(f"{SOURCE}/{n}.png", f"roundtrip/in_persp/{n}.png")
    os.makedirs(f"roundtrip/out_{SET}/{n}", exist_ok=True)
    picture = Image.open(f"{CLEAR}/{n}.png") if os.path.isdir(CLEAR) else cut_out(f"{SOURCE}/{n}.png")
    picture.save(f"roundtrip/out_{SET}/{n}/input.png")
    t0 = time.perf_counter()
    with torch.no_grad():
        mesh, _ = model.run_image(picture, bake_resolution=1024, remesh="none", vertex_count=-1)
    mesh.export(f"roundtrip/out_{SET}/{n}/mesh.obj", include_normals=True)
    print(f"{n}: {len(mesh.faces)} triangles in {time.perf_counter() - t0:.1f} s")
