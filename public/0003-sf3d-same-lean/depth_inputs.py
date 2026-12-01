"""Draw the six round zero shapes as depth pictures, through the camera of journal entry 0003-3.

    ../TripoSR/.venv/bin/python depth_inputs.py

The camera is the perspective one: a 40 degree field of view from a distance of 1.9, at 35
degrees around and 20 degrees up. Each pixel holds how far the surface is from the camera along
the view direction. The nearest point of a shape is light and the farthest is dark.
It writes roundtrip/in_depth/{n}.png on mid gray, framed like the shaded pictures, and
roundtrip/in_depth_rgba/{n}.png with a clear background. tsr/roundtrip/in_depth gets a copy.
"""
import math
import os
import shutil
import sys

import numpy as np
from PIL import Image

sys.argv = sys.argv[:1]
sys.path.insert(0, "../FromThinAir")
import triposr_spike as spike

SIZE, NEAR, FAR = 1024, 235, 40  # Gray levels for the nearest and farthest surface point.
a, e = math.radians(spike.AZIMUTH), math.radians(spike.ELEVATION)
view = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
eye = view * 1.9
right = np.cross(-view, [0, 0, 1.0])
right /= np.linalg.norm(right)
up = np.cross(right, -view)
half = math.tan(math.radians(20))
grid = (np.arange(SIZE) + 0.5) / SIZE * 2 - 1
px, py = np.meshgrid(grid * half, -grid * half)
rays = (-view + px[..., None] * right + py[..., None] * up).reshape(-1, 3)  # Depth along the view is t.


def depth(verts, faces):
    """Depth of the first hit for every pixel, or infinity where a ray misses."""
    best = np.full(len(rays), np.inf)
    for tri in verts[faces]:
        e1, e2 = tri[1] - tri[0], tri[2] - tri[0]
        p = np.cross(rays, e2)
        det = p @ e1
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        s = eye - tri[0]
        u = (p @ s) * inv
        q = np.cross(s, e1)
        v = (rays @ q) * inv
        t = (q @ e2) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < best)
        best[hit] = t[hit]
    return best.reshape(SIZE, SIZE)


traces, _ = spike.load_round_zero()
for folder in ("roundtrip/in_depth", "roundtrip/in_depth_rgba", "tsr/roundtrip/in_depth"):
    os.makedirs(folder, exist_ok=True)
for n, i in enumerate(spike.picked(traces)):
    verts, faces, _ = spike.shape_job(traces[i]["steps"][-1])
    d = depth(verts, faces)
    seen = np.isfinite(d)
    gray = np.where(seen, NEAR + (FAR - NEAR) * (d - d[seen].min()) / (d[seen].max() - d[seen].min()), 0)
    shot = Image.fromarray(np.dstack([gray.astype(np.uint8)] * 3 + [(seen * 255).astype(np.uint8)]), "RGBA")
    shot = shot.crop(shot.getchannel("A").getbbox())
    side = int(max(shot.size) / 0.85)
    corner = ((side - shot.width) // 2, (side - shot.height) // 2)
    clear = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    clear.alpha_composite(shot, corner)
    clear.resize((512, 512), Image.LANCZOS).save(f"roundtrip/in_depth_rgba/{n}.png")
    paper = Image.new("RGBA", (side, side), (127, 127, 127, 255))
    paper.alpha_composite(shot, corner)
    paper.convert("RGB").resize((512, 512), Image.LANCZOS).save(f"roundtrip/in_depth/{n}.png")
    shutil.copy(f"roundtrip/in_depth/{n}.png", f"tsr/roundtrip/in_depth/{n}.png")
    print(n, "trace", i, f"depth {d[seen].min():.3f} to {d[seen].max():.3f}, {seen.mean():.0%} of the frame")
