"""Run TRELLIS.2 on the six perspective pictures from FromThinAir journal entry 0003-3.

    .venv/bin/python -u roundtrip_trellis.py

This is a copy kept with post 0004. It runs from a clone of shivampkumar/trellis-mac at commit
d58628f that sits next to the stable-fast-3d clone, and the paths below are relative to that clone.

It reads the cut-out pictures that roundtrip_sf3d.py saved in ../stable-fast-3d/roundtrip/out_persp,
which have a clear background. TRELLIS.2 skips its own background removal for such a picture.
It writes roundtrip/out_persp/{n}/mesh.obj here, which is the layout the roundtrip command of
triposr_spike.py expects. The setup at the top is copied from generate.py of this port.
"""

import os
import shutil
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_CONV_BACKEND", "none")  # The plain torch path, which also runs on the CPU.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "TRELLIS.2"))
sys.path.append(os.path.join(HERE, "stubs"))

import torch
from PIL import Image

from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

SOURCE = "../stable-fast-3d/roundtrip"

start = time.perf_counter()
pipeline = Trellis2ImageTo3DPipeline.from_pretrained("microsoft/TRELLIS.2-4B")
pipeline.to(torch.device("mps"))


def decode_on_cpu(shape_slat, tex_slat, resolution):
    """Decode the shape on the CPU and skip the texture.

    On the GPU the macOS watchdog kills the shape decoder on most runs. Only the mesh is measured
    here, and the texture decoder is not needed for that.
    """
    # The decoder is called directly, because decode_shape_slat moves it back to the GPU.
    decoder = pipeline.models["shape_slat_decoder"].cpu().float()
    decoder.dtype = torch.float32  # The decoder casts its input to this, and it was half precision.
    decoder.set_resolution(resolution)
    meshes, _ = decoder(shape_slat.cpu(), return_subs=True)
    for m in meshes:
        m.fill_holes()
    return meshes


pipeline.decode_latent = decode_on_cpu
print(f"model loaded in {time.perf_counter() - start:.1f} s")

os.makedirs("roundtrip/in_persp", exist_ok=True)
for n in range(6):
    shutil.copy(f"{SOURCE}/in_persp/{n}.png", f"roundtrip/in_persp/{n}.png")
    os.makedirs(f"roundtrip/out_persp/{n}", exist_ok=True)
    if os.path.exists(f"roundtrip/out_persp/{n}/mesh.obj"):
        continue  # A GPU error can end a run early, and the next run picks up here.
    picture = Image.open(f"{SOURCE}/out_persp/{n}/input.png")
    assert picture.mode == "RGBA", picture.mode
    t0 = time.perf_counter()
    outputs = pipeline.run(picture, seed=42, pipeline_type="512")
    mesh = outputs[0] if isinstance(outputs, list) else outputs
    verts, faces = mesh.vertices.cpu().numpy(), mesh.faces.cpu().numpy()
    assert len(faces) > 0, f"picture {n} gave an empty mesh"
    with open(f"roundtrip/out_persp/{n}/part.obj", "w") as f:
        for v in verts:
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
        for face in faces:
            f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")
    os.replace(f"roundtrip/out_persp/{n}/part.obj", f"roundtrip/out_persp/{n}/mesh.obj")
    print(f"{n}: {len(faces)} triangles in {time.perf_counter() - t0:.1f} s")
