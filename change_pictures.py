"""Change the pictures of round zero shapes with Stable Diffusion, image to image.

Run it from the TripoSR folder, after `triposr_spike.py render` has drawn the pictures. It
needs its own environment with torch and diffusers, because TripoSR pins older packages:

    .venv-sd/bin/python ../FromThinAir/change_pictures.py

It writes roundtrip/sd/<strength>/<n>.png for each picture and each strength.
"""
import os
import time

import torch
from diffusers import StableDiffusionImg2ImgPipeline
from PIL import Image

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
PROMPT = "a 3D render of a simple blocky object made of boxes, matte gray plastic, plain gray background"
STRENGTHS = (0.3, 0.5, 0.7)  # How much of the picture is redrawn. 0 keeps it, 1 replaces it.

start = time.perf_counter()
# The weights are stored in half precision to keep the download small. They are run in full
# precision, because half precision can give black pictures on Apple GPUs.
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    MODEL, variant="fp16", torch_dtype=torch.float32, safety_checker=None
).to("mps")
pipe.set_progress_bar_config(disable=True)
print(f"model loaded in {time.perf_counter() - start:.1f} s")

for strength in STRENGTHS:
    os.makedirs(f"roundtrip/sd/{strength}", exist_ok=True)
    for n in range(6):
        t0 = time.perf_counter()
        picture = Image.open(f"roundtrip/in/{n}.png").convert("RGB")
        # One fixed seed per picture, so a rerun gives the same pictures.
        out = pipe(prompt=PROMPT, image=picture, strength=strength, guidance_scale=7.5,
                   num_inference_steps=30, generator=torch.Generator().manual_seed(n)).images[0]
        out.save(f"roundtrip/sd/{strength}/{n}.png")
        print(f"strength {strength} picture {n}: {time.perf_counter() - t0:.1f} s")
print(f"total {time.perf_counter() - start:.1f} s")
