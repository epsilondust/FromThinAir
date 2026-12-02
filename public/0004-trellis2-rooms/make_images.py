"""Make the image for post 0004 from a picture in the repo.

    python public/0004-trellis2-rooms/make_images.py

It needs Pillow, which the TripoSR environment has.
It writes images/trellis.png: the six round zero shapes, each with the picture given to TRELLIS.2,
the original shape, and the mesh TRELLIS.2 returned.
The panels come from images/trellis_roundtrip.png, which the roundtrip command of triposr_spike.py
drew from TRELLIS.2's meshes. Nothing is redrawn. The column labels move from the top to the bottom.
"""

import os

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TOP = 30  # the title strip of the source picture

sheet = Image.open(os.path.join(HERE, "images", "trellis_roundtrip.png")).convert("RGB")
out = Image.new("RGB", sheet.size, "white")
out.paste(sheet.crop((0, TOP, sheet.width, sheet.height)), (0, 0))
out.paste(sheet.crop((0, 0, sheet.width, TOP)), (0, sheet.height - TOP))
out.save(os.path.join(HERE, "images", "trellis.png"))
