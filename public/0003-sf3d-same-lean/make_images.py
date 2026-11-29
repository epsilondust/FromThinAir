"""Make the image for post 0003 from pictures in the repo.

    python public/0003-sf3d-same-lean/make_images.py

It needs Pillow, which the TripoSR environment has.
It writes images/compare.png: one round zero shape, the picture given to both models, and the mesh
each model returned, with a caption below.
The TripoSR panels are cut from the picture of journal entry 0003-3. The SF3D panel is cut from
images/sf3d_roundtrip.png, which the roundtrip command of triposr_spike.py drew from SF3D's meshes.
That command titles its last column TripoSR, and in that picture the column holds SF3D's meshes.
"""

import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
JOURNAL = os.path.join(os.path.dirname(os.path.dirname(HERE)), "journal", "images")
CELL = 300  # the cell size of the journal pictures
TOP = 30  # the title strip of the journal pictures
ROW = 0  # trace 4, the shape closest to a plain cube
SIZE = 600  # each panel is drawn at twice its size, which keeps the image readable in a feed
BAND = 56
CAPTION = [
    "Same picture in, two different models. Both return a box that leans.",
    "The lean is not just TripoSR.",
]

tsr = Image.open(os.path.join(JOURNAL, "0003-3", "roundtrip_persp.png")).convert("RGB")
sf3d = Image.open(os.path.join(HERE, "images", "sf3d_roundtrip.png")).convert("RGB")
PANELS = [
    ("Perspective picture in", tsr, 0),
    ("Original shape", tsr, 1),
    ("TripoSR mesh out", tsr, 2),
    ("SF3D mesh out", sf3d, 2),
]

out = Image.new("RGB", (SIZE * 2, (SIZE + BAND) * 2 + 40 * len(CAPTION) + 24), "white")
draw = ImageDraw.Draw(out)
font = ImageFont.load_default(size=28)
for k, (words, sheet, column) in enumerate(PANELS):
    x, y = k % 2 * SIZE, k // 2 * (SIZE + BAND)
    box = (column * CELL, TOP + ROW * CELL, (column + 1) * CELL, TOP + (ROW + 1) * CELL)
    draw.text((x + 16, y + 12), words, fill="black", font=font)
    out.paste(sheet.crop(box).resize((SIZE, SIZE), Image.LANCZOS), (x, y + BAND))
for line, words in enumerate(CAPTION):
    draw.text((16, (SIZE + BAND) * 2 + 12 + 40 * line), words, fill="black", font=font)

out.save(os.path.join(HERE, "images", "compare.png"))
