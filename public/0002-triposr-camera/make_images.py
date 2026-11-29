"""Make the image for post 0002 from the journal pictures.

    python public/0002-triposr-camera/make_images.py

It needs Pillow, which the TripoSR environment has.
It writes images/wedge.png: one round zero shape, the picture given to TripoSR and the mesh that came
back, once for an orthographic picture and once for a perspective picture, with a caption below.
The panels are cut from the pictures of journal entries 0003-1 and 0003-3, and nothing is redrawn.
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
    "Same cube in both rows. The orthographic picture comes back as a wedge.",
    "The perspective picture comes back as a box, and the box still leans.",
]

ROWS = [
    ("Orthographic picture in", os.path.join(JOURNAL, "0003-1", "roundtrip.png")),
    ("Perspective picture in", os.path.join(JOURNAL, "0003-3", "roundtrip_persp.png")),
]


def panel(sheet, column):
    box = (column * CELL, TOP + ROW * CELL, (column + 1) * CELL, TOP + (ROW + 1) * CELL)
    return sheet.crop(box).resize((SIZE, SIZE), Image.LANCZOS)


out = Image.new("RGB", (SIZE * 2, (SIZE + BAND) * 2 + 40 * len(CAPTION) + 24), "white")
draw = ImageDraw.Draw(out)
font = ImageFont.load_default(size=28)
for y, (words, path) in enumerate(ROWS):
    sheet = Image.open(path).convert("RGB")
    top = y * (SIZE + BAND)
    draw.text((16, top + 12), words, fill="black", font=font)
    draw.text((SIZE + 16, top + 12), "TripoSR mesh out", fill="black", font=font)
    out.paste(panel(sheet, 0), (0, top + BAND))
    out.paste(panel(sheet, 2), (SIZE, top + BAND))
for line, words in enumerate(CAPTION):
    draw.text((16, (SIZE + BAND) * 2 + 12 + 40 * line), words, fill="black", font=font)

os.makedirs(os.path.join(HERE, "images"), exist_ok=True)
out.save(os.path.join(HERE, "images", "wedge.png"))
