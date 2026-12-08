"""Make one GIF per thing in journal 0010-1 that plays its build from the cube, move by move.

Run `python build_gifs.py` after `python things.py`. It needs rsvg-convert and ffmpeg.
It also draws each target again in the dark journal style, over the light one things.py wrote.
Both use one scale and camera, so a GIF lines up with its target.
"""
import json
import os
import subprocess
import tempfile

from builds import as_drawing
from moves import apply_move, cube, faces
from render import DARK, DARK_TARGET, draw, fit
from things import OUT, THINGS, surface

STEP = 0.45   # Seconds each step stays on screen.
HOLD = 2.0   # Seconds the finished build stays on screen.
WIDTH = 360

# The frames are only needed while a GIF is being put together.
work = tempfile.mkdtemp()
results = json.load(open("data/things-close.json"))
captions = json.load(open(f"{OUT}/captions.json"))

for name in THINGS:
    moves = results[name][captions[name]["cut"]]["moves"]
    mesh = cube()
    steps = [as_drawing(mesh[0], faces(mesh))]
    for move in moves:
        mesh = apply_move(mesh, move)
        steps.append(as_drawing(mesh[0], faces(mesh)))
    target = as_drawing(*surface(THINGS[name]))
    scale, cam, _ = fit({"steps": [target, steps[-1]], "moves": []})
    with open(f"{OUT}/{name}-target.svg", "w") as f:
        f.write(draw(target, -1, scale, cam, **DARK_TARGET))

    lines = []
    for i, step in enumerate(steps):
        # Each frame marks the face the next move acts on. The finished build marks none.
        mark = moves[i]["face"] if i < len(moves) else -1
        svg, png = f"{work}/{name}-{i}.svg", f"{work}/{name}-{i}.png"
        with open(svg, "w") as f:
            f.write(draw(step, mark, scale, cam, **DARK))
        subprocess.run(["rsvg-convert", "-w", str(WIDTH), svg, "-o", png], check=True)
        lines += [f"file '{os.path.abspath(png)}'", f"duration {HOLD if i == len(moves) else STEP}"]
    # The concat reader ignores the last duration unless the last file is listed again.
    lines.append(lines[-2])
    listing = f"{work}/{name}.txt"
    open(listing, "w").write("\n".join(lines) + "\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing,
                    "-vf", "split[a][b];[a]palettegen[p];[b][p]paletteuse", "-fps_mode", "vfr",
                    f"{OUT}/{name}-build.gif"], check=True)
    print(name, len(steps), "frames")
