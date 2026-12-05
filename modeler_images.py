"""Draw what the modeler guessed on held-out pairs, and how its training went.

    python modeler_images.py data/round0.npz journal/images/0007-2

For each input kind it draws the first pairs of each kind of outcome. A pair gets three images:
the current mesh with the guessed face in orange, the current mesh with the face the trace used
in orange, and the end mesh. It also draws one chart of the share of held-out pairs guessed right
after each epoch. It needs NumPy and nothing else.
"""

import json
import os
import sys

import numpy as np

from evals import step_mesh
from modeler import CHOICES, DONE
from render import SIZE, draw, fit

PER_KIND = 4


def say(index):
    if index == DONE:
        return "done"
    op, amount = CHOICES[index % len(CHOICES)]
    return f"{op} {amount:g}"


def chart(curves):
    """One line per input kind: the share of held-out pairs guessed right after each epoch."""
    w, h, left, bottom = 640, 300, 50, 36
    epochs = max(len(c) for c in curves.values())
    colors = {"points": "#2a6fdb", "distance": "#d9822b"}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="system-ui, sans-serif" font-size="13">',
             f'<rect width="{w}" height="{h}" fill="#f4f5f7"/>']
    for share in (0, 0.25, 0.5, 0.75, 1):
        y = h - bottom - share * (h - bottom - 16)
        parts.append(f'<line x1="{left}" x2="{w - 12}" y1="{y:.1f}" y2="{y:.1f}" stroke="#d5d9e0"/>')
        parts.append(f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" fill="#5c6470">{share:.0%}</text>')
    for i, (name, curve) in enumerate(curves.items()):
        xy = " ".join(
            f"{left + (row['epoch'] - 1) / (epochs - 1) * (w - left - 12):.1f},{h - bottom - row['test_right'] * (h - bottom - 16):.1f}"
            for row in curve
        )
        parts.append(f'<polyline points="{xy}" fill="none" stroke="{colors[name]}" stroke-width="2"/>')
        parts.append(f'<text x="{left + 12}" y="{32 + 18 * i}" fill="{colors[name]}">{name} input</text>')
    parts.append(f'<text x="{left}" y="{h - 10}" fill="#5c6470">epoch 1</text>')
    parts.append(f'<text x="{w - 12}" y="{h - 10}" text-anchor="end" fill="#5c6470">epoch {epochs}</text>')
    return "\n".join(parts) + "\n</svg>\n"


if __name__ == "__main__":
    shard, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    d = dict(np.load(shard))
    pairs = dict(np.load(shard.replace(".npz", "-pairs.npz")))
    corner_start = np.concatenate([[0], np.cumsum(d["face_sizes"], dtype=np.int64)])

    def mesh(s):
        verts, faces = step_mesh(d, corner_start, s)
        return {"verts": verts.tolist(), "faces": [f.tolist() for f in faces]}

    curves, captions = {}, {}
    for kind in ("points", "distance"):
        base = shard.replace(".npz", f"-modeler-{kind}")
        curves[kind] = json.load(open(base + ".json"))["curve"]
        r = dict(np.load(base + ".npz"))
        moving = r["label"] != DONE
        same_face = r["guess"] // len(CHOICES) == r["label"] // len(CHOICES)
        outcomes = {
            "right": moving & (r["guess"] == r["label"]),
            "right-face": moving & same_face & (r["guess"] != r["label"]),
            "wrong-face": moving & ~same_face & (r["guess"] != DONE),
            "early-done": moving & (r["guess"] == DONE),
        }
        for outcome, mask in outcomes.items():
            # The first few of each outcome, in the order of the file. They are not hand-picked.
            for n, k in enumerate(np.where(mask)[0][:PER_KIND]):
                pair, guess, label = int(r["pair"][k]), int(r["guess"][k]), int(r["label"][k])
                current, end = mesh(pairs["current"][pair]), mesh(pairs["end"][pair])
                face = label // len(CHOICES)
                scale, cam, _ = fit({"steps": [current, end], "moves": [{"face": face}]})
                name = f"{kind}-{outcome}-{n}"
                for tag, m, highlight in (("guess", current, -1 if guess == DONE else guess // len(CHOICES)), ("trace", current, face), ("end", end, -1)):
                    with open(f"{out}/{name}-{tag}.svg", "w") as f:
                        f.write(draw(m, highlight, scale, cam, **({"line": None} if tag == "end" else {})))
                captions[name] = {"guess": say(guess), "trace": say(label), "apart": int(pairs["end"][pair] - pairs["current"][pair])}
    with open(f"{out}/curve.svg", "w") as f:
        f.write(chart(curves))
    json.dump(captions, open(f"{out}/captions.json", "w"), indent=1)
    print(f"wrote {3 * len(captions) + 1} images to {out}")
