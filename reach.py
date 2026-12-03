"""Build the modeler's guesses on held-out pairs that are one move apart, and count how many reach the end shape.

This file runs under Blender's Python, because the executor needs bmesh:

    blender -b --factory-startup --python reach.py -- data/round0.npz

A guess can differ from the move in the trace and still build the end shape. Sliding a face out
and extruding it by the same amount give the same surface. The model also sees each shape centered,
so growing a box to the left looks the same as growing it to the right.

The built mesh and the end mesh are compared the way the model sees them: each centered and
scaled to a bounding box diagonal of 1.
"""

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evals import step_mesh  # noqa: E402
from executor import AMOUNTS, run  # noqa: E402
from pairs import changes_shape  # noqa: E402


# The same order as CHOICES in modeler.py, which cannot be imported here because Blender has no PyTorch.
CHOICES = [(op, amount) for op in sorted(AMOUNTS) for amount in AMOUNTS[op]]
DONE = 26 * len(CHOICES)


def framed(verts, faces):
    low, high = verts.min(axis=0), verts.max(axis=0)
    return (verts - (low + high) / 2) / np.linalg.norm(high - low), faces


if __name__ == "__main__":
    shard = sys.argv[sys.argv.index("--") + 1]
    d = dict(np.load(shard))
    pairs = dict(np.load(shard.replace(".npz", "-pairs.npz")))
    corner_start = np.concatenate([[0], np.cumsum(d["face_sizes"], dtype=np.int64)])
    names = [str(name) for name in d["op_names"]]
    results = {}
    for kind in ("points", "distance"):
        r = dict(np.load(shard.replace(".npz", f"-modeler-{kind}.npz")))
        clock = time.perf_counter()
        copied = built = total = 0
        for pair, guess, label in zip(r["pair"], r["guess"], r["label"]):
            if label == DONE or pairs["end"][pair] - pairs["current"][pair] != 1:
                continue
            total += 1
            copied += int(guess == label)
            if guess == DONE:
                continue
            # Replay the trace up to the current step, then apply the guess.
            m0 = d["trace_move_start"][pairs["trace"][pair]]
            moves = [{"op": names[d["move_op"][m]], "face": int(d["move_face"][m]), "amount": float(d["move_amount"][m])}
                     for m in range(m0, pairs["move"][pair])]
            op, amount = CHOICES[guess % len(CHOICES)]
            step = run(moves + [{"op": op, "face": int(guess // len(CHOICES)), "amount": amount}])[-1]
            mesh = (np.array(step["verts"], float), [np.array(f) for f in step["faces"]])
            built += int(not changes_shape(framed(*mesh), framed(*step_mesh(d, corner_start, pairs["end"][pair])), eps=1e-4))
        seconds = time.perf_counter() - clock
        results[kind] = {"pairs": total, "copied_the_trace": copied, "built_the_end_shape": built, "seconds": seconds}
        print(f"{kind}: pairs {total}, copied the trace {copied} ({copied / total:.1%}), built the end shape {built} ({built / total:.1%}), TIME {seconds:.1f}s")
    # The trace's own move must always build the end shape. This checks the replay and the comparison.
    assert results["points"]["built_the_end_shape"] >= results["points"]["copied_the_trace"]
    assert results["distance"]["built_the_end_shape"] >= results["distance"]["copied_the_trace"]
    json.dump(results, open(shard.replace(".npz", "-modeler-reach.json"), "w"), indent=1)
