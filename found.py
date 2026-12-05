"""Search for a build of every training shape, and turn the builds into training pairs.

    python found.py data/round0.npz

That command writes data/round0-found.npz, and modeler.py --found trains on it. It needs NumPy
and PyTorch, and no Blender.

A trace is one random way to make its final shape, and often a long one. The beam search in
beam.py finds its own way from the cube to the same shape, with the modeler's guesses. When that
build has no more moves than the trace, its pairs take the place of the trace's pairs in training.
A shape the search does not reach keeps the pairs of its trace.

An optional second word picks the weights to search with, such as "-found", and a third word is
added to the name of the file it writes.
"""

import json
import sys
import time

import numpy as np
import torch

from beam import SETTINGS, search
from evals import step_mesh
from modeler import CHOICES, DEVICE, DONE, MAX_FACES, Modeler, step_features
from moves import apply_move, cube, faces
from pairs import changes_shape

if __name__ == "__main__":
    shard = sys.argv[1]
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    out_tag = sys.argv[3] if len(sys.argv) > 3 else ""
    d = dict(np.load(shard))
    pairs = dict(np.load(shard.replace(".npz", "-pairs.npz")))
    corner_start = np.concatenate([[0], np.cumsum(d["face_sizes"], dtype=np.int64)])
    traces = np.unique(pairs["trace"][~pairs["test"]])
    length = np.diff(d["trace_move_start"])

    weights = torch.load(shard.replace(".npz", f"-modeler-distance{tag}.pt"), map_location=DEVICE)
    # The width of the model and the kind of its input are read from the weights themselves.
    model = Modeler(encoder=False, dim=len(weights["done"]), rich=weights["face.weight"].shape[1] > 21, grid=weights["face.weight"].shape[1] > 53).to(DEVICE)
    model.load_state_dict(weights)
    model.eval()
    rng = np.random.default_rng(0)
    width, top = SETTINGS[-1]

    tokens, points, count, rows, replaced = [], [], [], [], []
    reached = shorter = 0
    clock = time.perf_counter()
    for t in traces:
        target = step_mesh(d, corner_start, d["trace_step_start"][t + 1] - 1)
        goal = torch.from_numpy(step_features(*target, rng)[1].astype(np.float32)).to(DEVICE)[None]
        moves, _ = search(model, target, goal, width, top, rng)
        reached += moves is not None
        if not moves or len(moves) > length[t]:
            continue
        meshes = [cube()]
        for move in moves:
            meshes.append(apply_move(meshes[-1], move))
        steps = [(m[0], faces(m)) for m in meshes]
        if len(steps[-1][1]) > MAX_FACES:
            continue
        shorter += len(moves) < length[t]
        replaced.append(t)
        first = len(tokens)
        for verts, quads in steps:
            a, b = step_features(verts, quads, rng)
            row = np.zeros((MAX_FACES, 19), np.float32)
            row[:len(quads)] = a
            tokens.append(row), points.append(b), count.append(len(quads))
        label = [m["face"] * len(CHOICES) + CHOICES.index((m["op"], m["amount"])) for m in moves]
        # The same pairs as pairs.py lists for a trace: every later step is an end, unless the
        # move before it changed no shape.
        for i in range(len(steps)):
            rows.append((first + i, first + i, DONE))
            for j in range(i + 1, len(steps)):
                if changes_shape(steps[j - 1], steps[j]):
                    rows.append((first + i, first + j, label[i]))
    seconds = time.perf_counter() - clock

    current, end, label = map(np.array, zip(*rows))
    # Every pair starts at or before its end, inside one build, and names a face that exists.
    assert (current <= end).all() and ((label == DONE) == (current == end)).all()
    assert (label[label != DONE] // len(CHOICES) < np.array(count)[current[label != DONE]]).all()
    stats = {
        "training_shapes": len(traces), "reached": int(reached), "builds_used": len(replaced),
        "builds_shorter_than_the_trace": int(shorter), "pairs": len(rows), "pairs_with_a_move": int((label != DONE).sum()),
        "moves_in_the_traces_replaced": int(length[replaced].sum()), "moves_in_the_builds": int(len(tokens) - len(replaced)),
        "seconds": seconds,
    }
    for k, v in stats.items():
        print(k, v)
    print(f"TIME search {seconds:.1f}s")
    out = shard.replace(".npz", f"-found{out_tag}")
    json.dump(stats, open(out + ".json", "w"), indent=1)
    np.savez_compressed(out + ".npz", tokens=np.array(tokens), points=np.array(points, np.float32), count=np.array(count),
                        current=current, end=end, label=label, replaced=np.array(replaced))
