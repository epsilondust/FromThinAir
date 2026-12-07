"""Build held-out shapes from the cube, with the modeler choosing every move.

    python builds.py data/round0.npz journal/images/0008-1

A target is the final shape of a held-out trace. A build starts at the cube. The modeler looks
at the current mesh and the target, picks its top move, and moves.py applies it. That repeats
until the modeler says "done" or the build has made 10 moves. A build reaches its target when
the two surfaces are the same, each centered and scaled to a bounding box diagonal of 1.

Random search gets the same 10 moves per target. It walks from the cube with random moves,
starts again at the cube after 5, and reaches a target when any mesh on the way matches it.

It needs NumPy and PyTorch, and no Blender.
"""

import json
import os
import random
import sys
import time

import numpy as np
import torch

from evals import shape_distance, step_mesh
from modeler import CHOICES, DEVICE, DONE, MAX_FACES, Modeler, frame_of, step_features, use_points
from moves import apply_move, cube, faces
from pairs import changes_shape
from render import draw, fit

MAX_MOVES = 10
WALK = 5  # The longest trace in round zero.
PER_KIND = 6


def framed(verts, quads):
    verts = np.asarray(verts, np.float64)
    low, high = verts.min(axis=0), verts.max(axis=0)
    return (verts - (low + high) / 2) / np.linalg.norm(high - low), list(quads)


def same_shape(a, b):
    a, b = framed(*a), framed(*b)
    # Two shapes with different side lengths cannot match. This quick test skips most of the work.
    if np.abs(np.ptp(a[0], axis=0) - np.ptp(b[0], axis=0)).max() > 1e-4:
        return False
    return not changes_shape(a, b, eps=1e-4)


def build(model, targets, in_frame=False):
    """Run every build at once, one move per pass. Return the final meshes and the moves made."""
    rng = np.random.default_rng(0)
    goal = torch.from_numpy(np.stack([step_features(v, f, rng)[1] for v, f in targets]).astype(np.float32)).to(DEVICE)
    meshes = [cube() for _ in targets]
    made = [[] for _ in targets]
    active = list(range(len(targets)))
    for _ in range(MAX_MOVES):
        # A mesh with more than 26 faces has no place in the model's output. Its build stops.
        active = [i for i in active if len(faces(meshes[i])) <= MAX_FACES]
        if not active:
            break
        tokens = np.zeros((len(active), MAX_FACES, 19), np.float32)
        count = np.zeros(len(active), np.int64)
        for row, i in enumerate(active):
            quads = faces(meshes[i])
            count[row] = len(quads)
            tokens[row, :len(quads)] = step_features(meshes[i][0], quads, None, frame_of(targets[i][0]) if in_frame else None)[0]
        with torch.no_grad():
            guess = model(torch.from_numpy(tokens).to(DEVICE), torch.from_numpy(count).to(DEVICE), goal[active]).argmax(-1).tolist()
        still = []
        for i, g in zip(active, guess):
            if g == DONE:
                continue
            op, amount = CHOICES[g % len(CHOICES)]
            move = {"op": op, "face": g // len(CHOICES), "amount": amount}
            meshes[i] = apply_move(meshes[i], move)
            made[i].append(move)
            still.append(i)
        active = still
    return meshes, made


def random_search(target, rng, calls=MAX_MOVES):
    """Say whether random walks from the cube pass through the target within the move limit."""
    mesh = cube()
    for call in range(calls):
        if call % WALK == 0:
            mesh = cube()
        op, amount = rng.choice(CHOICES)
        mesh = apply_move(mesh, {"op": op, "face": rng.randrange(len(faces(mesh))), "amount": amount})
        if same_shape((mesh[0], faces(mesh)), target):
            return True
    return False


def as_drawing(verts, quads):
    return {"verts": np.asarray(verts, float).tolist(), "faces": [list(map(int, q)) for q in quads]}


if __name__ == "__main__":
    shard, out = sys.argv[1], sys.argv[2]
    # An optional third word picks other weights, such as "-any", and is added to the name of the results file.
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    os.makedirs(out, exist_ok=True)
    d = dict(np.load(shard))
    pairs = dict(np.load(shard.replace(".npz", "-pairs.npz")))
    corner_start = np.concatenate([[0], np.cumsum(d["face_sizes"], dtype=np.int64)])
    traces = np.unique(pairs["trace"][pairs["test"]])
    targets = [step_mesh(d, corner_start, d["trace_step_start"][t + 1] - 1) for t in traces]
    length = np.diff(d["trace_move_start"])[traces]

    use_points(tag)
    weights = torch.load(shard.replace(".npz", f"-modeler-distance{tag}.pt"), map_location=DEVICE)
    # The width of the model and the kind of its input are read from the weights themselves.
    model = Modeler(encoder=False, dim=len(weights["done"]), rich=weights["face.weight"].shape[1] > 21, grid=weights["face.weight"].shape[1] > 53).to(DEVICE)
    model.load_state_dict(weights)
    model.eval()

    # A cube must match a larger cube that sits somewhere else, because size and place are ignored.
    assert same_shape((cube()[0], faces(cube())), (cube()[0] * 3 + 1, faces(cube())))

    clock = time.perf_counter()
    # Weights trained with --frame see the current mesh inside the end shape. The cube of a trace
    # starts at the origin of the space its end shape sits in, so the true place of the cube is known here.
    meshes, made = build(model, targets, "-frame" in tag)
    seconds_build = time.perf_counter() - clock
    built = [(m[0], faces(m)) for m in meshes]
    reached = np.array([same_shape(b, t) for b, t in zip(built, targets)])

    clock = time.perf_counter()
    rng = random.Random(0)
    by_chance = np.array([random_search(t, rng) for t in targets])
    seconds_random = time.perf_counter() - clock

    # How far the build ended from its target, next to how far the cube started from it.
    start = (cube()[0], faces(cube()))
    gap_end = np.array([shape_distance(framed(*b), framed(*t), count=1000) for b, t in zip(built, targets)])
    gap_start = np.array([shape_distance(framed(*start), framed(*t), count=1000) for t in targets])
    moves_made = np.array([len(m) for m in made])

    results = {
        "targets": len(targets), "max_moves": MAX_MOVES,
        "reached": int(reached.sum()), "reached_by_random_search": int(by_chance.sum()),
        "by_trace_length": {
            int(n): {"targets": int((length == n).sum()), "reached": int(reached[length == n].sum()),
                     "reached_by_random_search": int(by_chance[length == n].sum())}
            for n in range(1, 6)
        },
        "moves_made_mean": float(moves_made.mean()),
        "stopped_at_the_move_limit": int((moves_made == MAX_MOVES).sum()),
        "gap_from_cube_mean": float(gap_start.mean()),
        "gap_at_end_mean": float(gap_end.mean()),
        "gap_at_end_mean_when_missed": float(gap_end[~reached].mean()),
        "gap_from_cube_mean_when_missed": float(gap_start[~reached].mean()),
        "ended_closer_than_the_cube_when_missed": int((gap_end < gap_start)[~reached].sum()),
        "missed": int((~reached).sum()),
        "seconds_build": seconds_build, "seconds_random_search": seconds_random,
    }
    for k, v in results.items():
        print(k, v)
    print(f"TIME builds {seconds_build:.1f}s, random search {seconds_random:.1f}s")
    json.dump(results, open(shard.replace(".npz", f"-builds{tag}.json"), "w"), indent=1)

    # The first few reached targets that took the most moves, and the first few misses.
    captions = {}
    picks = {"reached": [i for i in np.argsort(-length, kind="stable") if reached[i]][:PER_KIND],
             "missed": [i for i in range(len(targets)) if not reached[i]][:PER_KIND]}
    for kind, chosen in picks.items():
        for n, i in enumerate(chosen):
            target, result = as_drawing(*targets[i]), as_drawing(*built[i])
            scale, cam, _ = fit({"steps": [target, result], "moves": []})
            for tag, mesh in (("target", target), ("built", result)):
                with open(f"{out}/{kind}-{n}-{tag}.svg", "w") as f:
                    f.write(draw(mesh, -1, scale, cam, **({"line": None} if tag == "target" else {})))
            captions[f"{kind}-{n}"] = {
                "trace_moves": int(length[i]), "moves": [f"{m['op']} {m['amount']:g}" for m in made[i]],
                "gap": float(gap_end[i]),
            }
    json.dump(captions, open(f"{out}/captions.json", "w"), indent=1)
    print(f"wrote {2 * len(captions)} images to {out}")
