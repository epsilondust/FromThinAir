"""Run the closeness search of things.py with Cedar's moves and the Cedar model, playing the moves with moves.py on the CPU.

    python cedar_close.py cedar
    python cedar_close.py furniture

The first command runs the search on held-out Cedar targets, which our own moves made, and prints
how often it ends at a gap of almost zero. It writes nothing. The second runs the three searches of
the Birch furniture run on the 120 pieces of furniture.py and writes data/furniture-close-cedar.json,
in the same layout as data/furniture-close.json.

gpu.py plays Birch's moves only, so this file plays every move with moves.apply_move. The
closeness measure, the target points and the frames are things.py's, which keeps the gap the same
measure as in the Birch run. The settings are the same too: 20 builds kept, 5 moves on each, 6 moves deep.

It needs NumPy and PyTorch, and no Blender.
"""

import json
import math
import sys
import time

import numpy as np
import torch

import modeler
from beam import DEPTH
from evals import step_mesh
from modeler import DEVICE, Modeler, step_features, use_points
from moves import Illegal, apply_move, cube, faces
from things import TAG, TOP, WIDTH, closeness, pack_any, prepare, replay

SHARD = "data/cedar.npz"


def load_model():
    """Load the Cedar model. The set is picked first, because the model's output size comes from it."""
    modeler.use_set("cedar")
    use_points(TAG)
    weights = torch.load(SHARD.replace(".npz", f"-modeler-distance{TAG}.pt"), map_location=DEVICE)
    model = Modeler(encoder=False, dim=len(weights["done"]), rich=True, grid=True).to(DEVICE)
    model.load_state_dict(weights)
    return model.eval()


def legal_top(scores, mesh, top):
    """Return the model's top legal moves on a mesh, as (log-probability, move, mesh after it).

    The choices are tried from the highest score down. A move that is not legal, or that leaves more
    faces than the model can hold, is passed over, and the next one is tried in its place.
    """
    choices, out = modeler.CHOICES, []
    for g in np.argsort(-scores, kind="stable"):
        if len(out) == top or scores[g] == -np.inf:
            break
        op, amount = choices[g % len(choices)]
        move = {"op": op, "face": int(g // len(choices)), "amount": amount}
        try:
            after = apply_move(mesh, move)
        except Illegal:
            continue
        if len(faces(after)) <= modeler.MAX_FACES:
            out.append((float(scores[g]), move, after))
    return out


def measure(meshes, end, points, size):
    """Return the mean and the largest gap of each mesh to one target, as shares of the target's size."""
    n = len(meshes)
    mean, high = closeness(pack_any([(m[0], faces(m)) for m in meshes]), [t[[0] * n] for t in end], points[[0] * n])
    return (mean / size).tolist(), (high / size).tolist()


def search(model, end, points, size, goal, frame, cut, width=WIDTH, top=TOP):
    """Run the beam search of things.search on one target, and return its closest build over all depths.

    cut is "model" to keep the builds the model scores highest, or "closeness" to keep the closest.
    """
    best, tried = None, 0
    # A build is (model score, moves, mesh, mean gap).
    beam = [(0.0, [], cube(), 0.0)]
    for _ in range(DEPTH):
        tokens = np.zeros((len(beam), modeler.MAX_FACES, 19), np.float32)
        count = np.zeros(len(beam), np.int64)
        for row, b in enumerate(beam):
            quads = faces(b[2])
            count[row] = len(quads)
            tokens[row, :len(quads)] = step_features(b[2][0], quads, None, frame)[0]
        with torch.no_grad():
            scores = model(torch.from_numpy(tokens).to(DEVICE), torch.from_numpy(count).to(DEVICE), goal.expand(len(beam), -1, -1))
        # "Done" is left out, as in beam.pick. The search keeps going to its full depth.
        scores = scores.log_softmax(-1)[:, :modeler.DONE].cpu().numpy()
        made = [(b[0] + value, b[1] + [move], after) for b, row in zip(beam, scores) for value, move, after in legal_top(row, b[2], top)]
        if not made:
            break
        mean, high = measure([m[2] for m in made], end, points, size)
        grown = []
        for k, (score, moves, after) in enumerate(made):
            tried += 1
            if best is None or mean[k] < best["gap_mean"]:
                best = {"gap_mean": mean[k], "gap_max": high[k], "moves": moves, "found_after": tried}
            grown.append((score, moves, after, mean[k]))
        order = (lambda b: -b[0]) if cut == "model" else (lambda b: b[3])
        beam = sorted(grown, key=order)[:width]
    return {**best, "tried": tried}


def random_close(end, points, size, budget, seed=0):
    """Return the closest mesh that random walks of DEPTH legal moves from the cube make, with budget moves in all.

    Moves count in the order walk 0, then walk 1, and so on, as in things.random_close. Each move is
    picked evenly from every choice on every face, and picked again until it is legal.
    """
    rng = np.random.default_rng(seed)
    meshes, history = [], []
    for _ in range(math.ceil(budget / DEPTH)):
        mesh, moves = cube(), []
        for _ in range(DEPTH):
            while True:
                op, amount = modeler.CHOICES[rng.integers(len(modeler.CHOICES))]
                move = {"op": op, "face": int(rng.integers(len(faces(mesh)))), "amount": amount}
                try:
                    after = apply_move(mesh, move)
                except Illegal:
                    continue
                if len(faces(after)) <= modeler.MAX_FACES:
                    break
            mesh, moves = after, moves + [move]
            meshes.append(mesh)
            history.append(moves)
    meshes, history = meshes[:budget], history[:budget]
    mean, high = measure(meshes, end, points, size)
    k = int(np.argmin(mean))
    return {"gap_mean": mean[k], "gap_max": high[k], "moves": history[k], "found_after": k + 1, "tried": budget}


def cedar(limit=60):
    """Run the closeness search on held-out Cedar targets, and print how many end at a gap of almost zero."""
    d = dict(np.load(SHARD))
    pairs = dict(np.load(SHARD.replace(".npz", "-pairs.npz")))
    corner_start = np.concatenate([[0], np.cumsum(d["face_sizes"], dtype=np.int64)])
    traces = np.unique(pairs["trace"][pairs["test"]])[:limit]
    targets = [step_mesh(d, corner_start, d["trace_step_start"][t + 1] - 1) for t in traces]
    model = load_model()
    goals, frames, points, size, ends = prepare(targets)
    clock = time.perf_counter()
    runs = []
    for i in range(len(targets)):
        runs.append(search(model, [t[i:i + 1] for t in ends], points[i:i + 1], size[i], goals[i:i + 1], frames[i], "closeness"))
    seconds = time.perf_counter() - clock
    mean = np.array([r["gap_mean"] for r in runs])
    print(f"Cedar test targets {len(targets)}: mean gap under 1e-4 {(mean < 1e-4).sum()}, under 1e-3 {(mean < 1e-3).sum()}, "
          f"median gap {np.median(mean):.4f}, TIME {seconds:.1f}s")
    print("moves in the trace of the targets reached:", sorted(int(np.diff(d["trace_move_start"])[t]) for t, m in zip(traces, mean) if m < 1e-4))


def furniture():
    from furniture import FURNITURE, solid
    from things import surface
    names = list(FURNITURE)
    targets = [surface(solid(FURNITURE[n])) for n in names]
    model = load_model()
    goals, frames, points, size, ends = prepare(targets)
    start = pack_any([(cube()[0], faces(cube()))] * len(names))
    cube_mean, _ = (x / size for x in closeness(start, ends, points))
    results = {}
    total = time.perf_counter()
    for i, name in enumerate(names):
        one, at = [t[i:i + 1] for t in ends], points[i:i + 1]
        row = {"faces": len(targets[i][1]), "size": frames[i][1], "cube": cube_mean[i].item()}
        for cut in ("model", "closeness"):
            clock = time.perf_counter()
            row[cut] = {**search(model, one, at, size[i], goals[i:i + 1], frames[i], cut), "seconds": time.perf_counter() - clock}
        clock = time.perf_counter()
        row["random"] = {**random_close(one, at, size[i], row["model"]["tried"]), "seconds": time.perf_counter() - clock}
        for kind in ("model", "closeness", "random"):
            r = row[kind]
            # Each build is made again from the cube and measured again, which checks the moves that are saved.
            again = closeness(pack_any([replay(r["moves"])]), one, at)[0].item() / frames[i][1]
            assert abs(again - r["gap_mean"]) < 1e-5, (name, kind, again, r["gap_mean"])
            r["moves"] = [{**m, "amount": float(m["amount"])} for m in r["moves"]]
        results[name] = row
        print(f"{name:28s} cube {row['cube']:.4f}  model {row['model']['gap_mean']:.4f}  closeness {row['closeness']['gap_mean']:.4f}  "
              f"random {row['random']['gap_mean']:.4f}  tried {row['model']['tried']} {row['closeness']['tried']}  "
              f"TIME {sum(row[k]['seconds'] for k in ('model', 'closeness', 'random')):.1f}s", flush=True)
    json.dump(results, open("data/furniture-close-cedar.json", "w"), indent=1)
    print(f"TOTAL {time.perf_counter() - total:.1f}s for {len(names)} pieces")


if __name__ == "__main__":
    {"cedar": cedar, "furniture": furniture}[sys.argv[1]]()
