"""Build held-out shapes from the cube with a beam search over the modeler's top guesses.

    python beam.py data/round0.npz journal/images/0008-2

builds.py takes only the modeler's top guess at each step, and one wrong move ends the build.
A beam search keeps the best few unfinished builds. At each step it tries the modeler's top
moves on every one of them and checks each new mesh against the target. It stops at the first
mesh that matches. The builds it keeps are the ones the modeler scored highest so far.

Random search gets as many moves per target as the widest beam can use.

It needs NumPy and PyTorch, and no Blender.
"""

import json
import os
import random
import sys
import time

import numpy as np
import torch

from builds import as_drawing, random_search, same_shape
from evals import step_mesh
from modeler import CHOICES, DEVICE, DONE, MAX_FACES, Modeler, step_features
from moves import apply_move, cube, faces
from render import draw, fit

DEPTH = 6  # One more than the longest trace in round zero.
SETTINGS = [(1, 1), (5, 3), (20, 5)]  # Builds kept, and guesses tried on each. (1, 1) is the plain build.
PER_KIND = 6


def search(model, target, goal, width, top, rng):
    """Return the moves of the first build that matches the target, or None, and the moves tried."""
    start = cube()
    if same_shape((start[0], faces(start)), target):
        return [], 0
    beam, tried = [(0.0, start, [])], 0
    for _ in range(DEPTH):
        # A mesh with more than 26 faces has no place in the model's output.
        beam = [b for b in beam if len(faces(b[1])) <= MAX_FACES]
        if not beam:
            break
        tokens = np.zeros((len(beam), MAX_FACES, 19), np.float32)
        count = np.zeros(len(beam), np.int64)
        for row, (_, mesh, _) in enumerate(beam):
            quads = faces(mesh)
            count[row] = len(quads)
            tokens[row, :len(quads)] = step_features(mesh[0], quads, rng)[0]
        with torch.no_grad():
            scores = model(torch.from_numpy(tokens).to(DEVICE), torch.from_numpy(count).to(DEVICE), goal.expand(len(beam), -1, -1))
        # "Done" is left out. The search stops by itself when a mesh matches the target.
        best = scores.log_softmax(-1)[:, :DONE].topk(top, dim=-1)
        grown = []
        for (score, mesh, moves), values, guesses in zip(beam, best.values.tolist(), best.indices.tolist()):
            for value, g in zip(values, guesses):
                if value == float("-inf"):
                    continue
                op, amount = CHOICES[g % len(CHOICES)]
                move = {"op": op, "face": g // len(CHOICES), "amount": amount}
                after = apply_move(mesh, move)
                tried += 1
                if same_shape((after[0], faces(after)), target):
                    return moves + [move], tried
                grown.append((score + value, after, moves + [move]))
        grown.sort(key=lambda b: -b[0])
        beam = grown[:width]
    return None, tried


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

    weights = torch.load(shard.replace(".npz", f"-modeler-distance{tag}.pt"), map_location=DEVICE)
    # The width of the model is read from the weights themselves.
    model = Modeler(encoder=False, dim=len(weights["done"])).to(DEVICE)
    model.load_state_dict(weights)
    model.eval()
    rng = np.random.default_rng(0)
    goals = torch.from_numpy(np.stack([step_features(v, f, rng)[1] for v, f in targets]).astype(np.float32)).to(DEVICE)

    results, found = {}, {}
    for width, top in SETTINGS:
        clock = time.perf_counter()
        runs = [search(model, target, goals[i:i + 1], width, top, rng) for i, target in enumerate(targets)]
        seconds = time.perf_counter() - clock
        reached = np.array([moves is not None for moves, _ in runs])
        tried = np.array([n for _, n in runs])
        shorter = sum(len(moves) < length[i] for i, (moves, _) in enumerate(runs) if moves is not None)
        found[(width, top)] = runs
        results[f"{width}x{top}"] = {
            "kept": width, "tried_on_each": top, "reached": int(reached.sum()),
            "by_trace_length": {int(n): int(reached[length == n].sum()) for n in range(1, 6)},
            "moves_tried_mean": float(tried.mean()), "moves_tried_max": int(tried.max()),
            "reached_in_fewer_moves_than_the_trace": int(shorter), "seconds": seconds,
        }
        print(f"kept {width}, tried {top}: reached {reached.sum()} of {len(targets)}, by trace length {results[f'{width}x{top}']['by_trace_length']}, "
              f"moves tried mean {tried.mean():.0f} max {tried.max()}, shorter than the trace {shorter}, TIME {seconds:.1f}s")

    width, top = SETTINGS[-1]
    budget = width * top * DEPTH
    clock = time.perf_counter()
    walker = random.Random(0)
    by_chance = np.array([random_search(t, walker, budget) for t in targets])
    seconds = time.perf_counter() - clock
    results["random_search"] = {
        "moves_per_target": budget, "reached": int(by_chance.sum()),
        "by_trace_length": {int(n): int(by_chance[length == n].sum()) for n in range(1, 6)}, "seconds": seconds,
    }
    results["targets_by_trace_length"] = {int(n): int((length == n).sum()) for n in range(1, 6)}
    print(f"random search with {budget} moves per target: reached {by_chance.sum()}, by trace length {results['random_search']['by_trace_length']}, TIME {seconds:.1f}s")
    json.dump(results, open(shard.replace(".npz", f"-beam{tag}.json"), "w"), indent=1)

    # The first targets that the plain build missed and the widest search reached, and the first it still missed.
    plain, wide = found[SETTINGS[0]], found[SETTINGS[-1]]
    picks = {
        "gained": [i for i in range(len(targets)) if plain[i][0] is None and wide[i][0] is not None][:PER_KIND],
        "missed": [i for i in range(len(targets)) if wide[i][0] is None][:PER_KIND],
    }
    captions = {}
    for kind, chosen in picks.items():
        for n, i in enumerate(chosen):
            target = as_drawing(*targets[i])
            steps = [target]
            if kind == "gained":
                mesh = cube()
                for move in wide[i][0]:
                    mesh = apply_move(mesh, move)
                steps.append(as_drawing(mesh[0], faces(mesh)))
            scale, cam, _ = fit({"steps": steps, "moves": []})
            for tag, mesh in zip(("target", "built"), steps):
                with open(f"{out}/{kind}-{n}-{tag}.svg", "w") as f:
                    f.write(draw(mesh, -1, scale, cam))
            captions[f"{kind}-{n}"] = {
                "trace_moves": int(length[i]), "tried": int(wide[i][1]),
                "moves": [f"{m['op']} {m['amount']:g}" for m in wide[i][0]] if kind == "gained" else None,
            }
    json.dump(captions, open(f"{out}/captions.json", "w"), indent=1)
    print(f"wrote images to {out}")
