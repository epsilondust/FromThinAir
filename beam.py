"""Build held-out shapes from the cube with a beam search over the modeler's top guesses.

    python beam.py data/round0.npz journal/images/0008-2
    python beam.py data/round0.npz journal/images/0008-10 -rich 3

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

import gpu
from builds import as_drawing, random_search, same_shape
from evals import step_mesh
from modeler import CHOICES, DEVICE, DONE, MAX_FACES, Modeler, frame_of, step_features, use_points
from moves import apply_move, cube, faces
from render import draw, fit

DEPTH = 6  # One more than the longest trace in round zero.
SETTINGS = [(1, 1), (5, 3), (20, 5)]  # Builds kept, and guesses tried on each. (1, 1) is the plain build.
PER_KIND = 6
# The grid model needs about 9 MB of GPU memory per mesh. At 512 meshes a chunk takes about
# 4.5 GiB, and the time per mesh is as low as it gets. Larger chunks run slower per mesh.
CHUNK = 512


INSET = torch.tensor([op == "inset" for op, _ in CHOICES] * MAX_FACES)


def guesses(model, meshes, goals, top, rng, only=None, frames=None):
    """Return the modeler's top moves on each mesh as rows of (log-probability, move).

    goals holds the end points of each mesh's own target, and frames its frame, so one call can
    serve meshes of many targets.
    """
    tokens = np.zeros((len(meshes), MAX_FACES, 19), np.float32)
    count = np.zeros(len(meshes), np.int64)
    for row, mesh in enumerate(meshes):
        quads = faces(mesh)
        count[row] = len(quads)
        tokens[row, :len(quads)] = step_features(mesh[0], quads, None, frames[row] if frames else None)[0]
    return pick(model, torch.from_numpy(tokens).to(DEVICE), torch.from_numpy(count).to(DEVICE), goals, top, only)


def pick(model, tokens, count, goals, top, only=None):
    """Return the modeler's top moves for each row of face tokens, as guesses does."""
    with torch.no_grad():
        scores = torch.cat([model(tokens[i:i + CHUNK], count[i:i + CHUNK], goals[i:i + CHUNK]) for i in range(0, len(tokens), CHUNK)])
    # "Done" is left out. The search stops by itself when a mesh matches the target.
    scores = scores.log_softmax(-1)[:, :DONE]
    if only is not None:
        scores = scores.masked_fill(~only.to(DEVICE), float("-inf"))
    best = scores.topk(top, dim=-1)
    rows = []
    for values, picks in zip(best.values.tolist(), best.indices.tolist()):
        row = []
        for value, g in zip(values, picks):
            if value > float("-inf"):
                op, amount = CHOICES[g % len(CHOICES)]
                row.append((value, {"op": op, "face": g // len(CHOICES), "amount": amount}))
        rows.append(row)
    return rows


def search(model, target, goal, width, top, rng, pairs=0, frame=None):
    """Return the moves of the first build that matches the target, or None, and the moves tried.

    An inset leaves the shape as it was, and it only shows once a later move uses the new faces.
    With pairs above zero, the top insets on each build are made as well, and the modeler's top
    moves are tried on each of those meshes within the same step.
    """
    def guess(meshes, top, only=None):
        return guesses(model, meshes, goal.expand(len(meshes), -1, -1), top, rng, only, [frame] * len(meshes))

    start = cube()
    if same_shape((start[0], faces(start)), target):
        return [], 0
    beam, tried = [(0.0, start, [])], 0
    for _ in range(DEPTH):
        # A mesh with more faces than MAX_FACES has no place in the model's output.
        beam = [b for b in beam if len(faces(b[1])) <= MAX_FACES]
        if not beam:
            break
        grown = []
        for (score, mesh, moves), row in zip(beam, guess([b[1] for b in beam], top)):
            for value, move in row:
                after = apply_move(mesh, move)
                tried += 1
                if same_shape((after[0], faces(after)), target):
                    return moves + [move], tried
                grown.append((score + value, after, moves + [move]))
        if pairs:
            inset = []
            for (score, mesh, moves), row in zip(beam, guess([b[1] for b in beam], pairs, INSET)):
                # An inset adds four faces, and the mesh must still fit the model's output.
                if len(moves) + 2 <= DEPTH and len(faces(mesh)) + 4 <= MAX_FACES:
                    inset += [(score + value, apply_move(mesh, move), moves + [move]) for value, move in row]
            tried += len(inset)
            for (score, mesh, moves), row in zip(inset, guess([b[1] for b in inset], top) if inset else []):
                for value, move in row:
                    after = apply_move(mesh, move)
                    tried += 1
                    if same_shape((after[0], faces(after)), target):
                        return moves + [move], tried
                    grown.append((score + value, after, moves + [move]))
        grown.sort(key=lambda b: -b[0])
        beam = grown[:width]
    return None, tried


def search_all(model, targets, goals, width, top, rng, frames):
    """Run search on every target at once, with no inset follow. Return (moves or None, moves tried) per target.

    Each target keeps its own beam. At each step the meshes of every unfinished target go to the
    model in one call, because many small calls cost far more than one large one. Playout, the
    face tokens and the match check run on the GPU for the whole step at once, and the meshes stay
    there from one step to the next.
    """
    start = cube()
    found, beams = {}, {}
    for i, target in enumerate(targets):
        if same_shape((start[0], faces(start)), target):
            found[i] = ([], 0)
        else:
            # A build is (score, moves, its row in the playout state of the last step).
            beams[i] = [(0.0, [], 0)]
    tried = dict.fromkeys(beams, 0)
    ends = gpu.pack(targets)
    # Weights trained with a frame see each mesh inside its target. Without one, a mesh is seen in its own frame.
    given = torch.tensor([f is not None for f in frames], device=DEVICE)
    centers = torch.tensor(np.array([np.zeros(3) if f is None else f[0] for f in frames]), dtype=torch.float32, device=DEVICE)
    sizes = torch.tensor([1.0 if f is None else f[1] for f in frames], dtype=torch.float32, device=DEVICE)
    state = gpu.pack_play([start])
    for _ in range(DEPTH):
        # A mesh with more faces than MAX_FACES has no place in the model's output.
        # A target with no build left drops out.
        count = state["live"].sum(1).tolist()
        beams = {i: kept for i, beam in beams.items() if (kept := [b for b in beam if count[b[2]] <= MAX_FACES])}
        if not beams:
            break
        rows = [(i, b) for i, beam in beams.items() for b in beam]
        owner = torch.tensor([i for i, _ in rows], dtype=torch.int64, device=DEVICE)
        state = gpu.take(state, torch.tensor([b[2] for _, b in rows], dtype=torch.int64, device=DEVICE))
        verts, quads, count = gpu.view(state)
        low, high, _ = gpu.bounds(verts, count)
        center = torch.where(given[owner, None], centers[owner], (low + high) / 2)
        size = torch.where(given[owner], sizes[owner], (high - low).norm(dim=-1))
        picks = pick(model, gpu.face_tokens(verts, quads, count, center, size), count, goals[owner], top)
        made = [(r, i, score + value, moves + [move]) for r, ((i, (score, moves, _)), row) in enumerate(zip(rows, picks)) for value, move in row]
        state, done = gpu.play(gpu.take(state, torch.tensor([m[0] for m in made], dtype=torch.int64, device=DEVICE)), *gpu.encode([m[3][-1] for m in made]))
        # SLOTS and ROOM hold any move on a mesh of at most MAX_FACES faces, so every move is made.
        assert done.all()
        mine = torch.tensor([m[1] for m in made], dtype=torch.int64, device=DEVICE)
        verts, quads, count = gpu.view(state)
        match = gpu.same_shapes((verts, quads, count), [t[mine] for t in ends]).tolist()
        # A mesh over MAX_FACES faces does not fit the view. It is checked on the CPU, as before.
        over = (count > MAX_FACES).nonzero()[:, 0]
        for k, mesh in zip(over.tolist(), gpu.unpack_play(gpu.take(state, over)) if len(over) else []):
            match[k] = same_shape((mesh[0], faces(mesh)), targets[made[k][1]])
        grown = {i: [] for i in beams}
        for k, (_, i, score, moves) in enumerate(made):
            # A target that matched earlier in this step has no use for its other builds.
            if i not in grown:
                continue
            tried[i] += 1
            if match[k]:
                found[i] = (moves, tried[i])
                del grown[i]
                continue
            grown[i].append((score, moves, k))
        beams = {i: sorted(g, key=lambda b: -b[0])[:width] for i, g in grown.items()}
    return [found.get(i, (None, tried.get(i))) for i in range(len(targets))]


if __name__ == "__main__":
    shard, out = sys.argv[1], sys.argv[2]
    # An optional third word picks other weights, such as "-any", and is added to the name of the results file.
    tag = sys.argv[3] if len(sys.argv) > 3 else ""
    # An optional fourth word is the number of insets to follow one move further on each build.
    follow = int(sys.argv[4]) if len(sys.argv) > 4 else 0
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
    rng = np.random.default_rng(0)
    goals = torch.from_numpy(np.stack([step_features(v, f, rng)[1] for v, f in targets]).astype(np.float32)).to(DEVICE)

    # Weights trained with --frame see the current mesh inside the end shape. The cube of a trace
    # starts at the origin of the space its end shape sits in, so the true place of the cube is
    # known here. For a shape with no trace the place of the cube would have to be searched.
    frames = [frame_of(v) if "-frame" in tag else None for v, _ in targets]

    results, found = {}, {}
    for width, top in SETTINGS:
        clock = time.perf_counter()
        # search_all has no inset follow. With follow, each target runs on its own through search.
        if follow:
            runs = [search(model, target, goals[i:i + 1], width, top, rng, follow, frames[i]) for i, target in enumerate(targets)]
        else:
            runs = search_all(model, targets, goals, width, top, rng, frames)
        seconds = time.perf_counter() - clock
        # Every build the search returns is made again from the cube and checked against its target.
        for (moves, _), target in zip(runs, targets):
            mesh = cube()
            for move in moves or []:
                mesh = apply_move(mesh, move)
            assert moves is None or same_shape((mesh[0], faces(mesh)), target)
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
    json.dump(results, open(shard.replace(".npz", f"-beam{tag}{f'-pairs{follow}' if follow else ''}.json"), "w"), indent=1)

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
                    f.write(draw(mesh, -1, scale, cam, **({"line": None} if tag == "target" else {})))
            captions[f"{kind}-{n}"] = {
                "trace_moves": int(length[i]), "tried": int(wide[i][1]),
                "moves": [f"{m['op']} {m['amount']:g}" for m in wide[i][0]] if kind == "gained" else None,
            }
    json.dump(captions, open(f"{out}/captions.json", "w"), indent=1)
    print(f"wrote images to {out}")
