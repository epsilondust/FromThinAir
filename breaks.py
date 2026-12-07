"""Find the step where the search loses each held-out target it misses.

    python breaks.py data/round0.npz -rich

That command writes data/round0-breaks-rich.json. It needs NumPy and PyTorch, and the answer sets
from answers.py.

The widest search of beam.py is run on every held-out target. Then the trace of each target is
walked from the cube, and at every step the modeler is asked for its scores with the trace's end
shape as the target. The rank of the best correct move is kept. The search tries the top 5 moves
on each build, so the first step where no correct move is in the top 5 is where the search has to
leave the trace. That step is called the break.

The correct moves come from answers.py. They follow the trace, and a target can often be built
another way, so a break does not mean the target is out of reach. Targets the search reached are
walked too, to show how often it gets around a break.

Two moves on different faces can often be made in either order. The walk is scored a second time
with those moves counted as correct too. For each step, the moves left in the trace are tried in
every order, with each face found again by its corners, and the first move of every order that
still builds the end shape is added to the correct moves.

A move of the trace is called spare when the trace still builds the end shape with that move left
out. An inset that no later move uses is spare.
"""

import itertools
import json
import sys
import time
from collections import Counter

import numpy as np
import torch

from beam import SETTINGS, search
from builds import same_shape
from evals import step_mesh
from modeler import CHOICES, DEVICE, DONE, MAX_FACES, Modeler, frame_of, step_features, use_points
from moves import apply_move, cube, faces

WIDTH, TOP = SETTINGS[-1]


def as_pair(mesh):
    return mesh[0], faces(mesh)


def builds_it(moves, target):
    """Say whether a list of moves builds the target from the cube."""
    mesh = cube()
    try:
        for move in moves:
            mesh = apply_move(mesh, move)
    except IndexError:  # A move names a face that the mesh does not have.
        return False
    return same_shape(as_pair(mesh), target)


def find_face(mesh, corners, prefer=None, eps=1e-4):
    """Return the number of the face with these corners, or None. On a tie, prefer the face numbered prefer."""
    gap = np.linalg.norm(mesh[0][faces(mesh)][:, :, None] - corners[None, None], axis=-1)
    match = np.flatnonzero((gap.min(axis=1).max(axis=1) < eps) & (gap.min(axis=2).max(axis=1) < eps))
    # Two faces can sit on the same corners. The trace's own number then picks the face it moved.
    if prefer in match:
        return prefer
    return int(match[0]) if len(match) else None


def other_orders(mesh, rest, target):
    """Return the first moves, as places in the model's output, of every order of the rest of the trace that builds the target."""
    first = {}
    for order in itertools.permutations(range(len(rest))):
        if order[0] in first:
            continue
        now = mesh
        for j in order:
            move, corners = rest[j]
            face = find_face(now, corners, move["face"])
            if face is None:
                break
            if j == order[0]:
                lead = face * len(CHOICES) + CHOICES.index((move["op"], move["amount"]))
            now = apply_move(now, {**move, "face": face})
        else:
            if same_shape(as_pair(now), target):
                first[order[0]] = lead
    # The trace's own order always builds the target.
    assert 0 in first
    return list(first.values())


def walk(model, moves, first_move, target, goal, near, far, rng, frame=None):
    """Return one row for each step of the trace up to the first mesh that matches the target."""
    meshes = [cube()]
    for move in moves:
        if same_shape(as_pair(meshes[-1]), target):
            break
        meshes.append(apply_move(meshes[-1], move))
    steps = len(meshes) - 1
    if steps == 0 or max(len(faces(mesh)) for mesh in meshes[:-1]) > MAX_FACES:
        return []
    tokens = np.zeros((steps, MAX_FACES, 19), np.float32)
    count = np.zeros(steps, np.int64)
    for k, mesh in enumerate(meshes[:-1]):
        quads = faces(mesh)
        count[k] = len(quads)
        tokens[k, :len(quads)] = step_features(mesh[0], quads, None, frame)[0]
    with torch.no_grad():
        scores = model(torch.from_numpy(tokens).to(DEVICE), torch.from_numpy(count).to(DEVICE), goal.expand(steps, -1, -1))
    scores = scores[:, :DONE].cpu().numpy()
    rest = [(moves[k], meshes[k][0][faces(meshes[k])[moves[k]["face"]]]) for k in range(steps)]
    rows = []
    for k in range(steps):
        # The last step only has to build the end shape. An earlier step has to build the mesh
        # that the rest of the trace is made from.
        correct = (near if k == steps - 1 else far)[first_move + k, :DONE]
        rank = int((scores[k] > scores[k][correct].max()).sum()) + 1
        any_order = correct.copy()
        any_order[other_orders(meshes[k], rest[k:], target)] = True
        rows.append({"op": moves[k]["op"], "to_go": steps - k, "rank": rank,
                     "rank_any_order": int((scores[k] > scores[k][any_order].max()).sum()) + 1,
                     "spare": builds_it(moves[:k] + moves[k + 1:], target)})
    return rows


def bucket(rank):
    return "top 5" if rank <= 5 else "6 to 10" if rank <= 10 else "11 to 20" if rank <= 20 else "past 20"


if __name__ == "__main__":
    shard, tag = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ""
    d = dict(np.load(shard))
    pairs = dict(np.load(shard.replace(".npz", "-pairs.npz")))
    answers = np.load(shard.replace(".npz", "-answers.npz"))
    near, far = answers["near"], answers["far"]
    names = [str(name) for name in d["op_names"]]
    corner_start = np.concatenate([[0], np.cumsum(d["face_sizes"], dtype=np.int64)])
    traces = np.unique(pairs["trace"][pairs["test"]])
    targets = [step_mesh(d, corner_start, d["trace_step_start"][t + 1] - 1) for t in traces]

    use_points(tag)
    weights = torch.load(shard.replace(".npz", f"-modeler-distance{tag}.pt"), map_location=DEVICE)
    model = Modeler(encoder=False, dim=len(weights["done"]), rich=weights["face.weight"].shape[1] > 21, grid=weights["face.weight"].shape[1] > 53).to(DEVICE)
    model.load_state_dict(weights)
    model.eval()
    rng = np.random.default_rng(0)
    goals = torch.from_numpy(np.stack([step_features(v, f, rng)[1] for v, f in targets]).astype(np.float32)).to(DEVICE)

    frames = [frame_of(v) if "-frame" in tag else None for v, _ in targets]

    clock = time.perf_counter()
    reached = np.array([search(model, target, goals[i:i + 1], WIDTH, TOP, rng, frame=frames[i])[0] is not None for i, target in enumerate(targets)])
    search_seconds = time.perf_counter() - clock

    clock = time.perf_counter()
    walks = []
    for i, t in enumerate(traces):
        m0, m1 = int(d["trace_move_start"][t]), int(d["trace_move_start"][t + 1])
        moves = [{"op": names[d["move_op"][m]], "face": int(d["move_face"][m]), "amount": float(d["move_amount"][m])} for m in range(m0, m1)]
        rows = walk(model, moves, m0, targets[i], goals[i:i + 1], near, far, rng, frames[i])
        # The walk must end on the target, or the ranks would be measured against the wrong end.
        assert not rows or builds_it(moves[:len(rows)], targets[i])
        walks.append(rows)
    walk_seconds = time.perf_counter() - clock

    results = {"targets": len(targets), "targets_reached": int(reached.sum()), "kept": WIDTH, "tried_on_each": TOP,
               "search_seconds": search_seconds, "walk_seconds": walk_seconds}
    for name, group in (("missed", ~reached), ("reached", reached)):
        chosen = [walks[i] for i in np.flatnonzero(group)]
        results[name] = {"targets": len(chosen), "steps_per_target_mean": float(np.mean([len(rows) for rows in chosen]))}
        for key in ("rank", "rank_any_order"):
            breaks = [next((row for row in rows if row[key] > TOP), None) for rows in chosen]
            hit = [b for b in breaks if b is not None]
            results[name][f"by_{key}"] = {
                "no_break_on_the_trace": sum(b is None for b in breaks),
                "break_on_a_spare_move": sum(b["spare"] for b in hit),
                "break_by_move": dict(Counter(b["op"] for b in hit)),
                "break_by_move_not_spare": dict(Counter(b["op"] for b in hit if not b["spare"])),
                "break_by_moves_to_go": dict(sorted(Counter(b["to_go"] for b in hit).items())),
                "break_by_rank": dict(Counter(bucket(b[key]) for b in hit)),
                "breaks_per_target_mean": float(np.mean([sum(row[key] > TOP for row in rows) for rows in chosen])),
            }
        print(name, json.dumps(results[name], indent=1))
    steps = [row for rows in walks for row in rows]
    results["trace_moves_walked"] = dict(Counter(row["op"] for row in steps))
    print("trace moves walked", results["trace_moves_walked"])
    print(f"TIME search {search_seconds:.1f}s, walk {walk_seconds:.1f}s")
    json.dump(results, open(shard.replace(".npz", f"-breaks{tag}.json"), "w"), indent=1)
