"""Fit builds to simple things made of boxes, which no trace of ours made, and score how close each build gets.

    python things.py
    python things.py birch

The first command runs three searches on every thing and writes data/things-close.json and the
pictures in journal/images/0010-1. The second runs the closeness search on the held-out Birch
targets, which our own moves made, and prints how often it ends at a gap of almost zero. It
writes nothing.

A thing will never match a build exactly. So the search does not stop on a match. It scores every
mesh it makes with a closeness measure, and each thing keeps its closest build over all depths.
This is the coarse stage, which looks at the rough shape only.

It needs NumPy and PyTorch, and no Blender.
"""

import json
import math
import os
import sys
import time

import numpy as np
import torch

import gpu
from beam import DEPTH, pick, search_all
from builds import as_drawing, same_shape
from evals import distance_to_surface, sample_points, shape_distance, step_mesh, triangles
from modeler import CHOICES, DEVICE, MAX_FACES, Modeler, frame_of, step_features, use_points
from moves import apply_move, cube, faces
from render import draw, fit

SHARD = "data/birch.npz"
TAG = "-rich-frame-grid-points1024"
WIDTH, TOP = 20, 5
OUT = "journal/images/0010-1"
# Points sampled on each target, for the distance from the target to a build.
TARGET_POINTS = 1024
# Each triangle of a build is cut into SPLIT by SPLIT equal pieces, and the center of each piece is
# a point for the distance from the build to the target.
SPLIT = 4
# The two distances of 64 rows of 46 faces took about 1 GiB of GPU memory. Larger chunks ran no faster.
CLOSE_CHUNK = 64

CUBE = [(-1, -1, -1), (1, 1, 1)]
# Each thing is a list of boxes, as (low corner, high corner). Box 0 is the start cube, in the
# place cube() puts it. The other boxes touch it or each other. That way the place and the size of
# the cube inside the thing are known, as they are for a trace. Some things are within reach of 6
# moves and 46 faces, and some are not. Four legs need a face split, and no move makes one.
THINGS = {
    "table": [CUBE, [(-3, -1, -1), (-1, 1, 1)], [(1, -1, -1), (3, 1, 1)], [(-3, -3, -1), (3, -1, 1)], [(-3, 1, -1), (3, 3, 1)],
              [(-3, -3, -5), (-2, -2, -1)], [(2, -3, -5), (3, -2, -1)], [(-3, 2, -5), (-2, 3, -1)], [(2, 2, -5), (3, 3, -1)]],
    "pedestal-table": [CUBE, [(-1, -1, -3), (1, 1, -1)], [(-3, -3, 1), (3, 3, 1.5)], [(-2, -2, -3.5), (2, 2, -3)]],
    "stool": [CUBE, [(-1, -1, -4), (-0.5, -0.5, -1)], [(0.5, -1, -4), (1, -0.5, -1)], [(-1, 0.5, -4), (-0.5, 1, -1)], [(0.5, 0.5, -4), (1, 1, -1)]],
    "chair": [CUBE, [(-1, 0.5, 1), (1, 1, 4)], [(-1, -1, -4), (-0.5, -0.5, -1)], [(0.5, -1, -4), (1, -0.5, -1)],
              [(-1, 0.5, -4), (-0.5, 1, -1)], [(0.5, 0.5, -4), (1, 1, -1)]],
    "bottle": [CUBE, [(-1, -1, -3), (1, 1, -1)], [(-0.6, -0.6, 1), (0.6, 0.6, 2.5)]],
    "mug": [CUBE, [(-1, -1, -2), (1, 1, -1)], [(1, -0.25, 0.25), (2, 0.25, 0.75)], [(1.5, -0.25, -1.25), (2, 0.25, 0.25)],
            [(1, -0.25, -1.75), (2, 0.25, -1.25)]],
    "monitor": [CUBE, [(-0.25, -0.25, 1), (0.25, 0.25, 3)], [(-3, -0.25, 3), (3, 0.25, 6.5)]],
    "hammer": [CUBE, [(1, -1, -1), (2.5, 1, 1)], [(-2, -1, -1), (-1, 1, 1)], [(-0.4, -0.4, -7), (0.4, 0.4, -1)]],
    "stairs": [CUBE, [(1, -1, -1), (3, 1, 3)], [(3, -1, -1), (5, 1, 5)]],
    "letter-t": [CUBE, [(-2, -1, -1), (-1, 1, 1)], [(1, -1, -1), (2, 1, 1)], [(-1, -1, -3), (1, 1, -1)]],
    "letter-l": [CUBE, [(-1, -1, 1), (1, 1, 3)], [(1, -1, -1), (3, 1, 1)]],
    "house": [CUBE, [(1, -1, -1), (2.5, 1, 1)], [(1.5, -0.3, 1), (2, 0.3, 1.8)]],
    "plus": [CUBE, [(1, -1, -1), (2, 1, 1)], [(-2, -1, -1), (-1, 1, 1)], [(-1, 1, -1), (1, 2, 1)], [(-1, -2, -1), (1, -1, 1)]],
    "pillar": [CUBE, [(-1, -1, 1), (1, 1, 3.6)]],
    "couch": [CUBE, [(-3, -1, -1), (-1, 1, 1)], [(1, -1, -1), (3, 1, 1)], [(-3, 1, -1), (3, 2, 3)]],
}


def check_boxes(boxes):
    """Assert that box 0 is the start cube, that no two boxes overlap, and that every box touches another one."""
    boxes = np.array(boxes, float)
    assert (boxes[0] == np.array(CUBE)).all()
    low, high = np.maximum(boxes[:, None, 0], boxes[None, :, 0]), np.minimum(boxes[:, None, 1], boxes[None, :, 1])
    side = high - low
    overlap = (side > 0).all(-1) & ~np.eye(len(boxes), dtype=bool)
    # Two boxes touch when they meet on a patch of area, which is one side of length 0 and two longer.
    touch = ((side == 0).sum(-1) == 1) & ((side >= 0).all(-1)) & ((side > 0).sum(-1) == 2)
    assert not overlap.any() and touch.any(1).all()


def surface(boxes):
    """Return the outer surface of touching boxes as (verts, faces), one quad per piece, facing out.

    Boxes that touch share hidden faces. A face is cut into pieces along the edges of the boxes on
    its far side, and a piece is dropped when a box covers it.
    """
    boxes = np.array(boxes, float)
    verts, quads = [], []
    for low, high in boxes:
        for axis in range(3):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            for side, c in ((-1, low[axis]), (1, high[axis])):
                # Only a box whose opposite face lies in this plane can cover part of this face.
                other = boxes[boxes[:, 0 if side > 0 else 1, axis] == c]

                def cuts(a):
                    return np.unique(np.clip(np.concatenate([[low[a], high[a]], other[:, :, a].ravel()]), low[a], high[a]))

                for u0, u1 in zip(cuts(u)[:-1], cuts(u)[1:]):
                    for v0, v1 in zip(cuts(v)[:-1], cuts(v)[1:]):
                        mid = np.zeros(3)
                        mid[axis], mid[u], mid[v] = c + side * 1e-6, (u0 + u1) / 2, (v0 + v1) / 2
                        if ((boxes[:, 0] < mid) & (mid < boxes[:, 1])).all(1).any():
                            continue
                        # Going round u then v turns about +axis. The low side goes the other way round.
                        corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)][::side]
                        for a, b in corners:
                            p = np.zeros(3)
                            p[axis], p[u], p[v] = c, a, b
                            verts.append(p)
                        quads.append(np.arange(len(verts) - 4, len(verts)))
    return np.array(verts), quads


def pack_any(meshes):
    """Return verts, quads and count tensors of (verts, faces) meshes, padded to the largest of them."""
    width = max(len(f) for _, f in meshes)
    verts = np.zeros((len(meshes), max(len(v) for v, _ in meshes), 3), np.float32)
    quads = np.zeros((len(meshes), width, 4), np.int64)
    for row, (v, f) in enumerate(meshes):
        verts[row, :len(v)], quads[row, :len(f)] = v, np.array(f)
    count = np.array([len(f) for _, f in meshes])
    return torch.from_numpy(verts).to(DEVICE), torch.from_numpy(quads).to(DEVICE), torch.from_numpy(count).to(DEVICE)


def on_faces(verts, quads, count):
    """Return points spread evenly over every face, a weight per point, and which points are real.

    The points lie on the triangles (0, 1, 2) and (0, 2, 3) of each quad, as triangles in evals.py
    cuts it. A quad that is not flat bulges off those triangles, so points placed on the quad
    itself would show a gap that is not there. A point's weight is its share of the surface's area.
    """
    # The pieces of a triangle cut SPLIT by SPLIT ways all have the same area. Their centers, in
    # steps along the edges a to b and a to c, are the pieces that point up and those that point down.
    up = [(i + 1 / 3, j + 1 / 3) for i in range(SPLIT) for j in range(SPLIT - i)]
    down = [(i + 2 / 3, j + 2 / 3) for i in range(SPLIT) for j in range(SPLIT - i - 1)]
    s, t = torch.tensor(up + down, device=verts.device).T / SPLIT
    rows = torch.arange(len(verts), device=verts.device)[:, None, None]
    tris = verts[rows, quads[:, :, [[0, 1, 2], [0, 2, 3]]].flatten(1, 2)]
    a, b, c = tris[:, :, None, 0], tris[:, :, None, 1], tris[:, :, None, 2]
    points = (a + s[:, None] * (b - a) + t[:, None] * (c - a)).flatten(1, 2)
    area = torch.linalg.cross(b - a, c - a).norm(dim=-1) / 2
    real = (torch.arange(quads.shape[1], device=verts.device)[None] < count[:, None]).repeat_interleave(2, 1)
    weight = (area * real[..., None] / SPLIT ** 2).expand(-1, -1, SPLIT ** 2).flatten(1)
    return points, weight, real.repeat_interleave(SPLIT ** 2, 1)


def closeness(build, target, points):
    """Return the mean and the largest gap between each build and its target, both ways, as two tensors.

    build and target are batches as pack_any returns them, one target per build, and points holds
    points on each row's target. The mean is shape_distance in evals.py: the mean gap from the target
    to the build and the mean gap from the build to the target, averaged. Both ways measure points
    to the other surface itself, not to points on it.
    """
    means, highs = [], []
    for i in range(0, len(points), CLOSE_CHUNK):
        b, g = [t[i:i + CLOSE_CHUNK] for t in build], [t[i:i + CLOSE_CHUNK] for t in target]
        # The cost grows with the padded face count, so each chunk is cut down to its largest real one.
        b, g = [[v, q[:, :int(n.max())], n] for v, q, n in (b, g)]
        out = gpu.nearest(points[i:i + CLOSE_CHUNK], *b)
        p, weight, real = on_faces(*b)
        back = gpu.nearest(p, *g)
        means.append((out.mean(1) + (back * weight).sum(1) / weight.sum(1)) / 2)
        highs.append(torch.maximum(out.amax(1), back.masked_fill(~real, 0).amax(1)))
    return torch.cat(means), torch.cat(highs)


def search(model, ends, points, size, goals, frames, width, top, cut):
    """Run the beam search of search_all in beam.py on every target, scoring every mesh it makes by closeness.

    Nothing stops on a match. cut is "model" to keep the builds the model scores highest, as
    search_all does, or "closeness" to keep the closest ones. Return one dict per target with its
    closest build over all depths: its moves, its gap as a share of the target's size, the moves
    tried when it was found, and the moves tried in all.
    """
    centers = torch.tensor(np.array([f[0] for f in frames]), dtype=torch.float32, device=DEVICE)
    sizes = torch.tensor([f[1] for f in frames], dtype=torch.float32, device=DEVICE)
    best, tried = [None] * len(goals), [0] * len(goals)
    # A build is (model score, moves, its row in the playout state, its mean gap).
    beams = {i: [(0.0, [], 0, 0.0)] for i in range(len(goals))}
    state = gpu.pack_play([cube()])
    for _ in range(DEPTH):
        # A mesh with more faces than MAX_FACES has no place in the model's output.
        count = state["live"].sum(1).tolist()
        beams = {i: kept for i, beam in beams.items() if (kept := [b for b in beam if count[b[2]] <= MAX_FACES])}
        if not beams:
            break
        rows = [(i, b) for i, beam in beams.items() for b in beam]
        owner = torch.tensor([i for i, _ in rows], dtype=torch.int64, device=DEVICE)
        state = gpu.take(state, torch.tensor([b[2] for _, b in rows], dtype=torch.int64, device=DEVICE))
        verts, quads, count = gpu.view(state)
        picks = pick(model, gpu.face_tokens(verts, quads, count, centers[owner], sizes[owner]), count, goals[owner], top)
        made = [(r, i, b[0] + value, b[1] + [move]) for r, ((i, b), row) in enumerate(zip(rows, picks)) for value, move in row]
        state, done = gpu.play(gpu.take(state, torch.tensor([m[0] for m in made], dtype=torch.int64, device=DEVICE)), *gpu.encode([m[3][-1] for m in made]))
        # SLOTS and ROOM hold any move on a mesh of at most MAX_FACES faces, so every move is made.
        assert done.all()
        mine = torch.tensor([m[1] for m in made], dtype=torch.int64, device=DEVICE)
        # The wide view holds a mesh of any face count. A mesh over MAX_FACES is still scored, and only dropped as a parent.
        mean, high = closeness(gpu.view(state, gpu.SLOTS), [t[mine] for t in ends], points[mine])
        mean, high = (mean / size[mine]).tolist(), (high / size[mine]).tolist()
        grown = {i: [] for i in beams}
        for k, (_, i, score, moves) in enumerate(made):
            tried[i] += 1
            if best[i] is None or mean[k] < best[i]["gap_mean"]:
                best[i] = {"gap_mean": mean[k], "gap_max": high[k], "moves": moves, "found_after": tried[i]}
            grown[i].append((score, moves, k, mean[k]))
        order = (lambda b: -b[0]) if cut == "model" else (lambda b: b[3])
        beams = {i: sorted(g, key=order)[:width] for i, g in grown.items()}
    return [{**b, "tried": n} for b, n in zip(best, tried)]


def random_close(ends, points, size, budgets, seed=0):
    """Return the closest mesh that random walks of DEPTH moves from the cube make, with budgets[i] moves for target i.

    The walks run side by side. Moves count in the order walk 0, then walk 1, and so on, and a
    move past the budget is not scored.
    """
    rng = np.random.default_rng(seed)
    walks = [math.ceil(n / DEPTH) for n in budgets]
    owner = np.repeat(np.arange(len(budgets)), walks)
    walk = np.concatenate([np.arange(n) for n in walks])
    state = gpu.take(gpu.pack_play([cube()]), torch.zeros(len(owner), dtype=torch.int64, device=DEVICE))
    history = [[] for _ in owner]
    best = [None] * len(budgets)
    mine = torch.from_numpy(owner).to(DEVICE)
    for depth in range(DEPTH):
        count = state["live"].sum(1).cpu().numpy()
        choice, face = rng.integers(len(CHOICES), size=len(owner)), (rng.random(len(owner)) * count).astype(int)
        moves = [{"op": CHOICES[c][0], "face": int(f), "amount": CHOICES[c][1]} for c, f in zip(choice, face)]
        state, done = gpu.play(state, *gpu.encode(moves))
        assert done.all()
        mean, high = closeness(gpu.view(state, gpu.SLOTS), [t[mine] for t in ends], points[mine])
        mean, high = (mean / size[mine]).tolist(), (high / size[mine]).tolist()
        for k, i in enumerate(owner):
            history[k].append(moves[k])
            n = walk[k] * DEPTH + depth + 1
            if n <= budgets[i] and (best[i] is None or mean[k] < best[i]["gap_mean"]):
                best[i] = {"gap_mean": mean[k], "gap_max": high[k], "moves": list(history[k]), "found_after": int(n)}
    return [{**b, "tried": int(n)} for b, n in zip(best, budgets)]


def replay(moves):
    mesh = cube()
    for move in moves:
        mesh = apply_move(mesh, move)
    return mesh[0], faces(mesh)


def load_model():
    use_points(TAG)
    weights = torch.load(SHARD.replace(".npz", f"-modeler-distance{TAG}.pt"), map_location=DEVICE)
    model = Modeler(encoder=False, dim=len(weights["done"]), rich=weights["face.weight"].shape[1] > 21, grid=weights["face.weight"].shape[1] > 53).to(DEVICE)
    model.load_state_dict(weights)
    return model.eval()


def prepare(targets):
    """Return the end points the model reads, the frames, the closeness points, the sizes and the packed targets."""
    rng = np.random.default_rng(0)
    goals = torch.from_numpy(np.stack([step_features(v, f, rng)[1] for v, f in targets]).astype(np.float32)).to(DEVICE)
    # The cube sits in each target where box 0 is, so the frame of the target is the frame a trace would give.
    frames = [frame_of(v) for v, _ in targets]
    points = torch.from_numpy(np.stack([sample_points(v, f, TARGET_POINTS, rng) for v, f in targets]).astype(np.float32)).to(DEVICE)
    size = torch.tensor([s for _, s in frames], dtype=torch.float32, device=DEVICE)
    return goals, frames, points, size, pack_any(targets)


def self_check():
    for boxes in THINGS.values():
        check_boxes(boxes)
    # A cube with a box on one side is one long box. Its surface has the long box's area, and the
    # hidden faces where the two touch are gone.
    long = surface([CUBE, [(1, -1, -1), (3, 1, 1)]])
    assert len(long[1]) == 10 and abs(sum(np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) / 2 for t in triangles(*long)) - 40) < 1e-9
    # Every piece faces out: its corners turn about a normal that points away from the middle of the box.
    t = triangles(*long)
    assert (np.einsum("ij,ij->i", np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), t.mean(1) - [1, 0, 0]) > 0).all()

    # Two extrudes of the +x face of the cube make that long box, which gives a gap of almost zero.
    def plus_x(verts, quads):
        return max(range(len(quads)), key=lambda k: verts[quads[k]][:, 0].mean())

    first = {"op": "extrude", "face": plus_x(*replay([])), "amount": 1.0}
    mesh = replay([first, {"op": "extrude", "face": plus_x(*replay([first])), "amount": 1.0}])
    # A cube with one corner lifted has faces that are not flat. Against itself, its gap is still almost zero.
    bent = cube()[0].copy()
    bent[7] += 0.3
    bent = (bent, faces(cube()))
    rng = np.random.default_rng(1)
    pairs = [(mesh, long), (bent, bent),(replay([{"op": "inset0.2+slide", "face": 5, "amount": 0.5}]), surface(THINGS["letter-l"])),
             ((cube()[0], faces(cube())), surface(THINGS["bottle"]))]
    builds, targets = pack_any([p[0] for p in pairs]), pack_any([p[1] for p in pairs])
    points = torch.from_numpy(np.stack([sample_points(*p[1], TARGET_POINTS, rng) for p in pairs]).astype(np.float32)).to(DEVICE)
    mean, high = closeness(builds, targets, points)
    assert (mean[:2] < 1e-6).all() and (high[:2] < 1e-5).all(), (mean, high)
    # Each way, every point's gap agrees with distance_to_surface in evals.py on the CPU.
    out = gpu.nearest(points, *builds).cpu().numpy()
    grid, _, real = on_faces(*builds)
    back = gpu.nearest(grid, *targets).cpu().numpy()
    for row, (b, g) in enumerate(pairs):
        assert np.allclose(out[row], distance_to_surface(points[row].cpu().numpy(), triangles(*b)), atol=1e-5)
        keep = real[row].cpu().numpy()
        assert np.allclose(back[row][keep], distance_to_surface(grid[row][keep].cpu().numpy(), triangles(*g)), atol=1e-5)
        # The mean agrees with shape_distance. Both sample points at random, and on a far target
        # 1024 points miss by a few percent, so the bound is loose. It catches a wrong weighting.
        want = shape_distance(b, g, count=20000)
        assert abs(mean[row].item() - want) <= 0.1 * want + 1e-6, (row, mean[row].item(), want)


def birch():
    """Run the closeness search on the held-out Birch targets next to search_all, and print how they agree."""
    d = dict(np.load(SHARD))
    pairs = dict(np.load(SHARD.replace(".npz", "-pairs.npz")))
    corner_start = np.concatenate([[0], np.cumsum(d["face_sizes"], dtype=np.int64)])
    traces = np.unique(pairs["trace"][pairs["test"]])
    targets = [step_mesh(d, corner_start, d["trace_step_start"][t + 1] - 1) for t in traces]
    model = load_model()
    goals, frames, points, size, ends = prepare(targets)
    clock = time.perf_counter()
    exact = search_all(model, targets, goals, WIDTH, TOP, None, frames)
    print(f"search_all: reached {sum(m is not None for m, _ in exact)} of {len(targets)}, TIME {time.perf_counter() - clock:.1f}s")
    for cut in ("model", "closeness"):
        clock = time.perf_counter()
        runs = search(model, ends, points, size, goals, frames, WIDTH, TOP, cut)
        seconds = time.perf_counter() - clock
        mean = np.array([r["gap_mean"] for r in runs])
        high = np.array([r["gap_max"] for r in runs])
        reached = np.array([m is not None for m, _ in exact])
        near = mean < 1e-4
        print(f"cut by {cut}: mean gap under 1e-4 {near.sum()}, largest gap under 1e-4 {(high < 1e-4).sum()}, TIME {seconds:.1f}s")
        print(f"  both {(near & reached).sum()}, exact only {(reached & ~near).sum()}, closeness only {(near & ~reached).sum()}")
        # Why the two disagree. same_shape compares shapes after centering and scaling them, and closeness compares them in place.
        # A build that matches with a frame unlike its target's is the same shape moved or scaled.
        moved = [i for i in np.nonzero(reached & ~near)[0]
                 if np.abs(np.r_[frame_of(replay(exact[i][0])[0])] - np.r_[frames[i]]).max() > 1e-4]
        print(f"  exact only, where the exact build sits in another place or at another size: {len(moved)} of {(reached & ~near).sum()}")
        for i in np.nonzero(near & ~reached)[0][:10]:
            print(f"  closeness only, target {i}: mean {mean[i]:.2e}, largest {high[i]:.2e}, same_shape {same_shape(replay(runs[i]['moves']), targets[i])}")


def main():
    os.makedirs(OUT, exist_ok=True)
    names = list(THINGS)
    targets = [surface(THINGS[n]) for n in names]
    model = load_model()
    goals, frames, points, size, ends = prepare(targets)
    start = pack_any([(cube()[0], faces(cube()))] * len(names))
    cube_mean, cube_high = (x / size for x in closeness(start, ends, points))

    results = {name: {"faces": len(targets[i][1]), "size": frames[i][1], "cube": {"gap_mean": cube_mean[i].item(), "gap_max": cube_high[i].item()}}
               for i, name in enumerate(names)}
    for i, name in enumerate(names):
        one = [t[i:i + 1] for t in ends]
        for cut in ("model", "closeness"):
            clock = time.perf_counter()
            run = search(model, one, points[i:i + 1], size[i:i + 1], goals[i:i + 1], frames[i:i + 1], WIDTH, TOP, cut)[0]
            results[name][cut] = {**run, "seconds": time.perf_counter() - clock}
        clock = time.perf_counter()
        run = random_close(one, points[i:i + 1], size[i:i + 1], [results[name]["model"]["tried"]])[0]
        results[name]["random"] = {**run, "seconds": time.perf_counter() - clock}
        # Every build is made again on the CPU from the cube, and its gap measured again, which checks the playout on the GPU.
        for kind in ("model", "closeness", "random"):
            r = results[name][kind]
            again = closeness(pack_any([replay(r["moves"])]), one, points[i:i + 1])[0].item() / frames[i][1]
            assert abs(again - r["gap_mean"]) < 1e-5, (name, kind, again, r["gap_mean"])
        row = results[name]
        print(f"{name:15s} cube {row['cube']['gap_mean']:.4f}  model {row['model']['gap_mean']:.4f}  closeness {row['closeness']['gap_mean']:.4f}  "
              f"random {row['random']['gap_mean']:.4f}  tried {row['model']['tried']}  TIME {row['model']['seconds'] + row['closeness']['seconds'] + row['random']['seconds']:.1f}s")
    for row in results.values():
        for kind in ("model", "closeness", "random"):
            row[kind]["moves"] = [{**m, "amount": float(m["amount"])} for m in row[kind]["moves"]]
    json.dump(results, open("data/things-close.json", "w"), indent=1)

    captions = {}
    for i, name in enumerate(names):
        kind = min(("model", "closeness"), key=lambda k: results[name][k]["gap_mean"])
        run = results[name][kind]
        steps = [as_drawing(*targets[i]), as_drawing(*replay(run["moves"]))]
        scale, cam, _ = fit({"steps": steps, "moves": []})
        for tag, mesh in zip(("target", "built"), steps):
            with open(f"{OUT}/{name}-{tag}.svg", "w") as f:
                f.write(draw(mesh, -1, scale, cam, **({"line": None} if tag == "target" else {})))
        captions[name] = {"cut": kind, "gap_mean": round(run["gap_mean"], 4), "gap_max": round(run["gap_max"], 4),
                          "cube_gap_mean": round(results[name]["cube"]["gap_mean"], 4), "tried": run["tried"],
                          "moves": [f"{m['op']} {m['amount']:g}" for m in run["moves"]]}
    json.dump(captions, open(f"{OUT}/captions.json", "w"), indent=1)
    print(f"wrote data/things-close.json and the pictures in {OUT}")


if __name__ == "__main__":
    self_check()
    print(f"self-check passed on {DEVICE}")
    if sys.argv[1:] == ["birch"]:
        birch()
    else:
        main()
