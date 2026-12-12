"""Check Cedar's moves in moves.py against Blender in executor.py: strip, corner patch, mirror and bridge.

    blender -b --factory-startup --python cedar_check.py -- --n 2000 --legal 100 --bridges 200
    blender -b --factory-startup --python cedar_check.py -- --shard data/cedar-check.npz

It makes random traces of 1 to 5 moves that mix Birch's moves with the four new ones, picked
from legal moves only, by kind with fixed shares. A bridge is rare on such traces, so it also
makes traces that end in a bridge. Then it checks these things.

    moves.py gives the same vertices within 1e-5 and the same faces as Blender on every step.
    Every mesh is closed and all quads, with V - E + F = 2 - 2 g, where g counts the holes.
    A loop cut alone leaves the surface where it was. On a bent or non-convex face it shifts a
    little, and that shift is reported and not counted as a failure.
    A mirror doubles the volume, and the result is its own mirror image across the plane.
    A bridge adds 2 faces and no vertex.
    moves.py and executor.py agree on which moves are legal, for every choice on every face of
    a sample of the meshes.

With --shard it checks only the meshes of that shard: all quads, at most 64 faces, closed, and
with no pinched vertex. It writes nothing.
"""

import argparse
import os
import random
import re
import sys
import time

import bmesh
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import executor  # noqa: E402
import moves  # noqa: E402
from evals import is_closed, shape_distance, step_mesh, volume  # noqa: E402

# The kinds, their shares and the picking are executor.py's, the same that a Cedar shard is made with.
KINDS, SHARES, pick = executor.KINDS, executor.SHARES, executor.pick


def kind_of(op):
    if op in ("mirror", "bridge"):
        return op
    return "strip" if op.startswith("cut") else "corner" if op.startswith("corner") else "birch"


def start():
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bm.normal_update()
    return bm


def random_trace(rng):
    return executor.cedar_moves(rng)


def bridge_trace(rng):
    """Make random moves of the other kinds until some face has a legal bridge, then make it.

    Half of these traces go on to a mirror when one is legal, which doubles the hole.
    """
    while True:
        bm, made = start(), []
        for _ in range(rng.randint(1, 4)):
            move = None
            while move is None or move["op"] == "bridge":
                move = pick(rng, bm)
            executor.apply_move(bm, move)
            made.append(move)
            ok = [f for f in range(len(bm.faces)) if executor.legal(bm, {"op": "bridge", "face": f, "amount": 0.0})]
            if ok:
                made.append({"op": "bridge", "face": rng.choice(ok), "amount": 0.0})
                executor.apply_move(bm, made[-1])
                ok = [f for f in range(len(bm.faces)) if executor.legal(bm, {"op": "mirror", "face": f, "amount": 0.0})]
                if ok and rng.random() < 0.5:
                    made.append({"op": "mirror", "face": rng.choice(ok), "amount": 0.0})
                bm.free()
                return made
        bm.free()


def replay(made):
    bm = start()
    for move in made:
        executor.apply_move(bm, move)
    return bm


def plane_of(mesh, face):
    """The center and normal of a face, and the faces that lie on its plane, as mirror in moves.py finds them."""
    q = moves.faces(mesh)[face]
    normal, center = moves.face_normal(mesh[0][q]), mesh[0][q].mean(axis=0)
    on = np.abs((mesh[0] - center) @ normal) <= moves.PLANE_TOL
    return center, normal, [f for f in moves.faces(mesh) if on[f].all()]


def euler(rows):
    """V - E + F of a set of faces. For the faces on a mirror plane, each piece that is a disk gives 1."""
    edges = {frozenset(e) for f in rows for e in zip(f, list(f[1:]) + [f[0]])}
    return len({v for f in rows for v in f}) - len(edges) + len(rows)


def is_own_mirror(mesh, center, normal):
    """Whether reflecting every vertex across the plane gives the same vertices and the same faces."""
    v = mesh[0].astype(np.float64)
    image = v - 2 * ((v - center) @ normal)[:, None] * normal

    # Faces are compared by where their corners are, within 1e-4, because two vertices can sit in
    # one place after a slide undoes an extrude, and then matching vertex to vertex is not clear.
    corners = v[moves.faces(mesh)]
    for f in moves.faces(mesh):
        gap = np.linalg.norm(image[f][None, :, None] - corners[:, None], axis=-1)
        if not ((gap.min(2).max(1) <= 1e-4) & (gap.min(1).max(1) <= 1e-4)).any():
            return False
    return True


def check_shard(path):
    """Check every mesh of a shard: all quads, at most 64 faces, closed, and with no pinched vertex."""
    clock = time.perf_counter()
    d = dict(np.load(path))
    corner_start = np.concatenate([[0], np.cumsum(d["face_sizes"], dtype=np.int64)])
    bad, most = [], 0
    for s in range(len(d["step_face_start"]) - 1):
        f0, f1 = d["step_face_start"][s], d["step_face_start"][s + 1]
        verts, quads = step_mesh(d, corner_start, s)
        most = max(most, len(quads))
        try:
            if (d["face_sizes"][f0:f1] != 4).any() or len(quads) > moves.CEDAR_FACES:
                raise moves.Illegal("not all quads, or more than 64 faces")
            # moves.py's own test of a closed surface, which also finds a pinched vertex.
            moves.closed([list(map(int, q)) for q in quads], len(verts))
        except moves.Illegal as e:
            bad.append((s, str(e)))
    print(f"shard {path}: meshes {len(d['step_face_start']) - 1}, failed {len(bad)}, most faces {most}", bad[:5])
    print(f"TIME shard check {time.perf_counter() - clock:.1f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--legal", type=int, default=100)
    # Bridges are rare on random traces, so this many more traces are made to end in one.
    parser.add_argument("--bridges", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    # With a shard, only that shard's meshes are checked, and nothing else runs.
    parser.add_argument("--shard")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    if args.shard:
        check_shard(args.shard)
        sys.exit()
    rng = random.Random(args.seed)

    clock = time.perf_counter()
    traces = [random_trace(rng) for _ in range(args.n)]
    seconds_random = time.perf_counter() - clock
    traces += [bridge_trace(rng) for _ in range(args.bridges)]
    steps = [executor.run(t) for t in traces]
    seconds_make = time.perf_counter() - clock
    counts = {k: sum(kind_of(m["op"]) == k for t in traces for m in t) for k in KINDS}

    # moves.py against Blender, the shape of every mesh, and the mirror and bridge checks, on every step.
    clock = time.perf_counter()
    failed, worst, meshes, most_holes = [], 0.0, 0, 0
    mirror_bad, bridge_bad = [], []
    for i, (made, want) in enumerate(zip(traces, steps)):
        mesh, holes = moves.cube(), 0
        for k, move in enumerate([None] + made):
            if move is not None:
                if not moves.legal(mesh, move):
                    failed.append((i, k, "moves.py calls it not legal"))
                    break
                before = mesh
                mesh = moves.apply_move(mesh, move)
                if move["op"] == "mirror":
                    center, normal, plane = plane_of(before, move["face"])
                    # Every hole is doubled. Each piece of the plane past the first opens one more,
                    # and a piece with a hole in it, such as a bridge's opening, gives one less.
                    holes = 2 * holes - 1 + euler(plane)
                    ratio = volume(mesh[0].astype(float), list(moves.faces(mesh))) / volume(before[0].astype(float), list(moves.faces(before)))
                    if abs(ratio - 2) > 1e-5 or not is_own_mirror(mesh, center, normal):
                        mirror_bad.append((i, k, ratio))
                if move["op"] == "bridge":
                    holes += 1
                    if len(moves.faces(mesh)) != len(moves.faces(before)) + 2 or len(mesh[0]) != len(before[0]):
                        bridge_bad.append((i, k))
            got = moves.faces(mesh)
            blender = want[k]
            if got.tolist() != blender["faces"]:
                failed.append((i, k, "faces differ"))
                break
            gap = float(np.abs(mesh[0] - np.array(blender["verts"], np.float32)).max())
            worst = max(worst, gap)
            if gap > 1e-5:
                failed.append((i, k, f"vertex gap {gap:.1e}"))
                break
            edges = sum(len(f) for f in got) / 2
            if not (got.shape[1] == 4 and is_closed(list(got)) and len(mesh[0]) - edges + len(got) == 2 - 2 * holes):
                failed.append((i, k, f"not closed, not all quads, or V - E + F is not 2 - 2 * {holes}"))
                break
            most_holes = max(most_holes, holes)
            meshes += 1
    seconds_compare = time.perf_counter() - clock

    # Each loop cut alone, before its extrude, leaves the surface where it was. On a bent or
    # non-convex face it shifts a little. That is accepted, and only reported.
    clock = time.perf_counter()
    cut_gaps = []
    for made in traces:
        mesh = moves.cube()
        for move in made:
            if kind_of(move["op"]) in ("strip", "corner"):
                at = [i for i, s in enumerate(mesh[1]) if s is not None][move["face"]]
                q = mesh[1][at]
                # The same first cut the move makes: a strip's own cut, or a corner patch's first cut.
                width = float(re.search(r"[\d.]+", move["op"])[0])
                if move["op"].startswith("cut"):
                    d, e = map(int, re.search(r"d(\d)e(\d)", move["op"]).groups())
                    u, w = (q[d], q[d + 1]) if e == 0 else (q[d + 1], q[d])
                else:
                    c = int(re.search(r"c(\d)", move["op"])[1])
                    u, w = (q[0], q[1]) if c in (0, 3) else (q[1], q[0])
                after, _ = moves.cut(mesh, at, u, w, width)
                assert np.array_equal(after[0][:len(mesh[0])], mesh[0])
                cut_gaps.append(shape_distance((mesh[0], list(moves.faces(mesh))), (after[0], list(moves.faces(after))), count=500))
            mesh = moves.apply_move(mesh, move)
    seconds_cut = time.perf_counter() - clock

    # Legal or not agrees on every choice on every face of a sample of meshes.
    clock = time.perf_counter()
    choices = [(op, a) for table in KINDS.values() for op in sorted(table) for a in table[op]]
    tested, disagree, illegal, why, with_bridge = 0, [], {k: 0 for k in KINDS}, {}, 0
    for i, made in enumerate(traces[:args.legal]):
        bm, mesh = replay(made), moves.cube()
        for move in made:
            mesh = moves.apply_move(mesh, move)
        any_bridge = False
        for face in range(len(bm.faces)):
            for op, amount in choices:
                move = {"op": op, "face": face, "amount": amount}
                yes = executor.legal(bm, move)
                if yes != moves.legal(mesh, move):
                    disagree.append((i, move))
                any_bridge |= yes and op == "bridge"
                illegal[kind_of(op)] += not yes
                if not yes:
                    try:
                        moves.apply_move(mesh, move)
                        reason = f"{kind_of(op)}: face limit"
                    except moves.Illegal as error:
                        reason = f"{kind_of(op)}: {error}"
                    why[reason] = why.get(reason, 0) + 1
                tested += 1
        with_bridge += any_bridge
        bm.free()
    seconds_legal = time.perf_counter() - clock

    print(f"random traces {args.n} in {seconds_random:.1f}s, bridge traces {args.bridges}")
    print(f"traces {len(traces)}, moves {sum(counts.values())}, shares {SHARES}: {counts}")
    print(f"against Blender: meshes passed {meshes}, failed traces {len(failed)}, largest vertex gap {worst:.1e}, most holes in a mesh {most_holes}")
    for f in failed[:20]:
        print("  failed", f, traces[f[0]])
    print(f"loop cuts alone {len(cut_gaps)}, largest surface gap {max(cut_gaps):.1e}, "
          f"cuts with a gap over 1e-9 (bent or non-convex faces, accepted): {sum(g > 1e-9 for g in cut_gaps)}")
    print(f"mirror checks failed {len(mirror_bad)} of {counts['mirror']}, bridge checks failed {len(bridge_bad)} of {counts['bridge']}")
    for f in (mirror_bad + bridge_bad)[:10]:
        print("  bad", f, traces[f[0]])
    print(f"legal: choices tested {tested} on {min(args.legal, len(traces))} meshes, disagreements {len(disagree)}, "
          f"meshes with a legal bridge {with_bridge}, not legal by kind {illegal}")
    for reason, n in sorted(why.items()):
        print(f"  {reason}: {n}")
    for d in disagree[:20]:
        print("  disagree", d)
    print(f"TIME make traces {seconds_make:.1f}s, compare {seconds_compare:.1f}s, cuts alone {seconds_cut:.1f}s, legal {seconds_legal:.1f}s")
