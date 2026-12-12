"""Run modeling moves on a mesh and record a trace of every step.

This file runs under Blender's Python, because bmesh only exists there:

    blender -b --factory-startup --python executor.py -- --n 20 --seed 0 --out traces.npz
    blender -b --factory-startup --python executor.py -- --set cedar --n 2000 --seed 0 --out data/cedar-check.npz

The output is a shard file. See shard.py for its layout.

A move is a dict: {"op": "extrude" | "inset" | "slide", "face": index, "amount": number}.
A face is named by its index in the mesh that the move is applied to.

An inset is a setup move, and the traces never make one alone. A paired move such as
"inset0.2+extrude" insets the face by 0.2 and then extrudes the inner face by the amount.

A trace is {"moves": [...], "steps": [...]}. steps[0] is the start cube.
steps[i] is the mesh after move i. Each step is {"verts": [[x, y, z]], "faces": [[i, j, ...]]}.
"""

import argparse
import hashlib
import os
import random
import re
import sys
import time

import bmesh
from mathutils.geometry import intersect_ray_tri

# Blender does not put this folder on the import path by itself.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shard  # noqa: E402
# Only the names and the limit come from moves.py. The cuts here are Blender's own, as a second opinion.
from moves import CEDAR_FACES, CEDAR_OPS, PLANE_TOL, Illegal  # noqa: E402

# The trial move set. Each move has a fixed list of amounts, so a move is one of 21 choices per face:
# 3 extrudes and 4 slides, each of them alone, after an inset of 0.2, or after an inset of 0.4.
AMOUNTS = {"extrude": [0.25, 0.5, 1.0], "slide": [-0.5, -0.25, 0.25, 0.5]}
INSETS = [0.2, 0.4]
AMOUNTS.update({f"inset{inset}+{op}": AMOUNTS[op] for inset in INSETS for op in ("extrude", "slide")})
# Cedar's strips and corner patches. They are kept out of AMOUNTS, because reach.py reads AMOUNTS as Birch's move set.
# A mirror and a bridge carry no amount, and 0 stands in for it.
CEDAR_AMOUNTS = {op: [0.0] if op in ("mirror", "bridge") else AMOUNTS["extrude"] for op in CEDAR_OPS}
# A Cedar trace picks a kind of move first, then a legal choice of that kind.
KINDS = {"birch": AMOUNTS,
         "strip": {op: a for op, a in CEDAR_AMOUNTS.items() if op.startswith("cut")},
         "corner": {op: a for op, a in CEDAR_AMOUNTS.items() if op.startswith("corner")},
         "mirror": {"mirror": [0.0]}, "bridge": {"bridge": [0.0]}}
# A mirror or a bridge is legal on few faces, and picked evenly they would almost never come up.
# So they get a fixed share, and every face is tried for them before another kind is picked.
SHARES = {"birch": 0.3, "strip": 0.2, "corner": 0.2, "mirror": 0.15, "bridge": 0.15}


def ring(face, edge, end):
    """Walk the ring of faces that a loop cut across edge of face runs through, on Blender's own links.

    end is the edge's vertex on the strip's side. Return the crossed edges in walking order, each
    with its vertex on the strip's side, and the faces, starting with face. Raise Illegal when the
    ring passes through a face twice.
    """
    first = next(l for l in face.loops if l.edge is edge)
    edges, faces, f = [], [face], face
    while True:
        edges.append((edge, end))
        g = next(x for x in edge.link_faces if x is not f)
        if g is face:
            # The ring closes only when it comes back through the edge opposite the one it left by.
            if edge is not first.link_loop_next.link_loop_next.edge:
                raise Illegal("the ring passes through its first face twice")
            return edges, faces
        if g in faces:
            raise Illegal("the ring passes through a face twice")
        faces.append(g)
        loop = next(l for l in g.loops if l.edge is edge)
        across = loop.link_loop_next.link_loop_next
        # The vertex next to the strip's side vertex, along the side edge of the quad, is on the strip's side too.
        end = loop.link_loop_prev.vert if loop.vert is end else across.vert
        edge, f = across.edge, g


def cut(bm, face, edge, end, width):
    """Loop cut across edge of face at width of each crossed edge from its strip side. Return the strip's face."""
    edges, faces = ring(face, edge, end)
    new = [bmesh.utils.edge_split(e, v, width)[1] for e, v in edges]
    strip = None
    for j, g in enumerate(faces):
        # Face j of the ring lies between crossed edges j - 1 and j. It is split between their new vertices.
        verts = list(g.verts)
        a, b = sorted((verts.index(new[j - 1]), verts.index(new[j])))
        part = bmesh.utils.face_split(g, verts[a], verts[b])[0]
        if j == 0:
            strip = g if end in g.verts else part
    return strip


def check_closed(bm):
    """Raise Illegal unless every vertex has a face and every edge joins two faces wound the same way."""
    if any(not v.link_faces for v in bm.verts) or any(e.link_faces and not e.is_contiguous for e in bm.edges):
        raise Illegal("the result is not a closed surface")
    # Blender's own test: a vertex is manifold when the faces round it form one fan. Where two
    # fans meet at one vertex, the mesh is not a surface there, and later moves assume one.
    if any(not v.is_manifold for v in bm.verts):
        raise Illegal("a vertex joins two fans of faces")


def mirror(bm, face):
    """Copy the mesh across the plane of face, and join the two halves there.

    The faces on the plane are removed, in face order. Each vertex off the plane gets a copy, in
    vertex order, and each face off the plane gets a copy turned to face out, in face order.
    """
    normal, center = face.normal.copy(), face.calc_center_median()
    height = {v: (v.co - center).dot(normal) for v in bm.verts}
    if max(abs(height[v]) for v in face.verts) > PLANE_TOL:
        raise Illegal("the face is not flat")
    # The face points out of the mesh, so the rest of the mesh must lie behind its plane.
    if max(height.values()) > PLANE_TOL:
        raise Illegal("the mesh lies on both sides of the plane")
    on = {v for v in bm.verts if abs(height[v]) <= PLANE_TOL}
    plane = [f for f in bm.faces if all(v in on for v in f.verts)]
    if on - {v for f in plane for v in f.verts}:
        raise Illegal("a vertex on the plane belongs to no face on the plane")
    rest = [list(f.verts) for f in bm.faces if not all(v in on for v in f.verts)]
    for f in plane:
        bm.faces.remove(f)
    # Edges inside the plane are left with no face. They are not part of the surface.
    for e in [e for e in bm.edges if not e.link_faces]:
        bm.edges.remove(e)
    copy = {v: v if v in on else None for v in bm.verts}
    for v in list(bm.verts):
        if copy[v] is None:
            copy[v] = bm.verts.new(v.co - normal * (2 * height[v]))
    for vs in rest:
        # Turning the copy over keeps each face's first vertex and walks the rest the other way.
        try:
            bm.faces.new([copy[vs[0]], copy[vs[3]], copy[vs[2]], copy[vs[1]]])
        except ValueError:
            # Blender refuses a face that is already there.
            raise Illegal("a copied face is already there")
    # A vertex inside the plane, with only plane faces round it, is left with no face.
    check_closed(bm)


def bridge(bm, face):
    """Remove face and the first face in front of it, and join their edges with 4 quads made by hand."""
    normal, center = face.normal.copy(), face.calc_center_median()
    best = None
    for g in bm.faces:
        if g is face:
            continue
        co = [v.co for v in g.verts]
        # A quad is tested as the two triangles of its fan, the same two that moves.py tests.
        for i, j, k in ((0, 1, 2), (0, 2, 3)):
            point = intersect_ray_tri(co[i], co[j], co[k], normal, center, True)
            t = None if point is None else (point - center).dot(normal)
            if t is not None and t > 1e-6 and (best is None or t < best[0]):
                best = (t, g)
    if best is None:
        raise Illegal("no face lies in front of the face")
    partner = best[1]
    if partner.normal.dot(normal) >= -0.9:
        raise Illegal("the face in front does not point back")
    a, b = list(face.verts), list(partner.verts)
    if set(a) & set(b):
        raise Illegal("the two faces share a vertex")
    # The partner faces back, so its corners run the other way. Corner i of the face goes with
    # corner s - i of the partner. Of the 4 choices of s, the shortest one wins. The pairing is
    # made here, so that Blender's bridge tool cannot pick another one.
    turn = min(range(4), key=lambda s: sum((a[i].co - b[(s - i) % 4].co).length for i in range(4)))
    bm.faces.remove(face)
    bm.faces.remove(partner)
    for i in range(4):
        try:
            bm.faces.new([a[i], a[(i + 1) % 4], b[(turn - i - 1) % 4], b[(turn - i) % 4]])
        except ValueError:
            # Blender refuses a face that is already there.
            raise Illegal("a side face of the bridge is already there")
    check_closed(bm)


def apply_move(bm, move):
    bm.faces.ensure_lookup_table()
    face = bm.faces[move["face"]]
    if move["op"] in ("mirror", "bridge"):
        (mirror if move["op"] == "mirror" else bridge)(bm, face)
        bm.normal_update()
        return
    amount = move["amount"]
    # The normal is copied first, because extrude replaces the face.
    normal = face.normal.copy()
    op = move["op"]
    strip = re.fullmatch(r"cut([\d.]+)d(\d)e(\d)\+extrude", op)
    patch = re.fullmatch(r"corner([\d.]+)c(\d)\+extrude", op)
    if strip:
        width, d, e = float(strip[1]), int(strip[2]), int(strip[3])
        # Direction d crosses edges d and d + 2. End 0 is the side of the edge's first vertex.
        loop = face.loops[d]
        face = cut(bm, face, loop.edge, loop.vert if e == 0 else loop.link_loop_next.vert, width)
        op = "extrude"
    elif patch:
        width, c = float(patch[1]), int(patch[2])
        corner = face.verts[c]
        # The first cut crosses edges 0 and 2 on the corner's side. The second crosses the other
        # way, starting at the whole edge on the corner's side, which the first cut left alone.
        other = face.verts[3 - c]
        loop = face.loops[0]
        face = cut(bm, face, loop.edge, loop.vert if c in (0, 3) else loop.link_loop_next.vert, width)
        face = cut(bm, face, bm.edges.get((corner, other)), corner, width)
        op = "extrude"
    elif "+" in op:
        # The inset keeps the face object as its inner face, so the second move acts on that one.
        first, op = op.split("+")
        shortest = min(edge.calc_length() for edge in face.edges)
        bmesh.ops.inset_individual(bm, faces=[face], thickness=float(first[len("inset"):]) * shortest)
    if op == "extrude":
        face = bmesh.ops.extrude_discrete_faces(bm, faces=[face])["faces"][0]
        bmesh.ops.translate(bm, verts=face.verts, vec=normal * amount)
    elif op == "inset":
        # The amount is a fraction of the shortest edge, so the inset always fits inside the face.
        shortest = min(edge.calc_length() for edge in face.edges)
        bmesh.ops.inset_individual(bm, faces=[face], thickness=amount * shortest)
    elif op == "slide":
        bmesh.ops.translate(bm, verts=face.verts, vec=normal * amount)
    else:
        raise ValueError(f"unknown move: {move['op']}")
    bm.normal_update()


def legal(bm, move, limit=CEDAR_FACES):
    """Say whether a move can be made and leaves at most limit faces. It is made on a copy to find out."""
    if not 0 <= move["face"] < len(bm.faces):
        return False
    copy = bm.copy()
    try:
        apply_move(copy, move)
        return len(copy.faces) <= limit
    except Illegal:
        return False
    finally:
        copy.free()


def snapshot(bm):
    bm.verts.index_update()
    return {
        "verts": [list(v.co) for v in bm.verts],
        "faces": [[v.index for v in f.verts] for f in bm.faces],
    }


def run(moves):
    """Apply the moves to a cube of size 2 and return the mesh after every step."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bm.normal_update()
    steps = [snapshot(bm)]
    for move in moves:
        apply_move(bm, move)
        steps.append(snapshot(bm))
    bm.free()
    return steps


def random_trace(rng, max_moves=5):
    """Pick moves one at a time, because the face count changes after every move."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bm.normal_update()
    moves = []
    for _ in range(rng.randint(1, max_moves)):
        op = rng.choice(["extrude", "slide"])
        # One move in three is set up by an inset.
        if rng.random() < 1 / 3:
            op = f"inset{rng.choice(INSETS)}+{op}"
        move = {"op": op, "face": rng.randrange(len(bm.faces)), "amount": rng.choice(AMOUNTS[op])}
        apply_move(bm, move)
        moves.append(move)
    bm.free()
    return {"moves": moves, "steps": run(moves)}


def pick(rng, bm):
    """Pick a kind by its share, then a legal choice of it. Return None when none came up."""
    kind = rng.choices(list(SHARES), weights=list(SHARES.values()))[0]
    table = KINDS[kind]
    faces = list(range(len(bm.faces)))
    rng.shuffle(faces)
    for face in faces if kind in ("mirror", "bridge") else faces[:20]:
        op = rng.choice(sorted(table))
        move = {"op": op, "face": face, "amount": rng.choice(table[op])}
        if legal(bm, move):
            return move
    return None


def cedar_moves(rng, max_moves=5):
    """Pick a Cedar trace's moves, from legal moves only. Every mesh keeps at most 64 faces, because legal says so."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=2.0)
    bm.normal_update()
    made = []
    for _ in range(rng.randint(1, max_moves)):
        move = None
        # A kind with no legal choice on this mesh is passed over, and another kind is picked.
        while move is None:
            move = pick(rng, bm)
        apply_move(bm, move)
        made.append(move)
    bm.free()
    return made


def cedar_trace(rng):
    moves = cedar_moves(rng)
    return {"moves": moves, "steps": run(moves)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="traces.npz")
    # Birch stays the default, so an old command writes the same shard as before.
    parser.add_argument("--set", choices=["birch", "cedar"], default="birch")
    # Blender keeps its own arguments before "--". Ours come after it.
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])

    clock = time.perf_counter()
    rng = random.Random(args.seed)
    # A trace is kept only when its final mesh is new. Without this, short traces repeat a lot,
    # because a cube has only 54 possible first moves.
    traces, seen, repeats = [], set(), 0
    while len(traces) < args.n:
        trace = random_trace(rng) if args.set == "birch" else cedar_trace(rng)
        key = hashlib.sha1(repr(trace["steps"][-1]).encode()).digest()
        if key in seen:
            repeats += 1
            continue
        seen.add(key)
        traces.append(trace)
    seconds_generate = time.perf_counter() - clock

    clock = time.perf_counter()
    shard.save(args.out, traces)
    seconds_save = time.perf_counter() - clock

    # The check. Everything read back from the file must rebuild the same mesh when its moves
    # are run again, down to vertex and face order. This covers the executor and the file format.
    clock = time.perf_counter()
    stored = shard.load(args.out)
    seconds_load = time.perf_counter() - clock
    assert len(stored) == len(traces)

    clock = time.perf_counter()
    for trace in stored:
        assert run(trace["moves"]) == trace["steps"], "replay gave a different mesh"
    seconds_replay = time.perf_counter() - clock

    print(f"WROTE {len(traces)} {args.set} traces to {args.out}, replay check passed, {repeats} repeats skipped")
    # The times go in the journal, so every run prints them.
    print(
        f"TIME generate {seconds_generate:.2f}s, save {seconds_save:.2f}s, "
        f"load {seconds_load:.2f}s, replay {seconds_replay:.2f}s"
    )
