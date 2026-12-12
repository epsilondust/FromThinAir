"""Apply modeling moves to a quad mesh with NumPy alone, the same way executor.py does in Blender.

    python moves.py data/round0.npz

That command replays every move in a shard and checks the result against the mesh that Blender
made. It needs NumPy and nothing else.

A mesh here is (verts, slots, free). verts is a float32 array with one row per vertex. slots
is a list with one entry per face slot: four vertex indices, or None for an empty slot. free is
the list of empty slots, and the last one in it is filled first. faces(mesh) gives the faces as
an array. A move is the same dict as in executor.py:
{"op": "extrude" | "inset" | "slide", "face": index, "amount": number}.

The new vertices and faces come out in the order Blender gives them, because a later move names
its face by index. Blender keeps faces in slots of memory. An extrude deletes a face and leaves
its slot empty, and the next new face goes into that slot and not to the end of the list.

Cedar adds two paired moves, both made of loop cuts and an extrude. Their names carry the setup,
as "inset0.2+extrude" does, and the amount is the extrude:

    "cut{width}d{direction}e{end}+extrude"   a strip, such as "cut0.25d1e0+extrude"
    "corner{width}c{corner}+extrude"         a corner patch, such as "corner0.5c3+extrude"

It also adds a mirror and a bridge, which are named by a face alone and carry an amount of 0:

    "mirror"   copy the mesh across the plane of the face, and join the halves there
    "bridge"   join the face to the first face in front of it with a tube, which makes a hole

legal(mesh, move) says whether a move may be made.
"""

import re
import sys
import time

import numpy as np

from evals import is_closed, step_mesh

# Cedar's mesh limit. Birch and Alder keep MAX_FACES = 46 in modeler.py.
CEDAR_FACES = 64
WIDTHS = [0.25, 0.5]
# Cedar's new ops: 8 strips and 8 corner patches, each with the 3 extrude amounts, and a mirror
# and a bridge with one choice each. That is 50 choices per face.
CEDAR_OPS = [f"cut{w}d{d}e{e}+extrude" for w in WIDTHS for d in (0, 1) for e in (0, 1)] + [f"corner{w}c{c}+extrude" for w in WIDTHS for c in range(4)] + ["mirror", "bridge"]
# A vertex this close to a plane counts as on it, in both files. Float32 drift stays near 1e-6.
PLANE_TOL = 1e-4


class Illegal(ValueError):
    """A move that cannot be made on this mesh."""


def unit(v):
    length = np.linalg.norm(v)
    # Blender leaves a vector of no length at zero.
    return v / length if length > 1e-35 else np.zeros(3, np.float32)


def face_normal(quad):
    # Blender takes the normal of a quad from its two diagonals.
    return unit(np.cross(quad[0] - quad[2], quad[1] - quad[3]))


def faces(mesh):
    return np.array([slot for slot in mesh[1] if slot is not None])


def ring(slots, at, u, w):
    """Walk the ring of faces that a loop cut across edge (u, w) of the face in slot at runs through.

    u is the vertex on the strip's side of the edge. Return the crossed edges in walking order,
    each as (vertex on the strip's side, other vertex), and the faces, starting with the face in
    slot at. The face after edge j is the face before edge j + 1. Raise Illegal when the ring
    passes through a face twice.
    """
    owner = {}
    for k, s in enumerate(slots):
        if s is not None:
            for a, b in zip(s, s[1:] + s[:1]):
                owner[(a, b)] = k

    def across(s, u, w):
        # The opposite edge of a quad, with the vertex next to u on the strip's side.
        i = s.index(u)
        return (s[i - 1], s[(i + 2) % 4]) if s[(i + 1) % 4] == w else (s[(i + 1) % 4], s[i - 2])

    edges, ring_faces, g, start = [], [at], at, (u, w)
    while True:
        edges.append((u, w))
        # The face across the edge holds it the other way round.
        g = owner[(w, u)] if owner.get((u, w)) == g else owner[(u, w)]
        if g == at:
            # The ring closes only when it comes back through the edge opposite the one it left by.
            if (u, w) != across(slots[at], *start):
                raise Illegal("the ring passes through its first face twice")
            return edges, ring_faces
        if g in ring_faces:
            raise Illegal("the ring passes through a face twice")
        ring_faces.append(g)
        u, w = across(slots[g], u, w)


def cut(mesh, at, u, w, width):
    """Return the mesh after a loop cut across edge (u, w) of the face in slot at, and the slot of the strip.

    Every crossed edge gets one new vertex at width of its length from its vertex on the strip's
    side. Every face of the ring is split in two. The strip is the part of the first face on u's side.
    """
    verts, slots, free = mesh[0], list(mesh[1]), list(mesh[2])
    edges, ring_faces = ring(slots, at, u, w)
    # Blender splits the edges in ring order, so the new vertices come in that order.
    t = np.float32(width)
    new = len(verts) + np.arange(len(edges))
    verts = np.concatenate([verts, np.array([(1 - t) * verts[a] + t * verts[b] for a, b in edges], np.float32)])
    at_edge = {frozenset(e): int(v) for e, v in zip(edges, new)}
    strip = None
    for g in ring_faces:
        s = slots[g]
        # The two crossed edges of a quad are its edges k and k + 2, and k is 0 or 1.
        k = 0 if frozenset(s[:2]) in at_edge else 1
        x, y = at_edge[frozenset((s[k], s[k + 1]))], at_edge[frozenset((s[k + 2], s[(k + 3) % 4]))]
        h = s[:k + 1] + [x] + s[k + 1:k + 3] + [y] + s[k + 3:]
        # This is how face_split in Blender lays out the two halves. The old face keeps its slot.
        # A quad that is bent or not convex is drawn as two triangles, and splitting it changes
        # them, which shifts the surface a little. The owner accepted that shift on Dec 11.
        old, part = ([h[1], h[2], h[3], h[4]], [h[0], h[1], h[4], h[5]]) if k == 0 else ([h[5], h[2], h[3], h[4]], [h[0], h[1], h[2], h[5]])
        slots[g] = old
        place = free.pop() if free else len(slots)
        if place == len(slots):
            slots.append(part)
        else:
            slots[place] = part
        if g == at:
            strip = at if u in old else place
    return (verts, slots, free), strip


def live(slots, at):
    """The index of the face in slot at among the faces that are there."""
    return sum(s is not None for s in slots[:at])


def add_faces(slots, free, rows):
    """Put new faces into empty slots, the last emptied first, then at the end, as Blender does."""
    for row in rows:
        if free:
            slots[free.pop()] = list(row)
        else:
            slots.append(list(row))


def closed(slots, count):
    """Raise Illegal unless the faces make a closed surface that uses every one of count vertices."""
    rows = [s for s in slots if s is not None]
    if not is_closed([np.array(s) for s in rows]) or len({v for s in rows for v in s}) != count:
        raise Illegal("the result is not a closed surface")
    # At every vertex the faces round it must form one fan. Where two fans meet at one vertex,
    # the mesh is not a surface there, and later moves and the closeness measure assume one.
    owner = {(a, b): s for s in rows for a, b in zip(s, s[1:] + s[:1])}
    corners = {}
    for s in rows:
        for v in s:
            corners[v] = corners.get(v, 0) + 1
    for v, n in corners.items():
        # Walk round v from one face to the next across the edge that leaves v, until back at the start.
        start = face = next(s for s in rows if v in s)
        steps = 0
        while True:
            steps += 1
            face = owner[(face[(face.index(v) + 1) % 4], v)]
            if face is start:
                break
        if steps != n:
            raise Illegal("a vertex joins two fans of faces")


def mirror(mesh, at):
    """Copy the mesh across the plane of the face in slot at, and join the two halves there.

    The faces on the plane are removed. The vertices on the plane are shared, and each other
    vertex gets a copy, in vertex order. Each face off the plane gets a copy turned to face out,
    in slot order.
    """
    verts, slots, free = mesh[0], list(mesh[1]), list(mesh[2])
    q = slots[at]
    normal, center = face_normal(verts[q]), verts[q].mean(axis=0)
    height = (verts - center) @ normal
    if np.abs(height[q]).max() > PLANE_TOL:
        raise Illegal("the face is not flat")
    # The face points out of the mesh, so the rest of the mesh must lie behind its plane.
    if height.max() > PLANE_TOL:
        raise Illegal("the mesh lies on both sides of the plane")
    on = np.abs(height) <= PLANE_TOL
    plane = [k for k, s in enumerate(slots) if s is not None and on[s].all()]
    if set(np.nonzero(on)[0]) - {v for k in plane for v in slots[k]}:
        raise Illegal("a vertex on the plane belongs to no face on the plane")
    rest = [s for s in slots if s is not None and not on[s].all()]
    for k in plane:
        slots[k] = None
        free.append(k)
    off = np.nonzero(~on)[0]
    copy = np.arange(len(verts))
    copy[off] = len(verts) + np.arange(len(off))
    verts = np.concatenate([verts, verts[off] - np.float32(2) * height[off, None] * normal])
    # Turning the copy over keeps each face's first vertex and walks the rest the other way.
    add_faces(slots, free, [copy[[s[0], s[3], s[2], s[1]]] for s in rest])
    # A vertex inside the plane, with only plane faces round it, would be left with no face.
    closed(slots, len(verts))
    return verts, slots, free


def hit(origin, ray, tri):
    """How far along the ray it meets the triangle, from either side, or None. Edges count, as in Blender."""
    e1, e2 = tri[1] - tri[0], tri[2] - tri[0]
    p = np.cross(ray, e2)
    det = e1 @ p
    if abs(det) < 1e-12:
        return None
    s = origin - tri[0]
    u = (s @ p) / det
    qv = np.cross(s, e1)
    v = (ray @ qv) / det
    t = (e2 @ qv) / det
    return t if u >= 0 and v >= 0 and u + v <= 1 and t >= 0 else None


def bridge(mesh, at):
    """Remove the face in slot at and the first face in front of it, and join their edges with 4 quads.

    The 4 quads come in the order of the face's edges, and go into the emptied slots, the
    partner's slot first.
    """
    verts, slots, free = mesh[0], list(mesh[1]), list(mesh[2])
    a = slots[at]
    normal, center = face_normal(verts[a]), verts[a].mean(axis=0).astype(np.float64)
    best = None
    for k, s in enumerate(slots):
        if s is None or k == at:
            continue
        # A quad is tested as the two triangles that evals.py and Blender's fan give it.
        for tri in ((0, 1, 2), (0, 2, 3)):
            t = hit(center, normal.astype(np.float64), verts[[s[i] for i in tri]].astype(np.float64))
            if t is not None and t > 1e-6 and (best is None or t < best[0]):
                best = (t, k)
    if best is None:
        raise Illegal("no face lies in front of the face")
    k = best[1]
    b = slots[k]
    if face_normal(verts[b]) @ normal >= -0.9:
        raise Illegal("the face in front does not point back")
    if set(a) & set(b):
        raise Illegal("the two faces share a vertex")
    # The partner faces back, so its corners run the other way. Corner i of the face goes with
    # corner s - i of the partner. Of the 4 choices of s, the shortest one wins.
    turn = min(range(4), key=lambda s: sum(float(np.linalg.norm(verts[a[i]] - verts[b[(s - i) % 4]])) for i in range(4)))
    for g in (at, k):
        slots[g] = None
        free.append(g)
    add_faces(slots, free, [[a[i], a[(i + 1) % 4], b[(turn - i - 1) % 4], b[(turn - i) % 4]] for i in range(4)])
    closed(slots, len(verts))
    return verts, slots, free


def legal(mesh, move, limit=CEDAR_FACES):
    """Say whether a move can be made on this mesh and leaves at most limit faces."""
    if not 0 <= move["face"] < len(faces(mesh)):
        return False
    try:
        return len(faces(apply_move(mesh, move))) <= limit
    except Illegal:
        return False


def apply_move(mesh, move, normal=None):
    """Return the mesh after one move. The input mesh is left as it was."""
    if move["op"] in ("mirror", "bridge"):
        at = [i for i, slot in enumerate(mesh[1]) if slot is not None][move["face"]]
        return (mirror if move["op"] == "mirror" else bridge)(mesh, at)
    strip = re.fullmatch(r"cut([\d.]+)d(\d)e(\d)\+extrude", move["op"])
    patch = re.fullmatch(r"corner([\d.]+)c(\d)\+extrude", move["op"])
    if strip or patch:
        at = [i for i, slot in enumerate(mesh[1]) if slot is not None][move["face"]]
        q = mesh[1][at]
        # The extrude goes along the normal of the face as it was before the cuts, as after an inset.
        normal = face_normal(mesh[0][q])
        if strip:
            width, d, e = float(strip[1]), int(strip[2]), int(strip[3])
            # Direction d crosses edges d and d + 2. End 0 is the side of q[d], and end 1 the side of q[d + 1].
            u, w = (q[d], q[d + 1]) if e == 0 else (q[d + 1], q[d])
            mesh, part = cut(mesh, at, u, w, width)
        else:
            width, c = float(patch[1]), int(patch[2])
            # The first cut crosses edges 0 and 2, on the side of the corner.
            u, w = (q[0], q[1]) if c in (0, 3) else (q[1], q[0])
            mesh, part = cut(mesh, at, u, w, width)
            # The second crosses the other way, starting at the whole edge of the corner's side that the first cut left.
            u, w = (q[c], q[3 - c])
            mesh, part = cut(mesh, part, u, w, width)
        return apply_move(mesh, {"op": "extrude", "face": live(mesh[1], part), "amount": move["amount"]}, normal)
    if "+" in move["op"]:
        # A paired move. The inner face of the inset keeps its slot. Its index can still change,
        # because the side faces of the inset may fill empty slots that come before it.
        first, op = move["op"].split("+")
        at = [i for i, slot in enumerate(mesh[1]) if slot is not None][move["face"]]
        old = mesh[1][at]
        mesh = apply_move(mesh, {"op": "inset", "face": move["face"], "amount": float(first[len("inset"):])})
        inner = sum(slot is not None for slot in mesh[1][:at])
        # The second move goes along the normal of the face as it was. An inset that is too deep
        # for a thin face turns the inner face over, and Blender still uses the old normal.
        return apply_move(mesh, {**move, "op": op, "face": inner}, face_normal(mesh[0][old]))
    verts, slots, free = mesh[0], list(mesh[1]), list(mesh[2])
    at = [i for i, slot in enumerate(slots) if slot is not None][move["face"]]
    f = np.array(slots[at])
    quad = verts[f]
    normal = face_normal(quad) if normal is None else normal
    amount = np.float32(move["amount"])
    new = np.arange(len(verts), len(verts) + 4)
    after = np.roll(f, -1)

    def add(rows):
        for row in rows:
            if free:
                slots[free.pop()] = row.tolist()
            else:
                slots.append(row.tolist())

    if move["op"] == "slide":
        verts = verts.copy()
        verts[f] += normal * amount
        return verts, slots, free

    if move["op"] == "extrude":
        # The lifted copy is made first, then one side face for each edge. The old face is
        # removed last, which leaves its slot empty for the next move.
        add([new])
        add(np.stack([after, np.roll(new, -1), new, f], axis=1))
        slots[at] = None
        free.append(at)
        return np.concatenate([verts, quad + normal * amount]), slots, free

    if move["op"] == "inset":
        edges = quad - np.roll(quad, -1, axis=0)
        thickness = amount * np.linalg.norm(edges, axis=1).min()
        # Each edge has a direction that points into the face. A corner moves along the sum of
        # the directions of its two edges.
        inward = np.array([unit(np.cross(e, normal)) for e in edges])
        corner = np.array([unit(a + b) for a, b in zip(np.roll(inward, 1, axis=0), inward)])
        # The inner face stays in the slot of the old one, and one side face is added for each edge.
        slots[at] = new.tolist()
        add(np.stack([f, after, np.roll(new, -1), new], axis=1))
        return np.concatenate([verts, quad + corner * thickness]), slots, free

    raise ValueError(f"unknown move: {move['op']}")


def cube():
    """The start cube, with its vertices and faces in Blender's order."""
    verts = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32)
    return verts, [[0, 1, 3, 2], [2, 3, 7, 6], [6, 7, 5, 4], [4, 5, 1, 0], [2, 6, 4, 0], [7, 3, 1, 5]], []


if __name__ == "__main__":
    d = dict(np.load(sys.argv[1]))
    corner_start = np.concatenate([[0], np.cumsum(d["face_sizes"], dtype=np.int64)])
    names = [str(name) for name in d["op_names"]]

    def blender(s):
        verts, faces = step_mesh(d, corner_start, s)
        return verts.astype(np.float32), np.array(faces)

    clock = time.perf_counter()
    worst, moves = 0.0, 0
    for t in range(len(d["trace_step_start"]) - 1):
        s0, m0 = int(d["trace_step_start"][t]), int(d["trace_move_start"][t])
        mesh = cube()
        assert np.array_equal(mesh[0], blender(s0)[0]) and np.array_equal(faces(mesh), blender(s0)[1])
        for k in range(int(d["trace_move_start"][t + 1]) - m0):
            move = {"op": names[d["move_op"][m0 + k]], "face": int(d["move_face"][m0 + k]), "amount": float(d["move_amount"][m0 + k])}
            # Each trace is replayed from the cube with no help from Blender, so errors would add up.
            mesh = apply_move(mesh, move)
            want = blender(s0 + k + 1)
            assert np.array_equal(faces(mesh), want[1]), (t, k, move)
            worst = max(worst, float(np.abs(mesh[0] - want[0]).max()))
            moves += 1
    seconds = time.perf_counter() - clock
    assert worst < 1e-4, worst
    print(f"moves {moves}, every face list is the same as Blender's")
    print(f"largest gap between a vertex and Blender's {worst:.2e}")
    print(f"TIME replay and check {seconds:.2f}s")
