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
"""

import sys
import time

import numpy as np

from evals import step_mesh


def unit(v):
    length = np.linalg.norm(v)
    # Blender leaves a vector of no length at zero.
    return v / length if length > 1e-35 else np.zeros(3, np.float32)


def face_normal(quad):
    # Blender takes the normal of a quad from its two diagonals.
    return unit(np.cross(quad[0] - quad[2], quad[1] - quad[3]))


def faces(mesh):
    return np.array([slot for slot in mesh[1] if slot is not None])


def apply_move(mesh, move, normal=None):
    """Return the mesh after one move. The input mesh is left as it was."""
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
