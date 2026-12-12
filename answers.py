"""Find every move that is a correct answer to a pair, and not only the one the trace made.

    python answers.py data/round0.npz

That command writes data/round0-answers.npz. It needs NumPy and nothing else.

The trace's own move is one correct answer. Other moves can be as good. Sliding a whole side out
gives the same shape as extruding it, and growing a box to the left gives the same centered shape
as growing it to the right. This file tries every legal move at every step of every trace and
keeps two sets for each move of the shard:

    near  the moves that build the shape of the next step. The model sees shapes centered and
          scaled, so the comparison is made that way. These are the correct answers to a pair
          whose end is one move away.
    far   the moves that build the mesh of the next step, face for face, once both are centered.
          The rest of the trace can still be made from such a mesh, so these are the correct
          answers to a pair whose end is further away.

Each set is a row of flags in the order of the model's scores, one for each face and move choice,
plus one for "done". far is always inside near.
"""

import sys
import time
from multiprocessing import Pool

import numpy as np

from builds import same_shape
import modeler
from moves import Illegal, apply_move, cube, faces

_shard = {}


def same_mesh(a, b, eps=1e-4):
    """Say whether two meshes have the same faces in the same places, once each is centered."""
    (va, qa), (vb, qb) = a, b
    if len(va) != len(vb) or len(qa) != len(qb) or np.abs(np.ptp(va, axis=0) - np.ptp(vb, axis=0)).max() > eps:
        return False
    ca = (va - (va.min(axis=0) + va.max(axis=0)) / 2)[qa]
    cb = (vb - (vb.min(axis=0) + vb.max(axis=0)) / 2)[qb]
    # Each face is matched to the face of the other mesh with the nearest center.
    match = np.linalg.norm(ca.mean(axis=1)[:, None] - cb.mean(axis=1)[None], axis=-1).argmin(axis=1)
    if len(set(match.tolist())) != len(match):
        return False
    gap = np.linalg.norm(ca[:, :, None] - cb[match][:, None], axis=-1)
    return bool(gap.min(axis=2).max() < eps and gap.min(axis=1).max() < eps)


def trace_answers(args):
    path, t = args
    if path not in _shard:
        _shard[path] = dict(np.load(path))
    d = _shard[path]
    names = [str(name) for name in d["op_names"]]
    # A worker process starts with Birch's set, so it is picked here from the shard.
    modeler.use_set(modeler.set_of(names))
    choices, done = modeler.CHOICES, modeler.DONE
    m0, m1 = int(d["trace_move_start"][t]), int(d["trace_move_start"][t + 1])
    near = np.zeros((m1 - m0, done + 1), bool)
    far = np.zeros((m1 - m0, done + 1), bool)
    mesh = cube()
    for k, m in enumerate(range(m0, m1)):
        own = {"op": names[d["move_op"][m]], "face": int(d["move_face"][m]), "amount": float(d["move_amount"][m])}
        after = apply_move(mesh, own)
        want = (after[0], faces(after))
        for face in range(min(len(faces(mesh)), modeler.MAX_FACES)):
            for c, (op, amount) in enumerate(choices):
                # Only a legal move can be a correct answer. A Birch move is always legal, and
                # never leaves more faces than the limit.
                try:
                    tried = apply_move(mesh, {"op": op, "face": face, "amount": amount})
                except Illegal:
                    continue
                if len(faces(tried)) > modeler.MAX_FACES:
                    continue
                got = (tried[0], faces(tried))
                if same_shape(got, want):
                    near[k, face * len(choices) + c] = True
                    far[k, face * len(choices) + c] = same_mesh(got, want)
        mesh = after
    return m0, near, far


def self_check():
    start = cube()
    raised = apply_move(start, {"op": "extrude", "face": 0, "amount": 0.5})
    lowered = apply_move(start, {"op": "extrude", "face": 2, "amount": 0.5})
    slid = apply_move(start, {"op": "slide", "face": 0, "amount": 0.5})
    as_pair = lambda m: (m[0], faces(m))
    # A mesh is the same as a copy of itself that sits somewhere else.
    assert same_mesh(as_pair(raised), (raised[0] + 3, faces(raised)))
    # Faces 0 and 2 of the cube are opposite. Extruding either gives the same shape. The meshes
    # are mirror images, with the new ring of edges at the other end, so they are not the same mesh.
    assert same_shape(as_pair(lowered), as_pair(raised)) and not same_mesh(as_pair(lowered), as_pair(raised))
    # A slide gives the same shape as the extrude and a different mesh, with no side faces.
    assert same_shape(as_pair(slid), as_pair(raised)) and not same_mesh(as_pair(slid), as_pair(raised))
    assert not same_mesh(as_pair(start), as_pair(raised))


if __name__ == "__main__":
    path = sys.argv[1]
    self_check()
    d = dict(np.load(path))
    names = [str(name) for name in d["op_names"]]
    modeler.use_set(modeler.set_of(names))
    CHOICES, DONE = modeler.CHOICES, modeler.DONE
    moves = len(d["move_op"])
    near = np.zeros((moves, DONE + 1), bool)
    far = np.zeros((moves, DONE + 1), bool)
    clock = time.perf_counter()
    with Pool() as pool:
        for m0, n, f in pool.imap_unordered(trace_answers, [(path, t) for t in range(len(d["trace_move_start"]) - 1)], chunksize=50):
            near[m0:m0 + len(n)], far[m0:m0 + len(f)] = n, f
    seconds = time.perf_counter() - clock

    choice = np.array([CHOICES.index((names[op], float(amount))) for op, amount in zip(d["move_op"], d["move_amount"])])
    own = d["move_face"] * len(CHOICES) + choice
    rows = np.arange(moves)
    # The trace's own move always builds its own next step. The face matching in same_mesh can
    # fail on a mesh where two faces share a center, so the own move is set by hand there.
    print(f"own move missed by near {(~near[rows, own]).sum()}, by far {(~far[rows, own]).sum()}")
    near[rows, own] = far[rows, own] = True
    assert not (far & ~near).any()
    print(f"moves {moves}, self-check passed")
    for name, flags in (("near", near), ("far", far)):
        n = flags.sum(axis=1)
        print(f"{name}: correct answers per move mean {n.mean():.2f}, max {n.max()}, moves with more than one {(n > 1).sum()} ({(n > 1).mean():.1%})")
    # Moves are grouped by how their name starts, as in modeler.py. A paired move such as
    # inset0.2+extrude counts as an inset, and a shard may have no plain inset at all.
    for op in ("extrude", "inset", "slide", "cut", "corner", "mirror", "bridge"):
        mask = np.array([names[i].startswith(op) for i in d["move_op"]])
        if not mask.any():
            continue
        print(f"{op}: near mean {near[mask].sum(axis=1).mean():.2f}, far mean {far[mask].sum(axis=1).mean():.2f}")
    print(f"TIME answers {seconds:.1f}s")
    np.savez_compressed(path.replace(".npz", "-answers.npz"), near=near, far=far)
