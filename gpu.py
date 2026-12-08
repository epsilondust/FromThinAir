"""Hold many meshes at once as fixed-size tensors on the GPU, and compute the modeler's face tokens for all of them.

    python gpu.py

That command runs the self-check. It needs NumPy and PyTorch.

A batch of meshes is three tensors on DEVICE:

    verts  (B, VERTS, 3) float32, padded with zeros
    quads  (B, MAX_FACES, 4) int64, four vertex indices per face, padded with zeros
    count  (B,) int64, the number of faces of each mesh

The faces are in the order faces() in moves.py gives them, which is the order of the model's output.
"""

import numpy as np
import torch

from builds import same_shape
from modeler import DEVICE, MAX_FACES, frame_of, step_features
from moves import apply_move, cube, faces

# Every move of a closed quad mesh adds as many vertices as faces, and a cube has 8 vertices and
# 6 faces. So a mesh always has two more vertices than faces. Every step of Birch shows this too.
VERTS = MAX_FACES + 2


def pack(meshes):
    """Return the verts, quads and count tensors of a list of moves.py meshes."""
    verts = np.zeros((len(meshes), VERTS, 3), np.float32)
    quads = np.zeros((len(meshes), MAX_FACES, 4), np.int64)
    count = np.zeros(len(meshes), np.int64)
    for row, mesh in enumerate(meshes):
        f = faces(mesh)
        verts[row, :len(mesh[0])] = mesh[0]
        quads[row, :len(f)] = f
        count[row] = len(f)
    return torch.from_numpy(verts).to(DEVICE), torch.from_numpy(quads).to(DEVICE), torch.from_numpy(count).to(DEVICE)


def face_tokens(verts, quads, count, center, size):
    """Return the face tokens of step_features for every mesh, seen in the frame of center (B, 3) and size (B,).

    Rows past the face count of a mesh are zero.
    """
    verts = (verts - center[:, None]) / size[:, None, None]
    corners = verts[torch.arange(len(verts), device=verts.device)[:, None, None], quads]
    # Half the cross product of the two diagonals is the area of a quad, pointing along its normal.
    across = torch.linalg.cross(corners[:, :, 2] - corners[:, :, 0], corners[:, :, 3] - corners[:, :, 1]) / 2
    area = across.norm(dim=-1, keepdim=True)
    # A face squeezed to a line has no area. Its normal is left at zero.
    tokens = torch.cat([corners.mean(dim=2), across / area.clamp_min(1e-12), area, corners.flatten(2)], -1)
    empty = torch.arange(MAX_FACES, device=verts.device)[None] >= count[:, None]
    return tokens.masked_fill(empty[..., None], 0)


def bounds(verts, count):
    """Return the low and high corners of each mesh's bounding box, and which vertices are real."""
    real = torch.arange(VERTS, device=verts.device)[None] < count[:, None] + 2
    # Padded vertices sit at zero, so they are kept out of the box.
    low = verts.masked_fill(~real[..., None], float("inf")).amin(1)
    high = verts.masked_fill(~real[..., None], float("-inf")).amax(1)
    return low, high, real


def framed(verts, count):
    """Center each mesh on the middle of its bounding box and scale it to a diagonal of 1, as framed in builds.py does.

    Return the framed vertices, the sides of the framed box, and which vertices are real.
    """
    low, high, real = bounds(verts, count)
    diagonal = (high - low).norm(dim=-1)
    return (verts - (low + high)[:, None] / 2) / diagonal[:, None, None], (high - low) / diagonal[:, None], real


def gap(points, real, verts, quads, count):
    """The largest distance from the real points of each row to the surface of that row's mesh, as distance_to_surface in evals.py measures it."""
    # Padded vertices are no points.
    return nearest(points, verts, quads, count).masked_fill(~real, 0).amax(-1)


def nearest(points, verts, quads, count):
    """The distance from each point of each row to the surface of that row's mesh, as distance_to_surface in evals.py measures it.

    quads may hold any number of faces per row, and count says how many of them are real.
    """
    # Each quad is cut into the fan (0, 1, 2) and (0, 2, 3), as triangles in evals.py does.
    rows = torch.arange(len(verts), device=verts.device)[:, None, None]
    tris = verts[rows, quads[:, :, [[0, 1, 2], [0, 2, 3]]].flatten(1, 2)]
    used = (torch.arange(quads.shape[1], device=verts.device)[None] < count[:, None]).repeat_interleave(2, 1)
    p = points[:, :, None]
    a, b, c = tris[:, None, :, 0], tris[:, None, :, 1], tris[:, None, :, 2]

    def to_segment(start, end):
        along = end - start
        length = (along * along).sum(-1).clamp_min(1e-30)
        t = (((p - start) * along).sum(-1) / length).clamp(0, 1)
        return (p - start - t[..., None] * along).norm(dim=-1)

    best = torch.minimum(torch.minimum(to_segment(a, b), to_segment(b, c)), to_segment(c, a))
    # When the point sits over the inside of the triangle, the flat distance to its plane is closer.
    normal = torch.linalg.cross(b - a, c - a)
    size = normal.norm(dim=-1)
    unit = normal / size.clamp_min(1e-30)[..., None]
    height = ((p - a) * unit).sum(-1)
    foot = p - height[..., None] * unit
    inside = ((torch.linalg.cross(b - a, foot - a) * unit).sum(-1) >= 0) \
        & ((torch.linalg.cross(c - b, foot - b) * unit).sum(-1) >= 0) \
        & ((torch.linalg.cross(a - c, foot - c) * unit).sum(-1) >= 0) & (size > 1e-12)
    # Padded faces are no triangles.
    return torch.where(inside, height.abs(), best).masked_fill(~used[:, None], float("inf")).amin(-1)


# One direction of the exact test on 2048 rows of 46 faces took 1 GiB of GPU memory on the Mac.
# That leaves room beside the model, whose chunk of 512 meshes takes about 4.5 GiB.
MATCH_CHUNK = 2048


def same_shapes(a, b, eps=1e-4):
    """Return one bool per row: whether mesh a and mesh b of that row give the same answer as same_shape in builds.py.

    a and b are batches as pack returns them, with one target in b for each candidate in a.
    """
    (va, qa, ca), (vb, qb, cb) = a, b
    (fa, sides_a, real_a), (fb, sides_b, real_b) = framed(va, ca), framed(vb, cb)
    # Two shapes with different side lengths cannot match. This quick test skips most of the work.
    same = (sides_a - sides_b).abs().amax(-1) <= eps
    rows = same.nonzero()[:, 0]
    for i in range(0, len(rows), MATCH_CHUNK):
        r = rows[i:i + MATCH_CHUNK]
        # The vertices of each shape must lie on the surface of the other, both ways, as in changes_shape in pairs.py.
        same[r] = (gap(fa[r], real_a[r], fb[r], qb[r], cb[r]) <= eps) & (gap(fb[r], real_b[r], fa[r], qa[r], ca[r]) <= eps)
    return same


# Playout keeps the full state of moves.py, because a later move names its face by its place
# among the live slots. A mesh in play is a dict of tensors on DEVICE:
#
#     verts   (B, ROOM, 3) float32, padded with zeros    nverts  (B,) int64
#     slots   (B, SLOTS, 4) int64, one quad per slot     live    (B, SLOTS) bool, False for an empty slot
#     nslots  (B,) int64, the length of the slot list    hole    (B,) int64, the free slot, or -1
#
# In moves.py an extrude frees one slot, and the next move's first new face fills it again before
# anything else is freed. So the free list never holds more than one slot, and one number keeps it.
# A move is played on a mesh of at most MAX_FACES faces. The deepest move, an inset and an extrude,
# adds 8 faces, 8 vertices and up to 9 slots. Two more vertices than faces gives the room for vertices.
SLOTS = MAX_FACES + 9
ROOM = MAX_FACES + 10
STATE = ("verts", "nverts", "slots", "live", "nslots", "hole")


def pack_play(meshes):
    """Return the playout state of a list of moves.py meshes."""
    verts = np.zeros((len(meshes), ROOM, 3), np.float32)
    slots = np.zeros((len(meshes), SLOTS, 4), np.int64)
    live = np.zeros((len(meshes), SLOTS), bool)
    nverts, nslots, hole = (np.zeros(len(meshes), np.int64) for _ in range(3))
    for row, (v, s, free) in enumerate(meshes):
        assert len(free) <= 1 and len(v) <= ROOM and len(s) <= SLOTS
        verts[row, :len(v)], nverts[row], nslots[row] = v, len(v), len(s)
        for k, slot in enumerate(s):
            if slot is not None:
                slots[row, k], live[row, k] = slot, True
        hole[row] = free[0] if free else -1
    return {name: torch.from_numpy(x).to(DEVICE) for name, x in zip(STATE, (verts, nverts, slots, live, nslots, hole))}


def unpack_play(state):
    """Return the moves.py meshes of a playout state."""
    verts, nverts, slots, live, nslots, hole = (state[name].cpu().numpy() for name in STATE)
    return [(verts[r, :nverts[r]].copy(), [slots[r, k].tolist() if live[r, k] else None for k in range(nslots[r])],
             [int(hole[r])] if hole[r] >= 0 else []) for r in range(len(verts))]


def take(state, index):
    """Return the rows of a playout state named by index, in that order."""
    return {name: t[index] for name, t in state.items()}


def view(state, width=MAX_FACES):
    """Return the verts, quads and count that face_tokens and same_shapes read.

    The faces come in the order of the live slots, as faces() in moves.py gives them. A row with
    more than width faces does not fit, and the caller must leave it out by its count. With width
    set to SLOTS, every row fits, which suits a measure that reads any number of faces.
    """
    live = state["live"]
    # Each live slot goes to its place among the live slots. Empty slots go to a spare column.
    place = torch.where(live, live.long().cumsum(1) - 1, SLOTS)
    quads = torch.zeros(len(live), SLOTS + 1, 4, dtype=torch.int64, device=live.device)
    quads = quads.scatter(1, place[..., None].expand(-1, -1, 4), state["slots"])
    return state["verts"][:, :width + 2], quads[:, :width], live.sum(1)


def encode(moves):
    """Return the moves.py moves as tensors: face, inset amount (0 for none), then 0, 1 or 2 for nothing, extrude or slide, and its amount."""
    face, inset, second, amount = [], [], [], []
    for move in moves:
        op, cut = move["op"], 0.0
        if "+" in op:
            first, op = op.split("+")
            cut = float(first[len("inset"):])
        elif op == "inset":
            cut, op = move["amount"], None
        face.append(move["face"]), inset.append(cut), second.append({None: 0, "extrude": 1, "slide": 2}[op]), amount.append(move["amount"])
    return (torch.tensor(face, device=DEVICE), torch.tensor(inset, dtype=torch.float32, device=DEVICE),
            torch.tensor(second, device=DEVICE), torch.tensor(amount, dtype=torch.float32, device=DEVICE))


def unit(v):
    length = v.norm(dim=-1, keepdim=True)
    # Blender leaves a vector of no length at zero, as unit in moves.py does.
    return torch.where(length > 1e-35, v / length, torch.zeros_like(v))


def put(t, index, value, mask):
    """Write value into t at index along dim 1, on the rows in mask. Other rows keep what they had."""
    index = index.clamp(0, t.shape[1] - 1)
    index = index.view(*index.shape, *[1] * (value.dim() - index.dim())).expand_as(value)
    keep = mask.view(-1, *[1] * (value.dim() - 1))
    return t.scatter(1, index, torch.where(keep, value, t.gather(1, index)))


def play(state, face, inset, second, amount):
    """Return the state after one move per row, as apply_move in moves.py makes it, and a flag per row: whether the move was made.

    A row whose move names no face, or would not fit in SLOTS or ROOM, is left as it was.
    """
    verts, nverts, slots, live, nslots, hole = (state[name] for name in STATE)
    rows = torch.arange(len(verts), device=verts.device)
    four = torch.arange(4, device=verts.device)
    cut, extrude, slide = inset > 0, second == 1, second == 2
    had = hole >= 0
    # The inset's first side face fills the free slot. The extrude's lifted face fills it if it is still free.
    after_inset = nslots + cut * (4 - had.long())
    after_extrude = after_inset + extrude * (5 - (had & ~cut).long())
    made = (face < live.sum(1)) & (after_extrude <= SLOTS) & (nverts + 4 * cut + 4 * extrude <= ROOM)
    cut, extrude, slide = cut & made, extrude & made, slide & made

    # The face a move names is the n-th live slot.
    at = ((live.long().cumsum(1) - 1 == face[:, None]) & live).long().argmax(1)
    f = slots[rows, at]
    quad = verts[rows[:, None], f]
    # Blender takes the normal of a quad from its two diagonals. A paired move keeps this normal
    # for its second part, even when the inset turns the inner face over.
    normal = unit(torch.linalg.cross(quad[:, 0] - quad[:, 2], quad[:, 1] - quad[:, 3]))

    # The inset. The inner face stays in the slot of the old one, and one side face is added per edge.
    new = nverts[:, None] + four
    edges = quad - quad.roll(-1, 1)
    thickness = inset * edges.norm(dim=-1).amin(1)
    inward = unit(torch.linalg.cross(edges, normal[:, None].expand_as(edges)))
    corner = unit(inward.roll(1, 1) + inward)
    verts = put(verts, new, quad + corner * thickness[:, None, None], cut)
    slots = put(slots, at[:, None], new[:, None], cut)
    sides = torch.stack([f, f.roll(-1, 1), new.roll(-1, 1), new], 2)
    place = nslots[:, None] + four - had[:, None].long()
    place[:, 0] = torch.where(had, hole, nslots)
    slots, live = put(slots, place, sides, cut), put(live, place, torch.ones_like(place, dtype=torch.bool), cut)
    nverts, nslots, hole = nverts + 4 * cut, torch.where(cut, after_inset, nslots), torch.where(cut, -1, hole)

    # The extrude or slide, on the face in the slot the move named, which after an inset is the inner face.
    f = slots[rows, at]
    quad = verts[rows[:, None], f]
    lifted = quad + normal[:, None] * amount[:, None, None]
    verts = put(verts, f, lifted, slide)
    # The lifted copy is made first, then one side face for each edge. The old face is removed
    # last, which leaves its slot free for the next move.
    new = nverts[:, None] + torch.arange(4, device=verts.device)
    verts = put(verts, new, lifted, extrude)
    faces5 = torch.cat([new[:, None], torch.stack([f.roll(-1, 1), new.roll(-1, 1), new, f], 2)], 1)
    had = hole >= 0
    place = nslots[:, None] + torch.arange(5, device=verts.device) - had[:, None].long()
    place[:, 0] = torch.where(had, hole, nslots)
    slots, live = put(slots, place, faces5, extrude), put(live, place, torch.ones_like(place, dtype=torch.bool), extrude)
    live = put(live, at[:, None], torch.zeros_like(at[:, None], dtype=torch.bool), extrude)
    nverts, nslots, hole = nverts + 4 * extrude, torch.where(extrude, after_extrude, nslots), torch.where(extrude, at, hole)
    return dict(zip(STATE, (verts, nverts, slots, live, nslots, hole))), made


def self_check():
    start = cube()
    meshes = [start]
    for move in ({"op": "extrude", "face": 0, "amount": 0.5}, {"op": "inset0.2+slide", "face": 3, "amount": -0.25},
                 {"op": "inset0.4+extrude", "face": 7, "amount": 1.0}, {"op": "slide", "face": 2, "amount": 0.25}):
        meshes.append(apply_move(meshes[-1], move))
    assert all(len(m[0]) == len(faces(m)) + 2 for m in meshes)
    # One mesh is seen in its own frame, and the others in the frame of a shape somewhere else.
    frames = [frame_of(meshes[0][0])] + [(np.array([0.5, -1.0, 0.25]), 7.0)] * (len(meshes) - 1)
    center = torch.tensor(np.array([c for c, _ in frames]), dtype=torch.float32, device=DEVICE)
    size = torch.tensor([s for _, s in frames], dtype=torch.float32, device=DEVICE)
    got = face_tokens(*pack(meshes), center, size).cpu().numpy()
    for row, (mesh, frame) in enumerate(zip(meshes, frames)):
        want = step_features(mesh[0], faces(mesh), None, frame)[0]
        assert np.allclose(got[row, :len(want)], want, atol=1e-6), np.abs(got[row, :len(want)] - want).max()
        assert not got[row, len(want):].any()

    # Pairs with a known answer, each checked against same_shape on the CPU too.
    raised = apply_move(start, {"op": "extrude", "face": 0, "amount": 0.5})
    pairs = [
        (meshes[3], meshes[3], True),
        # A slide of a whole side gives the same shape as an extrude of it.
        (apply_move(start, {"op": "slide", "face": 0, "amount": 0.5}), raised, True),
        # A cube far from the origin, with its padding at zero, must still match a cube.
        ((start[0] * 3 + 5, start[1], []), start, True),
        (meshes[3], apply_move(meshes[3], {"op": "slide", "face": 5, "amount": 0.25}), False),
        # The same box, with a bump in place of a whole raised side. It passes the quick test only.
        (apply_move(start, {"op": "inset0.2+extrude", "face": 0, "amount": 0.5}), raised, False),
    ]
    got = same_shapes(pack([p[0] for p in pairs]), pack([p[1] for p in pairs])).tolist()
    for (x, y, want), answer in zip(pairs, got):
        assert answer == want == same_shape((x[0], faces(x)), (y[0], faces(y))), (want, answer)
    verts, _, count = pack([pairs[-1][0], raised])
    sides = framed(verts, count)[1]
    assert (sides[0] - sides[1]).abs().max() <= 1e-4

    # Playout: one row for each kind of move, in one batch, against apply_move.
    # raised has a free slot, so the paired moves on it show that the free slot is filled first.
    big = start
    for k in range(12):
        big = apply_move(big, {"op": "extrude", "face": k, "amount": 0.25})
    plays = [(start, {"op": "slide", "face": 0, "amount": 0.5}), (start, {"op": "extrude", "face": 2, "amount": 0.25}),
             (start, {"op": "inset", "face": 1, "amount": 0.4}), (raised, {"op": "inset0.2+extrude", "face": 3, "amount": 1.0}),
             (raised, {"op": "inset0.4+slide", "face": 5, "amount": -0.25}), (meshes[4], {"op": "inset0.2+slide", "face": 9, "amount": 0.5})]
    state, made = play(pack_play([m for m, _ in plays]), *encode([move for _, move in plays]))
    assert made.all()
    verts, quads, count = view(state)
    for (mesh, move), got, q, n in zip(plays, unpack_play(state), quads.tolist(), count.tolist()):
        want = apply_move(mesh, move)
        assert got[1] == [None if s is None else list(s) for s in want[1]] and got[2] == want[2], move
        assert np.allclose(got[0], want[0], atol=1e-6) and q[:n] == faces(want).tolist(), move
    # A move that does not fit, and one on a face that does not exist, leave their rows as they were.
    assert len(faces(big)) == 54
    state = pack_play([big, start])
    after, made = play(state, *encode([{"op": "inset0.2+extrude", "face": 0, "amount": 0.5}, {"op": "slide", "face": 6, "amount": 0.5}]))
    assert not made.any() and all(torch.equal(state[k], after[k]) for k in STATE)


if __name__ == "__main__":
    self_check()
    print(f"self-check passed on {DEVICE}")
