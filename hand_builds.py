"""Furniture built by hand from the cube with Cedar's moves, and measured against the pieces of furniture.py.

    python hand_builds.py
    python hand_builds.py OUT

The first command replays every hand build, measures it with the closeness of things.py, and writes
data/hand-builds.json. With a folder it also draws each piece three ways to OUT: the target, the
build of the Cedar search, and the hand build, at one scale.

A build is written as calls on a Hand, which names a face by its normal and a point near its
center, since a face's index changes as the mesh grows. Every call becomes moves from Cedar's 71
choices, and a move that is not legal stops the build.

Z points up, and the front of a piece faces -y. It needs NumPy and PyTorch.
"""

import json
import os
import sys
import time

import numpy as np

import modeler
from moves import apply_move, cube, face_normal, faces, legal

AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+y": (0, 1, 0), "-y": (0, -1, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}


class Hand:
    def __init__(self):
        self.mesh, self.moves = cube(), []

    def find(self, side, near):
        """The index of the face that points along side and has its center closest to near.

        A None in near leaves that axis out, which helps when only two of the three are known.
        """
        verts, quads = self.mesh[0], faces(self.mesh)
        keep = [k for k, c in enumerate(near) if c is not None]
        best = None
        for i, q in enumerate(quads):
            if face_normal(verts[q]) @ np.array(AXES[side], np.float32) > 0.99:
                gap = np.abs(verts[q].mean(0)[keep] - np.array([near[k] for k in keep])).sum()
                if best is None or gap < best[0]:
                    best = (gap, i)
        assert best is not None, (side, near)
        return best[1]

    def play(self, op, amount, face):
        move = {"op": op, "face": int(face), "amount": float(amount)}
        assert (op, float(amount)) in modeler.CHOICES, move
        assert legal(self.mesh, move), (len(self.moves), move, len(faces(self.mesh)))
        self.mesh = apply_move(self.mesh, move)
        self.moves.append(move)

    def do(self, op, amount, side, near):
        self.play(op, amount, self.find(side, near))

    def push(self, side, near, dist):
        """Slide a face along its normal by dist, which may be negative, in steps of 0.5 and 0.25."""
        face = self.find(side, near)
        sign = 1 if dist > 0 else -1
        left = abs(dist)
        while left > 1e-9:
            step = 0.5 if left >= 0.5 - 1e-9 else 0.25
            assert left >= step - 1e-9, dist
            # A slide fills no slot and empties none, so the face keeps its index.
            self.play("slide", sign * step, face)
            left -= step

    def grow(self, side, near, dist):
        """Extrude a face and slide the new cap until it has moved dist. One extrude adds 4 faces, and a slide adds none."""
        first = max(a for a in (1.0, 0.5, 0.25) if a <= dist + 1e-9)
        face = self.find(side, near)
        center = self.mesh[0][faces(self.mesh)[face]].mean(0)
        self.play("extrude", first, face)
        if dist - first > 1e-9:
            self.push(side, center + first * np.array(AXES[side]), dist - first)

    def patch(self, kind, width, amount, side, near, toward):
        """Cut a strip ("cut") or a corner patch ("corner") out of a face and extrude it.

        The four ways to place it are tried, and the one whose new cap lies furthest toward the
        point `toward` is kept. That saves working out the order of the face's corners by hand.
        """
        face = self.find(side, near)
        names = [f"cut{width}d{d}e{e}+extrude" for d in (0, 1) for e in (0, 1)] if kind == "cut" else [f"corner{width}c{c}+extrude" for c in range(4)]
        best = None
        for op in names:
            move = {"op": op, "face": int(face), "amount": float(amount)}
            if legal(self.mesh, move):
                # The lifted cap is the last 4 vertices that an extrude adds.
                cap = apply_move(self.mesh, move)[0][-4:].mean(0)
                gap = np.abs(cap - np.array(toward)).sum()
                if best is None or gap < best[0]:
                    best = (gap, op)
        assert best is not None, (kind, side, near)
        self.play(best[1], amount, face)


# The hand builds. Each takes a fresh Hand. The comments name the part a block of moves makes.
BUILDS = {}


def build(name):
    def keep(f):
        BUILDS[name] = f
        return f
    return keep


@build("sideboard")
def sideboard(h):
    # A quarter of the body: the cube cut back to the two mirror planes and stretched to the left end.
    h.push("+x", (1, 0, 0), -1)
    h.push("+y", (0, 1, 0), -1)
    h.push("-x", (-1, None, 0), 3)
    # One leg at the outer corner. The patch is half of each edge, so it is slid thin along the long side.
    h.patch("corner", 0.5, 1.0, "-z", (-2, -0.5, -1), (-4, -1, -2))
    h.push("+x", (-2, -0.75, -1.5), -1.5)
    h.push("-z", (-3.75, -0.75, -2), 1)
    h.do("mirror", 0, "+x", (0, None, 0))
    h.do("mirror", 0, "+y", (None, 0, 0))


@build("bar-stool")
def bar_stool(h):
    h.push("+x", (1, 0, 0), -1)
    h.push("+y", (0, 1, 0), -1)
    # On a quarter of the seat, half of each edge is the leg's own width.
    h.patch("corner", 0.5, 1.0, "-z", (-0.5, -0.5, -1), (-1, -1, -2))
    h.push("-z", (-0.75, -0.75, -2), 5)
    h.do("mirror", 0, "+x", (0, None, 0))
    h.do("mirror", 0, "+y", (None, 0, 0))


@build("dining-chair")
def dining_chair(h):
    h.push("+x", (1, 0, 0), -1)
    # The back is a strip along the rear of the seat. Its cut also splits the underside in two, one face for each leg.
    h.patch("cut", 0.25, 1.0, "+z", (-0.5, 0, 1), (-0.5, 0.75, 2))
    h.push("+z", (-0.5, 0.75, 2), 2.5)
    # The front leg. An inset leg stands in the middle of its face, so two slides move it toward the corner.
    h.do("inset0.2+extrude", 1.0, "-z", (-0.5, -0.25, -1))
    h.push("+y", (-0.5, 0.3, -1.5), -0.75)
    h.push("+x", (-0.2, None, -1.5), -0.25)
    h.push("-z", (-0.6, -0.6, -2), 2)
    # The back leg.
    h.do("inset0.2+extrude", 1.0, "-z", (-0.5, 0.75, -1))
    h.push("+x", (-0.1, 0.75, -1.5), -0.5)
    h.push("-z", (-0.75, 0.75, -2), 2)
    h.do("mirror", 0, "+x", (0, None, 0))


@build("park-bench")
def park_bench(h):
    # A ledge behind the top of the end block, and a post up from it.
    h.patch("cut", 0.25, 0.5, "+y", (0, 1, 0), (0, 1.5, 0.75))
    h.grow("+z", (0, 1.25, 1), 0.75)
    # The top part of the post, which the back board grows from.
    h.grow("+z", (0, 1.25, 1.75), 1.5)
    # The seat and the board run to the middle of the bench, where the mirror plane is.
    h.grow("+x", (1, 0, 0.75), 3)
    h.grow("+x", (1, 1.25, 2.5), 3)
    h.do("mirror", 0, "+x", (4, None, None))


@build("bookshelf")
def bookshelf(h):
    h.push("+x", (1, 0, 0), 1)
    h.push("-x", (-1, 0, 0), 1)
    # Each compartment is a new block on top with a pit in its front. A pit made by an inset and
    # a slide has walls that slope in from the edge of the face, so the shelves end in a thin edge.
    for low, height in ((1, 1.75), (2.75, 1.75), (4.5, 1.5)):
        h.grow("+z", (0, 0, low), height)
        h.do("inset0.2+slide", -0.5, "-y", (0, -1, low + height / 2))
        h.push("-y", (0, -0.5, low + height / 2), -1)


@build("desk")
def desk(h):
    # The top is a slab over the cube that runs out to the right.
    h.grow("+z", (0, 0, 1), 0.5)
    h.grow("+x", (1, 0, 1.25), 4)
    # The end panel is a strip of the slab's underside. A quarter of the length is too thick, so it is slid thin.
    h.patch("cut", 0.25, 1.0, "-z", (3, 0, 1), (4.5, 0, 0))
    h.push("-z", (4.5, 0, 0), 1)
    h.push("-x", (4, 0, 0), -0.5)


@build("bed")
def bed(h):
    h.push("+x", (1, 0, 0), 1)
    h.push("-x", (-1, 0, 0), 1)
    h.push("+y", (0, 1, 0), 2.5)
    h.push("-y", (0, -1, 0), 2.5)
    # The headboard: a block behind the mattress, then up and down from it.
    h.grow("+y", (0, 3.5, 0), 0.5)
    h.grow("+z", (0, 3.75, 1), 2)
    h.grow("-z", (0, 3.75, -1), 0.5)
    # The footboard.
    h.grow("-y", (0, -3.5, 0), 0.5)
    h.grow("+z", (0, -3.75, 1), 0.5)
    h.grow("-z", (0, -3.75, -1), 0.5)


@build("l-desk")
def l_desk(h):
    # The pedestal reaches the floor.
    h.push("-z", (0, 0, -1), 1.5)
    # The top, in two blocks, so that the second one has a side face as wide as the return.
    h.grow("+z", (0, 0, 1), 0.5)
    h.grow("+x", (1, 0, 1.25), 3)
    h.grow("+x", (4, 0, 1.25), 2)
    h.grow("-y", (5, -1, 1.25), 5)
    # The panel under the end of the return.
    h.patch("cut", 0.25, 1.0, "-z", (5, -3.5, 1), (5, -5.4, 0))
    h.push("-z", (5, -5.4, 0), 2.5)
    h.push("+y", (5, -4.75, -1), -0.75)
    # The leg under the back corner.
    h.patch("corner", 0.25, 1.0, "-z", (5, 0, 1), (5.75, 0.75, 0))
    h.push("-z", (5.75, 0.75, 0), 2.5)


@build("fountain")
def fountain(h):
    # The floor of the basin: one wide flat block.
    for side, at in (("+x", (1, 0, 0)), ("-x", (-1, 0, 0)), ("+y", (0, 1, 0)), ("-y", (0, -1, 0))):
        h.push(side, at, 2.5)
    h.push("+z", (0, 0, 1), -2)
    h.push("-z", (0, 0, -1), 0.5)
    # The rim is four walls, each out from a side of the floor and then up. They do not meet at the corners.
    for side, at in (("+x", (3.5, 0, -1.25)), ("-x", (-3.5, 0, -1.25)), ("+y", (0, 3.5, -1.25)), ("-y", (0, -3.5, -1.25))):
        h.grow(side, at, 0.5)
    for x, y in ((3.75, 0), (-3.75, 0), (0, 3.75), (0, -3.75)):
        h.grow("+z", (x, y, -1), 0.75)
    # The column. The inset leaves it too wide, so each side is slid in to the cube's width.
    h.do("inset0.4+extrude", 1.0, "+z", (0, 0, -1))
    for side, at in (("+x", (1.5, 0, -0.5)), ("-x", (-1.5, 0, -0.5)), ("+y", (0, 1.5, -0.5)), ("-y", (0, -1.5, -0.5))):
        h.push(side, at, -0.5)
    h.push("+z", (0, 0, 0), 1)
    # The thin column and the spout. The upper basin is left out: no move widens a face.
    h.do("inset0.2+extrude", 1.0, "+z", (0, 0, 1))
    h.push("+z", (0, 0, 2), 0.5)
    h.do("inset0.4+extrude", 1.0, "+z", (0, 0, 2.5))
    h.push("+z", (0, 0, 3.5), 0.5)


@build("porch-swing")
def porch_swing(h):
    # Half of the seat.
    h.push("+x", (1, 0, 0), -1)
    h.push("-x", (-1, 0, 0), 1.5)
    # The chain. The inset leaves it thick and in the middle, so its sides are slid thin and out toward the end of the seat.
    h.do("inset0.4+extrude", 1.0, "+z", (-1.25, 0, 1))
    h.push("-x", (-1.8, 0, 1.5), 0.5)
    h.push("+x", (-0.7, 0, 1.5), -1)
    h.push("+y", (-2, 0.4, 1.5), -0.25)
    h.push("-y", (-2, -0.4, 1.5), -0.25)
    h.push("+z", (-2, 0, 2), 2.5)
    # The beam runs out from the top of the chain, and the post hangs from its end block.
    h.grow("+z", (-2, 0, 4.5), 0.5)
    h.grow("-x", (-2.3, 0, 4.75), 1.25)
    h.grow("-x", (-3.55, 0, 4.75), 0.5)
    h.grow("-z", (-3.8, 0, 4.5), 8.5)
    h.do("mirror", 0, "+x", (0, None, 0))
    # The two halves of the beam look at each other across the gap, and a bridge joins them.
    h.do("bridge", 0, "+x", (-1.7, 0, 4.75))


def kinds(moves):
    """Count the moves by kind."""
    count = {}
    for m in moves:
        op = m["op"]
        kind = "cut strip" if op.startswith("cut") else "corner patch" if op.startswith("corner") else "inset+" + op.split("+")[1] if "+" in op else op
        count[kind] = count.get(kind, 0) + 1
    return count


def run():
    import torch
    from furniture import FURNITURE, solid
    from things import TAG, closeness, pack_any, prepare, replay, surface
    clock = time.perf_counter()
    modeler.use_set("cedar")
    modeler.use_points(TAG)
    hands = {}
    for name, f in BUILDS.items():
        hands[name] = Hand()
        f(hands[name])
    # Every target is prepared in furniture.py's order, as cedar_close.py does. The points on a
    # target come from one stream of random numbers, so this gives each piece the same points.
    names = list(FURNITURE)
    targets = [surface(solid(FURNITURE[n])) for n in names]
    _, frames, points, size, ends = prepare(targets)
    cedar, birch = json.load(open("data/furniture-close-cedar.json")), json.load(open("data/furniture-close.json"))

    def gap(moves, i):
        mean, high = closeness(pack_any([replay(moves)]), [t[i:i + 1] for t in ends], points[i:i + 1])
        return mean.item() / frames[i][1], high.item() / frames[i][1]

    results = {}
    for name, hand in hands.items():
        i = names.index(name)
        # The search's own build is measured again here. A match shows this file measures as cedar_close.py does.
        search = min((cedar[name][k] for k in ("model", "closeness")), key=lambda r: r["gap_mean"])
        assert abs(gap(search["moves"], i)[0] - search["gap_mean"]) < 1e-5, name
        mean, high = gap(hand.moves, i)
        results[name] = {"moves": hand.moves, "move_count": len(hand.moves), "faces": len(faces(hand.mesh)), "kinds": kinds(hand.moves),
                         "gap_mean": mean, "gap_max": high, "cedar_search": search["gap_mean"],
                         "birch_search": min(birch[name][k]["gap_mean"] for k in ("model", "closeness")), "cube": cedar[name]["cube"]}
        print(f"{name:14s} moves {len(hand.moves):3d}  faces {len(faces(hand.mesh)):2d}  hand {mean:.4f}  cedar {search['gap_mean']:.4f}  "
              f"birch {results[name]['birch_search']:.4f}  cube {cedar[name]['cube']:.4f}  {kinds(hand.moves)}")
    json.dump(results, open("data/hand-builds.json", "w"), indent=1)
    print(f"TIME {time.perf_counter() - clock:.1f}s for {len(results)} pieces")

    if len(sys.argv) > 1:
        from builds import as_drawing
        from render import SIZE, camera, draw
        os.makedirs(sys.argv[1], exist_ok=True)
        for name in results:
            i = names.index(name)
            search = min((cedar[name][k] for k in ("model", "closeness")), key=lambda r: r["gap_mean"])
            meshes = [as_drawing(*targets[i]), as_drawing(*replay(search["moves"])), as_drawing(*replay(results[name]["moves"]))]
            # One scale and one center for the three, taken from the target, so they can be compared by eye.
            center = np.array(frames[i][0])
            for m in meshes:
                m["verts"] = (np.array(m["verts"]) - center).tolist()
            scale = (SIZE / 2 - 12) / (frames[i][1] / 2)
            for kind, m in zip(("target", "search", "hand"), meshes):
                with open(f"{sys.argv[1]}/{name}-{kind}.svg", "w") as f:
                    f.write(draw(m, -1, scale, camera(305, 25), line=None if kind == "target" else "#1b1e24"))


if __name__ == "__main__":
    run()
