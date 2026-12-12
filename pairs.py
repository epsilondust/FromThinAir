"""List the training pairs in a shard. A pair is two steps of one trace: a current mesh and an end mesh.

    python pairs.py data/round0.npz data/round0-surface.npy

That command writes data/round0-pairs.npz. It needs NumPy and nothing else.

The answer to a pair is the next move, the one the trace made at the current step. When the
current step is the end step, the answer is "done".

The arrays in the pairs file, one entry per pair:

    trace    the trace the pair comes from
    current  the step of the current mesh, as an index into the steps of the shard
    end      the step of the end mesh
    move     the answer, as an index into the moves of the shard, or -1 for "done"
    test     True when the pair is held out for testing
"""

import sys
import time

import numpy as np

import os

from evals import distance_to_surface, step_mesh, triangles, volume

TEST_SHARE = 10  # One surface group in ten is held out.


def changes_shape(before, after, eps=1e-5):
    """Say whether a move changed the surface. An inset on a flat face adds faces and leaves the surface as it was."""
    # A move that changes the surface puts a vertex off the other surface, or the middle of a
    # triangle. The vertices are enough for most moves, where sampled points could miss a small face.
    # A bridge needs the middles. It adds no vertex and only removes two faces, and the middles
    # of those faces are left over the hole. A middle lies on its own triangle, so a surface
    # that did not change still passes.
    tris_before, tris_after = triangles(*before), triangles(*after)
    return bool(
        distance_to_surface(np.concatenate([after[0], tris_after.mean(axis=1)]), tris_before).max() > eps
        or distance_to_surface(np.concatenate([before[0], tris_before.mean(axis=1)]), tris_after).max() > eps
    )


def surface_groups(d):
    """Give every trace a group number. Traces whose end meshes have the same surface share a group."""
    # shortcut: a surface is told by its volume, its area and the sides of its bounding box, rounded.
    # Two different surfaces can share a group, which only moves both to the same side of the split.
    # Compare the surfaces themselves if the groups are ever counted as distinct shapes.
    corner_start = np.concatenate([[0], np.cumsum(d["face_sizes"], dtype=np.int64)])
    keys = {}
    groups = []
    for t in range(len(d["trace_step_start"]) - 1):
        verts, quads = step_mesh(d, corner_start, int(d["trace_step_start"][t + 1]) - 1)
        tris = triangles(verts, quads)
        area = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum() / 2
        key = tuple(np.round([volume(verts, quads), area, *sorted(verts.max(axis=0) - verts.min(axis=0))], 3))
        groups.append(keys.setdefault(key, len(keys)))
    return np.array(groups)


def build(d, surface):
    corner_start = np.concatenate([[0], np.cumsum(d["face_sizes"], dtype=np.int64)])
    rows, dropped, by_op = [], 0, {}
    names = [str(name) for name in d["op_names"]]
    for t in range(len(d["trace_step_start"]) - 1):
        s0, m0 = int(d["trace_step_start"][t]), int(d["trace_move_start"][t])
        n = int(d["trace_move_start"][t + 1]) - m0
        meshes = [step_mesh(d, corner_start, s0 + k) for k in range(n + 1)]
        changed = [changes_shape(meshes[k], meshes[k + 1]) for k in range(n)]
        for k in range(n):
            key = (names[d["move_op"][m0 + k]], changed[k])
            by_op[key] = by_op.get(key, 0) + 1
        # Every surface made from the same final shape goes to the same side of the split.
        test = int(surface[t]) % TEST_SHARE == 0
        for i in range(n + 1):
            rows.append((t, s0 + i, s0 + i, -1, test))
            for j in range(i + 1, n + 1):
                # The end mesh is given as a shape only. When the last move before it changed
                # no shape, the pair looks the same as the one that ends a step earlier.
                if changed[j - 1]:
                    rows.append((t, s0 + i, s0 + j, m0 + i, test))
                else:
                    dropped += 1
    trace, current, end, move, test = map(np.array, zip(*rows))
    return dict(trace=trace, current=current, end=end, move=move, test=test), dropped, by_op


def self_check(d, surface, pairs, dropped):
    n = np.diff(d["trace_move_start"])
    moving = pairs["move"] >= 0
    assert moving.sum() + dropped == (n * (n + 1) // 2).sum()
    assert (~moving).sum() == len(d["step_face_start"]) - 1
    assert (pairs["current"][moving] < pairs["end"][moving]).all()
    assert (pairs["move"][moving] - d["trace_move_start"][pairs["trace"][moving]]
            == pairs["current"][moving] - d["trace_step_start"][pairs["trace"][moving]]).all()
    # No surface group sits on both sides of the split.
    groups = surface[pairs["trace"]]
    assert not set(groups[pairs["test"]]) & set(groups[~pairs["test"]])
    # A cube against itself is no change, and a cube with its top raised is a change.
    cube_verts = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    cube_faces = [np.array(f) for f in ([0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3])]
    raised = cube_verts + np.where(cube_verts[:, 2:] > 0, [0, 0, 0.25], 0)
    assert not changes_shape((cube_verts, cube_faces), (cube_verts, cube_faces))
    assert changes_shape((cube_verts, cube_faces), (raised, cube_faces))


if __name__ == "__main__":
    d = dict(np.load(sys.argv[1]))
    # A shard with no surface file yet gets one.
    if not os.path.exists(sys.argv[2]):
        np.save(sys.argv[2], surface_groups(d))
    surface = np.load(sys.argv[2])
    clock = time.perf_counter()
    pairs, dropped, by_op = build(d, surface)
    seconds = time.perf_counter() - clock
    self_check(d, surface, pairs, dropped)

    moving = pairs["move"] >= 0
    apart = (pairs["end"] - pairs["current"])[moving]
    print(f"traces {len(d['trace_move_start']) - 1}, self-check passed")
    print(f"pairs with a move {moving.sum()}, dropped for ending on a move that changes no shape {dropped}")
    print("moves that change the shape:", {op: n for (op, moved), n in sorted(by_op.items()) if moved})
    print("moves that change no shape:", {op: n for (op, moved), n in sorted(by_op.items()) if not moved})
    print(f"pairs that answer done {(~moving).sum()}")
    print("pairs by moves apart:", {int(k): int((apart == k).sum()) for k in np.unique(apart)})
    print(f"train {(~pairs['test']).sum()}, test {pairs['test'].sum()}")
    print(f"test traces {len(np.unique(pairs['trace'][pairs['test']]))}, test surface groups {len(np.unique(surface[pairs['trace'][pairs['test']]]))}")
    print(f"TIME pairs {seconds:.2f}s")
    np.savez_compressed(sys.argv[1].replace(".npz", "-pairs.npz"), **pairs)
