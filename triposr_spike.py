"""Spike: how do TripoSR shapes relate to the shapes in round zero?

TripoSR is not part of this repo. Clone it next to this repo, give it a venv, and run this
script from the TripoSR folder with that venv, because it needs trimesh, scipy and Pillow:

    .venv/bin/python ../FromThinAir/triposr_spike.py examples   # compare TripoSR's meshes of its own example images
    .venv/bin/python ../FromThinAir/triposr_spike.py render     # draw six round zero shapes as input images
    .venv/bin/python ../FromThinAir/triposr_spike.py roundtrip  # compare TripoSR's meshes of those images
    .venv/bin/python ../FromThinAir/triposr_spike.py render _persp     # the same pictures through a perspective camera
    .venv/bin/python ../FromThinAir/triposr_spike.py roundtrip _persp  # compare TripoSR's meshes of those
    .venv/bin/python ../FromThinAir/triposr_spike.py changed    # compare TripoSR's meshes of changed images

Each compare step expects TripoSR's run.py to have written its meshes first. The journal
entries 0002-1, 0003-1 and 0003-2 give the full commands.
"""
import itertools
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evals  # noqa: E402
import render  # noqa: E402
import shard  # noqa: E402

NAMES = ["chair", "iso_house", "robot", "teapot", "hamburger", "poly_fox"]
POINTS = 400  # Points per shape while searching. The search is coarse, so few points are enough.
FINE = 4000  # Points per shape for every reported number.
# Two separate samples of one surface are never a gap of 0 apart. The floor is about 0.035 with
# 400 points and about 0.011 with 4,000, so reported numbers use the larger count.
CELL = 300
AZIMUTH, ELEVATION = 35, 20  # The camera for the input images and for the round trip pictures.
rng = np.random.default_rng(0)


def normalize(points, low, high):
    """Center on the bounding box and scale its diagonal to 1, so distances are fractions of size."""
    return (points - (low + high) / 2) / np.linalg.norm(high - low)


def gap(a, b):
    """The two-way average distance between two point sets."""
    from scipy.spatial import cKDTree
    return (cKDTree(a).query(b)[0].mean() + cKDTree(b).query(a)[0].mean()) / 2


def rotations():
    """The 24 turns that map the axes onto each other without mirroring."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            m[range(3), perm] = signs
            if np.linalg.det(m) > 0:
                out.append(m)
    return out


def box_points(extents, count):
    """Points spread evenly over the surface of a box centered on the origin."""
    points = (rng.random((count, 3)) - 0.5) * extents
    areas = np.array([extents[1] * extents[2], extents[0] * extents[2], extents[0] * extents[1]])
    axis = rng.choice(3, size=count, p=areas / areas.sum())
    points[range(count), axis] = rng.choice((-0.5, 0.5), size=count) * extents[axis]
    return points


def sample_with_normals(verts, faces, count):
    t = evals.triangles(verts, faces)
    cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    areas = np.linalg.norm(cross, axis=1)
    pick = rng.choice(len(t), size=count, p=areas / areas.sum())
    r1, r2 = np.sqrt(rng.random(count)), rng.random(count)
    w = np.stack([1 - r1, r1 * (1 - r2), r1 * r2], axis=1)
    return np.einsum("ij,ijk->ik", w, t[pick]), cross[pick] / areas[pick, None]


def splat(points, normals, azim=35, elev=25, z_up=False):
    """Draw shaded surface points with a depth sort. It is crude, but it needs no renderer."""
    from PIL import Image
    if z_up:
        # Match render.camera, which looks at a z-up shape from the given azimuth.
        view, right, up = (np.array(axis) for axis in render.camera(azim, elev))
        frame = np.stack([right, up, view])
    else:
        a, e = np.radians(azim), np.radians(elev)
        turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        tilt = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
        frame = tilt @ turn
    p, n = points @ frame.T, normals @ frame.T
    # The normal may point either way, because the stand-in marching cubes does not fix winding.
    shade = 60 + 180 * np.abs(n @ np.array([0.35, 0.5, 0.79]))
    xy = np.clip(((p[:, :2] * [1, -1] * 0.9 + 0.5) * CELL).astype(int), 0, CELL - 2)
    img = np.full((CELL, CELL), 244, np.uint8)
    # Each point covers four pixels. All of them are written in one pass, far points first, so a
    # near point always overwrites a far one.
    order = np.repeat(np.argsort(p[:, 2]), 4)
    dx, dy = np.tile([0, 1, 0, 1], len(p)), np.tile([0, 0, 1, 1], len(p))
    img[xy[order, 1] + dy, xy[order, 0] + dx] = shade[order]
    return Image.fromarray(img).convert("RGB")


def shoot(jobs, perspective=False):
    """Render meshes with Blender through one camera, and return the pictures.

    Each job is (verts, faces, width). The verts are centered and z-up, the faces are
    triangles, and the width is how much of the mesh's own units the picture spans. The
    camera is orthographic unless perspective is set.
    """
    from PIL import Image
    os.makedirs("roundtrip/render", exist_ok=True)
    packed = {}
    for i, (verts, faces, width) in enumerate(jobs):
        packed.update({f"verts_{i}": verts, f"faces_{i}": faces, f"scale_{i}": width})
    np.savez("roundtrip/render/jobs.npz", **packed)
    t0 = time.perf_counter()
    subprocess.run(["blender", "-b", "--factory-startup", "--python", os.path.join(HERE, "blender_render.py"), "--",
                    "roundtrip/render/jobs.npz", os.path.abspath("roundtrip/render"), str(AZIMUTH), str(ELEVATION)]
                   + ["perspective"] * perspective, check=True, capture_output=True)
    print(f"Blender rendered {len(jobs)} meshes in {time.perf_counter() - t0:.1f} s")
    return [Image.open(f"roundtrip/render/{i}.png").convert("RGBA" if perspective else "RGB") for i in range(len(jobs))]


def shape_job(step):
    """A round zero shape as a render job, framed the way render_inputs frames its picture."""
    v = np.array(step["verts"])
    verts = normalize(v, v.min(0), v.max(0))
    faces = np.array([(f[0], f[k], f[k + 1]) for f in step["faces"] for k in range(1, len(f) - 1)])
    _, right, up = render.camera(AZIMUTH, ELEVATION)
    width = max(np.abs(verts @ np.array(right)).max(), np.abs(verts @ np.array(up)).max()) / 0.42
    return verts, faces, width


def mesh_job(mesh, place, width):
    """A TripoSR mesh as a render job, moved into our frame."""
    return place(normalize(np.asarray(mesh.vertices), *mesh.bounds)), np.asarray(mesh.faces), width


def load_mesh(path, count=120000):
    """Read a TripoSR mesh and return surface points, their normals, and the mesh."""
    import trimesh
    mesh = trimesh.load(path, force="mesh", process=False)
    points, face = trimesh.sample.sample_surface(mesh, count, seed=0)
    return normalize(np.asarray(points), *mesh.bounds), mesh.face_normals[face], mesh


def load_round_zero():
    """Return the traces and the index of one trace for each different surface."""
    traces = shard.load(os.path.join(HERE, "data/round0.npz"))
    surface = np.load(os.path.join(HERE, "data/round0-surface.npy"))
    return traces, np.unique(surface, return_index=True)[1]


def final_points(trace, count):
    step = trace["steps"][-1]
    v = np.array(step["verts"])
    return normalize(evals.sample_points(v, step["faces"], count, rng), v.min(0), v.max(0))


def finest(target, traces, candidates):
    """Measure a few candidate traces again with many points, and return the smallest gap and its trace."""
    return min((gap(target, final_points(traces[i], FINE)), i) for i in candidates)


def describe(trace):
    return " ".join(f"{m['op']}:{m['face']}:{m['amount']}" for m in trace["moves"]) or "plain cube"


def sheet(titles, rows):
    from PIL import Image, ImageDraw
    out = Image.new("RGB", (CELL * len(titles), CELL * len(rows) + 30), "white")
    draw = ImageDraw.Draw(out)
    for x, title in enumerate(titles):
        draw.text((x * CELL + 8, 8), title, fill="black")
    for y, row in enumerate(rows):
        for x, cell in enumerate(row):
            out.paste(cell.resize((CELL, CELL)), (x * CELL, 30 + y * CELL))
    return out


def examples():
    """Find the nearest round zero shape to each TripoSR mesh of its own example images."""
    from PIL import Image
    from scipy.spatial import cKDTree
    start = time.perf_counter()
    traces, first = load_round_zero()
    zero = np.array([final_points(traces[i], POINTS) for i in first])
    trees = [cKDTree(z) for z in zero]
    print(f"round zero: {len(zero)} surfaces loaded in {time.perf_counter() - start:.1f} s")

    def nearest(target, skip=-1):
        there = np.array([tree.query(target)[0].mean() for tree in trees])
        back = cKDTree(target).query(zero.reshape(-1, 3))[0].reshape(len(zero), POINTS).mean(1)
        both = (there + back) / 2
        if skip >= 0:
            both[skip] = np.inf
        return both

    # Two yardsticks: the floor of the measure, and how far apart round zero shapes are from each other.
    probe = rng.choice(len(zero), 50, replace=False)
    floor = [gap(final_points(traces[first[i]], FINE), final_points(traces[first[i]], FINE)) for i in probe]
    among = [finest(final_points(traces[first[i]], FINE), traces, first[np.argsort(nearest(zero[i], skip=i))[:10]])[0]
             for i in probe]
    print(f"floor, two samples of one shape: median {np.median(floor):.4f}")
    print(f"round zero shape to its nearest other round zero shape: median {np.median(among):.4f}")

    rows = []
    print(f"{'target':10} {'verts':>7} {'tris':>7} {'sealed':>6} {'parts':>5} {'to box':>7} {'to best':>7}  best trace")
    for row, name in enumerate(NAMES):
        t0 = time.perf_counter()
        pts, normals, mesh = load_mesh(f"output/{row}/mesh.obj")
        target = pts[:POINTS]
        low, high = mesh.bounds
        to_box = gap(box_points((high - low) / np.linalg.norm(high - low), FINE), pts[:FINE])
        coarse, r = min(((nearest(target @ r.T), r) for r in rotations()), key=lambda found: found[0].min())
        best, index = finest(pts[:FINE] @ r.T, traces, first[np.argsort(coarse)[:10]])
        trace = traces[index]
        step = trace["steps"][-1]
        v = np.array(step["verts"])
        zp, zn = sample_with_normals(v, step["faces"], 60000)
        zp = normalize(zp, v.min(0), v.max(0)) @ r  # Turn the match into the target's frame.
        rows.append([
            Image.open(f"output/{row}/input.png").convert("RGB"),
            splat(pts, normals), splat(pts, normals, azim=215), splat(zp, zn @ r),
        ])
        parts = len(mesh.split(only_watertight=False))
        print(f"{name:10} {len(mesh.vertices):7d} {len(mesh.faces):7d} {str(mesh.is_watertight):>6} {parts:5d} "
              f"{to_box:7.4f} {best:7.4f}  trace {index}: {describe(trace)}  ({time.perf_counter() - t0:.1f} s)")
    titles = ["input image", "TripoSR mesh", "TripoSR mesh, other side", "nearest round zero shape"]
    sheet(titles, rows).save("spike.png")
    print(f"total {time.perf_counter() - start:.1f} s, wrote spike.png")


def picked(traces):
    """Six clean traces: the first with an extrude for each length from 1 to 5, and one more of length 5."""
    clean = np.load(os.path.join(HERE, "data/round0-evals.npz"))["clean"]
    out = []
    for length in (1, 2, 3, 4, 5, 5):
        for i, trace in enumerate(traces):
            ops = [m["op"] for m in trace["moves"]]
            if clean[i] and len(ops) == length and "extrude" in ops and i not in out:
                out.append(i)
                break
    return out


def render_inputs_perspective():
    """Render the picked shapes through the perspective camera TripoSR assumes.

    TripoSR's own code looks at its results with a 40 degree field of view from a distance of
    1.9. An orthographic picture has no perspective at all, and TripoSR read it as a wedge.
    The picture is framed the way TripoSR frames its inputs: the shape fills 85% of a mid gray square.
    """
    from PIL import Image
    start = time.perf_counter()
    traces, _ = load_round_zero()
    os.makedirs("roundtrip/in_persp", exist_ok=True)
    chosen = picked(traces)
    for n, shot in enumerate(shoot([shape_job(traces[i]["steps"][-1]) for i in chosen], perspective=True)):
        shot = shot.crop(shot.getchannel("A").getbbox())
        side = int(max(shot.size) / 0.85)
        paper = Image.new("RGBA", (side, side), (127, 127, 127, 255))
        paper.alpha_composite(shot, ((side - shot.width) // 2, (side - shot.height) // 2))
        paper.convert("RGB").resize((512, 512), Image.LANCZOS).save(f"roundtrip/in_persp/{n}.png")
        print(n, "trace", chosen[n], describe(traces[chosen[n]]))
    print(f"wrote roundtrip/in_persp in {time.perf_counter() - start:.1f} s")


def render_inputs():
    """Draw the picked shapes the way TripoSR wants them: centered, on mid gray, filling most of the frame."""
    if SET == "_persp":
        return render_inputs_perspective()
    start = time.perf_counter()
    traces, _ = load_round_zero()
    os.makedirs("roundtrip/in", exist_ok=True)
    cam = render.camera(AZIMUTH, ELEVATION)
    for n, i in enumerate(picked(traces)):
        step = traces[i]["steps"][-1]
        v = np.array(step["verts"])
        v = v - (v.min(0) + v.max(0)) / 2
        reach = max(np.abs(v @ np.array(cam[1])).max(), np.abs(v @ np.array(cam[2])).max())
        svg = render.draw({"verts": v.tolist(), "faces": step["faces"]}, -1, 0.42 * render.SIZE / reach, cam,
                          line="#8f98a8", paper="#7f7f7f")
        with open(f"roundtrip/in/{n}.svg", "w") as f:
            f.write(svg)
        subprocess.run(["rsvg-convert", "-w", "512", f"roundtrip/in/{n}.svg", "-o", f"roundtrip/in/{n}.png"], check=True)
        print(n, "trace", i, describe(traces[i]))
    print(f"wrote roundtrip/in in {time.perf_counter() - start:.1f} s")


def shared_turn(pairs):
    """Find the one turn that takes TripoSR's frame to ours, using several shapes at once.

    TripoSR returns every mesh in a frame fixed to the camera of its input picture, and all of
    our pictures use one camera. One turn therefore fits them all. Fitting each mesh by itself
    is not safe, because a near-cube fits almost as well when it is turned onto another side.
    """
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    pairs = [(a[:POINTS], b[:POINTS]) for a, b in pairs]
    trees = [(cKDTree(a), cKDTree(b)) for a, b in pairs]
    turns = np.concatenate([np.array(rotations()), Rotation.random(12000, random_state=0).as_matrix()])
    # With a pure turn, the gap from a to the turned b equals the gap from the un-turned a to b.
    coarse = [sum(ta.query(b @ r.T)[0].mean() + tb.query(a @ r)[0].mean() for (a, b), (ta, tb) in zip(pairs, trees))
              for r in turns]

    def total(x, r):
        turn = Rotation.from_rotvec(x).as_matrix() @ r
        return sum(gap(a, b @ turn.T) for a, b in pairs)

    best = (np.inf, None)
    for index in np.argsort(coarse)[:5]:
        found = minimize(total, np.zeros(3), args=(turns[index],), method="Nelder-Mead",
                         options={"maxiter": 300, "xatol": 1e-4, "fatol": 1e-6})
        if found.fun < best[0]:
            best = (found.fun, Rotation.from_rotvec(found.x).as_matrix() @ turns[index])
    return best[1]


def fit(source, target, turn):
    """Apply the shared turn, then scale and shift the target to lie on the source as closely as possible."""
    from scipy.optimize import minimize
    a, b = source[:POINTS], target[:POINTS] @ turn.T
    found = minimize(lambda x: gap(a, b * np.exp(x[0]) + x[1:]), np.zeros(4), method="Nelder-Mead",
                     options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-6})
    return lambda points, turned_only=False: points @ turn.T if turned_only else (points @ turn.T) * np.exp(found.x[0]) + found.x[1:]


def roundtrip():
    """Measure how close TripoSR's mesh of a rendered round zero shape comes to that shape."""
    from PIL import Image
    start = time.perf_counter()
    traces, first = load_round_zero()
    surface = np.load(os.path.join(HERE, "data/round0-surface.npy"))
    zero = np.array([final_points(traces[i], POINTS) for i in first])
    jobs, loaded = [], []
    for n, i in enumerate(picked(traces)):
        step = traces[i]["steps"][-1]
        v = np.array(step["verts"])
        sp, sn = sample_with_normals(v, step["faces"], 60000)
        loaded.append((normalize(sp, v.min(0), v.max(0)), sn, *load_mesh(f"roundtrip/out{SET}/{n}/mesh.obj")))
    turn = shared_turn([(sp, pts) for sp, _, pts, _, _ in loaded])
    np.save(f"roundtrip/turn{SET}.npy", turn)
    print(f"shared turn found in {time.perf_counter() - start:.1f} s")
    print(f"{'trace':>6} {'moves':>5} {'tris':>7} {'sealed':>6} {'parts':>5} {'floor':>7} {'fitted':>7} {'neighbor':>8}")
    for n, i in enumerate(picked(traces)):
        t0 = time.perf_counter()
        sp, sn, pts, normals, mesh = loaded[n]
        place = fit(sp, pts, turn)
        moved = place(pts)
        fitted = gap(sp[:FINE], moved[:FINE])
        floor = gap(sp[:FINE], sp[FINE:2 * FINE])
        # The nearest round zero shape with a different surface, for scale.
        coarse = np.array([gap(sp[:POINTS], z) for z in zero])
        coarse[surface[first] == surface[i]] = np.inf
        neighbor = finest(sp[:FINE], traces, first[np.argsort(coarse)[:10]])[0]
        original = shape_job(traces[i]["steps"][-1])
        jobs += [mesh_job(mesh, place, original[2]), original]
        parts = len(mesh.split(only_watertight=False))
        print(f"{i:6d} {len(traces[i]['moves']):5d} {len(mesh.faces):7d} {str(mesh.is_watertight):>6} {parts:5d} "
              f"{floor:7.4f} {fitted:7.4f} {neighbor:8.4f}  {describe(traces[i])}  ({time.perf_counter() - t0:.1f} s)")
    shots = shoot(jobs)
    rows = [[Image.open(f"roundtrip/in{SET}/{n}.png").convert("RGB"), shots[2 * n + 1], shots[2 * n]] for n in range(len(loaded))]
    sheet(["image given to TripoSR", "our original shape", "TripoSR mesh, same direction"], rows).save(f"roundtrip{SET}.png")
    print(f"total {time.perf_counter() - start:.1f} s, wrote roundtrip{SET}.png")


def changed():
    """Measure TripoSR's meshes of pictures that Stable Diffusion changed first.

    The gap is to the round zero shape the picture started from, after lining up. A larger
    gap means the target moved further from the shape we already have.
    """
    from PIL import Image
    start = time.perf_counter()
    traces, _ = load_round_zero()
    strengths = sorted(os.listdir("roundtrip/sd"))
    turn = np.load("roundtrip/turn.npy")  # Found by the roundtrip command from the unchanged pictures.
    rows, jobs = [], []
    print(f"{'trace':>6} {'strength':>8} {'tris':>7} {'sealed':>6} {'parts':>5} {'gap':>7}")
    for n, i in enumerate(picked(traces)):
        step = traces[i]["steps"][-1]
        v = np.array(step["verts"])
        sp = normalize(evals.sample_points(v, step["faces"], 2 * FINE, rng), v.min(0), v.max(0))
        row = [Image.open(f"roundtrip/in/{n}.png").convert("RGB")]
        for strength in strengths:
            pts, normals, mesh = load_mesh(f"roundtrip/sdout/{strength}/{n}/mesh.obj")
            place = fit(sp, pts, turn)
            moved = place(pts)
            row += [Image.open(f"roundtrip/sd/{strength}/{n}.png").convert("RGB"), None]
            jobs.append(mesh_job(mesh, place, shape_job(step)[2]))
            parts = len(mesh.split(only_watertight=False))
            print(f"{i:6d} {strength:>8} {len(mesh.faces):7d} {str(mesh.is_watertight):>6} {parts:5d} "
                  f"{gap(sp[:FINE], moved[:FINE]):7.4f}")
        rows.append(row)
    shots = iter(shoot(jobs))
    rows = [[cell or next(shots) for cell in row] for row in rows]
    titles = ["picture of our shape"]
    for strength in strengths:
        titles += [f"changed, strength {strength}", "TripoSR mesh of it, same camera"]
    sheet(titles, rows).save("changed.png")
    print(f"total {time.perf_counter() - start:.1f} s, wrote changed.png")


SET = sys.argv[2] if len(sys.argv) > 2 else ""  # "" for the orthographic pictures, "_persp" for perspective.

if __name__ == "__main__":
    {"examples": examples, "render": render_inputs, "roundtrip": roundtrip, "changed": changed}[sys.argv[1]]()
