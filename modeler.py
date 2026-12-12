"""Train the first modeler: a small network that looks at a current mesh and an end shape, and picks the next move.

    python modeler.py data/round0.npz --input points
    python modeler.py data/round0.npz --input distance
    python modeler.py data/round0.npz --input distance --answers

It needs NumPy and PyTorch. It reads the pairs written by pairs.py, and it writes its results
next to the shard as round0-modeler-points.json and round0-modeler-points.npz, and its weights
as round0-modeler-points.pt.

The output is one score for each face and move choice, plus one score for "done". A mesh has
at most 46 faces and a face has 21 move choices, so there are 46 * 21 + 1 = 967 scores.
On a Cedar shard, which this file tells from the moves in it, a mesh has at most 64 faces and a
face has 71 choices, so there are 64 * 71 + 1 = 4545 scores.

The current mesh enters as one token per face: its center, normal, area and four corners.
The end shape enters as 256 points sampled on its surface, with no faces. Each shape is
centered and scaled to a bounding box diagonal of 1 on its own.

--input points     the face tokens attend to the end points through a small encoder
--input distance   no encoder. Each face gets two numbers about the end point nearest its center.
--answers          count every move listed by answers.py as correct, and not only the trace's own move.
                   The files it writes get "-any" added to their names.
--found            train on the builds that found.py searched out. Where a build took the place of a
                   trace, the pairs of that trace are left out. The files get "-found" added.
--dim 216          a width other than 96 is added to the names too, as "-dim216".
--rich             with --input distance, each face learns more about the end shape: the same two
                   numbers for each of its four corners, and where the 8 end points nearest its
                   center lie. The files get "-rich" added.
--frame            show the current mesh in the frame of the end shape, placed and sized as it sits
                   inside it, and not centered and scaled on its own. The files get "-frame" added.
--grid             with --rich, each face is tested against the end shape at 25 places spread evenly
                   over it, and not only at its center and corners. The pattern shows whether the
                   face lies under one feature of the end shape or cuts across one. The files get
                   "-grid" added.
--points 1024      sample that many points on the end shape, and not 256. The files get "-points1024" added.
"""

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from evals import sample_points, step_mesh
from moves import CEDAR_FACES, CEDAR_OPS

POINTS = 256
# The same table as AMOUNTS in executor.py, which cannot be imported outside Blender.
AMOUNTS = {"extrude": [0.25, 0.5, 1.0], "slide": [-0.5, -0.25, 0.25, 0.5]}
AMOUNTS.update({f"inset{inset}+{op}": AMOUNTS[op] for inset in (0.2, 0.4) for op in ("extrude", "slide")})
BIRCH_CHOICES = [(op, amount) for op in sorted(AMOUNTS) for amount in AMOUNTS[op]]
# Cedar keeps Birch's 21 choices first and adds its own 50 after them. A strip and a corner patch
# have the 3 extrude amounts, and a mirror and a bridge have one choice, with 0 for the amount.
CEDAR_CHOICES = BIRCH_CHOICES + [(op, amount) for op in CEDAR_OPS for amount in ([0.0] if op in ("mirror", "bridge") else AMOUNTS["extrude"])]
# Each set is the most faces a mesh can have, and the choices per face.
SETS = {"birch": (46, BIRCH_CHOICES), "cedar": (CEDAR_FACES, CEDAR_CHOICES)}
SET = "birch"
MAX_FACES, CHOICES = SETS[SET]
DONE = MAX_FACES * len(CHOICES)


def use_set(name):
    """Pick the move set that the model and load work with. Birch is the default.

    A file that imported MAX_FACES or CHOICES by name keeps Birch's. gpu.py does that, and it
    stays on Birch. A file that works on Cedar reads them as modeler.MAX_FACES and so on.
    """
    global SET, MAX_FACES, CHOICES, DONE
    SET = name
    MAX_FACES, CHOICES = SETS[name]
    DONE = MAX_FACES * len(CHOICES)


def set_of(op_names):
    """Name the set of a shard from the moves in it. Any of Cedar's own moves makes it a Cedar shard."""
    return "cedar" if any(str(name) in CEDAR_OPS for name in op_names) else "birch"

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def use_points(tag):
    """Set the number of end points from the name of a set of weights, such as "-rich-points1024"."""
    global POINTS
    if "-points" in tag:
        POINTS = int(tag.split("-points")[1].split("-")[0])


def frame_of(verts):
    """Return the center and the size of a mesh: the middle and the diagonal of its bounding box."""
    low, high = verts.min(axis=0), verts.max(axis=0)
    return (low + high) / 2, np.linalg.norm(high - low)


def step_features(verts, faces, rng, frame=None):
    """Return the face tokens and the surface points of one mesh, in its own centered and scaled frame.

    With a frame, which is the center and size of another mesh, that frame is used in place of its own.
    """
    center, size = frame or frame_of(verts)
    verts = (verts - center) / size
    quads = verts[np.array(faces)]
    # Half the cross product of the two diagonals is the area of a quad, pointing along its normal.
    across = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1]) / 2
    area = np.linalg.norm(across, axis=1, keepdims=True)
    # A face squeezed to a line has no area. Its normal is left at zero.
    tokens = np.concatenate([quads.mean(axis=1), across / np.maximum(area, 1e-12), area, quads.reshape(len(faces), 12)], axis=1)
    # A caller that wants only the face tokens passes no rng, and the surface points are not sampled.
    return tokens, sample_points(verts, faces, POINTS, rng) if rng is not None else None


def reframe(tokens, ratio, shift):
    """Move face tokens to another frame. The places are scaled and shifted, and the areas are scaled twice."""
    ratio, shift = ratio[:, None, None], shift[:, None]
    corners = tokens[..., 7:19].unflatten(-1, (4, 3)) * ratio[..., None] + shift[:, :, None]
    return torch.cat([tokens[..., :3] * ratio + shift, tokens[..., 3:6], tokens[..., 6:7] * ratio ** 2, corners.flatten(-2)], -1)


def load(shard_path, answers=False, found=False, frame=False):
    """Return the features of every step and the pairs, as arrays."""
    d = dict(np.load(shard_path))
    pairs = dict(np.load(shard_path.replace(".npz", "-pairs.npz")))
    corner_start = np.concatenate([[0], np.cumsum(d["face_sizes"], dtype=np.int64)])
    steps = len(d["step_face_start"]) - 1
    tokens = np.zeros((steps, MAX_FACES, 19), np.float32)
    points = np.zeros((steps, POINTS, 3), np.float32)
    count = np.diff(d["step_face_start"])
    center, size = np.zeros((steps, 3), np.float32), np.zeros(steps, np.float32)
    # shortcut: the end points are sampled once, so a step always shows the same 256 points.
    # Sample fresh points each epoch if the model starts to memorize them.
    rng = np.random.default_rng(0)
    for s in range(steps):
        verts, quads = step_mesh(d, corner_start, s)
        tokens[s, :count[s]], points[s] = step_features(verts, quads, rng)
        center[s], size[s] = frame_of(verts)

    names = [str(name) for name in d["op_names"]]
    choice = np.array([CHOICES.index((names[op], float(amount))) for op, amount in zip(d["move_op"], d["move_amount"])])
    label = np.where(pairs["move"] >= 0, d["move_face"][pairs["move"]] * len(CHOICES) + choice[pairs["move"]], DONE)
    # One row of flags per pair: the answers that count as correct. Without answers.py that is the trace's move alone.
    correct = np.zeros((len(label), DONE + 1), bool)
    correct[np.arange(len(label)), label] = True
    if answers:
        sets = np.load(shard_path.replace(".npz", "-answers.npz"))
        moving, one_apart = pairs["move"] >= 0, pairs["end"] - pairs["current"] == 1
        correct[moving & one_apart] = sets["near"][pairs["move"][moving & one_apart]]
        correct[moving & ~one_apart] = sets["far"][pairs["move"][moving & ~one_apart]]
    if found:
        f = np.load(shard_path.replace(".npz", "-found.npz"))
        keep = ~np.isin(pairs["trace"], f["replaced"])
        assert not pairs["test"][~keep].any()  # Only training traces are ever replaced.
        pairs = {k: v[keep] for k, v in pairs.items()}
        n = len(f["label"])
        extra = np.zeros((n, DONE + 1), bool)
        extra[np.arange(n), f["label"]] = True
        # The meshes of the builds are added after the steps of the shard.
        pairs = dict(trace=np.concatenate([pairs["trace"], np.full(n, -1)]), move=np.concatenate([pairs["move"], np.full(n, -1)]),
                     current=np.concatenate([pairs["current"], f["current"] + steps]), end=np.concatenate([pairs["end"], f["end"] + steps]),
                     test=np.concatenate([pairs["test"], np.zeros(n, bool)]))
        label, correct = np.concatenate([label[keep], f["label"]]), np.concatenate([correct[keep], extra])
        tokens, points, count = np.concatenate([tokens, f["tokens"]]), np.concatenate([points, f["points"]]), np.concatenate([count, f["count"]])
    data = dict(tokens=tokens, points=points, count=count, label=label, correct=correct, **pairs)
    if frame:
        assert not found  # The builds of found.py are stored without their place in the trace.
        data.update(center=center, size=size)
    return data


def loss_of(scores, correct):
    """The model is charged for the share of its belief that sits outside the correct answers."""
    return -scores.log_softmax(-1).masked_fill(~correct, float("-inf")).logsumexp(-1).mean()


WAVES = 6
AROUND = 8  # The end points nearest a face center that --rich shows to the face.


SIDE = 5  # The places that --grid tests on a face form a 5 by 5 grid.


def grid_weights():
    """Return the share of each of the four corners in each place of the grid, from corner to corner."""
    v, u = torch.meshgrid(torch.linspace(0, 1, SIDE), torch.linspace(0, 1, SIDE), indexing="ij")
    return torch.stack([(1 - u) * (1 - v), u * (1 - v), u * v, (1 - u) * v], -1).flatten(0, 1)


class Waves(nn.Module):
    """Add sines and cosines of each coordinate at rising frequencies, so that nearby points can be told apart."""

    def forward(self, x):
        scaled = x[..., None] * (torch.pi * 2 ** torch.arange(WAVES, device=x.device))
        return torch.cat([x, scaled.sin().flatten(-2), scaled.cos().flatten(-2)], -1)


class Modeler(nn.Module):
    """One block of attention, run `passes` times with the same weights."""

    def __init__(self, encoder, dim=96, passes=8, heads=4, rich=False, grid=False):
        super().__init__()
        self.passes = passes
        self.rich = rich
        self.grid = grid
        if grid:
            self.register_buffer("spots", grid_weights(), persistent=False)
        self.face = nn.Linear(19 if encoder else 19 + 2 * (SIDE * SIDE if grid else 5) + 3 * AROUND if rich else 21, dim)
        self.done = nn.Parameter(torch.zeros(dim))
        self.point = nn.Sequential(Waves(), nn.Linear(3 + 6 * WAVES, dim), nn.GELU(), nn.Linear(dim, dim)) if encoder else None
        self.among = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.toward = nn.MultiheadAttention(dim, heads, batch_first=True) if encoder else None
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))
        self.move_out = nn.Linear(dim, len(CHOICES))
        self.done_out = nn.Linear(dim, 1)

    def forward(self, tokens, count, points):
        B = len(tokens)
        empty = torch.arange(MAX_FACES, device=tokens.device)[None] >= count[:, None]
        if self.point is None and self.rich:
            center, normal = tokens[..., :3], tokens[..., 3:6]
            # Five places on each face: its center and its four corners. For each one, the nearest
            # end point: how far it is, and how far along the normal of the face. With the grid
            # there are 25 places, and the one in the middle is the center.
            corners = tokens[..., 7:19].unflatten(-1, (4, 3))
            places = self.spots @ corners if self.grid else torch.cat([center[:, :, None], corners], 2)
            middle = SIDE * SIDE // 2 if self.grid else 0
            gaps = torch.cdist(places.flatten(1, 2), points).unflatten(1, (MAX_FACES, places.shape[2]))
            rows = torch.arange(B, device=tokens.device)[:, None, None]
            offset = points[rows, gaps.argmin(-1)] - places
            # The end points nearest the center, nearest first, as offsets from the center.
            around = points[rows, gaps[:, :, middle].topk(AROUND, largest=False).indices] - center[:, :, None]
            tokens = torch.cat([tokens, offset.norm(dim=-1), (offset * normal[:, :, None]).sum(-1), around.flatten(2)], -1)
            faces = self.face(tokens)
        elif self.point is None:
            # The end point nearest each face center: how far it is, and how far along the normal.
            center, normal = tokens[..., :3], tokens[..., 3:6]
            nearest = torch.cdist(center, points).argmin(-1)
            offset = torch.gather(points, 1, nearest[..., None].expand(-1, -1, 3)) - center
            tokens = torch.cat([tokens, offset.norm(dim=-1, keepdim=True), (offset * normal).sum(-1, keepdim=True)], -1)
            faces = self.face(tokens)
        else:
            end = self.point(points)
            # The face center goes through the same encoder as the end points, so a face and the
            # end points near it start out alike. Without this the faces never find the points.
            faces = self.face(tokens) + self.point(tokens[..., :3])
        z = torch.cat([self.done.expand(B, 1, -1), faces], 1)
        hidden = torch.cat([empty.new_zeros(B, 1), empty], 1)
        for _ in range(self.passes):
            h = self.norms[0](z)
            z = z + self.among(h, h, h, key_padding_mask=hidden, need_weights=False)[0]
            if self.point is not None:
                h = self.norms[1](z)
                z = z + self.toward(h, end, end, need_weights=False)[0]
            z = z + self.mlp(self.norms[2](z))
        scores = torch.cat([self.move_out(z[:, 1:]).flatten(1), self.done_out(z[:, 0])], 1)
        # A slot with no face in it is never a legal move.
        illegal = torch.cat([empty.repeat_interleave(len(CHOICES), 1), empty.new_zeros(B, 1)], 1)
        return scores.masked_fill(illegal, float("-inf"))


def batch(data, index):
    current, end = data["current"][index], data["end"][index]
    tokens = data["tokens"][current]
    if "size" in data:
        # Both steps of a pair sit in the space of their trace, so the current mesh can be shown
        # where it lies inside the end shape.
        tokens = reframe(tokens, data["size"][current] / data["size"][end], (data["center"][current] - data["center"][end]) / data["size"][end][:, None])
    return tokens, data["count"][current], data["points"][end]


@torch.no_grad()
def evaluate(model, data, index, size=2048):
    model.eval()
    size = 256 if model.grid else size  # The grid measures 25 places on every face against every end point.
    scores = torch.cat([model(*batch(data, index[i:i + size])) for i in range(0, len(index), size)])
    model.train()
    return scores


def self_check():
    cube_verts = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
    cube_faces = [np.array(f) for f in ([0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3])]
    tokens, points = step_features(cube_verts, cube_faces, np.random.default_rng(0))
    # A cube scaled to a diagonal of 1 has sides of 1/sqrt(3). Its normals point out from the center.
    assert np.allclose(tokens[:, 6], 1 / 3) and np.allclose(np.linalg.norm(tokens[:, 3:6], axis=1), 1)
    assert (np.einsum("ij,ij->i", tokens[:, :3], tokens[:, 3:6]) > 0).all()
    assert np.allclose(np.abs(points).max(axis=1), 0.5 / np.sqrt(3))
    # Tokens moved to another frame are the tokens made in that frame.
    there = (np.array([0.5, -1.0, 0.25]), 7.0)
    moved = reframe(torch.from_numpy(tokens)[None], torch.tensor([np.sqrt(12) / there[1]]), torch.from_numpy(-there[0] / there[1])[None])
    assert np.allclose(moved[0].numpy(), step_features(cube_verts, cube_faces, np.random.default_rng(0), there)[0])
    # The middle place of the grid is the center of the face, and the first place is its first corner.
    spots = grid_weights()
    assert torch.allclose(spots[SIDE * SIDE // 2], torch.full((4,), 0.25)) and torch.allclose(spots[0], torch.tensor([1.0, 0, 0, 0]))
    assert torch.allclose(spots.sum(-1), torch.ones(SIDE * SIDE))
    # The model is checked on both sets, and the set in use is put back after.
    assert len(BIRCH_CHOICES) == 21 and len(CEDAR_CHOICES) == 71 and len(set(CEDAR_CHOICES)) == 71
    was = SET
    for name in SETS:
        use_set(name)
        for encoder, rich, grid in ((True, False, False), (False, False, False), (False, True, False), (False, True, True)):
            model = Modeler(encoder, passes=2, rich=rich, grid=grid)
            scores = model(torch.zeros(2, MAX_FACES, 19), torch.tensor([6, MAX_FACES]), torch.zeros(2, POINTS, 3))
            assert scores.shape == (2, DONE + 1)
            assert torch.isinf(scores[0, 6 * len(CHOICES):DONE]).all() and torch.isfinite(scores[0, :6 * len(CHOICES)]).all()
            assert torch.isfinite(scores[1]).all()
    assert (use_set("birch"), DONE)[1] == 46 * 21 and (use_set("cedar"), DONE)[1] == 64 * 71
    use_set(was)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("shard")
    p.add_argument("--input", choices=["points", "distance"], default="points")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--dim", type=int, default=96)
    p.add_argument("--passes", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--answers", action="store_true")
    p.add_argument("--found", action="store_true")
    p.add_argument("--rich", action="store_true")
    p.add_argument("--frame", action="store_true")
    p.add_argument("--grid", action="store_true")
    p.add_argument("--points", type=int, default=POINTS)
    args = p.parse_args()
    tail = "" if args.points == POINTS else f"-points{args.points}"
    use_points(tail)
    self_check()
    # The shard says which set it is, from the moves in it.
    use_set(set_of(np.load(args.shard)["op_names"]))
    torch.manual_seed(args.seed)

    clock = time.perf_counter()
    data = {k: torch.from_numpy(np.asarray(v)).to(DEVICE) for k, v in load(args.shard, args.answers, args.found, args.frame).items()}
    train, test = torch.where(~data["test"])[0], torch.where(data["test"])[0]
    print(f"set {SET}, {MAX_FACES} faces, {len(CHOICES)} choices per face, device {DEVICE}, train pairs {len(train)}, test pairs {len(test)}, TIME features {time.perf_counter() - clock:.1f}s")

    model = Modeler(args.input == "points", args.dim, args.passes, rich=args.rich, grid=args.grid).to(DEVICE)
    print(f"weights {sum(w.numel() for w in model.parameters())}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps = args.epochs * (len(train) // args.batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps, pct_start=0.05)

    curve = []
    clock = time.perf_counter()
    for epoch in range(args.epochs):
        order = train[torch.randperm(len(train), device=DEVICE)]
        total = 0.0
        for i in range(0, len(order) - args.batch + 1, args.batch):
            index = order[i:i + args.batch]
            loss = loss_of(model(*batch(data, index)), data["correct"][index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item()
        scores = evaluate(model, data, test)
        row = {
            "epoch": epoch + 1,
            "train_loss": total / (len(train) // args.batch),
            "test_loss": loss_of(scores, data["correct"][test]).item(),
            "test_right": data["correct"][test, scores.argmax(-1)].float().mean().item(),
            "seconds": time.perf_counter() - clock,
        }
        curve.append(row)
        print(" ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()), flush=True)
    seconds = time.perf_counter() - clock

    # The results on the held-out pairs.
    label, guess = data["label"][test], scores.argmax(-1)
    right = data["correct"][test, guess]
    top3 = data["correct"][test].gather(1, scores.topk(3).indices).any(-1)
    moving = label != DONE
    apart = (data["end"] - data["current"])[test]
    # A blind guess picks evenly among the scores of the faces there: every choice on each face, and "done".
    blind = 1 / (data["count"][data["current"][test]] * len(CHOICES) + 1)

    def share(mask):
        return right[mask].float().mean().item()

    results = {
        "input": args.input, "weights": sum(w.numel() for w in model.parameters()),
        "epochs": args.epochs, "seconds": seconds,
        "right": share(torch.ones_like(right)), "right_top3": top3.float().mean().item(),
        "right_blind": blind.mean().item(),
        "right_moves": share(moving), "right_done": share(~moving),
        "copied_the_trace_moves": (guess == label)[moving].float().mean().item(),
        "said_done_too_early": (guess[moving] == DONE).float().mean().item(),
        "right_face": (guess[moving] // len(CHOICES) == label[moving] // len(CHOICES)).float().mean().item(),
        "right_by_moves_apart": {int(k): share(moving & (apart == k)) for k in range(1, 6)},
        "right_by_move": {name: share(moving & torch.tensor([c[0].startswith(name) for c in CHOICES], device=DEVICE)[label % len(CHOICES)])
                          for name in ("extrude", "inset", "slide") + (("cut", "corner", "mirror", "bridge") if SET == "cedar" else ())},
        "curve": curve,
    }
    for k, v in results.items():
        if k != "curve":
            print(k, v)
    print(f"TIME training {seconds:.1f}s, {seconds / args.epochs:.1f}s per epoch")
    out = args.shard.replace(".npz", f"-modeler-{args.input}{'-any' if args.answers else ''}{'-found' if args.found else ''}{'' if args.dim == 96 else f'-dim{args.dim}'}{'-rich' if args.rich else ''}{'-frame' if args.frame else ''}{'-grid' if args.grid else ''}{tail}")
    json.dump(results, open(out + ".json", "w"), indent=1)
    torch.save(model.state_dict(), out + ".pt")
    np.savez_compressed(out + ".npz", pair=test.cpu().numpy(), guess=guess.cpu().numpy(), label=label.cpu().numpy())


if __name__ == "__main__":
    main()
