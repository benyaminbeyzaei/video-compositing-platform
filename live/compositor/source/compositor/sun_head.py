"""Estimate camera-relative sun direction from frozen V-JEPA view features."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from . import camhead
from . import mounted_gbuffer_targets as mounted


DATA = mounted.DATA.parent
OUTPUT = DATA / "sun_head_20261124"
FULL_GRID = (24, 42)
GRID = (6, 7)
SEED = 20261124
MOVING = mounted.MOVING
CC = mounted.CC


def sun_world(azimuth, elevation):
    """Convert captured CARLA shadow heading and elevation to a ray toward the sun."""
    a, e = np.deg2rad([azimuth, elevation])
    return np.array([-np.cos(e) * np.cos(a), -np.cos(e) * np.sin(a), np.sin(e)])


def to_camera(world, pose):
    local = CC.pose_matrix(pose)[:3, :3].T @ world
    return np.array([local[1], -local[2], local[0]])


def to_world(optical, pose):
    x, y, z = optical
    return CC.pose_matrix(pose)[:3, :3] @ np.array([z, x, -y])


def angles(world):
    x, y, z = world
    return (float(np.degrees(np.arctan2(y, x)) % 360), float(np.degrees(np.arctan2(z, np.hypot(x, y)))))


class SunHead(camhead.Head):
    def __init__(self):
        super().__init__(dim=128, depth=1, grid=GRID, dropout=0.1, token_drop=0.1)
        self.out[-1] = nn.Linear(self.out[-1].in_features, 3)
        self.mean = torch.zeros(3)
        self.std = torch.ones(3)

    def forward(self, tokens):
        if tokens.shape[1] == FULL_GRID[0] * FULL_GRID[1]:
            tokens = camhead.pool_tokens(tokens, *FULL_GRID, grid=GRID)
        return F.normalize(super().forward(tokens).float(), dim=-1)


def load(path, device="cuda"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = SunHead()
    model.load_state_dict(saved["state"])
    return model.to(device).eval(), saved["protocol"]


@lru_cache(maxsize=16)
def source_metadata(directory):
    run = MOVING.read_json(directory / "run.json")
    weather = run.get("weather")
    if weather:
        sun = [weather["sun_azimuth_angle"], weather["sun_altitude_angle"]]
    else:
        source = MOVING.read_json(directory / "spec.json")["sun"]
        sun = [source["azimuth"], source["altitude"]]
    return run["record"]["cameras"], sun


def labelled_rows():
    folder = DATA / "geometry_labels"
    views = MOVING.read_json(folder / "manifest.json")["views"]
    cache = MOVING.read_json(folder / "tokens.json")
    if [v["id"] for v in views] != cache["ids"] or cache["encoder"] != "real":
        raise ValueError("View manifest and frozen token cache differ")
    exact = mounted.DATA / "exact"
    recent = {
        r["id"]: i
        for i, r in enumerate(MOVING.read_json(exact / "dataset.json")["samples"])
        if r["pool"] == "static_exact"
    }
    rows = []
    for i, (view, usable) in enumerate(zip(views, cache["ok"], strict=True)):
        if not usable or view["split"] == "buffer":
            continue
        poses, sun = source_metadata(Path(view["video"]).parents[1])
        camera = np.asarray(poses[view["cam"]])
        if (
            np.ptp(camera[:, :3], axis=0).max() > 0.02
            or np.ptp(np.unwrap(camera[:, 3:], period=360, axis=0), axis=0).max() > 0.2
        ):
            continue
        pose = camera[len(camera) // 2].tolist()
        consecutive = view["id"] in recent
        rows.append(
            dict(
                id=view["id"],
                take=view["take"],
                site=view["site"],
                town=view["town"],
                split=view["split"],
                pose=pose,
                carla_sun=sun,
                tokens=str((exact if consecutive else folder) / "tokens.npy"),
                token_index=recent[view["id"]] if consecutive else i,
                window="16x1" if consecutive else "two 16x8 windows",
            )
        )

    root = DATA / "semantic_head_20261123_720p"
    motion = root / "moving/cache/16x1"
    plans = MOVING.read_json(root / "capture_plan.json")
    takes = {r["take"] for r in rows if r["split"] == "train"}
    planned = {}
    for view in plans:
        frames = {r["index"]: r["pose"] for r in view["frames"]}
        sun = view["sun"]
        for anchor in view["anchors"]:
            planned[anchor["id"]] = (frames[anchor["index"]], [sun["azimuth"], sun["altitude"]])
    for i, row in enumerate(MOVING.read_json(motion / "dataset.json")["samples"]):
        take = row["id"].split("/")[0]
        if take in takes:
            raise ValueError(f"Moving evaluation clip also appears in training: {take}")
        pose, sun = planned[row["id"]]
        rows.append(
            dict(
                id=row["id"],
                take=take,
                site=row["site"],
                town=row["town"],
                split="moving",
                pose=pose,
                carla_sun=sun,
                tokens=str(motion / "tokens.npy"),
                token_index=i,
                window="16x1",
            )
        )
    trained_sites = {r["site"] for r in rows if r["split"] == "train"}
    if trained_sites.intersection(r["site"] for r in rows if r["split"] != "train"):
        raise ValueError("Training site overlaps evaluation")
    return rows


def mounted_rows():
    manifest = MOVING.read_json(mounted.OUTPUT / "dataset.json")
    rows = []
    for clip in manifest["clips"]:
        for row in clip["anchors"]:
            rows.append(
                dict(
                    id=f"{clip['take_id']}:{row['frame']}",
                    group=clip["group_id"],
                    take=clip["take_id"],
                    town=clip["town"],
                    pose=row["camera_pose"],
                    tokens=clip["token_file"],
                    token_index=row["target_row"],
                )
            )
    return rows


def pooled(rows):
    by_file = defaultdict(list)
    for i, row in enumerate(rows):
        by_file[row["tokens"]].append((i, row["token_index"]))
    features = torch.empty((len(rows), GRID[0] * GRID[1], 768), dtype=torch.float16, device="cuda")
    for name, items in by_file.items():
        array = np.load(name, mmap_mode="r")
        for start in range(0, len(items), 48):
            dest, src = zip(*items[start : start + 48])
            batch = torch.from_numpy(array[list(src)]).cuda()
            features[list(dest)] = camhead.pool_tokens(batch, *FULL_GRID, grid=GRID).half()
    return features


def angular(pred, target):
    return np.degrees(np.arccos(np.clip(np.sum(pred * target, axis=-1), -1, 1)))


def summarize(pred, truth, rows):
    angle = angular(pred, truth)
    actual = np.array([angles(sun_world(*r["carla_sun"])) for r in rows])
    estimate = np.array([angles(to_world(p, r["pose"])) for p, r in zip(pred, rows, strict=True)])
    az = np.abs((estimate[:, 0] - actual[:, 0] + 180) % 360 - 180)
    el = np.abs(estimate[:, 1] - actual[:, 1])
    return dict(
        views=len(rows),
        sites=len({r["site"] for r in rows}),
        mean_deg=float(angle.mean()),
        median_deg=float(np.median(angle)),
        p90_deg=float(np.percentile(angle, 90)),
        under_15_deg=float((angle < 15).mean()),
        azimuth_mae_deg=float(az.mean()),
        elevation_mae_deg=float(el.mean()),
    )


@torch.inference_mode()
def predict(model, features):
    model.eval()
    return torch.cat([model(batch) for batch in features.split(96)]).cpu().numpy()


def train(out, rows, features, epochs):
    torch.manual_seed(SEED)
    truth = np.stack([to_camera(sun_world(*row["carla_sun"]), row["pose"]) for row in rows])
    y = torch.tensor(truth, dtype=torch.float32, device="cuda")
    splits = {
        s: np.array([i for i, r in enumerate(rows) if r["split"] == s])
        for s in ("train", "val", "eval", "eval_town", "moving")
    }
    train_ids = torch.from_numpy(splits["train"]).cuda()
    val = splits["val"]
    model = SunHead().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=0.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00003)
    history = []
    best = float("inf")
    selected = None
    for epoch in range(1, epochs + 1):
        model.train()
        perm = train_ids[torch.randperm(len(train_ids), device="cuda")]
        for ids in perm.split(48):
            pred = model(features[ids])
            loss = 1 - (pred * y[ids]).sum(dim=1).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        schedule.step()
        value = float(angular(predict(model, features[val]), truth[val]).mean())
        history.append(dict(epoch=epoch, validation_mean_deg=value))
        if value < best:
            best, selected = value, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch}/{epochs} · validation angular MAE {value:.2f}°", flush=True)
    model.load_state_dict(state)
    prior = truth[splits["train"]].mean(axis=0)
    prior /= np.linalg.norm(prior)
    protocol = dict(
        epochs=epochs,
        selected_epoch=selected,
        seed=SEED,
        input_grid=FULL_GRID,
        head_grid=GRID,
        coordinate_frame="optical right, down, forward",
        output="unit 3-vector toward the sun",
        selection="static validation angular MAE",
    )
    path = out / "sun_head.pt"
    staging = out / "sun_head.part.pt"
    torch.save(dict(state=state, protocol=protocol), staging)
    staging.replace(path)
    all_pred = predict(model, features)
    results = {}
    for split, ids in splits.items():
        subset = [rows[i] for i in ids]
        results[split] = dict(
            head=summarize(all_pred[ids], truth[ids], subset),
            constant=summarize(np.broadcast_to(prior, truth[ids].shape), truth[ids], subset),
            altitude_counts=dict(Counter(str(float(row["carla_sun"][1])) for row in subset)),
        )
    MOVING.dump(out / "results.json", dict(protocol=protocol, results=results, history=history))
    return model


def apply_mounted(out, model):
    rows = mounted_rows()
    pred = predict(model, pooled(rows))
    by_group = defaultdict(list)
    for row, camera in zip(rows, pred, strict=True):
        world = to_world(camera, row["pose"])
        az, el = angles(world)
        by_group[row["group"]].append(world)
        row.update(
            camera_direction=camera.tolist(), world_direction=world.tolist(), world_azimuth_deg=az, elevation_deg=el
        )
    groups = {}
    for group, directions in by_group.items():
        rays = np.stack(directions)
        mean = rays.mean(axis=0)
        mean /= np.linalg.norm(mean)
        az, el = angles(mean)
        errors = angular(rays, mean)
        groups[group] = dict(
            frames=len(rays),
            world_azimuth_deg=az,
            carla_shadow_azimuth_deg=(az + 180) % 360,
            elevation_deg=el,
            mean_disagreement_deg=float(errors.mean()),
            p90_disagreement_deg=float(np.percentile(errors, 90)),
        )
    MOVING.dump(
        out / "mounted_estimates.json",
        dict(
            reference="Unscored. The original group captures contain no applied weather values.",
            group_estimates=groups,
            frames=rows,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    rows = labelled_rows()
    MOVING.dump(args.out / "labelled_views.json", rows)
    print("Labelled views", dict(Counter(r["split"] for r in rows)), flush=True)
    model = train(args.out, rows, pooled(rows), args.epochs)
    apply_mounted(args.out, model)


if __name__ == "__main__":
    main()
