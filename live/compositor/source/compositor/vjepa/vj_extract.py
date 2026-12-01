"""Extract frozen V-JEPA 2.1 ViT-B features of background clips, with the camera labels
that step 1 needs.  Read-only on the dataset; writes one .npz.

Usage: python -I vj_extract.py REPO CKPT OUT.npz [MAX_CLIPS]
"""

import glob
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import vj_load  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data")  # the repository's data folder
W, H = 1280, 720
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)


def pose_matrix(pose):
    x, y, z, pitch, yaw, roll = pose
    cy, sy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    cr, sr = math.cos(math.radians(roll)), math.sin(math.radians(roll))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    return np.array(
        [
            [cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr, x],
            [sy * cp, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr, y],
            [sp, -cp * sr, cp * cr, z],
            [0, 0, 0, 1.0],
        ]
    )


def project_row(point, cam_pose, k):
    p = np.linalg.inv(pose_matrix(cam_pose)) @ np.array([point[0], point[1], point[2], 1.0])
    fwd, right, down = p[0], p[1], -p[2]
    if fwd < 0.5:
        return None
    return k["fy"] * down / fwd + k["cy"], k["fx"] * right / fwd + k["cx"]


def clips():
    out = []
    # 20-second takes (lossy mp4)
    for t in sorted(glob.glob(ROOT + "/icf_review/collection150_20261114/batches/*/takes/*")):
        out.append((t, "mp4", 600, 240, "c150"))
    # lossless 10-second takes
    for t in sorted(glob.glob(ROOT + "/batch01/takes/t*")):
        out.append((t, "mkv", 300, 90, "b01"))
    res = []
    for t, ext, nfr, start, src in out:
        try:
            meta = json.load(open(t + "/meta.json"))
            comp = json.load(open(t + "/comp/run.json"))
        except Exception:
            continue
        spec = meta["spec"]
        bgd = os.path.normpath(os.path.join(t, meta["bg_dir"]))
        kind = spec["object"].get("kind", spec["object"].get("name"))
        rec = comp["record"]
        zs = [o[2] for o in rec["object"]]
        walker = "walker" in str(spec["object"].get("blueprint", "")) or kind in ("walker", "pedestrian")
        ground_z = float(spec["anchor"]["z_ground"]) if walker else float(np.mean(zs))
        for ci, cam in enumerate(("cam1", "cam2", "cam3")):
            k = meta["intrinsics"].get(cam)
            if not k or k.get("model", "pinhole") != "pinhole":
                continue
            path = "%s/%s/rgb.%s" % (bgd, cam, ext)
            if not os.path.exists(path):
                continue
            frames = [start + 8 * i for i in range(16)]
            poses = np.array([rec["cameras"][cam][f] for f in frames])
            pitch, roll, cz = poses[:, 3].mean(), poses[:, 5].mean(), poses[:, 2].mean()
            moving = (
                float(np.abs(np.array(rec["cameras"][cam][0][:3]) - np.array(rec["cameras"][cam][-1][:3])).max()) > 0.05
            )
            f = k["fx"]
            tt = -math.radians(pitch)
            v0 = k["cy"] - f * math.tan(tt)
            rows = []
            for fr in range(0, nfr, 20):
                o = rec["object"][fr]
                r = project_row((o[0], o[1], ground_z), rec["cameras"][cam][fr], k)
                if r is not None and 0 <= r[0] < H and 0 <= r[1] < W:
                    rows.append(r[0])
            role = spec["cameras"][ci].get("role", cam) if ci < len(spec.get("cameras", [])) else cam
            res.append(
                dict(
                    path=path,
                    start=start,
                    take=os.path.basename(t),
                    src=src,
                    cam=cam,
                    role=str(role),
                    map=spec["map"],
                    site=str(spec.get("viewpoint_id")),
                    kind=str(kind),
                    f=f,
                    pitch=float(pitch),
                    roll=float(roll),
                    v0=float(v0),
                    h=float(cz - ground_z),
                    moving=moving,
                    v_near=float(max(rows)) if rows else float("nan"),
                    v_far=float(min(rows)) if rows else float("nan"),
                )
            )
    return res


def decode(c):
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-ss",
        "%.4f" % (c["start"] / 30.0),
        "-i",
        c["path"],
        "-vf",
        "select='not(mod(n\\,8))',scale=672:384:flags=area",
        "-vsync",
        "0",
        "-frames:v",
        "16",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    buf = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True).stdout
    if len(buf) != 16 * 384 * 672 * 3:
        return None
    return np.frombuffer(buf, np.uint8).reshape(16, 384, 672, 3)


def main():
    repo, ckpt, out = sys.argv[1:4]
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
    cl = clips()
    if limit:
        cl = cl[:: max(1, len(cl) // limit)][:limit]
    print("clips:", len(cl), flush=True)
    enc, _, _ = vj_load.load_encoder(repo, ckpt, out_layers=[5, 8, 11])
    feats = {k: [] for k in ("w_glob", "w_rows", "w_grid", "s_glob", "s_rows", "s_grid", "rgb_rows")}
    keep = []
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        for n, (c, fr) in enumerate(zip(cl, ex.map(decode, cl))):
            if fr is None:
                print("decode failed:", c["path"], flush=True)
                continue
            x = torch.from_numpy(fr.copy()).cuda().permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0  # 1,3,T,H,W
            rgb_rows = x[0].mean(dim=(1, 3)).T.reshape(-1)  # 384 rows x 3
            xn = (x - MEAN.cuda()) / STD.cuda()
            xs = (
                F.interpolate(
                    xn[0].permute(1, 0, 2, 3), size=(384, 384), mode="bilinear", antialias=True, align_corners=False
                )
                .permute(1, 0, 2, 3)
                .unsqueeze(0)
            )
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for tag, inp, gw in (("w", xn, 42), ("s", xs, 24)):
                    outs = enc(inp)  # 3 layers
                    lay = [o.float().reshape(8, 24, gw, 768).mean(0) for o in outs]  # time average
                    feats[tag + "_glob"].append(
                        torch.stack([l.mean(dim=(0, 1)) for l in lay]).cpu().numpy().astype(np.float32)
                    )
                    feats[tag + "_rows"].append(
                        torch.stack([l.mean(dim=1) for l in lay]).cpu().numpy().astype(np.float16)
                    )
                    g = F.avg_pool2d(lay[-1].permute(2, 0, 1).unsqueeze(0), 2)[0].permute(1, 2, 0)  # 12 x gw/2 x 768
                    feats[tag + "_grid"].append(g.cpu().numpy().astype(np.float16))
            feats["rgb_rows"].append(rgb_rows.cpu().numpy().astype(np.float32))
            keep.append(c)
            if n % 50 == 0:
                print("  %d / %d  (%.0f s)" % (n, len(cl), time.time() - t0), flush=True)
    np.savez(out, labels=json.dumps(keep), **{k: np.stack(v) for k, v in feats.items()})
    print("saved", out, "clips", len(keep), "in %.0f s" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
