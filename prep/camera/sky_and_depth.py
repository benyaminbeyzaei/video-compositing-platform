# Camera stage, sky_and_depth method: the camera estimated once from the clean plate and then frozen: the sky edge, a plane
# fit to DepthPro's metric depth and the ground line of DepthPro and Depth Anything V2, combined with a confidence.
# inputs: {"plate": <folder with plate.png>}   params: {"cache": <folder for the models' outputs, default out/cache>}
#   -> out/camera.json (docs/CONTRACTS.md)
# Conventions (render/README.md): camera at (0, h, 0) pitched down by theta, no roll; v = cy - f*tan(theta) is the horizon.
import json, math

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter1d

from metric_depth import GROUND
from models import dav2_cached, depthpro_cached

VERSION = 1
WARN_PX = 15      # horizon estimates further apart than this need the user's correction
SKY_CLEAR = 3     # the sky edge counts when it is this many times stronger than any other row change
MARGIN, BLOCKS, SPAN = 0.04, 16, 0.6   # sky edge: rows ignored at top and bottom, column blocks, share that must agree
AGREE_PX = 25     # horizon rows this close count as agreeing (confidence)
FOV_RANGE, FOV_DEFAULT = (35, 80), 55   # horizontal field of view in degrees of real and game cameras for such shots


def ground_rows(h):
    return np.arange(int(h * (1 - GROUND)), h)


def line_fit(depth):
    """On flat ground 1/depth is linear in the image row and zero at the horizon. Returns (horizon row, slope)."""
    h, w = depth.shape
    rows = ground_rows(h)
    inv = np.median(1 / depth[rows, int(w * 0.3):int(w * 0.7)], axis=1)  # central columns: depth ~ distance
    v = rows + 0.5
    a, b = np.polyfit(v, inv, 1)
    for _ in range(3):  # drop rows far off the line (an object on the ground), refit
        r = np.abs(inv - (a * v + b))
        ok = r <= 3 * np.median(r) + 1e-12
        a, b = np.polyfit(v[ok], inv[ok], 1)
    return -b / a, a


def plane_fit(points, rng, iters=500):
    """RANSAC plane through (N, 3) points, refined on the inliers. Returns unit normal n, offset d (n.p = d), inlier share."""
    tol = 0.01 * np.median(np.linalg.norm(points, axis=1))
    best = None
    for _ in range(iters):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        ok = np.abs(points @ n - n @ a) < tol
        if best is None or ok.sum() > best.sum():
            best = ok
    p = points[best]
    centre = p.mean(axis=0)
    n = np.linalg.svd(p - centre)[2][-1]
    return n, n @ centre, best.mean()


def sky_edge(plate):
    """Row of the strongest change in the row-mean colour (the sky/ground line) that spans most of the width, and how much
    it beats any other row change. The top and bottom MARGIN of the rows and dark rows of one colour (letterbox bars) are
    ignored; a row spans a column block when the block's own colour changes at least half as much within 3 rows."""
    p = plate.astype(np.float64)
    h, w = p.shape[:2]
    m = p.mean(axis=1)
    g = np.linalg.norm(m[1:] - m[:-1], axis=1)  # g[r]: change between rows r and r + 1
    b = p[:, :w // BLOCKS * BLOCKS].reshape(h, BLOCKS, -1, 3).mean(axis=2)
    gb = maximum_filter1d(np.linalg.norm(b[1:] - b[:-1], axis=2), 7, axis=0)
    span = (gb >= 0.5 * g[:, None]).mean(axis=1)
    # shortcut: only dark bars count, because a flat rendered sky is one colour too; upgrade if light bars turn up.
    bar = (p.std(axis=1).max(axis=1) < 2) & (m.max(axis=1) < 24)
    ok = ~bar[:-1] & ~bar[1:]
    margin = round(MARGIN * h)
    ok[:margin] = ok[h - 1 - margin:] = False
    r = int(np.where(ok & (span >= SPAN), g, -1).argmax())
    if not (ok[r] and span[r] >= SPAN):  # no edge across the picture
        return {"horizon_v": r + 1.0, "strength_ratio": 0.0, "span": float(span[r])}
    rest = np.where(ok, g, 0)
    rest[max(0, r - 2):r + 3] = 0
    return {"horizon_v": r + 1.0, "strength_ratio": float(g[r] / max(rest.max(), 1e-9)), "span": float(span[r])}


def estimate(plate, cache, metric=depthpro_cached, name="depthpro"):
    """Every single estimate, keyed by method. Angles in degrees, rows in pixels (continuous, v down).
    The depth models' outputs are kept in the folder cache, under a hash of the plate. metric(plate, cache) gives the
    metric depth and focal length (default DepthPro), keyed name_plane and name_line."""
    h, w = plate.shape[:2]
    cx, cy = w / 2, h / 2
    est = {}

    depth, f = metric(plate, cache)
    f = float(f)
    # Point map in camera coordinates (x right, y down, z forward) for the ground rows, plane fit.
    rows = ground_rows(h)
    v, u = np.meshgrid(rows + 0.5, np.arange(w) + 0.5, indexing="ij")
    z = depth[rows]
    pts = np.stack([(u - cx) * z / f, (v - cy) * z / f, z], axis=-1).reshape(-1, 3)
    rng = np.random.default_rng(0)
    n, d, share = plane_fit(pts[rng.choice(len(pts), min(20000, len(pts)), replace=False)], rng)
    if n[1] > 0:  # make n point up: up has negative y in camera coordinates (y down)
        n, d = -n, -d
    theta = math.atan2(-n[2], -n[1])  # up is (0, -cos theta, -sin theta) in camera coordinates
    est[f"{name}_plane"] = {"f": f, "theta_deg": math.degrees(theta), "roll_deg": math.degrees(math.atan2(n[0], -n[1])),
                             "h": abs(d), "horizon_v": cy - f * math.tan(theta), "inlier_share": float(share)}
    vh, slope = line_fit(depth)
    est[f"{name}_line"] = {"horizon_v": vh, "slope": slope}
    est["dav2_line"] = {"horizon_v": line_fit(dav2_cached(plate, cache))[0]}
    est["sky_edge"] = sky_edge(plate)
    return est


def fov_deg(f, w):
    return math.degrees(2 * math.atan(w / 2 / f))


def combine(est, w, h, name="depthpro"):
    """Confidence is high when a clear sky edge has a depth-based row within AGREE_PX of it, or the depth-based rows
    agree within AGREE_PX. High: f is the median of the f estimates (the default field of view when outside the usual
    range); the horizon is the sky edge when it is clear, else the median of the depth-based rows; h is the metric plane
    fit when plausible, else 1.6 m. Low: a plausible start instead, from no single doubtful number: the median of all
    rows, the default field of view, h 1.6 m and occlusion off. theta follows from the horizon row and f.
    Returns the camera, the warnings, where h came from, and the fields for clip.json."""
    cx, cy = w / 2, h / 2
    f = float(np.median([e["f"] for e in est.values() if "f" in e]))
    sky = est["sky_edge"]
    depth_rows = [e["horizon_v"] for k, e in est.items() if k != "sky_edge"]
    rows = depth_rows + ([sky["horizon_v"]] if sky["strength_ratio"] > 0 else [])  # 0: no edge across the picture
    clear = sky["strength_ratio"] >= SKY_CLEAR
    high = (clear and min(abs(r - sky["horizon_v"]) for r in depth_rows) <= AGREE_PX
            or max(depth_rows) - min(depth_rows) <= AGREE_PX)
    fields = {"confidence": "high" if high else "low", "horizon_spread_px": float(max(rows) - min(rows))}
    warnings = []
    f_default = w / 2 / math.tan(math.radians(FOV_DEFAULT) / 2)
    if high and not FOV_RANGE[0] <= fov_deg(f, w) <= FOV_RANGE[1]:
        warnings.append(f"estimated field of view {fov_deg(f, w):.0f} deg is outside {FOV_RANGE[0]}..{FOV_RANGE[1]}: "
                        f"using {FOV_DEFAULT} deg")
        f = f_default
    if not high:
        f, vh = f_default, float(np.median(rows))
        fields["occlusion"] = "off"
        warnings.append(f"camera uncertain (horizon estimates {min(rows):.0f} to {max(rows):.0f}): started from their "
                        f"median, {FOV_DEFAULT} deg field of view, 1.6 m and the metric depth test off (hiding by "
                        "ground row does not use the camera)")
    elif clear:
        vh = sky["horizon_v"]
    else:
        vh = float(np.median(depth_rows))
    if high and max(rows) - min(rows) > WARN_PX:
        warnings.append(f"horizon estimates differ by {max(rows) - min(rows):.1f} px: check the horizon by hand")
    roll = est[f"{name}_plane"]["roll_deg"]
    if abs(roll) > 1:
        warnings.append(f"estimated roll {roll:.2f} deg; the page assumes none")
    cam_h, scale_source = est[f"{name}_plane"]["h"], f"{name} plane fit (metric depth model)"
    if not high:
        cam_h, scale_source = 1.6, "default 1.6 m (camera uncertain)"
    elif not 0.2 <= cam_h <= 50:
        cam_h, scale_source = 1.6, f"default 1.6 m ({name} gave an implausible {cam_h:.3g} m)"
        warnings.append("camera height not measured: set the object size by hand")
    cam = {"f": f, "cx": cx, "cy": cy, "h": cam_h, "theta_deg": math.degrees(math.atan2(cy - vh, f))}
    return cam, warnings, scale_source, fields


def run(inputs, out, params, metric=depthpro_cached, name="depthpro"):
    """metric, name: another metric depth model in DepthPro's place (camera/depthpro2.py, camera/moge2.py)."""
    plate = np.asarray(Image.open(f"{inputs['plate']}/plate.png").convert("RGB"))
    h, w = plate.shape[:2]
    est = estimate(plate, params.get("cache") or f"{out}/cache", metric, name)
    cam, warnings, scale_source, fields = combine(est, w, h, name)
    for k, e in est.items():
        print(f"  {k:15s} " + "  ".join(f"{q}={x:.4g}" for q, x in e.items()))
    print("  camera          " + "  ".join(f"{q}={x:.4g}" for q, x in cam.items()) + f"  confidence={fields['confidence']}")
    for line in warnings:
        print("  warning:", line)
    with open(f"{out}/camera.json", "w") as fh:
        json.dump({"camera": cam, **fields, "scale_source": scale_source, "estimates": est, "warnings": warnings}, fh, indent=2)
    print(f"wrote {out}/camera.json")
