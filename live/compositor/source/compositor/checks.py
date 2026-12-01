"""The checks of sections 3.6 and 4 of docs/compositor_plan.md, run on stored takes.

Path B is driven here by the label numbers (milestone 1), so these checks measure the
method and the code, not a trained head. The same functions serve the head later: pass
its numbers in place of the labels.

    identity        C = the object's own place: the overlay must reproduce the stored
                    composite inside the object and leave the background untouched
    replay          drive the recorded ground path from one reference frame; compare
                    foot position and object size with the stored complete mask
    cross_position  resample the object of the reference frame to the other frames'
                    positions; compare silhouettes
    idle            play the object clip with no key pressed, at a fixed spot; the foot
                    must stay put and the size must stay the same (stability)

Usage (from the repository root):
    python -m compositor.checks t036 t024 --cam cam1 --ground level
    python -m compositor.checks --speed
"""

import argparse
import time

import numpy as np
import torch

from . import clip as CL
from . import ground as G
from . import overlay as O
from .takes import Take
from .video import Reader, terminal_kept


def _take(t):
    return t if isinstance(t, Take) else Take(t)


def measure(mask, min_px=50):
    """Foot, size and box of a boolean mask (numpy [H, W]); None if (nearly) empty. The
    foot is the canvas's foot anchor (overlay.foot_anchor): mean column, bottom edge."""
    ys, xs = np.nonzero(mask)
    if len(ys) < min_px:
        return None
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    H, W = mask.shape
    return dict(
        u=float(xs.mean()) + 0.5,
        v=float(y1),
        height=float(y1 - y0),
        width=float(x1 - x0),
        inside=bool(x0 > 1 and y0 > 1 and x1 < W - 1 and y1 < H - 1),
    )


def _ring(mask, width):
    """Inner edge ring of a boolean torch mask: pixels within `width` of its boundary."""
    return mask & ~(O._erode(mask.to(torch.float32), width) > 0)


# ---------------------------------------------------------------- step 4: identity


def identity(take, cam, frames, device="cpu"):
    """Overlay with the object at its own place. Per frame:

    wrong_in_visible      pixels of the visible object that differ from the stored composite
    wrong_away_from_fill  the same, not counting the 2-pixel band next to a hidden part
                          (there the stored object stream holds foreground-run colour by
                          construction, see merge_fg in collect/common.py)
    changed_outside       pixels outside the object that differ from the background
    wrong_hidden          with the visible mask fed in as step 3: hidden object pixels
                          that differ from the background
    psnr_visible          of the visible object against the stored composite (99 = identical)
    soft_changes_core     with soft alpha and edge cleaning: pixels deeper than 2 pixels
                          inside the object that differ from the plain result
    soft_ring_mae         with soft alpha and edge cleaning: mean absolute difference from
                          the stored composite in the object's inner 2-pixel edge ring
                          (information only: a binary mask does not say how much of an
                          edge pixel the object covers)
    """
    t = _take(take)
    frames = list(frames)
    bg = t.rgb("bg", cam, "rgb", frames)
    comp = t.rgb("comp", cam, "rgb", frames)
    fg = t.rgb("fg", cam, "object_on_green", frames)
    full = t.mask("fg", cam, "mask_full", frames)
    vis = t.mask("comp", cam, "mask_visible", frames)
    rows = []
    for i, f in enumerate(frames):
        b = torch.from_numpy(bg[i].copy()).to(device)
        c = torch.from_numpy(comp[i].copy()).to(device)
        mf = torch.from_numpy(full[i].copy()).to(device)
        mv = torch.from_numpy(vis[i].copy()).to(device) & mf
        canvas = O.make_canvas(torch.from_numpy(fg[i].copy()).to(device), mf, soft=False, clean=0)
        if canvas is None:
            continue
        home = canvas.home_matrix()
        out, _ = O.composite(b, canvas, home)
        out3, _ = O.composite(b, canvas, home, occlusion=mv.to(torch.float32))
        diff = (out.to(torch.int16) - c.to(torch.int16)).abs()
        dv = diff[mv].to(torch.float64)
        mse = float((dv**2).mean()) if dv.numel() else 0.0
        soft = O.make_canvas(torch.from_numpy(fg[i].copy()).to(device), mf, soft=True, clean=1)
        outs, _ = O.composite(b, soft, soft.home_matrix())
        ring = _ring(mv, 2)
        hidden = mf & ~mv
        near_fill = O._erode(1.0 - hidden.to(torch.float32), 2) == 0  # within 2 pixels of a hidden part
        wrong = diff.amax(-1) > 0
        rows.append(
            dict(
                frame=f,
                object_px=int(mf.sum()),
                visible_px=int(mv.sum()),
                hidden_px=int(hidden.sum()),
                wrong_in_visible=int((wrong & mv).sum()),
                wrong_away_from_fill=int((wrong & mv & ~near_fill).sum()),
                changed_outside=int(((out != b).any(-1) & ~mf).sum()),
                wrong_hidden=int(((out3 != b).any(-1) & hidden).sum()),
                step3_changes_visible=int(((out3 != out).any(-1) & mv).sum()),
                psnr_visible=99.0 if mse == 0 else float(10.0 * np.log10(255.0**2 / mse)),
                soft_changes_core=int(((outs != out).any(-1) & mf & ~_ring(mf, 2)).sum()),
                soft_ring_mae=float((outs.to(torch.float32) - c.to(torch.float32)).abs()[ring].mean())
                if ring.any()
                else 0.0,
            )
        )
    return rows


# ---------------------------------------------------------------- step 1: replay


def _track(t, cam, ground, step):
    frames = list(range(0, t.n, step))
    full = t.mask("fg", cam, "mask_full", frames)
    cam_g = t.camera(cam, ground=ground)
    X, Y, off = cam_g.ground_coords(t.object_in_camera(cam, frames))
    meas = [measure(m) for m in full]
    use = [i for i, m in enumerate(meas) if m is not None and m["inside"]]
    if len(use) < 2:
        raise ValueError("%s %s: the object is inside the frame in fewer than two sampled frames" % (t.id, cam))
    ref = max(use, key=lambda i: meas[i]["height"])  # the nearest view is the reference
    path_b = G.PathB(cam_g, meas[ref]["u"], meas[ref]["v"], 1.0)
    states = {i: (path_b.start[0] + X[i] - X[ref], path_b.start[1] + Y[i] - Y[ref]) for i in use}
    return dict(
        frames=frames,
        full=full,
        cam=cam_g,
        meas=meas,
        use=use,
        ref=ref,
        path_b=path_b,
        states=states,
        off_plane=float(np.abs(off[use]).max()),
    )


def replay(take, cam, ground="level", step=10):
    """Drive the recorded ground path from the reference frame and compare with the
    stored complete mask. Errors are absolute; sizes in per cent, positions in pixels."""
    t = _take(take)
    tr = _track(t, cam, ground, step)
    meas, ref, path_b = tr["meas"], tr["ref"], tr["path_b"]
    foot, height, width, travel, scales = [], [], [], [], []
    for i in tr["use"]:
        if i == ref:
            continue
        u, v, s = path_b.place(*tr["states"][i])
        m = meas[i]
        foot.append(float(np.hypot(u - m["u"], v - m["v"])))
        travel.append(float(np.hypot(m["u"] - meas[ref]["u"], m["v"] - meas[ref]["v"])))
        height.append(100.0 * abs(s * meas[ref]["height"] - m["height"]) / m["height"])
        width.append(100.0 * abs(s * meas[ref]["width"] - m["width"]) / m["width"])
        scales.append(s)
    g = tr["cam"]
    return dict(
        take=t.id,
        cam=cam,
        ground=ground,
        object=t.spec["object"]["name"],
        frames=len(foot),
        v0=g.v0,
        f=g.f,
        h=g.h,
        tilt_deg=float(np.degrees(g.tilt)),
        scale_min=float(min(scales)),
        travel_px=float(max(travel)),
        foot_mean=float(np.mean(foot)),
        foot_max=float(np.max(foot)),
        foot_share=100.0 * float(np.sum(foot)) / max(1e-9, float(np.sum(travel))),
        height_mean=float(np.mean(height)),
        height_max=float(np.max(height)),
        width_mean=float(np.mean(width)),
        width_max=float(np.max(width)),
        off_plane_m=tr["off_plane"],
    )


# ---------------------------------------------------------------- step 1 + 4: cross position


def _iou(a, b):
    return float((a & b).sum()) / max(1.0, float((a | b).sum()))


def cross_position(take, cam, ground="level", step=30, device="cpu"):
    """Resample the reference frame's object to each other frame's position with path B
    and compare silhouettes. iou_box is the same with scale and shift read off the target
    mask's own box (bottom centre and height) instead of predicted by path B."""
    t = _take(take)
    tr = _track(t, cam, ground, step)
    meas, ref, path_b = tr["meas"], tr["ref"], tr["path_b"]
    f_ref = tr["frames"][ref]
    rgb = torch.from_numpy(t.rgb("fg", cam, "object_on_green", [f_ref])[0].copy()).to(device)
    canvas = O.make_canvas(rgb, torch.from_numpy(tr["full"][ref].copy()).to(device), soft=False, clean=0)

    def silhouette(C):
        res = O.warp(canvas, C, (t.H, t.W))
        out = np.zeros((t.H, t.W), dtype=bool)
        if res is not None:
            rgba, (y0, y1, x0, x1), _ = res
            out[y0:y1, x0:x1] = (rgba[3] > 0.5).cpu().numpy()
        return out

    ious, fits = [], []
    for i in tr["use"]:
        if i == ref:
            continue
        m = meas[i]
        ious.append(_iou(silhouette(path_b.matrix(*tr["states"][i])), tr["full"][i]))
        fits.append(_iou(silhouette(G.path_b_matrix(m["height"] / meas[ref]["height"], m["u"], m["v"])), tr["full"][i]))
    return dict(
        take=t.id,
        cam=cam,
        ground=ground,
        object=t.spec["object"]["name"],
        pairs=len(ious),
        iou_min=float(np.min(ious)),
        iou_mean=float(np.mean(ious)),
        iou_box_min=float(np.min(fits)),
        iou_box_mean=float(np.mean(fits)),
    )


# ---------------------------------------------------------------- stability with the clip playing


def idle(take, cam, rescale=True, step=3, device="cpu"):
    """The object clip playing with no key pressed: C is held fixed, the clip runs.

    clip_change   largest over smallest height of the object in its own clip
    out_change    largest over smallest height of the object in the output
    out_dev_max   largest deviation of the output height from its median, per cent
    foot_u_max, foot_v_max  how far the foot (mean column, bottom edge) strays from the
                  spot C puts it, pixels
    label_rms, label_max    the size factor against the one the labels give (the
                  object's distance below the vanishing line of its own camera), per cent
    """
    t = _take(take)
    r = Reader(t.path("fg", cam, "mask_full"), t.W, t.H, "gray")
    try:
        masks = [r.frame(n) > 127 for n in range(t.n)]
    finally:
        r.close()
    heights, clear = CL.measure(masks)
    factors = CL.size_factors(heights, clear, t.fps) if rescale else np.ones(t.n)
    u, v = t.W / 2.0, 0.9 * t.H
    s = min(1.0, 0.8 * t.H / float(np.nanmax(heights * factors)))  # keep the whole object in the frame
    C = G.path_b_matrix(s, u, v)
    blank = torch.zeros((t.H, t.W, 3), dtype=torch.uint8, device=device)
    out_h, du, dv = [], [], []
    for n in range(0, t.n, step):
        if not clear[n]:
            continue
        canvas = O.make_canvas(
            blank, torch.from_numpy(masks[n]).to(device), soft=False, clean=0, size_factor=float(factors[n])
        )
        rgba, (y0, y1, x0, x1), _ = O.warp(canvas, C, (t.H, t.W))
        a = rgba[3].double().cpu().numpy()
        m = measure(a > 0.5, min_px=1)
        out_h.append(m["height"])
        du.append(abs((a.sum(0) * (np.arange(x0, x1) + 0.5)).sum() / a.sum() - u))
        dv.append(abs(y0 + m["v"] - v))
    out_h = np.array(out_h)
    res = dict(
        take=t.id,
        cam=cam,
        object=t.spec["object"]["name"],
        rescale=bool(rescale),
        frames=len(out_h),
        clip_change=float(np.nanmax(heights[clear]) / np.nanmin(heights[clear])),
        out_change=float(out_h.max() / out_h.min()),
        out_dev_max=100.0 * float(np.abs(out_h / np.median(out_h) - 1.0).max()),
        foot_u_max=float(np.max(du)),
        foot_v_max=float(np.max(dv)),
    )
    k_obj = t.intrinsics(cam)
    P = t.object_in_camera(cam, range(t.n))
    d = t.camera(cam, "level").line_distance(
        k_obj["fx"] * P[:, 0] / P[:, 2] + k_obj["cx"], k_obj["fy"] * P[:, 1] / P[:, 2] + k_obj["cy"]
    )
    dev = np.log(factors[clear] * d[clear])
    dev = dev - dev.mean()
    res.update(label_rms=100.0 * float(dev.std()), label_max=100.0 * float(np.abs(dev).max()))
    return res


# ---------------------------------------------------------------- cost


def speed(device="cuda", frames=200, size=(720, 1280), object_hw=(360, 240)):
    """Median and 95th-percentile time of one composite call (ms), background and object
    already on the device. Decoding, upload and display are not included."""
    g = torch.Generator().manual_seed(0)
    H, W = size
    bg = torch.randint(0, 256, (H, W, 3), generator=g, dtype=torch.uint8).to(device)
    src = torch.randint(0, 256, (H, W, 3), generator=g, dtype=torch.uint8).to(device)
    yy, xx = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    mask = (((yy - H / 2) / (object_hw[0] / 2)) ** 2 + ((xx - W / 2) / (object_hw[1] / 2)) ** 2 < 1).to(device)
    cam = G.GroundCamera(v0=250.0, r=0.0, f=1200.0, h=1.8, cx=W / 2, cy=H / 2)
    path_b = G.PathB(cam, W / 2, 620.0, 1.0)
    state = G.GroundState(*path_b.start)
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)
    out = {}
    for name, per_frame_canvas in (("composite", False), ("canvas + composite", True)):
        canvas = O.make_canvas(src, mask)
        ts = []
        for n in range(frames + 20):
            state.step("wd" if (n // 40) % 2 == 0 else "sa", 1.0 / 30.0)
            sync()
            t0 = time.perf_counter()
            if per_frame_canvas:
                canvas = O.make_canvas(src, mask)
            O.composite(bg, canvas, path_b.matrix(state.X, state.Y))
            sync()
            if n >= 20:
                ts.append((time.perf_counter() - t0) * 1000.0)
        out[name] = (float(np.median(ts)), float(np.percentile(ts, 95)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("takes", nargs="*")
    ap.add_argument("--cam", default="cam1")
    ap.add_argument("--ground", default="level", choices=("level", "depth"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--speed", action="store_true")
    a = ap.parse_args(argv)
    if a.speed:
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        for name, (med, p95) in speed(dev).items():
            print("%-5s %-20s median %.2f ms, 95th percentile %.2f ms" % (dev, name, med, p95))
    for name in a.takes:
        t = Take(name)
        rows = identity(t, a.cam, [0, t.n // 2, t.n - 1], a.device)
        print(
            "%s %s identity: %s"
            % (
                t.id,
                a.cam,
                "; ".join(
                    "frame %d: %d of %d visible object px differ (%d away from a hidden part, PSNR %.1f), %d changed outside"
                    % (
                        r["frame"],
                        r["wrong_in_visible"],
                        r["visible_px"],
                        r["wrong_away_from_fill"],
                        r["psnr_visible"],
                        r["changed_outside"],
                    )
                    for r in rows
                ),
            )
        )
        for rescale in (False, True):
            i = idle(t, a.cam, rescale=rescale, device=a.device)
            print(
                "%s %s idle keys, clip playing, %s: the object's height changes by x%.2f in its clip and by x%.3f in the output "
                "(up to %.1f %% from its median) | foot within %.2f px sideways, %.2f px vertically | size factor against labels: "
                "%.1f %% rms, %.1f max"
                % (
                    i["take"],
                    i["cam"],
                    "rescaled by mask height" if rescale else "not rescaled",
                    i["clip_change"],
                    i["out_change"],
                    i["out_dev_max"],
                    i["foot_u_max"],
                    i["foot_v_max"],
                    i["label_rms"],
                    i["label_max"],
                )
            )
        if t.kind == "walker":
            print("%s: replay and cross-position need a rigid object" % t.id)
            continue
        r = replay(t, a.cam, a.ground)
        print(
            "%s %s replay (%s ground, %s): v0 %.0f, f %.0f, h %.2f m, tilt %.1f deg | %d frames, size down to %.2f, "
            "travel %.0f px | foot off %.1f px mean, %.1f max (%.1f %% of travel) | height off %.1f %% mean, %.1f max | "
            "width off %.1f %% mean, %.1f max"
            % (
                r["take"],
                r["cam"],
                r["ground"],
                r["object"],
                r["v0"],
                r["f"],
                r["h"],
                r["tilt_deg"],
                r["frames"],
                r["scale_min"],
                r["travel_px"],
                r["foot_mean"],
                r["foot_max"],
                r["foot_share"],
                r["height_mean"],
                r["height_max"],
                r["width_mean"],
                r["width_max"],
            )
        )
        if a.ground == "depth":
            print(
                "%s %s ground fit: %d ground px, %.0f %% on the plane, recorded path up to %.2f m off it"
                % (t.id, a.cam, t.last_fit["points"], 100.0 * t.last_fit["inlier_share"], r["off_plane_m"])
            )
        c = cross_position(t, a.cam, a.ground, device=a.device)
        print(
            "%s %s cross-position: silhouette overlap %.3f mean, %.3f min over %d pairs (scale and shift read off the target's box: %.3f, %.3f)"
            % (c["take"], c["cam"], c["iou_mean"], c["iou_min"], c["pairs"], c["iou_box_mean"], c["iou_box_min"])
        )


if __name__ == "__main__":
    with terminal_kept():
        main()
