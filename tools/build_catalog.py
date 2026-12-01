"""Writes data/catalog/catalog.json and the small media the studio client (app/) shows.

What to list, titles, descriptions, each item's input video, older versions and the configs the stages do not offer
(`not_on_stage`) come from app/catalog.config.json;
the facts (sizes, frame counts, camera, confidence, warnings, light) are read from each version's folder in data/: a
rendered clip, an older prepared folder, or a run of a config (data/runs/<config>/<video>/, prep/run.py); a run's
version also carries what preparing it took (`run`: seconds and GPU) beside its `frames` and `fps`. Also gathers
every config in configs/ with its stages, the cost of its runs, its result file (results/<config>.<bench>.json) and the
scores' explanations from docs/EVALUATION.md. Reads data/clips, data/prepared and data/runs; writes data/catalog, and
lists every run for the live page in web/clips.local.json and web/clips/<run>.json as prep/run.py does (both
git-ignored), so runs made in another checkout open here too. Safe to rerun: media newer than their inputs are kept.

    .venv/bin/python tools/build_catalog.py
"""

import fnmatch
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import BENCH, BETTER  # noqa: E402  the benchmark, and which way is better for every score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "catalog"
WIDE = 960  # width of the process pictures
INV_ZC_GREY = 0.3  # 1/zc (1/m) shown as white: 3.3 m and nearer; the same scale for exact and estimated depth
ACCENT = (64, 132, 255)

made = 0


RUNS = DATA / "runs"
BASE = "depthpro-dav2"  # the config the others build on (configs/depthpro-dav2.json)


def folder(
    name,
):  # a page name: a run <config>.<video> is data/runs/<config>/<video>; else data/clips/<name>, else data/prepared/<name>
    config, _, video = name.partition(".")
    if video and (RUNS / config / video).is_dir():
        return RUNS / config / video
    d = DATA / "clips" / name
    return d if d.is_dir() else DATA / "prepared" / name


def source_video(clip):
    """A prepared clip's input video: the path its run recorded when that file is here, else the file of that name in
    data/inputs/ or data/prepared/inputs/ (a plate made on the cluster and a starter install record another machine's)."""
    recorded = clip.get("input", {}).get("path")
    places = [Path(recorded)] if recorded else []
    places += [DATA / "inputs" / clip["source"], DATA / "prepared" / "inputs" / clip["source"]]
    return next((p for p in places if p.exists()), places[-1])


def stale(out, *inputs):
    """True when out is missing or older than any input; also counts what gets made."""
    global made
    if out.exists() and all(out.stat().st_mtime >= Path(i).stat().st_mtime for i in inputs):
        return False
    out.parent.mkdir(parents=True, exist_ok=True)
    made += 1
    return True


def rel(path):
    return path.relative_to(ROOT).as_posix()


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", *map(str, args)], check=True)


FIT = "scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=0x7f7f7f"


def videos(out_dir, source, frames_pattern=None, fps=30, loop=None, cutout=False, crop="", also=None):
    """preview.mp4 (3 s, 480 x 270), poster.jpg and original.mp4 (the whole clip, 960 wide) from a video or PNG frames."""
    inp = ["-framerate", fps, "-i", frames_pattern] if frames_pattern else ["-i", source]
    src = source if not frames_pattern else Path(frames_pattern).parent / "0000.png"
    # A cut-out (RGBA frames) is shown on mid grey; its loop repeats to fill the 3 s preview.
    grey = f"color=0x7f7f7f:s=512x512:r={fps}[g];[g][0]overlay=shortest=1," if cutout else "[0]"
    repeat = f"loop={math.ceil(3 * fps / loop) - 1}:{loop}," if loop and loop < 3 * fps else ""
    for name, w, h, extra in [
        ("preview.mp4", 480, 270, ["-t", 3, "-crf", 26]),
        ("original.mp4", 960, 540, ["-crf", 22]),
    ]:
        out = out_dir / name
        if stale(out, src, *([also] if also and name == "preview.mp4" else [])):  # also: the crop's source
            chain = grey + (crop + repeat if name == "preview.mp4" else "") + FIT.format(w=w, h=h) + ",format=yuv420p"
            ffmpeg(
                *inp,
                "-filter_complex",
                chain,
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "slow",
                *extra,
                "-movflags",
                "+faststart",
                out,
            )
    poster = out_dir / "poster.jpg"
    if stale(poster, out_dir / "preview.mp4"):
        ffmpeg("-i", out_dir / "preview.mp4", "-frames:v", 1, "-q:v", 3, poster)


def save(img, out, width=WIDE):
    if img.width > width:
        img = img.resize((width, round(img.height * width / img.width)), Image.LANCZOS)
    img.convert("RGB").save(out, quality=88)


def depth_grey(png, inv_zc_max, out):
    """A depth PNG (1/zc as 16 bits, red high byte, green low) as grey: near is bright, sky black."""
    if not stale(out, png):
        return
    a = np.asarray(Image.open(png).convert("RGB")).astype(np.float32)
    inv = (a[..., 0] * 256 + a[..., 1]) / 65535
    inv = inv * inv_zc_max / INV_ZC_GREY if inv_zc_max else inv / max(inv.max(), 1e-6)  # no scale known: own range
    save(
        Image.fromarray((np.clip(inv, 0, 1) ** 0.5 * 255).astype(np.uint8)), out
    )  # square root: far things stay visible


def rows_grey(png, scale, out):
    """The ground-row PNG (the rows stage, prep/rows/depth_models.py) as grey: the row over the picture's height, so the ground darkens
    up the picture and a thing standing on it has its base's grey; beyond the ground black."""
    if not stale(out, png):
        return
    a = np.asarray(Image.open(png).convert("RGB")).astype(np.float32)
    v = a[..., 0] * 256 + a[..., 1]
    grey = np.where(v == 0, 0, 40 + 215 * np.clip((v - 1) / scale / a.shape[0], 0, 1))
    save(Image.fromarray(grey.astype(np.uint8)), out)


def normals_picture(png, out):  # world normals as n * 0.5 + 0.5; alpha 0 (nothing to light) shown black
    if not stale(out, png):
        return
    a = np.asarray(Image.open(png).convert("RGBA")).astype(np.float32)
    save(Image.fromarray((a[..., :3] * (a[..., 3:] > 0)).astype(np.uint8)), out)


def checker(size, step=16):
    y, x = np.mgrid[: size[1], : size[0]]
    return Image.fromarray(np.where((x // step + y // step) % 2, 214, 240).astype(np.uint8)).convert("RGB")


def horizon_row(cam):
    return cam["cy"] - cam["f"] * math.tan(math.radians(cam["theta_deg"]))


def fov(cam):
    return 2 * math.degrees(math.atan(cam["cx"] / cam["f"]))


def sun_angles(s):  # compass (0 = forward, 90 = right) and height above the horizon, degrees
    return [
        round(math.degrees(math.atan2(s[0], s[2])) % 360, 1),
        round(math.degrees(math.atan2(s[1], math.hypot(s[0], s[2]))), 1),
    ]


def camera_facts(cam):
    return {"fov_deg": round(fov(cam), 1), "horizon_row": round(horizon_row(cam), 1), "height_m": round(cam["h"], 2)}


CONFIG = (
    ROOT / "app" / "catalog.config.json"
)  # which versions are twins: the true horizon and the object crops depend on it


def plate_with_horizon(plate, est, true, out):
    if not stale(out, plate, CONFIG):
        return
    img = Image.open(plate).convert("RGB")
    d = ImageDraw.Draw(img)
    if true:  # dashed white: the truth
        v = horizon_row(true)
        for x in range(0, img.width, 24):
            d.line([(x, v), (x + 12, v)], fill=(255, 255, 255), width=3)
    v = horizon_row(est)
    d.line([(0, v), (img.width, v)], fill=ACCENT, width=3)
    save(img, out)


def ground_point(cam, u, v):
    """The flat ground's point (X, Z) seen at pixel (u, v), render/README.md conventions."""
    t = math.radians(cam["theta_deg"])
    zc = cam["h"] / ((v - cam["cy"]) / cam["f"] * math.cos(t) + math.sin(t))
    return (u - cam["cx"]) * zc / cam["f"], (cam["cy"] - v) * zc / cam["f"] * math.sin(t) + zc * math.cos(t)


def ground_pixel(cam, x, z):
    t = math.radians(cam["theta_deg"])
    yc, zc = cam["h"] * math.cos(t) - z * math.sin(t), cam["h"] * math.sin(t) + z * math.cos(t)
    return cam["cx"] + cam["f"] * x / zc, cam["cy"] + cam["f"] * yc / zc


def shadow_picture(plate, mask, cam, sun, true_sun, out):
    """The plate with the dark ground regions the shadow stage found outlined, and from a ground point below the middle of
    the picture an arrow along the shadow's direction (away from the sun): blue the estimate, dashed white the truth."""
    if not stale(out, plate, mask, plate.parent / "clip.json", CONFIG):
        return
    img = Image.open(plate).convert("RGB")
    m = np.asarray(Image.open(mask)) > 0
    edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
    a = np.asarray(img).copy()
    a[edge] = (255, 0, 255)
    img = Image.fromarray(a)
    d = ImageDraw.Draw(img)
    x0, z0 = ground_point(cam, cam["cx"], (horizon_row(cam) + img.height) / 2)
    for s, dashed in ((true_sun, True), (sun, False)):
        if not s:
            continue
        n = math.hypot(s[0], s[2])
        x1, z1 = x0 - s[0] / n * 0.4 * z0, z0 - s[2] / n * 0.4 * z0  # the shadow points away from the sun
        p, q = ground_pixel(cam, x0, z0), ground_pixel(cam, x1, z1)
        colour = (255, 255, 255) if dashed else ACCENT
        steps = 12 if dashed else 1
        for k in range(0, steps, 2 if dashed else 1):
            d.line(
                [
                    tuple(p[i] + (q[i] - p[i]) * k / steps for i in range(2)),
                    tuple(p[i] + (q[i] - p[i]) * (k + 1) / steps for i in range(2)),
                ],
                fill=colour,
                width=5,
            )
        ang = math.atan2(q[1] - p[1], q[0] - p[0])
        for side in (2.6, -2.6):
            d.line([q, (q[0] + 22 * math.cos(ang + side), q[1] + 22 * math.sin(ang + side))], fill=colour, width=5)
    save(img, out)


def light_series(light):
    """A list of one number per frame for the chart, or None for steady light."""
    frames = (light or {}).get("frames") or []
    if not frames:
        return None
    if "gain" in frames[0]:
        return [round(sum(f["gain"]) / 3, 4) for f in frames]
    s = [round(f["sun_strength"], 4) for f in frames]
    return s if max(s) - min(s) > 1e-3 else None


def background(name, item):
    d = folder(name)
    clip = json.loads((d / "clip.json").read_text())
    o = OUT / "bg" / name
    prepared = bool(clip.get("prepared"))
    v = {
        "name": name,
        "kind": "estimated" if prepared else "exact",
        "frames": clip["frames"],
        "fps": clip["fps"],
        "width": clip["width"],
        "height": clip["height"],
        "pictures": {},
    }
    if prepared:
        videos(o, source_video(clip))
        v["source"] = clip["source"]
        v["stage_times"] = stage_times(d)
        v["run"] = run_facts(d)
    else:
        videos(o, None, d / "background" / "%04d.png", clip["fps"])
        v["complexity"] = clip["complexity"]
    v.update(
        {k: rel(o / f) for k, f in [("preview", "preview.mp4"), ("poster", "poster.jpg"), ("original", "original.mp4")]}
    )

    cam = clip["camera"]
    v["camera"] = camera_facts(cam)
    twin = next((n for n in item["versions"] if n != name and folder(n).parent.name == "clips"), None)  # the render
    true_cam = json.loads((folder(twin) / "clip.json").read_text())["camera"] if prepared and twin else None
    if prepared:
        v.update(
            {
                "confidence": clip.get("confidence"),
                "warnings": clip.get("warnings", []),
                "scale_source": clip.get("scale_source"),
                "camera_motion_px": round(clip.get("camera_motion_px", 0), 1),
                "occlusion_off": clip.get("occlusion") == "off",
                "camera_copied": name in item.get("camera_copied", []),
            }
        )
        if true_cam:
            v["camera_true"] = camera_facts(true_cam)
        if stale(o / "plate.jpg", d / "plate.png"):
            save(Image.open(d / "plate.png"), o / "plate.jpg")
        v["pictures"]["plate"] = rel(o / "plate.jpg")
    plate_with_horizon(d / ("plate.png" if prepared else "background/0000.png"), cam, true_cam, o / "horizon.jpg")
    v["pictures"]["horizon"] = rel(o / "horizon.jpg")
    v["code_bits"] = clip["atlas"]["code_bits"]

    # Depth and normals: the G-buffer (the gbuffer stage) or, for occlusion only, depth/0000.png. A rendered clip shows its
    # exact depth where it has one; its gbuffer/depth.png is an estimate, so it is not shown as the clip's own.
    gb_file = d / "gbuffer" / "gbuffer.json"
    gb = json.loads(gb_file.read_text()) if gb_file.exists() else {}
    kind = "estimated" if prepared else "exact"
    # The method is recorded by the gbuffer stage ("recipe") and the depth stage (depth/0000.json); files made before
    # plan 021 record none and used the old fit.
    depth_json = d / "depth" / "0000.json"
    v["depth_method"] = (
        (gb.get(kind, {}).get("recipe") or {}).get("method")
        or (json.loads(depth_json.read_text()).get("method") if depth_json.exists() else None)
        or "fit"
    )
    v["occlusion_depth"] = (d / "depth" / "0000.png").exists()
    if kind in gb:
        depth_grey(d / "gbuffer" / gb[kind]["depth"], gb[kind]["inv_zc_max"], o / "depth.jpg")
        normals_picture(d / "gbuffer" / gb[kind]["normal"], o / "normals.jpg")
        v["pictures"].update(depth=rel(o / "depth.jpg"), normals=rel(o / "normals.jpg"))
    elif prepared and (d / "depth" / "0000.png").exists():
        depth_grey(d / "depth" / "0000.png", None, o / "depth.jpg")
        v["pictures"]["depth"] = rel(o / "depth.jpg")
        v["depth_relative"] = True

    rows_file = d / "depth" / "rows.json"
    if prepared and rows_file.exists():
        v["rows"] = json.loads(rows_file.read_text())
        rows_grey(d / "depth" / "rows.png", v["rows"]["scale"], o / "rows.jpg")
        v["pictures"]["rows"] = rel(o / "rows.jpg")

    if prepared and clip.get("sun_source") and (d / "depth" / "shadow_mask.png").exists():
        true_clip = json.loads((folder(twin) / "clip.json").read_text()) if twin else {}
        true_settings = ROOT / "web" / "clips" / f"{twin}.json"
        v["shadow"] = {
            k: clip.get(k)
            for k in ("sun_source", "sun_confidence", "sun_reason", "sun_estimates", "shadow", "shadow_source")
        }
        v["shadow"].update(
            angles=sun_angles(clip["sun"]) if clip.get("sun") else None,
            true_angles=sun_angles(true_clip["sun"]) if true_clip.get("sun") else None,
            true_shadow=json.loads(true_settings.read_text()).get("shadow")
            if twin and true_settings.exists()
            else None,
        )
        shadow_picture(
            d / "plate.png",
            d / "depth" / "shadow_mask.png",
            cam,
            clip.get("sun"),
            true_clip.get("sun"),
            o / "shadow.jpg",
        )
        v["pictures"]["shadow"] = rel(o / "shadow.jpg")

    movers = clip.get("movers")  # the movers stage: which path the video took and why
    if prepared and movers:
        v["movers"] = {k: movers.get(k) for k in ("path", "method", "reason", "measured")}
        if (d / "movers" / "movers.png").exists():
            if stale(o / "movers.jpg", d / "movers" / "movers.png"):
                save(Image.open(d / "movers" / "movers.png").convert("RGB"), o / "movers.jpg")
            v["pictures"]["movers"] = rel(o / "movers.jpg")

    light_file = d / "light.json"
    light = json.loads(light_file.read_text()) if light_file.exists() else None
    v["light"] = {"series": light_series(light), "estimated": prepared and light is not None}
    if light and not prepared and light["frames"] and light["frames"][0]["sun"] != light["frames"][-1]["sun"]:
        a, b = light["frames"][0]["sun"], light["frames"][-1]["sun"]
        turn = math.degrees(math.atan2(b[0], b[2]) - math.atan2(a[0], a[2]))  # round the vertical
        v["light"]["sun_turn_deg"] = round(abs((turn + 180) % 360 - 180), 1)

    atlas, played = o / "atlas.jpg", d / ("movers/atlas.mp4" if (d / "movers" / "atlas.mp4").exists() else "atlas.mp4")
    if stale(atlas, played):  # the video the page plays: with moving things, the copy with their layer in the band
        # frame 85 (binary 1010101), so the frame code shows white squares; frame 0's are all black
        ffmpeg("-i", played, "-frames:v", 1, "-vf", rf"select=eq(n\,85),scale={WIDE}:-2", "-q:v", 3, atlas)
    v["pictures"]["atlas"] = rel(atlas)
    if (d / "reference.mp4").exists():
        v["reference"] = rel(d / "reference.mp4")
    return v


def tile(sheet_png):  # the first tile of a sheet (premultiplied), over black
    size = json.loads((sheet_png.parent / "clip.json").read_text())["object_sheet"]["tile"]
    img = Image.open(sheet_png).convert("RGBA").crop((0, 0, size, size))
    return Image.alpha_composite(Image.new("RGBA", img.size, (0, 0, 0, 255)), img)


def object_box(names):
    """[u0, v0, u1, v1]: the part of the 512 px tile any version's object covers in any frame (every fifth)."""
    boxes = [
        Image.open(f).getchannel("A").point(lambda x: 255 * (x > 8)).getbbox()
        for n in names
        for f in sorted((folder(n) / "object").glob("*.png"))[::5]
    ]
    u0, v0, u1, v1 = np.array(boxes).T
    return int(u0.min()), int(v0.min()), int(u1.max()), int(v1.max())


def around(box, aspect, margin):  # a box of the given width / height around box, with a margin, inside the 512 px tile
    u0, v0, u1, v1 = box
    h = min(512, round(max(v1 - v0, (u1 - u0) / aspect) * margin))
    w = min(512, round(h * aspect))
    x, y = int(np.clip((u0 + u1 - w) / 2, 0, 512 - w)), int(np.clip((v0 + v1 - h) / 2, 0, 512 - h))
    return x, y, x + w, y + h


def obj(name, item, box):
    """box: object_box() of all the item's versions, so exact and estimated pictures line up for the comparison."""
    d = folder(name)
    clip = json.loads((d / "clip.json").read_text())
    o = OUT / "obj" / name
    prepared = bool(clip.get("prepared"))
    # shortcut: the crop is measured in the 512 px tiles and applied to the source video, right only for 512 x 512 sources
    # (every listed object); scale it by the source's size when an object comes from another size of video.
    x0, y0, x1, y1 = around(box, 16 / 9, 1.3)  # the preview: only where the object is, 16:9
    crop = f"crop={x1 - x0}:{y1 - y0}:{x0}:{y0},"
    if prepared:
        videos(o, source_video(clip), crop=crop, also=CONFIG)
    else:
        videos(o, None, d / "object" / "%04d.png", 30, loop=clip["loop"], cutout=True, crop=crop, also=CONFIG)
    v = {
        "name": name,
        "kind": "estimated" if prepared else "exact",
        "loop": clip["loop"],
        "height_m": clip["object_height"],
        "px_per_m": round(clip["tile"]["px_per_m"], 1),
        "pictures": {},
    }
    v.update(
        {k: rel(o / f) for k, f in [("preview", "preview.mp4"), ("poster", "poster.jpg"), ("original", "original.mp4")]}
    )
    if prepared:
        v["source"] = clip["source"]
        v["stage_times"] = stage_times(d)
        v["run"] = run_facts(d)
        if v["run"]:  # the loop plays at the frame rate the matte stage converted the video to
            v.update(frames=clip["loop"], fps=v["run"].pop("fps"))

    first = d / "object" / "0000.png"
    rgba = Image.open(first).convert("RGBA")
    square = around(box, 1, 1.25)  # the process pictures: a square around the object, shown at 512 px

    def keep(img, out, quality=88):
        img.crop(square).resize((512, 512), Image.LANCZOS).convert("RGB").save(out, quality=quality)

    p = v["pictures"]
    if stale(o / "cutout.jpg", first, CONFIG):
        keep(Image.alpha_composite(checker(rgba.size, 8).convert("RGBA"), rgba), o / "cutout.jpg")
    if stale(o / "mask.jpg", first, CONFIG):
        keep(rgba.getchannel("A"), o / "mask.jpg", 92)
    if prepared and stale(
        o / "edge.png", first
    ):  # 64 x 64 px around the top of the mask, four times larger, pixels kept square
        a = np.asarray(rgba)[..., 3]
        rows, cols = np.nonzero(a > 8)
        top, mid = rows.min(), int(np.median(cols[rows < rows.min() + 6]))
        x, y = int(np.clip(mid - 32, 0, 448)), int(np.clip(top - 16, 0, 448))
        part = rgba.crop((x, y, x + 64, y + 64))
        Image.alpha_composite(checker(part.size, 4).convert("RGBA"), part).resize((256, 256), Image.NEAREST).save(
            o / "edge.png"
        )
    if stale(
        o / "foot.jpg", first, d / "clip.json", CONFIG
    ):  # a cross at the foot, a bar as tall as the object (px_per_m x height)
        img = Image.alpha_composite(Image.new("RGBA", rgba.size, (127, 127, 127, 255)), rgba).convert("RGB")
        g = ImageDraw.Draw(img)
        fu, fv = clip["tile"]["foot"]
        top_v = fv - clip["tile"]["px_per_m"] * clip["object_height"]
        g.line([(fu - 8, fv), (fu + 8, fv)], fill=ACCENT, width=2)
        g.line([(fu, fv - 8), (fu, fv + 8)], fill=ACCENT, width=2)
        x = min(square[2] - 8, rgba.getbbox()[2] + 8)
        g.line([(x, fv), (x, top_v)], fill=ACCENT, width=2)
        for yy in (fv, top_v):
            g.line([(x - 5, yy), (x + 5, yy)], fill=ACCENT, width=2)
        keep(img, o / "foot.jpg")
    p.update(cutout=rel(o / "cutout.jpg"), mask=rel(o / "mask.jpg"), foot=rel(o / "foot.jpg"))
    if prepared:
        p["edge"] = rel(o / "edge.png")

    sheet = next(
        (d / f for f in ["object_normal_sheet.png", "object_normal_model_sheet.png"] if (d / f).exists()), None
    )
    if sheet:
        if stale(o / "normals.jpg", sheet, CONFIG):
            keep(tile(sheet), o / "normals.jpg")
        p["normals"] = rel(o / "normals.jpg")
        v["normals"] = "exact" if sheet.name == "object_normal_sheet.png" else "model"
    return v


def list_runs():
    """Every run in data/runs/ of a config in configs/ as {(config, video): page name}; lists them for the live page like
    prep/run.py's make_run. Runs of a removed config stay on disk, unlisted."""
    runs, entries = {}, []
    for f in sorted(RUNS.glob("*/*/run.json")):
        r = json.loads(f.read_text())
        if not (ROOT / "configs" / f"{r['config']}.json").exists():
            continue
        name, d = f"{r['config']}.{r['video']}", f.parent
        runs[r["config"], r["video"]] = name
        entries.append(
            {"name": name, "path": rel(d), "kind": "object" if (d / "object_sheet.png").exists() else "background"}
        )
        depth = d / "depth" / "0000.json"
        scale = json.loads(depth.read_text()).get("inv_zc_max") if depth.exists() else None
        inputs = DATA / "inputs" / f"{r['video']}.json"
        setup = json.loads(inputs.read_text()).get("setup") if inputs.exists() else None
        page = {**({"depth": {"inv_zc_max": scale}} if scale else {}), **({"setup": setup} if setup else {})}
        settings = ROOT / "web" / "clips" / f"{name}.json"
        old = json.loads(settings.read_text()) if settings.exists() else {}
        if page and {**old, **page} != old:
            settings.write_text(json.dumps({**old, **page}))
    local = ROOT / "web" / "clips.local.json"
    listed = json.loads(local.read_text()) if local.exists() else []
    names = {e["name"] for e in entries}
    merged = [e for e in listed if e["name"] not in names] + entries
    if merged != listed:
        local.write_text(json.dumps(merged, indent=1))
    return runs


def score_texts():
    """{score: one line} from the table under "The scores" in docs/EVALUATION.md; a cell may name several scores or use *."""
    texts = {}
    for line in (ROOT / "docs" / "EVALUATION.md").read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 3 or not cells[0].startswith("`"):
            continue
        for k in BETTER:
            if any(fnmatch.fnmatch(k, pattern) for pattern in re.findall(r"`([^`]+)`", cells[0])):
                texts.setdefault(k, cells[2].replace("`", ""))
    return texts


def resolve(config, base):
    """The stages of a config with no run or result yet, as prep/run.py resolves them (without its checks and the methods'
    default params): BASE's entry for a stage it does not name or names with BASE's method, and BASE's runtime for a
    stage that names none."""
    stages = {}
    for s, d in base.items():
        e = config.get("stages", {}).get(s, {})
        base = d if e.get("method", d["method"]) == d["method"] else {}
        stages[s] = {
            "method": e.get("method", base.get("method")),
            "params": {**base.get("params", {}), **e.get("params", {})},
            "runtime": e.get("runtime", d.get("runtime", "local")),
        }
    return stages


def machine_name(m):
    cpu = re.sub(r"\((R|TM)\)", "", m["cpu"]).replace("  ", " ").strip()
    return f"{cpu}, {m['gpu']}" if m.get("gpu") else f"{cpu}, no GPU"


def stage_times(d):
    """Seconds per stage of the run in folder d (its run.json), with the machine named."""
    run = d / "run.json"
    return (
        [
            {k: r.get(k) for k in ("stage", "runtime", "seconds", "seconds_per_frame", "device")}
            | {"machine": machine_name(r["machine"])}
            for r in json.loads(run.read_text())["cost"]["stages"]
        ]
        if run.exists()
        else None
    )


def run_facts(d):
    """What preparing the run in folder d took, else None: `seconds`, its run.json's cost.seconds (the sum of the stages'
    own seconds: compute with loading the models, no waiting in a queue), `gpu`, the GPU every stage's machine had (None
    when they differ or there was none), and for an object `fps`, the frame rate its loop was made at."""
    run = d / "run.json"
    if not run.exists():
        return None
    cost = json.loads(run.read_text())["cost"]
    gpus = {r["machine"].get("gpu") for r in cost["stages"]}
    fps = next((r["settings"].get("fps") for r in cost["stages"] if r["stage"] == "matte"), None)
    return {"seconds": cost["seconds"], "gpu": gpus.pop() if len(gpus) == 1 else None} | ({"fps": fps} if fps else {})


def configs(runs, settings):
    """Every configs/<name>.json, BASE first: its stages (marked where they differ from BASE's), its runs by video, the
    cost of its runs of the cost case and its result."""
    files = sorted((ROOT / "configs").glob("*.json"), key=lambda f: (f.stem != BASE, f.stem))
    base = None
    out = []
    for f in files:
        raw = json.loads(f.read_text())
        result_file = ROOT / "results" / f"{f.stem}.{BENCH}.json"
        result = json.loads(result_file.read_text()) if result_file.exists() else None
        run_files = sorted(RUNS.glob(f"{f.stem}/*/run.json"))
        # the newest run's config first: a result may predate a stage (movers, plan 041)
        resolved = (json.loads(run_files[-1].read_text())["resolved"] if run_files else None) or (result or {}).get(
            "resolved"
        )
        stages = (resolved or {}).get("stages") or resolve(
            raw, base or {s: {**e, "runtime": "local"} for s, e in raw["stages"].items()}
        )
        if base is None:
            base = stages
        given = raw.get("stages", {})
        rows = [
            {
                "stage": s,
                **e,
                "differs": s in given
                and (
                    s not in base
                    or e["method"] != base[s]["method"]
                    or e["runtime"] != base[s]["runtime"]
                    or any(e["params"].get(k) != base[s]["params"].get(k) for k in given[s].get("params", {}))
                ),
            }
            for s, e in stages.items()
        ]
        records = []
        for video in settings["cost_case"].values():
            run = RUNS / f.stem / video / "run.json"
            if run.exists():
                records += json.loads(run.read_text())["cost"]["stages"]
        cost = None
        if records:
            slow = max(records, key=lambda r: r["seconds"])
            cost = {
                "seconds": round(sum(r["seconds"] for r in records), 2),
                "peak_mb": max(r["peak_mb"] for r in records),
                "slowest": {"stage": slow["stage"], "seconds": slow["seconds"]},
                "devices": sorted({r["device"] for r in records}),
                "machines": sorted({machine_name(r["machine"]) for r in records}),
                "stages": [
                    {
                        k: r.get(k)
                        for k in (
                            "stage",
                            "method",
                            "params",
                            "runtime",
                            "seconds",
                            "seconds_per_frame",
                            "peak_mb",
                            "device",
                        )
                    }
                    | {"machine": machine_name(r["machine"])}
                    for r in records
                ],
            }
        out.append(
            {
                "name": f.stem,
                "title": raw.get("title", f.stem),
                "description": raw.get("description", ""),
                "kind": raw.get("kind", "prepared"),
                "untested": bool(raw.get("untested")),
                "stages": rows,
                "runs": {v: n for (c, v), n in runs.items() if c == f.stem},
                "cost": cost,
                "result": result
                and {
                    "bench": result["bench"],
                    "date": result["date"],
                    "machine": machine_name(result["machine"]),
                    "summary": result["summary"],
                    "real_time": result["real_time"],
                },
            }
        )
    return out


def main():
    config = json.loads(CONFIG.read_text())
    runs = list_runs()
    pages = {
        e if isinstance(e, str) else e["name"]
        for f in ["web/clips.json", "web/clips.local.json"]
        if (ROOT / f).exists()
        for e in json.loads((ROOT / f).read_text())
    }
    catalog = {"backgrounds": [], "objects": []}
    for shelf, make in [("backgrounds", background), ("objects", obj)]:
        for item in config[shelf]:
            versions = []
            # the older versions named in the config, then this item's video as each config's run processed it
            names = item.get("versions", []) + [n for (c, v), n in runs.items() if v == item.get("video")]
            if shelf == "objects":
                box = object_box([n for n in names if (folder(n) / "clip.json").exists()])
            for name in names:
                if not (folder(name) / "clip.json").exists():
                    print(f"skipped {name}: no {rel(folder(name))}/clip.json", file=sys.stderr)
                    continue
                if name not in pages:
                    print(
                        f"warning: {name} is not in web/clips.json or web/clips.local.json, the stage cannot open it",
                        file=sys.stderr,
                    )
                v = make(name, item) if shelf == "backgrounds" else make(name, item, box)
                if folder(name).parent.parent == RUNS:
                    v["config"] = name.split(".")[0]
                versions.append(v)
            if versions:
                catalog[shelf].append(
                    {
                        **{k: item[k] for k in ["id", "title", "description"]},
                        "video": item.get("video"),
                        "tags": item.get("tags", []),
                        "reference_object": item.get("reference_object"),
                        "versions": versions,
                    }
                )
    texts = score_texts()
    catalog.update(
        configs=configs(runs, config),
        bench=BENCH,
        cost_case=config["cost_case"],
        not_on_stage=config.get("not_on_stage", []),  # configs whose runs the stages do not offer
        scores={k: {"better": way, "text": texts.get(k, "")} for k, way in BETTER.items()},
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "catalog.json").write_text(json.dumps(catalog, indent=1))
    n = sum(len(i["versions"]) for s in ("backgrounds", "objects") for i in catalog[s])
    print(
        f"{rel(OUT / 'catalog.json')}: {len(catalog['backgrounds'])} backgrounds, {len(catalog['objects'])} objects, "
        f"{n} versions, {len(catalog['configs'])} configs, {len(runs)} runs; {made} media files made"
    )


if __name__ == "__main__":
    main()
