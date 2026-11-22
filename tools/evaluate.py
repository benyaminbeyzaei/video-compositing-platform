"""Scores one config on a frozen benchmark (bench/<bench>.json) and writes results/<config>.<bench>.json: the stages, the
final picture, the cost, and whether the config is fast enough for real time (docs/EVALUATION.md).
It prepares what is missing with prep/run.py, captures the page headless with tools/capture.mjs, measures it with
tools/measure.py, walks occluders with tools/occlusion_pass.mjs, times the page with tools/bench.mjs (a live config:
tools/check_live.mjs) and runs the stage scorers of prep/ through prep/score.py. A page server must run on --port.
Captures and their numbers are kept in data/out/p029-eval/ and reused (the folder of a prepared pair is named after its
runs' store keys, so another config with the same outputs reuses them).
Usage: .venv/bin/python tools/evaluate.py --config <name> [--bench v1] [--port 8000]
       .venv/bin/python tools/evaluate.py --compare <config> <config> [--bench v1]
       .venv/bin/python tools/evaluate.py --table        docs/results.md from results/default.v1.json and the others"""
import argparse
import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from measure import measure  # noqa: E402

OUT = Path("data/out/p029-eval")
PREP = "prep/.venv/bin/python"
# Every summary score and which way is better; --compare marks the better side from this table only.
BETTER = {
    "camera.horizon_px": "lower", "camera.tilt_deg": "lower", "camera.f_pct": "lower", "camera.walk_px": "lower",
    "depth.order_pct": "higher", "depth.edge_px": "lower", "rows.order_pct": "higher",
    "cutout.alpha": "lower", "cutout.alpha_edge": "lower", "cutout.alpha_flicker": "lower",
    "light.max_diff": "lower", "light.mean_diff": "lower",
    "shadow.stills_compass_deg": "lower", "shadow.stills_height_deg": "lower", "shadow.stills_darkness": "lower",
    "shadow.video_compass_deg": "lower", "shadow.video_height_deg": "lower", "shadow.video_darkness": "lower",
    "end_to_end.box": "lower", "end_to_end.flicker": "lower", "end_to_end.overlap": "lower",
    "end_to_end.occlusion_share_error": "lower", "end_to_end.occlusion_flips_off": "lower",
    "end_to_end.movers_right_pct": "higher",
    "cost.object_seconds_per_frame": "lower", "cost.page_frame_ms_p95": "lower",
}
CLOCK_JITTER_MS = 1  # a video frame presented on time reads 33.4 ms against a 33.3 ms budget (docs/REPORT.md, Frame rate)


def prep_json(*args):
    """One prep/score.py result (its last stdout line: model loaders may print before it)."""
    out = subprocess.run([PREP, "prep/score.py", *args], check=True, stdout=subprocess.PIPE, text=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def read(path):
    return json.loads(Path(path).read_text())


# ---- preparing the inputs ----
def prepare(config, case):
    """The case's input videos (made from the truth if missing) and the config's runs of them; the runs' folders."""
    inputs = Path("data/inputs")
    inputs.mkdir(parents=True, exist_ok=True)
    bg, obj = case["background"], case.get("object")
    if not any(Path(d, f"{bg['video']}.mp4").exists() for d in (inputs, Path("data/prepared/inputs"))):
        subprocess.run(["ffmpeg", "-v", "error", "-framerate", "30", "-start_number", "0", "-i", f"{bg['frames']}/%04d.png",
                        "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(inputs / f"{bg['video']}.mp4")], check=True)
    cmd = [PREP, "prep/run.py", "--config", config, "--background", bg["video"]]
    with_object = obj and read_config(config)["config"]["kind"] == "prepared"
    if with_object:
        if not (inputs / f"{obj['video']}.mp4").exists():
            shutil.copyfile(obj["from"], inputs / f"{obj['video']}.mp4")
        if not (inputs / f"{obj['video']}.json").exists():  # it may hold a saved set-up: never overwritten
            (inputs / f"{obj['video']}.json").write_text(json.dumps({"object_height": obj["object_height"]}) + "\n")
        cmd += ["--object", obj["video"]]
    runs = Path(f"data/runs/{config}")
    if not (runs / bg["video"] / "run.json").exists() or (with_object and not (runs / obj["video"] / "run.json").exists()):
        subprocess.run(cmd, check=True)
    else:  # the runs exist: prep/run.py only checks that the store still has every key (a few seconds)
        subprocess.run(cmd, check=True, capture_output=True)
    return runs / bg["video"], runs / obj["video"] if with_object else None


_configs = {}


def read_config(name):
    if name not in _configs:
        _configs[name] = prep_json("config", name)
    return _configs[name]


# ---- the final picture ----
def capture(folder, query, port, truth, track=None):
    """The page with query captured into folder, unless it holds every frame already; True when it was captured now."""
    if len(list(folder.glob("*.png"))) == read(f"{truth}/clip.json")["frames"]:
        return False
    cmd = ["node", "tools/capture.mjs", str(folder.relative_to("data/out")), "--query", query, "--port", str(port)]
    subprocess.run(cmd + (["--track", str(track)] if track else []), check=True)
    return True


def captured(folder, query, port, truth, track=None):
    """measure.py's numbers for the page with query, captured into folder unless it holds every frame already."""
    numbers = folder.with_suffix(".json")
    if capture(folder, query, port, truth, track):
        numbers.unlink(missing_ok=True)
    if not numbers.exists():
        masks = sorted(Path(f"{truth}/occluders").glob("*.png"))  # one, or one per frame where things move
        mask = masks if len(masks) > 1 else masks[0] if masks else None
        numbers.write_text(json.dumps(measure(folder, f"{truth}/reference", f"{truth}/track.json",
                                              mask_file=mask, clip_dir=truth), indent=2))
    m = read(numbers)
    o = m.get("error_overlap")
    return {"box": m["error_box"]["mean"], "box_max": m["error_box"]["max"], "flicker": m["flicker"]["mean"],
            "flicker_max": m["flicker"]["max"], "overlap": o["mean"] if o else None,
            "overlap_max": o["max"] if o else None, "detail": m["detail"], "query": query}


def scaled_walk(bg_run, case, folder):
    """The clip's walk scaled by h_estimated / h_true: a video does not show absolute scale (prep/score_background.py)."""
    k = read(f"{bg_run}/clip.json")["camera"]["h"] / read(f"{case['truth']}/clip.json")["camera"]["h"]
    path = folder / "walk.json"
    path.write_text(json.dumps({"scale": k, "frames": [{"x": f["x"] * k, "z": f["z"] * k}
                                                       for f in read(case["walk"])["frames"]]}))
    return path


def screen_walk(bg_run, walk, folder):
    """A walk file's frames moved so the object's foot lands on its true screen pixel ("foot") in every frame,
    turned into metres with the page's own camera (its clip.json, with a saved set-up's f and tilt): the object meets
    the moving things where the truth has them, however wrong the estimated camera is."""
    cam = read(f"{bg_run}/clip.json")["camera"]
    saved = Path(f"web/clips/{bg_run.parent.name}.{bg_run.name}.json")
    cam = {**cam, **{k: v for k, v in (read(saved).get("setup", {}) if saved.exists() else {}).items() if k in ("f", "theta_deg")}}
    t = math.radians(cam["theta_deg"])
    frames = []
    for f in read(walk)["frames"]:
        q = (f["foot"][1] - cam["cy"]) / cam["f"]
        d = cam["h"] / (q * math.cos(t) + math.sin(t))
        frames.append({"x": d * (f["foot"][0] - cam["cx"]) / cam["f"], "z": d * (math.cos(t) - q * math.sin(t))})
    path = folder / "screen-walk.json"
    path.write_text(json.dumps({"frames": frames}))
    return path


def movers(folder, pair, port, truth, walk, page_walk):
    """Is the right one in front where a moving thing overlaps the object (docs/EVALUATION.md, Moving things)? Three
    captures along page_walk (walk, the case's true positions, made screen-true for the page by screen_walk), without the cast shadow: the page (on), with hiding off (top: the object over everything) and
    without the object (bare). The object is drawn where top differs from bare; it is shown where on is nearer top than
    bare. Overlap: drawn and inside the truth's movers/ mask. The truth puts the object in front where its zc (the card
    at its true position in walk) is smaller than the exact depth there (depth/NNNN.exr, which has the moving things)."""
    sys.path.insert(0, "tools")
    import numpy as np
    from PIL import Image
    from make_depth_png import read_exr
    queries = {"on": "shadow=0", "top": "shadow=0&occlusion=0", "bare": "noobject=1"}
    for k, q in queries.items():
        capture(folder / f"movers-{k}", f"{pair}&{q}", port, truth, page_walk)
    cam, track = read(f"{truth}/clip.json")["camera"], read(walk)["frames"]
    t = math.radians(cam["theta_deg"])
    n = {"front": 0, "front_right": 0, "behind": 0, "behind_right": 0}
    frames = []
    for i, f in enumerate(track):
        mask = np.asarray(Image.open(f"{truth}/movers/{i:04d}.png").convert("L")) > 127
        on, top, bare = (np.asarray(Image.open(folder / f"movers-{k}" / f"{i:04d}.png").convert("RGB"), np.int32) for k in queries)
        drawn = np.abs(top - bare).sum(axis=2) > 30
        overlap = drawn & mask
        if not overlap.any():
            continue
        shown = np.abs(on - top).sum(axis=2) < np.abs(on - bare).sum(axis=2)
        front = (cam["h"] * math.sin(t) + f["z"] * math.cos(t)) < read_exr(f"{truth}/depth/{i:04d}.exr")
        for side, where in (("front", overlap & front), ("behind", overlap & ~front)):
            n[side] += int(where.sum())
            n[f"{side}_right"] += int((where & (shown == front)).sum())
        frames.append(i)
    total = n["front"] + n["behind"]
    pct = lambda a, b: round(100 * a / b, 2) if b else None
    return {"right_pct": pct(n["front_right"] + n["behind_right"], total), "pixels": total, "frames": frames,
            "object_in_front_right_pct": pct(n["front_right"], n["front"]), "object_in_front_pixels": n["front"],
            "object_behind_right_pct": pct(n["behind_right"], n["behind"]), "object_behind_pixels": n["behind"]}


def project(cam, x, z):
    """The screen pixel of ground point (x, z) (render/README.md's camera)."""
    t = math.radians(cam["theta_deg"])
    zc = cam["h"] * math.sin(t) + z * math.cos(t)
    return cam["cx"] + cam["f"] * x / zc, cam["cy"] + cam["f"] * (cam["h"] * math.cos(t) - z * math.sin(t)) / zc


def occlusion(page_obj, page_bg, passes, truth, port, screen, extra=""):
    """occlusion_pass.mjs's passes against the truth: per pass flips (page, truth) and mean |share - truth|."""
    clip = Path(truth).name
    if screen:  # the true positions as screen pixels, walked with the page's own camera
        cam = read(f"{truth}/clip.json")["camera"]
        passes = [[*project(cam, x0, z0), *project(cam, x1, z1)] for x0, z0, x1, z1 in passes]
    cmd = ["node", "tools/occlusion_pass.mjs", "--obj", page_obj, "--bg", page_bg, "--port", str(port), "--truth", clip,
           *(["--screen"] if screen else []), *(["--query", extra] if extra else []),
           *[f"--pass={','.join(f'{v:g}' for v in p)}" for p in passes]]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    rows = [{"flips": int(a), "truth_flips": int(b), "share_error": float(c)} for a, b, c in
            re.findall(r"flips (\d+); truth: min [\d.]+, flips (\d+), mean \|share - truth\| ([\d.]+)", out)]
    assert len(rows) == len(passes), out
    return {"passes": rows, "share_error": sum(r["share_error"] for r in rows) / len(rows),
            "flips_off": sum(abs(r["flips"] - r["truth_flips"]) for r in rows)}


def cached(path, make):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(make(), indent=2))
    return read(path)


# ---- cost and the real-time verdict ----
def stage_costs(run):
    """Per stage of a run (its run.json): the video, seconds, seconds per frame where it applies, peak memory (and GPU memory on a
    GPU), device, machine."""
    keep = ("stage", "method", "runtime", "seconds", "seconds_per_frame", "frames", "peak_mb", "gpu_peak_mb", "gpu_process_mb",
            "device", "machine")
    return [{"video": Path(run).name} | {k: r[k] for k in keep if k in r} for r in read(f"{run}/run.json")["cost"]["stages"]]


def bench_page(query, port):
    """tools/bench.mjs, one headless run without waiting for an idle machine; the frame times and the load."""
    out = subprocess.run(["node", "tools/bench.mjs", "--window", "headless", "--runs", "1", "--no-wait", "--port", str(port),
                          "--query", query], check=True, capture_output=True, text=True).stdout
    r = json.loads(out.strip().splitlines()[-1])
    return {"query": query, "frame_ms_median": r["median"], "frame_ms_p95": r["p95"], "skipped": r["skipped"],
            "display_ms_median": r["display_median"], "display_ms_p95": r["display_p95"], "load": r["load"],
            "renderer": r["renderer"]}


def real_time(kind, object_stages, page, fps, machine):
    """The verdict (docs/EVALUATION.md, Real time). object_stages: [{"stage", "seconds_per_frame"}] of the frame-by-frame
    stages on the object side (a live config: the live method on the page); page: {"frame_ms_p95"}; fps: the video's."""
    budget = 1 / fps
    stages = {s["stage"]: {"seconds_per_frame": s["seconds_per_frame"], "fps": round(1 / s["seconds_per_frame"], 3),
                           "fast_enough": s["seconds_per_frame"] < budget,
                           "times_over_budget": round(s["seconds_per_frame"] / budget, 2)} for s in object_stages}
    page_ok = page is not None and page["frame_ms_p95"] <= 1000 * budget + CLOCK_JITTER_MS
    fast = page_ok and bool(stages) and all(s["fast_enough"] for s in stages.values())
    verdict = ("yes" if fast else "no") if kind == "live" else "no (prepared ahead)"
    return {"real_time": verdict, "machine": machine, "budget_ms": round(1000 * budget, 2), "object_stages": stages,
            "page": {"frame_ms_p95": page and page["frame_ms_p95"], "fast_enough": page_ok},
            "background": "background stages are prepared once per video and do not count against real time"}


# ---- one config ----
def evaluate(config, bench, port):
    b = read(f"bench/{bench}.json")
    c = read_config(config)
    kind = c["config"]["kind"]
    cases, object_stages, page, fps = {}, [], None, None
    for case in b["cases"]:
        name, truth, r = case["name"], case["truth"], {"stages": {}, "end_to_end": {}, "cost": {}}
        print(f"== {name}", flush=True)
        if case["inputs"] == "exact":  # the rendered clip on the page: the same for every config
            for v in case["variants"]:
                label, switches = b["variants"][v]
                query = f"obj={Path(truth).name}&bg={Path(truth).name}" + (f"&{switches}" if switches else "")
                r["end_to_end"][v] = captured(OUT / "exact" / Path(truth).name / v, query, port, truth)
            if "occlusion" in case["scores"]:
                clip = Path(truth).name
                folder = OUT / "exact" / clip
                r["end_to_end"]["ours"]["occlusion"] = cached(folder / "occlusion-ours.json", lambda: occlusion(
                    clip, clip, b["passes"][clip], truth, port, False))
                r["end_to_end"]["plain"]["occlusion"] = cached(folder / "occlusion-plain.json", lambda: occlusion(
                    clip, clip, b["passes"][clip], truth, port, False, "occlusion=0"))
        elif case["inputs"] == "videos":
            try:
                bg_run, obj_run = prepare(config, case)
            except subprocess.CalledProcessError as e:  # a method's own output can break a later stage: a result, kept
                err = (e.stderr or b"").decode().strip()  # set only when the runs existed and the output was captured
                print(err)
                r["error"] = f"prep/run.py failed (exit {e.returncode}){': ' + err.splitlines()[-1] if err else ''}; no run, so no scores for this case"
                cases[name] = r
                continue
            clip = Path(truth).name
            r["runs"] = [str(bg_run)] + ([str(obj_run)] if obj_run else [])
            if "camera" in case["scores"]:
                r["stages"]["camera"] = prep_json("camera", str(bg_run), clip)
            if "shadow" in case["scores"]:
                r["stages"]["shadow"] = prep_json("shadow", str(bg_run), clip)
            if "light" in case["scores"]:
                r["stages"]["light"] = prep_json("light", f"{bg_run}/light.json", clip)
            r["cost"]["stages"] = stage_costs(bg_run)
            r["movers"] = read(f"{bg_run}/clip.json").get("movers")  # the path the video took and why
            if obj_run:
                r["stages"]["cutout"] = prep_json("cutout", str(obj_run), clip)
                r["cost"]["stages"] += stage_costs(obj_run)
                object_stages = object_stages or [s for s in stage_costs(obj_run) if "seconds_per_frame" in s]
                fps = fps or read(f"{bg_run}/clip.json")["fps"]
                keys = read(f"{bg_run}/run.json")["keys"], read(f"{obj_run}/run.json")["keys"]
                folder = OUT / "runs" / hashlib.sha1(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:12]
                folder.mkdir(parents=True, exist_ok=True)
                pair = f"obj={config}.{obj_run.name}&bg={config}.{bg_run.name}"
                walk = scaled_walk(bg_run, case, folder)
                for v in case["variants"]:
                    switches = b["variants"][v][1]
                    r["end_to_end"][v] = captured(folder / v, pair + (f"&{switches}" if switches else ""), port, truth, walk)
                r["end_to_end"]["walk_scale"] = read(walk)["scale"]
                if "occlusion" in case["scores"]:
                    names = f"{config}.{obj_run.name}", f"{config}.{bg_run.name}"
                    r["end_to_end"]["ours"]["occlusion"] = cached(folder / "occlusion-ours.json", lambda: occlusion(
                        *names, b["passes"][clip], truth, port, True))
                    r["end_to_end"]["plain"]["occlusion"] = cached(folder / "occlusion-plain.json", lambda: occlusion(
                        *names, b["passes"][clip], truth, port, True, "occlusion=0"))
                if "movers" in case["scores"]:
                    r["end_to_end"]["ours"]["movers"] = cached(folder / "movers.json", lambda: movers(
                        folder, pair, port, truth, case["movers_walk"], screen_walk(bg_run, case["movers_walk"], folder)))
                if "page_cost" in case["scores"]:
                    page = r["cost"]["page"] = bench_page(pair, port)
            elif case.get("object"):
                r["note"] = "a live config has no prepared object: no cut-out, final picture or page cost here"
        elif case["inputs"] == "stills":
            st = c["config"]["stages"]
            if "depth" in case["scores"]:
                m = st["depth"]["method"]
                per = cached(OUT / "stills" / f"depth-{m}.json", lambda: prep_json("depth-stills", m))
                if per is None:  # shortcut: the stills' model outputs live in data/prepared/; add the model there to score it
                    r["note"] = f"depth method {m} has no recipe on the stills (prep/score_depth.py, METHOD_ON_STILLS): not scored"
                else:
                    assert sorted(per) == sorted(case["stills"]), f"{name}: the scorer's scenes {sorted(per)} are not the bench's"
                    r["stages"]["depth"] = {s: {"order": v["order"], "edge": v["edge"]} for s, v in per.items()}
                    if st["rows"]["method"] == "depth_models":
                        r["stages"]["rows"] = {s: {"order": v["rows_order"]} for s, v in per.items()}
            if "shadow" in case["scores"] and st["shadow"]["method"] == "scene":
                r["stages"]["shadow"] = cached(OUT / "stills" / "shadow-scene.json", lambda: prep_json("shadow-stills"))
                assert list(r["stages"]["shadow"]) == case["stills"], f"{name}: the scorer's stills are not the bench's"
        elif case["inputs"] == "live":
            if kind != "live":
                continue
            live = c["config"]["live"]
            query = "&".join([f"method={live['method']}"] + [f"{k}={v}" for k, v in live["params"].items()])
            out = OUT / "live" / (hashlib.sha1(query.encode()).hexdigest()[:12] + ".json")
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["node", "tools/check_live.mjs", "--clip", truth, "--bg", case["background"], "--frames",
                                case["frames"], "--port", str(port), "--query", query, "--out", str(out)], check=True)
            k = read(out)
            # check_live.mjs's alpha errors are 0-1; times 255 for the cut-out scale. Its edge band is 3 px around alpha 0.5.
            r["stages"]["cutout"] = {"alpha": 255 * k["mae_tile"], "alpha_edge": 255 * k["mae_band"], "alpha_flicker": None,
                                     "alpha_box": 255 * k["mae_box"]}
            lb = k["bench"]["live"]
            page = r["cost"]["page"] = {"query": f"bg={case['background']}&live=<green clip>&{query}", "frame_ms_median": lb["median"],
                                        "frame_ms_p95": lb["p95"], "skipped": lb["skipped"],
                                        "display_ms_median": lb["display_median"], "display_ms_p95": lb["display_p95"],
                                        "key_ms_median": lb["key_ms_median"], "key_ms_p95": lb["key_ms_p95"],
                                        "renderer": lb["renderer"]}
            object_stages = [{"stage": f"live {live['method']} key", "seconds_per_frame": lb["key_ms_p95"] / 1000}]
            fps = read(f"data/clips/{case['background']}/clip.json")["fps"]
        cases[name] = r
    result = {"config": config, "resolved": c["config"], "bench": bench, "versions": c["versions"],
              "date": time.strftime("%Y-%m-%d %H:%M"), "machine": c["machine"], "cases": cases}
    result["summary"] = summary(cases)
    result["real_time"] = real_time(kind, object_stages, page, fps or 30, c["machine"])
    Path("results").mkdir(exist_ok=True)
    path = Path(f"results/{config}.{bench}.json")
    path.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {path}: real time {result['real_time']['real_time']}")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def summary(cases):
    """One number per score of BETTER: means over the cases (camera errors as absolute values)."""
    st = lambda part: [c["stages"][part] for c in cases.values() if part in c["stages"]]
    cam, light, cut = st("camera"), st("light"), st("cutout")
    first = lambda part, videos: next((c["stages"][part] for c in cases.values()
                                       if part in c["stages"] and ("runs" in c) == videos), {})
    depth, rows, sh_stills = first("depth", False), first("rows", False), first("shadow", False)
    sh_video = [c["stages"]["shadow"] for c in cases.values() if "runs" in c and "shadow" in c["stages"]]
    videos = [c["end_to_end"]["ours"] for c in cases.values() if c.get("runs") and "ours" in c["end_to_end"]]
    occl = [e["occlusion"] for e in videos if "occlusion" in e]
    obj_spf = [s["seconds_per_frame"] for c in cases.values() for s in c["cost"].get("stages", [])
               if s["stage"] in ("matte", "normals")]
    pages = [c["cost"]["page"] for c in cases.values() if "page" in c["cost"]]
    s = {
        "camera.horizon_px": mean([abs(x["horizon_px"]) for x in cam]), "camera.tilt_deg": mean([abs(x["theta_deg"]) for x in cam]),
        "camera.f_pct": mean([abs(x["f_pct"]) for x in cam]), "camera.walk_px": mean([x["foot_mean_px"] for x in cam]),
        "depth.order_pct": mean([100 * v["order"] for v in depth.values()]), "depth.edge_px": mean([v["edge"] for v in depth.values()]),
        "rows.order_pct": mean([100 * v["order"] for v in rows.values()]),
        "cutout.alpha": mean([x["alpha"] for x in cut]), "cutout.alpha_edge": mean([x["alpha_edge"] for x in cut]),
        "cutout.alpha_flicker": mean([x["alpha_flicker"] for x in cut]),
        "light.max_diff": mean([x["max"] for x in light]), "light.mean_diff": mean([x["mean"] for x in light]),
        "shadow.stills_compass_deg": mean([v["compass_error"] for v in sh_stills.values()]),
        "shadow.stills_height_deg": mean([v["height_error"] and abs(v["height_error"]) for v in sh_stills.values()]),
        "shadow.stills_darkness": mean([v["darkness_error"] for v in sh_stills.values()]),
        "shadow.video_compass_deg": mean([x["compass_error"] for x in sh_video]),
        "shadow.video_height_deg": mean([x["height_error"] and abs(x["height_error"]) for x in sh_video]),
        "shadow.video_darkness": mean([x["darkness_error"] for x in sh_video]),
        "end_to_end.box": mean([e["box"] for e in videos]), "end_to_end.flicker": mean([abs(e["flicker"]) for e in videos]),  # negative: changes less than the truth
        "end_to_end.overlap": mean([e["overlap"] for e in videos]),
        "end_to_end.occlusion_share_error": mean([o["share_error"] for o in occl]),
        "end_to_end.occlusion_flips_off": mean([o["flips_off"] for o in occl]),
        "end_to_end.movers_right_pct": mean([e["movers"]["right_pct"] for e in videos if "movers" in e]),
        # shortcut: the sum over the object stages of the first prepared pair; a config with per-video costs needs a mean
        "cost.object_seconds_per_frame": sum(obj_spf[:2]) if obj_spf else None,
        "cost.page_frame_ms_p95": mean([p["frame_ms_p95"] for p in pages]),
    }
    assert set(s) == set(BETTER)
    return s


# ---- two configs ----
def compare(a, b, bench):
    ra, rb = read(f"results/{a}.{bench}.json"), read(f"results/{b}.{bench}.json")
    print(f"{'score':36} {'better':6} {a:>12} {b:>12} {'difference':>11}  better side")
    for k, way in BETTER.items():
        x, y = ra["summary"][k], rb["summary"][k]
        if x is None and y is None:
            continue
        if x is None or y is None:
            print(f"{k:36} {way:6} {fmt(x):>12} {fmt(y):>12} {'':>11}  only one has it")
            continue
        d = y - x
        side = "same" if abs(d) < 1e-9 else (a if (d > 0) == (way == "lower") else b)
        print(f"{k:36} {way:6} {fmt(x):>12} {fmt(y):>12} {d:+11.4f}  {side}")
    for r in (ra, rb):
        print(f"{r['config']}: real time {r['real_time']['real_time']} on {r['machine']['cpu']} "
              f"(GPU {r['machine']['gpu'] or 'none'}); page p95 {r['real_time']['page']['frame_ms_p95']} ms, budget "
              f"{r['real_time']['budget_ms']} ms")


def fmt(v):
    return "-" if v is None else f"{v:.4f}"


# ---- docs/results.md ----
def table():
    r = read("results/default.v1.json")
    variants = read("bench/v1.json")["variants"]
    lines = ["| clip | variant | object box mean / max | extra flicker mean / max | overlap region mean / max | detail |",
             "|---|---|---|---|---|---|"]

    def line(clip, label, m):
        overlap = f"{m['overlap']:.3f} / {m['overlap_max']:.3f}" if m["overlap"] is not None else "-"
        lines.append(f"| {clip} | {label} | {m['box']:.3f} / {m['box_max']:.3f} | {m['flicker']:.3f} / {m['flicker_max']:.3f} "
                     f"| {overlap} | {m['detail']:.3f} |")
    for name, c in r["cases"].items():
        if "runs" in c or not any(k in variants for k in c["end_to_end"]):
            continue
        for v, m in c["end_to_end"].items():
            line(name, variants[v][0], m)
        videos = r["cases"].get(f"{name} from videos")
        if videos:
            line(name, "ours from plain videos", videos["end_to_end"]["ours"])
    xs = [read(path) for path in sorted(Path("results").glob("*.v1.json"))]
    configs = ["| score | better | " + " | ".join(x["config"] for x in xs) + " |", "|---|---|" + "---|" * len(xs),
               "| kind | | " + " | ".join(x["resolved"]["kind"] for x in xs) + " |"]
    configs += [f"| {k} | {way} | " + " | ".join(fmt(x["summary"][k]) for x in xs) + " |" for k, way in BETTER.items()]
    configs.append("| **real time** | | " + " | ".join(x["real_time"]["real_time"] for x in xs) + " |")
    old = Path("docs/results.md").read_text()
    kept = old[old.find("\n## Light estimated"):]  # sections written from other tools (plans 019, 018, 022) stay
    Path("docs/results.md").write_text(f"""# Results

Written by `tools/evaluate.py --table` from the result files `results/<config>.v1.json` (`docs/EVALUATION.md` says what
every score means and how to run it). The table below is the default config on bench v1: every row is the live page
captured frame by frame with `tools/capture.mjs` along the clip's scripted walk and measured against the clip's
`reference/` with `tools/measure.py`; each row's page address is in the result file.

- **object box**: mean absolute colour difference (0-255) in a box around the object, mean and worst frame.
- **extra flicker**: how much more the object box changes from frame to frame than in the reference (0-255); negative
  when the box changes less than the reference (for example with no object at all).
- **overlap region**: the error where the object box overlaps the trees and bench of `park-v1` (its occluder mask).
- **detail**: mean brightness-gradient strength inside the object (the reference's object mask, shrunk 2 px) in the
  page's frames divided by the reference's; 1.0 is as sharp as the truth, below 1 blurrier. Valid only where the
  reference's object has the outline of the flat picture the page draws (`docs/REPORT.md`, Resolution and detail).
- **ours from plain videos**: background and object prepared by `prep/` with the default config from two videos with
  only the object's height given; the walk is scaled by the estimated camera height over the true one. Where the
  estimated camera puts the object far from the true box, the box error mostly measures background (`docs/REPORT.md`).

{chr(10).join(lines)}

## Every config on bench v1

One column per result file: the summary scores (`docs/EVALUATION.md`, The scores, says which way is better for each) and
the real-time verdict, which holds only for the machine named in the file. Compare two with
`.venv/bin/python tools/evaluate.py --compare <config> <config>`.

{chr(10).join(configs)}
{kept}""")
    print("wrote docs/results.md")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config")
    p.add_argument("--compare", nargs=2, metavar="CONFIG")
    p.add_argument("--table", action="store_true")
    p.add_argument("--bench", default="v1")
    p.add_argument("--port", default=8000, type=int)
    a = p.parse_args()
    if a.compare:
        compare(*a.compare, a.bench)
    elif a.table:
        table()
    elif a.config:
        evaluate(a.config, a.bench, a.port)
    else:
        p.error("give --config, --compare or --table")


if __name__ == "__main__":
    main()
