# Checks prep/pair.py's size logic, its reused-name stop and its camera and recipe records without running any model: every step's
# output exists, so each is skipped. Run: prep/.venv/bin/python prep/test_pair.py      (prints ok)
import contextlib, io, json, os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assemble, pair
from shadow import scene as shadow

CAM = {"f": 1000.0, "cx": 640, "cy": 360, "h": 1.6, "theta_deg": 5.0}


def run(*flags):
    sys.argv = ["pair.py", f"{pair.ROOT}/bg.mp4", f"{pair.ROOT}/obj.mp4", "--name", "t", *flags]
    out = io.TextIOWrapper(io.BytesIO())  # pair.py reconfigures stdout, which a StringIO cannot
    with contextlib.redirect_stdout(out):
        pair.main()
    out.flush()
    return out.buffer.getvalue().decode()


def make_pair(root):
    """A finished pair t-bg, t-obj in root/prepared whose G-buffer and depth were made with CAM."""
    pair.ROOT, pair.PREP = root, os.path.join(root, "prepared")
    for d in ("t-bg/gbuffer", "t-bg/depth", "t-obj", "../web"):
        os.makedirs(os.path.join(pair.PREP, d), exist_ok=True)
    for name, data in (("t-bg/plate.json", {"fps": 30}),
                       ("t-bg/camera.json", {"camera": CAM, "warnings": [], "confidence": "low"}),
                       ("t-bg/shadow.json", {"shadow_recipe": shadow.current(CAM)}),
                       ("t-obj/matte.json", {"object_height": 0.6, "tile": {"px_per_m": 181.667}}),
                       ("t-bg/gbuffer/gbuffer.json", {"estimated": {"camera": pair.made_with(CAM), "recipe": pair.recipe()}}),
                       ("t-bg/depth/0000.json", {"camera": pair.made_with(CAM), "recipe": pair.recipe()}),
                       ("t-bg/depth/rows.json", {"recipe": pair.ROWS_RECIPE})):
        json.dump(data, open(os.path.join(pair.PREP, name), "w"))
    for name in ("t-obj/object_normal_model_sheet.png", "t-bg/light.json", "t-bg/depth/0000.png", "t-bg/depth/rows.png",
                 "t-bg/depth/shadow_mask.png",
                 "../bg.mp4", "../obj.mp4"):
        open(os.path.join(pair.PREP, name), "w").close()


def test_height_round_trip_and_low_confidence_note():
    with tempfile.TemporaryDirectory() as root:
        make_pair(root)
        ppm = lambda: json.load(open(os.path.join(pair.PREP, "t-obj", "clip.json")))["tile"]["px_per_m"]
        printed = run("--object-height", "1.2", "--depth")
        assert abs(ppm() - 90.8335) < 1e-6, ppm()
        assert ("confidence low" in printed and "normals: skipped" in printed and "gbuffer: skipped" in printed
                and "depth: skipped" in printed and "rows: skipped" in printed and "shadow: skipped" in printed
                and "&normals=model" in printed), printed
        run()  # no flag: the size stays
        assert abs(ppm() - 90.8335) < 1e-6, ppm()
        run("--object-height", "0.6")
        assert abs(ppm() - 181.667) < 1e-6, ppm()
        entries = json.load(open(os.path.join(root, "web", "clips.local.json")))
        assert [e["name"] for e in entries] == ["t-bg", "t-obj"], entries


def test_camera_change_remakes_depth_and_gbuffer():
    with tempfile.TemporaryDirectory() as root:
        make_pair(root)
        ran, real_step = [], pair.step
        pair.step = lambda label, output, args, force: ran.append(label) if force or not os.path.exists(output) else None
        try:
            run("--depth")
            assert ran == [], ran
            run("--depth", "--camera-height", "2.0")  # a new height: all three are baked with the old one
            assert ran == ["shadow", "gbuffer", "depth"], ran
        finally:
            pair.step = real_step


def test_older_recipe_remakes_depth_and_gbuffer():
    with tempfile.TemporaryDirectory() as root:
        make_pair(root)
        pair.update_json(f"{pair.PREP}/t-bg/depth/0000.json", lambda d: d.update(recipe=pair.recipe("fit")))
        pair.update_json(f"{pair.PREP}/t-bg/gbuffer/gbuffer.json", lambda d: d["estimated"].pop("recipe"))  # before plan 022
        pair.update_json(f"{pair.PREP}/t-bg/depth/rows.json", lambda d: d.update(recipe={"method": "rows", "version": 0}))
        ran, real_step = [], pair.step
        pair.step = lambda label, output, args, force: ran.append(label) if force or not os.path.exists(output) else None
        try:
            printed = run("--depth")
        finally:
            pair.step = real_step
        assert ran == ["rows", "shadow", "gbuffer", "depth"], ran  # the shadow reads the rows
        assert "rows: made again, the recipe changed" in printed and "depth: made again, the recipe changed" in printed and "gbuffer: made again, the recipe changed" in printed, printed


def test_new_object_video_drops_saved_size():
    with tempfile.TemporaryDirectory() as root:
        make_pair(root)
        other = f"{root}/other.mp4"
        open(other, "w").write("another object")
        json.dump({"input": pair.input_record(other)}, open(f"{pair.PREP}/t-obj/clip.json", "w"))
        os.makedirs(f"{root}/web/clips")
        open(f"{root}/web/clips/t-bg.json", "w").write('{"objects": {"t-obj": {"object_height": 2}}}')
        real_step = pair.step
        pair.step = lambda label, output, args, force: force
        try:
            run("--force")
        finally:
            pair.step = real_step
        assert not os.path.exists(f"{root}/web/clips/t-bg.json")
        assert json.load(open(f"{pair.PREP}/t-bg/clip.json"))["version"] == 2
        assert json.load(open(f"{pair.PREP}/t-obj/clip.json"))["input"] == pair.input_record(f"{root}/obj.mp4")


def test_reused_name_stops_and_force_replaces():
    with tempfile.TemporaryDirectory() as root:
        folder, video, other = f"{root}/prepared/x-bg", f"{root}/a.mp4", f"{root}/b.mp4"
        os.makedirs(folder)
        for v in (video, other):
            open(v, "w").write(v)
        json.dump({"input": pair.input_record(video), "version": 3}, open(f"{folder}/clip.json", "w"))
        pair.ROOT = root
        assert pair.check_input(folder, video, False) == 3  # the same video: carry on
        try:
            pair.check_input(folder, other, False)
            raise AssertionError("a different video must stop the run")
        except SystemExit as e:
            assert "--force" in str(e) and "a.mp4" in str(e) and "b.mp4" in str(e), e
        os.makedirs(f"{root}/web/clips")
        open(f"{root}/web/clips/x-bg.json", "w").write("{}")
        assert pair.check_input(folder, other, True) == 4
        assert not os.path.exists(f"{root}/web/clips/x-bg.json")


def test_split_then_assemble_gives_the_same_clip():
    """A folder made before the stages: splitting its clip.json and assembling it again changes no value."""
    bg = {"name": "x-bg", "prepared": True, "source": "a.mp4", "input": {"path": "/a.mp4", "size": 1, "mtime": 2.0},
          "version": 2, "width": 1280, "height": 720, "fps": 30, "frames": 150, "camera": CAM, "confidence": "low",
          "horizon_spread_px": 40.0, "occlusion": "off", "camera_motion_px": 4.0, "scale_source": "given",
          "estimates": {"sky_edge": {"horizon_v": 300.0}}, "warnings": ["camera uncertain", "the camera moves up to 4 px"],
          "sun": [0.0, 0.6, 0.8], "atlas": {"width": 1280, "height": 1232}, "sun_source": "estimated",
          "sun_confidence": "high", "shadow": [0.5, 0.5, 0.6], "shadow_source": "estimated", "sun_estimates": {},
          "shadow_warnings": [], "shadow_recipe": shadow.current(CAM)}
    obj = {"name": "x-obj", "prepared": True, "source": "o.mp4", "method": "birefnet", "loop": 30, "object_height": 0.6,
           "height_source": "given", "tile": {"size": 512, "foot": [1, 2], "px_per_m": 10}, "sun": None,
           "object_sheet": {"columns": 8}, "input": {"path": "/o.mp4"}}
    with tempfile.TemporaryDirectory() as root:
        for clip in bg, obj:
            os.makedirs(f"{root}/{clip['name']}")
            json.dump(clip, open(f"{root}/{clip['name']}/clip.json", "w"))
            assemble.split(f"{root}/{clip['name']}")
        assemble.background(f"{root}/x-bg", 2)
        assemble.obj(f"{root}/x-obj", obj["input"])
        assert json.load(open(f"{root}/x-bg/clip.json")) == bg, json.load(open(f"{root}/x-bg/clip.json"))
        assert json.load(open(f"{root}/x-obj/clip.json")) == obj, json.load(open(f"{root}/x-obj/clip.json"))


if __name__ == "__main__":
    test_height_round_trip_and_low_confidence_note()
    test_camera_change_remakes_depth_and_gbuffer()
    test_older_recipe_remakes_depth_and_gbuffer()
    test_new_object_video_drops_saved_size()
    test_reused_name_stops_and_force_replaces()
    test_split_then_assemble_gives_the_same_clip()
    print("ok")
