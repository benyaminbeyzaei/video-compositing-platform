# Checks prep/run.py without running any model: the config loader's errors, which stage keys two configs share and
# which a changed setting changes, and the run folder's links. Run: prep/.venv/bin/python prep/test_run.py   (prints ok)
import json, os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assemble, run

VIDEOS = {"background": "b" * 40, "object": "o" * 40}
SETTINGS = run.stage_settings({}, {"object_height": 0.6}, 30.0)


def error(config):
    try:
        run.resolve(config, "t")
    except ValueError as e:
        return str(e)
    raise AssertionError(f"{config} was accepted")


def test_bad_names_are_refused():
    assert "unknown stage 'dept'" in error({"stages": {"dept": {"method": "fit"}}})
    assert "stage depth: no method 'fitt'; methods: agree, depthpro2, fit" in error({"stages": {"depth": {"method": "fitt"}}})
    run.cluster.SETTINGS = "/nonexistent/runtimes.local.json"
    assert "stage depth: runtime 'cluster' is not set up: copy runtimes.example.json" in error(
        {"stages": {"depth": {"runtime": "cluster"}}})
    assert "unknown key colour" in error({"colour": 1})
    assert "stage normals: method model has no param smoth" in error({"stages": {"normals": {"params": {"smoth": 1}}}})
    assert "needs a \"live\" entry" in error({"kind": "live"})
    assert "unknown stage 'matte'" in error({"kind": "live", "live": {"method": "chroma"}, "stages": {"matte": {}}})


def test_defaults_are_filled_in():
    c = run.resolve({"stages": {"depth": {"method": "fit"}}}, "t")
    assert c["stages"]["depth"] == {"method": "fit", "params": {}, "runtime": "local"}, c
    assert c["stages"]["normals"]["params"] == {"smooth": True}, c
    one = run.resolve({"stages": {"gbuffer": {"params": {"exact": True}}}}, "t")["stages"]["gbuffer"]["params"]
    assert one == {"depth_method": "agree", "exact": True}, one  # merged over the default's params
    assert run.resolve({}, "t")["stages"] == run.load_config("default")["stages"]
    live = run.resolve({"kind": "live", "live": {"method": "chroma", "params": {"t1": 0.06}}}, "t")
    assert list(live["stages"]) == ["plate", "camera", "light", "rows", "shadow", "gbuffer", "depth"], live


def changed(a, b):
    return [s for s in a if a[s] != b[s]]


def test_keys_are_shared_and_follow_what_changed():
    default = run.keys(run.load_config("default"), VIDEOS, SETTINGS)
    assert list(default) == list(run.INPUTS), default
    fit = run.keys(run.load_config("depth-fit"), VIDEOS, SETTINGS)
    assert changed(default, fit) == ["depth"], changed(default, fit)
    gb = run.keys(run.resolve({"stages": {"gbuffer": {"params": {"depth_method": "fit"}}}}, "t"), VIDEOS, SETTINGS)
    assert changed(default, gb) == ["gbuffer"]
    smooth = run.keys(run.resolve({"stages": {"normals": {"params": {"smooth": False}}}}, "t"), VIDEOS, SETTINGS)
    assert changed(default, smooth) == ["normals"]
    # a given camera height changes the camera and everything that reads it
    high = run.keys(run.load_config("default"), VIDEOS, run.stage_settings({"camera_height": 2.0}, {"object_height": 0.6}, 30.0))
    assert changed(default, high) == ["camera", "light", "shadow", "gbuffer", "depth"], changed(default, high)
    # a set-up saved from the page: the stages that use its camera; the sun alone changes nothing
    setup = {"f": 1200.0, "theta_deg": 8.0, "sun": [0, 1, 0], "shadow": [0.6, 0.6, 0.6]}
    saved = run.keys(run.load_config("default"), VIDEOS, run.stage_settings({"setup": setup}, {"object_height": 0.6}, 30.0))
    assert changed(default, saved) == ["shadow", "gbuffer", "depth"], changed(default, saved)
    sun = run.keys(run.load_config("default"), VIDEOS, run.stage_settings(
        {"setup": {**setup, "sun": [1, 0, 0]}}, {"object_height": 0.6}, 30.0))
    assert sun == saved
    # another object video or height: the object stages only; no object: no object stages
    other = run.keys(run.load_config("default"), {**VIDEOS, "object": "x" * 40}, SETTINGS)
    assert changed(default, other) == ["matte", "normals"]
    tall = run.keys(run.load_config("default"), VIDEOS, run.stage_settings({}, {"object_height": 1.8}, 30.0))
    assert changed(default, tall) == ["matte", "normals"]
    assert list(run.keys(run.load_config("default"), {**VIDEOS, "object": None}, SETTINGS)) == list(run.INPUTS)[:7]
    # a method's new VERSION: that stage and what reads it
    run.module("rows", "depth_models").VERSION += 1
    try:
        newer = run.keys(run.load_config("default"), VIDEOS, SETTINGS)
    finally:
        run.module("rows", "depth_models").VERSION -= 1
    assert changed(default, newer) == ["rows", "shadow"], changed(default, newer)
    run.metric_depth.VERSION += 1  # the shared depth code: every stage that uses it
    try:
        newer = run.keys(run.load_config("default"), VIDEOS, SETTINGS)
    finally:
        run.metric_depth.VERSION -= 1
    assert changed(default, newer) == ["shadow", "gbuffer", "depth"], changed(default, newer)


def test_every_config_loads_and_a_cluster_runtime_is_in_the_key():
    with tempfile.TemporaryDirectory() as tmp:
        run.cluster.SETTINGS = f"{tmp}/runtimes.json"
        json.dump({"cluster": {"helper": "tools/test_cluster_helper.sh"}}, open(run.cluster.SETTINGS, "w"))
        for name in run.configs():
            run.load_config(name)
        assert "runtimes.local.json has no runtime 'gpu'" in error({"stages": {"depth": {"runtime": "gpu"}}})
        gpu = run.load_config("default-gpu")
        assert not any(run.load_config(n)["untested"] for n in ("camera-moge2", "camera-geocalib", "depthpro2"))  # plan 034
    assert [s for s, e in gpu["stages"].items() if e["runtime"] == "cluster"] == ["camera", "rows", "matte", "normals"]
    ks, default = run.keys(gpu, VIDEOS, SETTINGS), run.keys(run.load_config("default"), VIDEOS, SETTINGS)
    assert ks["plate"] == default["plate"] and all(ks[s] != default[s] for s in ks if s != "plate"), (ks, default)
    assert not gpu["untested"]


def test_links_are_relative_and_leave_the_record_out():
    with tempfile.TemporaryDirectory() as root:
        src = f"{root}/store/rows/k1"
        os.makedirs(f"{src}/depth")
        for name in ("stage.json", "depth/rows.json"):
            json.dump({"name": name}, open(f"{src}/{name}", "w"))
        assemble.link([src], f"{root}/runs/c/v")
        target = os.readlink(f"{root}/runs/c/v/depth/rows.json")
        assert target == "../../../../store/rows/k1/depth/rows.json", target
        assert json.load(open(f"{root}/runs/c/v/depth/rows.json")) == {"name": "depth/rows.json"}
        assert not os.path.exists(f"{root}/runs/c/v/stage.json")


if __name__ == "__main__":
    test_bad_names_are_refused()
    test_defaults_are_filled_in()
    test_keys_are_shared_and_follow_what_changed()
    test_every_config_loads_and_a_cluster_runtime_is_in_the_key()
    test_links_are_relative_and_leave_the_record_out()
    print("ok")
