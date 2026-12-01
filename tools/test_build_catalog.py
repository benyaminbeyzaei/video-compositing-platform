import json

import build_catalog as bc
from evaluate import BETTER


def test_every_score_has_its_explanation():
    texts = bc.score_texts()
    assert set(texts) == set(BETTER) and all(texts.values())


def test_resolve_keeps_the_base_where_the_method_is_the_same():
    base = {
        "camera": {"method": "sky_and_depth", "params": {"a": 1}, "runtime": "local"},
        "matte": {"method": "birefnet", "params": {}, "runtime": "local"},
    }
    out = bc.resolve({"stages": {"camera": {"method": "moge2", "runtime": "cluster"}}}, base)
    assert out["camera"] == {"method": "moge2", "params": {}, "runtime": "cluster"}
    assert out["matte"] == base["matte"]
    assert (
        bc.resolve(
            {"stages": {"camera": {"method": "moge2"}}}, {**base, "camera": {**base["camera"], "runtime": "cluster"}}
        )["camera"]["runtime"]
        == "cluster"
    )  # the base config's runtime, also for another method


def test_run_facts_are_the_runs_total_and_its_one_gpu(tmp_path):
    def stage(name, gpu, **more):
        return {"stage": name, "seconds": 1, "machine": {"cpu": "c", "gpu": gpu}, "settings": {}, **more}

    def facts(stages):
        (tmp_path / "run.json").write_text(json.dumps({"cost": {"seconds": 95.5, "stages": stages}}))
        return bc.run_facts(tmp_path)

    assert bc.run_facts(tmp_path) is None  # no run record: nothing to show
    assert facts([stage("plate", "NVIDIA L40S"), stage("camera", "NVIDIA L40S")]) == {
        "seconds": 95.5,
        "gpu": "NVIDIA L40S",
    }
    assert (
        facts([stage("plate", None), stage("camera", "NVIDIA L40S")])["gpu"] is None
    )  # two machines: no one GPU to name
    assert facts([stage("matte", "NVIDIA L40S", settings={"fps": 25.0})])["fps"] == 25.0
