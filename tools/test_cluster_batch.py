# tools/cluster_batch.py without a cluster: the order of the runs, and collect replacing an output only when asked.
import json
import os

from cluster_batch import build_args, collect, in_order, not_made


def test_a_failed_first_run_skips_the_rest_of_its_config_only():
    manifest = [["a", "a1", "n1"], ["b", "b1", "n2"], ["a", "a2", "n3"], ["b", "b2", "n4"], ["b", "b3", "n5"]]
    calls = []
    results = in_order(manifest, lambda c, spec, name: calls.append(spec) or spec not in ("a1", "b2"))
    assert calls == ["a1", "b1", "b2"]  # first runs first; a's rest skipped; b stops after its failed b2
    assert results == {"a": False, "b": False}
    assert in_order(manifest, lambda *m: True) == {"a": True, "b": True}


def test_collect_moves_only_finished_new_outputs(tmp_path):
    src, store = tmp_path / "fetched", tmp_path / "store"
    for folder in ("camera/new", "camera/old", "camera/half.tmp", "camera/norecord", "models"):
        (src / folder).mkdir(parents=True)
    for folder in ("camera/new", "camera/old", "camera/half.tmp"):
        (src / folder / "stage.json").write_text("{}")
    (src / "models" / "m.npz").write_text("gpu")
    (store / "camera" / "old").mkdir(parents=True)
    (store / "camera" / "old" / "stage.json").write_text(json.dumps({"laptop": True}))
    collect(str(src), str(store))
    assert sorted(os.listdir(store / "camera")) == ["new", "old"]
    assert json.loads((store / "camera" / "old" / "stage.json").read_text()) == {"laptop": True}
    assert (store / "models" / "m.npz").read_text() == "gpu"


def test_collect_replaces_a_forced_output_when_asked(tmp_path):
    src, store = tmp_path / "fetched", tmp_path / "store"
    for root, who in ((src, "gpu"), (store, "laptop")):
        (root / "camera" / "old").mkdir(parents=True)
        (root / "camera" / "old" / "stage.json").write_text(json.dumps(who))
        (root / "models").mkdir()
        (root / "models" / "m.npz").write_text(who)
    collect(str(src), str(store), replace=True)
    assert json.loads((store / "camera" / "old" / "stage.json").read_text()) == "gpu"
    assert (store / "models" / "m.npz").read_text() == "laptop"


def test_a_stage_an_earlier_run_made_is_not_made_again(tmp_path):
    (tmp_path / "plate").mkdir()
    tasks = [{"stage": "plate", "out": str(tmp_path / "plate")}, {"stage": "camera", "out": str(tmp_path / "camera")}]
    assert not_made(tasks) == tasks[1:]


def test_build_args():
    assert build_args(["--runtime", "cluster", "a:b", "--force", "plate", "--force", "matte", "c:d:e"]) == (
        ["a:b", "c:d:e"],
        "cluster",
        ["plate", "matte"],
    )
