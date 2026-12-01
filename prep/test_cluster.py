# Checks the cluster runtime (prep/cluster.py) without a cluster: the light stage of park-v1 run once here and once
# through the runtime with the fake helper tools/test_cluster_helper.sh (which runs the job script on this machine), and
# which stages go into one job. Needs park-v1's plate and camera in data/store (prep/run.py --config depthpro-dav2
# --background park-v1). Run: prep/.venv/bin/python prep/test_cluster.py   (prints ok)
import json, os, shutil, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cluster, run

PARK = {"plate": "d430d6afa215f2ab", "camera": "56cc4b4b2d5a6a61"}  # data/runs/depthpro-dav2/park-v1/run.json
LIGHT = {"method": "ground_ratio", "params": {}}


def task(data, stage, runtime, inputs, out):
    entry = {**LIGHT, "runtime": runtime}
    return {
        "stage": stage,
        "entry": entry,
        "inputs": {i: f"{data}/store/{i}/{k}" for i, k in inputs.items()},
        "out": f"{data}/store/{stage}/{out}",
        "extra": {},
        "record": {"stage": stage, "inputs": inputs},
    }


def setup(tmp):
    data = f"{tmp}/data"
    for s, k in PARK.items():
        shutil.copytree(f"{run.STORE}/{s}/{k}", f"{data}/store/{s}/{k}")
    json.dump(
        {
            "cluster": {
                "helper": os.path.join(run.ROOT, "tools/test_cluster_helper.sh"),
                "poll_s": 1,
                "setup": f"source {run.ROOT}/prep/.venv/bin/activate",
            }
        },
        open(f"{tmp}/runtimes.json", "w"),
    )
    cluster.SETTINGS, run.DATA = f"{tmp}/runtimes.json", data
    os.environ["FAKE_CLUSTER"] = f"{tmp}/cluster"
    return data


def test_light_through_the_runtime_equals_a_local_run(data):
    assert run.run_tasks([task(data, "light", "cluster", PARK, "there")]) == ["light"]  # first: no store/light/ yet
    assert run.run_tasks([task(data, "light", "local", PARK, "here")]) == ["light"]
    here, there = f"{data}/store/light/here", f"{data}/store/light/there"
    assert sorted(os.listdir(here)) == sorted(os.listdir(there)) == ["light.json", "stage.json"], os.listdir(there)
    assert open(f"{here}/light.json").read() == open(f"{there}/light.json").read()
    rec = json.load(open(f"{there}/stage.json"))
    assert rec["runtime"] == "cluster" and rec["device"] == "cpu" and rec["frames"] == 150, rec
    assert json.load(open(f"{here}/stage.json"))["runtime"] == "local"
    assert not os.path.exists(f"{data}/out/cluster/tmp") and os.listdir(f"{data}/out/cluster") == []  # copy removed


def test_one_job_for_the_stages_that_can_share_it(data, tmp):
    # camera and rows on the cluster, light (reads camera) here: one job with both, light after it
    os.environ["FAKE_CLUSTER"] = f"{tmp}/untouched"
    tasks = [
        task(data, "camera", "cluster", {"plate": PARK["plate"]}, "c"),
        task(data, "light", "local", {"plate": PARK["plate"], "camera": "c"}, "l"),
        task(data, "rows", "cluster", {"plate": PARK["plate"]}, "r"),
    ]
    assert run.run_tasks(tasks, f"{tmp}/dry") == ["camera", "rows", "light"]
    jobs = [f for f in os.listdir(f"{tmp}/dry/jobs") if f.endswith(".json")]
    assert len(jobs) == 1, jobs
    job = json.load(open(f"{tmp}/dry/jobs/{jobs[0]}"))
    assert [t["stage"] for t in job] == ["camera", "rows"] and job[0]["out"] == "data/store/camera/c", job
    script = open(f"{tmp}/dry/jobs/{jobs[0][:-5]}.sbatch").read()
    assert "#SBATCH --time=01:00:00" in script and "--mem=32G" in script and "--cpus-per-task=8" in script, script
    commands = open(f"{tmp}/dry/jobs/{jobs[0][:-5]}.commands.txt").read()
    assert f"data/store/plate/{PARK['plate']}" in commands and " sync " in commands, commands
    assert not os.path.exists(f"{tmp}/untouched")  # nothing was synced


def test_missing_settings_say_what_to_create(tmp):
    cluster.SETTINGS = f"{tmp}/none.json"
    try:
        cluster.settings("cluster")
    except ValueError as e:
        assert "copy runtimes.example.json to runtimes.local.json" in str(e), e
    else:
        raise AssertionError("accepted")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        data = setup(tmp)
        test_light_through_the_runtime_equals_a_local_run(data)
        test_one_job_for_the_stages_that_can_share_it(data, tmp)
        test_missing_settings_say_what_to_create(tmp)
    print("ok")
