"""Several prep/run.py runs' cluster stages in one GPU job, so the queue is waited in once and every run shares one GPU
(plan 034). The cluster runtime (prep/cluster.py) makes one job per run; this makes the same jobs' files for many runs
and one job that runs them in order: a smoke test, then the first run of each config, then the rest of each config
whose first run passed. A failed run never stops the others; each prints one RUN line and each config one METHOD line.
Usage (from the checkout root, with the cluster helper .ai/bin/cluster.sh of the project root as $R):
  prep/.venv/bin/python tools/cluster_batch.py build <folder> <config>:<background>[:<object>] ...
  $R sync <name> <folder> && $R submit <name> tools/cluster_batch.sbatch      (the job calls `job` below)
  $R fetch <name> data/store <folder>/fetched && $R fetch <name> 'tools/*.out' <folder>
  prep/.venv/bin/python tools/cluster_batch.py collect <folder>       new outputs and model outputs into data/store
then prep/run.py --config <config> --background <background> runs the local stages and makes the run as usual."""
import json, os, shutil, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "prep"))
SMOKE = "data/out/p034-smoke/normals"  # the smoke test's one stage, in the run's copy only
# every package the four cluster configs import, and the weights they load (tools/cluster_env.sh downloads them)
PACKAGES = ("torch", "transformers", "onnxruntime", "geocalib", "moge.model.v2", "depth_pro_2")
WEIGHTS = ("apple/DepthPro-hf", "depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf",
           "depth-anything/Depth-Anything-V2-Large-hf", "depth-anything/Depth-Anything-V2-Small-hf",
           "onnx-community/BiRefNet-ONNX", "Ruicheng/moge-2-vitl")
TORCH_WEIGHTS = ("hub/geocalib/pinhole.tar", "hub/checkpoints/depthpro2-l-tegstu7fim.pt",
                 "hub/checkpoints/depthpro2-fov-ew55zg4kq7.pt", "hub/checkpoints/vjepa2_1_vitb_dist_vitG_384.pt",
                 "vjepa2/app/vjepa_2_1/models/vision_transformer.py")  # under $TORCH_HOME


def build(folder, specs):
    """The run's copy in folder: the code, every input the jobs read, jobs/<name>.json per run with cluster stages, and
    jobs/manifest.json ([config, run, job name] in the order given)."""
    import cluster, run
    shutil.rmtree(folder, ignore_errors=True)
    plans = []
    cluster.dry = lambda batch, runtime, data, f: plans.append(cluster.plan(batch, runtime, data, folder))
    manifest = []
    for spec in specs:
        config, *videos = spec.split(":")
        n = len(plans)
        run.prepare(config, videos[0], videos[1] if len(videos) > 1 else None, dry=f"{folder}/dry")
        if len(plans) == n:
            print(f"{spec}: no cluster stage to run (all in the store)")
        manifest += [[config, spec, p[0]] for p in plans[n:]]
    shutil.rmtree(f"{folder}/dry")
    obj = json.load(open(f"{run.RUNS}/depthpro-dav2/park-v1-obj/run.json"))["keys"]  # the smoke test: depthpro-dav2's normals again
    rec = json.load(open(f"{run.STORE}/normals/{obj['normals']}/stage.json"))
    smoke = [{"stage": "normals", "entry": {"method": rec["method"], "params": rec["params"], "runtime": "cluster"},
              "inputs": {"matte": f"data/store/matte/{obj['matte']}"}, "out": SMOKE, "extra": {},
              "record": {k: rec[k] for k in ("stage", "method", "version", "params", "inputs", "settings")}}]
    json.dump(smoke, open(f"{folder}/jobs/smoke.json", "w"), indent=1)
    copies = {c for p in plans for c in p[3]} | {(f"{run.STORE}/matte/{obj['matte']}", f"data/store/matte/{obj['matte']}")}
    for src, dst in sorted(copies):
        if os.path.isdir(src):
            shutil.copytree(src, f"{folder}/{dst}", dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns(".venv", "__pycache__", "*.out"))
        else:
            os.makedirs(os.path.dirname(f"{folder}/{dst}"), exist_ok=True)
            shutil.copy2(src, f"{folder}/{dst}")
    json.dump(manifest, open(f"{folder}/jobs/manifest.json", "w"), indent=1)
    for config, spec, name in manifest:
        stages = [t["stage"] for t in json.load(open(f"{folder}/jobs/{name}.json"))]
        print(f"{spec}: job file {name} with {', '.join(stages)}")


def smoke():
    """A GPU torch can use, every package, every weight, and one cheap stage that writes its output and its record."""
    import importlib, torch
    from huggingface_hub import snapshot_download
    assert torch.cuda.is_available(), "torch sees no GPU"
    print("SMOKE gpu", torch.cuda.get_device_name(0))
    for p in PACKAGES:
        importlib.import_module(p)
        print("SMOKE import", p, "ok")
    import onnxruntime  # the provider list names CUDA even when its libraries do not load: open BiRefNet as the matte does
    onnxruntime.preload_dlls()
    session = onnxruntime.InferenceSession(snapshot_download(WEIGHTS[4], local_files_only=True) + "/onnx/model.onnx",
                                           providers=["CUDAExecutionProvider"])
    assert session.get_providers()[0] == "CUDAExecutionProvider", session.get_providers()
    print("SMOKE onnxruntime", onnxruntime.__version__, "on", session.get_providers()[0])
    for w in WEIGHTS:
        print("SMOKE weights", w, snapshot_download(w, local_files_only=True))
    for w in TORCH_WEIGHTS:
        path = os.path.join(os.environ["TORCH_HOME"], w)
        assert os.path.exists(path), path
        print("SMOKE weights", path)
    subprocess.run([sys.executable, "prep/run.py", "--job", "jobs/smoke.json"], check=True)
    rec = json.load(open(f"{SMOKE}/stage.json"))
    print("SMOKE record", json.dumps({k: rec.get(k) for k in ("device", "seconds", "seconds_per_frame", "gpu_peak_mb",
                                                              "gpu_process_mb")}), "gpu", rec["machine"]["gpu"])
    assert rec["device"] == "cuda" and rec["machine"]["gpu"], rec


def in_order(manifest, one):
    """Calls one(config, spec, name) for the first run of each config, then for the rest of each config whose runs have
    all passed so far; the result per config: True when every run of it passed."""
    configs = list(dict.fromkeys(m[0] for m in manifest))
    first = {c: next(m for m in manifest if m[0] == c) for c in configs}
    results = {c: one(*first[c]) for c in configs}
    for m in manifest:
        if m is not first[m[0]] and results[m[0]]:
            results[m[0]] = one(*m)
    return results


def job():
    """On the node: the smoke test (it ends the job when it fails), then the runs of jobs/manifest.json in_order."""
    os.chdir(ROOT)
    sys.stdout.reconfigure(line_buffering=True)  # our lines and the stages' in order in the log
    t = time.time()
    try:
        smoke()
    except Exception as e:
        sys.exit(f"SMOKE failed: {e!r}")
    print(f"SMOKE passed in {time.time() - t:.0f} s")

    def one(config, spec, name):
        t = time.time()
        ok = subprocess.run([sys.executable, "prep/run.py", "--job", f"jobs/{name}.json"]).returncode == 0
        print(f"RUN {spec}: {'passed' if ok else 'failed'} in {time.time() - t:.0f} s")
        return ok

    for c, ok in in_order(json.load(open("jobs/manifest.json")), one).items():
        print(f"METHOD {c}: {'passed' if ok else 'failed (see its RUN lines and the errors above them)'}")


def collect(src, store):
    """Moves the fetched outputs (src/<stage>/<key>/ with a record) and model outputs (src/models/) that the store does
    not have yet into it; never replaces anything, skips unfinished <key>.tmp folders."""
    for stage in sorted(os.listdir(src)):
        for k in sorted(os.listdir(f"{src}/{stage}")):
            dst = f"{store}/{stage}/{k}"
            done = stage == "models" or (not k.endswith(".tmp") and os.path.exists(f"{src}/{stage}/{k}/stage.json"))
            if done and not os.path.exists(dst):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.move(f"{src}/{stage}/{k}", dst)
                print("stored", stage, k)


if __name__ == "__main__":
    {"build": lambda: build(os.path.abspath(sys.argv[2]), sys.argv[3:]), "job": job,
     "collect": lambda: collect(f"{sys.argv[2]}/fetched/store", os.path.join(ROOT, "data", "store"))}[sys.argv[1]]()
