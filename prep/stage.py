# Runs one method of one stage and checks its output against the stage's contract (docs/CONTRACTS.md).
# Run: prep/.venv/bin/python prep/stage.py <stage> <method> --in name=path ... --out <folder> [--params '<json>']
# The method is the file prep/<stage>/<method>.py, its run(inputs, out, params); the check is check(out) in
# prep/<stage>/__init__.py.
import argparse, importlib, json, os, shutil, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def run(stage, method, inputs, out, params):
    m = importlib.import_module(f"{stage}.{method}")
    os.makedirs(out, exist_ok=True)
    m.run(inputs, out, params)
    importlib.import_module(stage).check(out)


def gpu_memory(sample):
    """Peak GPU memory of this process in MB: torch's peak allocation (gpu_peak_mb) and the card's own count for this
    process, sampled by nvidia-smi while the method ran (gpu_process_mb: with the CUDA context, and the only number for
    ONNX Runtime, which has no peak counter). Empty without a GPU."""
    out = {}
    torch = sys.modules.get("torch")
    if torch and torch.cuda.is_available() and torch.cuda.is_initialized():
        out["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
    if sample:
        out["gpu_process_mb"] = max(sample)
    return out


def sample_gpu(sample, stop):
    """Appends this process's GPU memory (MB, nvidia-smi) to sample once a second until stop is set."""
    while not stop.wait(1):
        rows = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        sample += [int(m) for p, m in (r.split(", ") for r in rows if ", " in r) if int(p) == os.getpid()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage")
    p.add_argument("method")
    p.add_argument("--in", dest="inputs", action="append", default=[], metavar="NAME=PATH")
    p.add_argument("--out", required=True)
    p.add_argument("--params", default="{}", help="settings as a JSON object")
    a = p.parse_args()
    methods = (
        sorted(f[:-3] for f in os.listdir(f"{HERE}/{a.stage}") if f.endswith(".py") and f != "__init__.py")
        if os.path.isfile(f"{HERE}/{a.stage}/__init__.py")
        else []
    )
    if a.method not in methods:
        sys.exit(
            f"no method {a.stage}/{a.method}"
            + (f"; methods: {', '.join(methods)}" if methods else f": {a.stage} is not a stage folder in {HERE}")
        )
    if not all("=" in i for i in a.inputs):
        sys.exit("--in takes name=path")
    inputs = {k: os.path.abspath(v) for k, v in (i.split("=", 1) for i in a.inputs)}
    t, sample, stop = time.time(), [], threading.Event()
    if shutil.which("nvidia-smi"):
        threading.Thread(target=sample_gpu, args=(sample, stop), daemon=True).start()
    run(a.stage, a.method, inputs, os.path.abspath(a.out), json.loads(a.params))
    stop.set()
    gpu = gpu_memory(sample)
    if gpu:  # read into the record by prep/run.py run_stage
        json.dump(gpu, open(f"{os.path.abspath(a.out)}.gpu.json", "w"))
    print(
        f"{a.stage} {a.method} (version {importlib.import_module(f'{a.stage}.{a.method}').VERSION}): "
        f"{time.time() - t:.0f} s, contract ok"
    )


if __name__ == "__main__":
    main()
