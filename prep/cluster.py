# The cluster runtime (prep/README.md, Runtimes): runs a batch of stages as one job on a GPU cluster, through a small
# helper script named in runtimes.local.json, and moves their outputs into the store, as if they had run here.
# A batch is a list of tasks as prep/run.py makes them: {"stage", "entry", "inputs", "out", "extra", "record"}, with
# every path under data/. The run's copy is a folder with the code (CODE), the inputs the batch does not make itself at
# the same paths under data/, and jobs/<name>.json (the tasks) and jobs/<name>.sbatch (the job script).
# The helper takes four commands: check, sync <name> <folder>, submit <name> <script>, fetch <name> <path> <dest folder>.
import hashlib, json, os, shlex, shutil, subprocess, time

from models import ROOT

SETTINGS = os.path.join(ROOT, "runtimes.local.json")
JOB = {"time": "01:00:00", "mem": "32G", "cpus": 8, "gpus": 1, "poll_s": 60}  # defaults of a runtime's settings
CODE = ("prep", "tools", "render")  # the code the stages import (render/encoding.py: the frame code)


def settings(runtime):
    """The runtime's entry in runtimes.local.json with JOB's defaults filled in; ValueError if there is none."""
    have = json.load(open(SETTINGS)) if os.path.exists(SETTINGS) else None
    if have is None:
        raise ValueError(
            f"runtime {runtime!r} is not set up: copy runtimes.example.json to runtimes.local.json in "
            f"{ROOT} and fill it in (prep/README.md, Runtimes)"
        )
    if runtime not in have:
        raise ValueError(f"runtimes.local.json has no runtime {runtime!r}; it has: {', '.join(have) or 'none'}")
    entry = {**JOB, **have[runtime]}
    if "helper" not in entry:
        raise ValueError(f'runtimes.local.json: runtime {runtime!r} needs a "helper" script')
    return {**entry, "helper": os.path.normpath(os.path.join(ROOT, os.path.expanduser(entry["helper"])))}


def relative(batch, data):
    """The batch with every path relative to data's parent, as data/...: the same paths in the run's copy."""

    def rel(p):
        r = os.path.relpath(p, data)
        if r.startswith(".."):
            raise ValueError(f"{p} is outside {data}: the cluster runtime copies only inputs under data/")
        return f"data/{r}"

    return [
        {
            **t,
            "inputs": {k: rel(p) for k, p in t["inputs"].items()},
            "out": rel(t["out"]),
            "extra": {k: rel(v) if k == "cache" else v for k, v in t["extra"].items()},
        }
        for t in batch
    ]


def job_script(name, s):
    return "\n".join(
        [
            "#!/bin/bash",
            f"#SBATCH --job-name={name}",
            f"#SBATCH --time={s['time']}",
            f"#SBATCH --mem={s['mem']}",
            f"#SBATCH --cpus-per-task={s['cpus']}",
            f"#SBATCH --gres=gpu:{s['gpus']}",
            f"#SBATCH --output={name}.out",
            f"# Made by prep/run.py (prep/cluster.py): runs the stages of jobs/{name}.json on this node, each writing its record",
            "# (prep/run.py run_stage), then jobs/<name>.done with the exit status, which the runtime waits for.",
            'cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}/.."',
            f"trap 'echo $? > jobs/{name}.done' EXIT",
            "trap 'exit 143' TERM  # the time limit: still write the .done file",
            "set -e",
            s.get("setup", ""),
            "nvidia-smi -L || true",
            f"python prep/run.py --job jobs/{name}.json",
            "",
        ]
    )


def plan(batch, runtime, data, folder):
    """The run's name, the copies to make (source, path in the copy) and the job's files written into folder/jobs/."""
    s = settings(runtime)
    tasks = relative(batch, data)
    name = "prep-" + hashlib.sha1(json.dumps(tasks, sort_keys=True).encode()).hexdigest()[:10]
    made = {t["out"] for t in tasks}
    copies = [(os.path.join(ROOT, c), c) for c in CODE] + sorted(
        {
            (p, r)
            for t, rt in zip(batch, tasks)
            for p, r in zip(t["inputs"].values(), rt["inputs"].values())
            if r not in made
        }
    )
    os.makedirs(f"{folder}/jobs", exist_ok=True)
    json.dump(tasks, open(f"{folder}/jobs/{name}.json", "w"), indent=1)
    with open(f"{folder}/jobs/{name}.sbatch", "w") as fh:
        fh.write(job_script(name, s))
    return name, s, tasks, copies


def calls(s, name, folder, tasks):
    """The helper calls, in order: copy up, submit, then (after the job) fetch each output and the models' cache."""
    h = s["helper"]
    return (
        [[h, "sync", name, folder], [h, "submit", name, f"jobs/{name}.sbatch"]]
        + [[h, "fetch", name, t["out"], f"{folder}/fetched/{t['stage']}"] for t in tasks]
        + [[h, "fetch", name, "data/store/models", f"{folder}/fetched"]]
    )


def dry(batch, runtime, data, folder):
    """Writes the job's files and jobs/<name>.commands.txt (the copies and the helper calls) into folder; contacts nothing."""
    name, s, tasks, copies = plan(batch, runtime, data, folder)
    lines = [f"copy {src} -> {folder}/{dst}" for src, dst in copies]
    lines += [" ".join(shlex.quote(a) for a in c) for c in calls(s, name, folder, tasks)]
    open(f"{folder}/jobs/{name}.commands.txt", "w").write("\n".join(lines) + "\n")
    print(f"job {name}: {', '.join(t['stage'] for t in tasks)} -> {os.path.relpath(folder, ROOT)}/jobs/{name}.sbatch")


def run(batch, runtime, data, base):
    """Runs the batch as one job: the run's copy in base/<name>, sync, submit, wait for jobs/<name>.done, fetch, and each
    output moved into the store (the batch's "out" paths); the models' new outputs into data/store/models."""
    tmp = f"{base}/tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    name, s, tasks, copies = plan(batch, runtime, data, tmp)
    folder = f"{base}/{name}"
    shutil.rmtree(folder, ignore_errors=True)
    os.rename(tmp, folder)
    for src, dst in copies:
        if os.path.isdir(src):
            shutil.copytree(src, f"{folder}/{dst}", ignore=shutil.ignore_patterns(".venv", "__pycache__"))
        else:
            os.makedirs(os.path.dirname(f"{folder}/{dst}"), exist_ok=True)
            shutil.copy2(src, f"{folder}/{dst}")
    sync, submit, *fetches = calls(s, name, folder, tasks)
    print(f"{runtime}: job {name} with {', '.join(t['stage'] for t in tasks)}")
    subprocess.run(sync, check=True)
    job = subprocess.run(submit, check=True, capture_output=True, text=True).stdout.strip()
    print(f"{runtime}: submitted job {job}; waiting (Ctrl+C stops waiting, not the job)")
    # shortcut: a run stopped while waiting submits a new job when started again; add a resume when that wastes GPU time.
    done = [s["helper"], "fetch", name, f"jobs/{name}.done", f"{folder}/jobs"]
    while subprocess.run(done, capture_output=True).returncode:
        time.sleep(s["poll_s"])
    subprocess.run([s["helper"], "fetch", name, f"jobs/{name}.out", f"{folder}/jobs"])
    status = open(f"{folder}/jobs/{name}.done").read().strip()
    if status != "0":
        log = f"{folder}/jobs/{name}.out"
        tail = open(log).read()[-3000:] if os.path.exists(log) else "(no log)"
        raise SystemExit(f"{tail}\n{runtime}: job {name} failed (exit {status}); log {log}; nothing was stored")
    for t, fetch, out in zip(tasks, fetches, [t["out"] for t in batch]):
        os.makedirs(fetch[-1], exist_ok=True)
        subprocess.run(fetch, check=True)
        shutil.rmtree(out, ignore_errors=True)  # only with --force
        os.makedirs(os.path.dirname(out), exist_ok=True)
        os.rename(f"{fetch[-1]}/{os.path.basename(out)}", out)
    models = f"{data}/store/models"
    if subprocess.run(fetches[-1], capture_output=True).returncode == 0:  # none when no stage ran a model
        os.makedirs(models, exist_ok=True)
        for f in os.listdir(f"{folder}/fetched/models"):
            if not os.path.exists(f"{models}/{f}"):
                shutil.move(f"{folder}/fetched/models/{f}", f"{models}/{f}")
    shutil.rmtree(folder)
