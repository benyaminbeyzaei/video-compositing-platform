"""A live session (live/README.md): live/server.py runs in an environment, the cluster (one batch job on a GPU, reached
through an SSH port forward) or this machine, and the website's back end (tools/serve.py) talks to it.

    .venv/bin/python tools/live_session.py start [--env cluster|local] [--minutes 30] [--gpu <type>] [--bg <name>]
    .venv/bin/python tools/live_session.py status
    .venv/bin/python tools/live_session.py stop
    .venv/bin/python tools/live_session.py environments

The cluster is described in runtimes.local.json (runtimes.example.json): "cluster": {"ssh_host", "dir", "run", "setup",
"live_tier": "paid" or "free", "sbatch": {"paid": [sbatch options], "free": [...]}}. Everyone uses their own login: the
ssh host is an alias in their own ~/.ssh/config, and nothing here ever sees a password. --gpu <type> asks the cluster for
that kind of GPU (a Slurm name such as nvidia_l40s, gpu_types() lists them); without it the job takes any GPU the tier's
options allow. --env local runs the same
program on this machine ("local": {"python"} names the Python with torch, default prep/.venv/bin/python). --bg <name>
(a background as in the page's bg= address) copies its files for the methods (copy_background). The session's facts go
to data/live/session.json, its token to data/live/token (readable only by you); VC_LIVE_DIR moves both.
"""

import argparse, json, os, platform, re, shlex, shutil, signal, socket, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIVE = Path(os.environ.get("VC_LIVE_DIR", ROOT / "data" / "live"))
SESSION, TOKEN, START_LOG = LIVE / "session.json", LIVE / "token", LIVE / "start.log"
IDLE_S = 600
# How long a start waits for the program's first answer. The program answers nothing while it loads its models (27 s
# measured on the cluster with the files already read once on that node, more from a cold network disk), and the forward
# is a new ssh connection through the login host. A session that cannot answer any more is told apart sooner: gone().
ANSWER_S = 180
APPLE = "Apple GPU: the normals methods run on it, slower than the cluster's; the V-JEPA compositor runs on the CPU, slowly."
STATES = ("none", "starting", "queued", "running", "connected", "ended")
# sbatch options per tier, unless runtimes.local.json's "sbatch" gives its own. The free tier: any lab member's GPUs, lent
# while idle. A higher-priority job can bump a session there at any time; the job is never requeued
# (live/session.sbatch: --no-requeue), so it ends and status says why.
TIERS = {"paid": [], "free": ["--partition=ICF-Free", "--account=research", "--qos=research"]}
# One connection carries every call (ControlMaster): a login host may lock out an address that opens many in a row.
SSH = [
    "ssh",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=20",
    "-o",
    "ControlMaster=auto",
    "-o",
    "ControlPersist=10m",
    "-o",
    f"ControlPath={Path.home() / '.ssh' / 'vc-%C'}",
]


def read():
    return json.loads(SESSION.read_text()) if SESSION.exists() else None


def write(s):
    LIVE.mkdir(parents=True, exist_ok=True)
    SESSION.write_text(json.dumps(s, indent=1))


def write_token(token):
    TOKEN.unlink(missing_ok=True)
    fd = os.open(TOKEN, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token)


def settings():
    f = ROOT / "runtimes.local.json"
    return json.loads(f.read_text()) if f.exists() else {}


def runtime():
    """The cluster's settings from runtimes.local.json, with the defaults filled in."""
    conf = settings().get("cluster")
    if not conf or "ssh_host" not in conf:
        raise RuntimeError(
            'runtimes.local.json has no "cluster" with an "ssh_host" (copy runtimes.example.json and fill it in)'
        )
    conf = {"dir": "vc", "run": "live", "live_tier": "paid", "setup": "source ~/vc/envs/prep/bin/activate", **conf}
    conf["sbatch"] = {**TIERS, **conf.get("sbatch", {})}
    if conf["live_tier"] not in conf["sbatch"]:
        raise RuntimeError(
            f'runtimes.local.json: "live_tier" is one of {", ".join(conf["sbatch"])}, not "{conf["live_tier"]}"'
        )
    return conf


GPU_TYPE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_.-]*"
)  # a Slurm GPU type name; it goes into a shell command on the cluster


def gres(options, gpu_type):
    """The tier's sbatch options asking for one GPU of gpu_type: any --gres=gpu... of their own is replaced."""
    return [o for o in options if not o.startswith("--gres=gpu")] + [f"--gres=gpu:{gpu_type}:1"]


def gpu_types(sinfo):
    """The GPU types in `sinfo -h -o %G`'s output (lines such as "gpu:nvidia_l40s:4(S:0-1),gpu:a40:2"), sorted."""
    return sorted(set(re.findall(r"gpu:([A-Za-z0-9][A-Za-z0-9_.-]*):\d", sinfo)))


def helper(cmd, *args):
    """The three things done on the cluster, over the user's own ssh login: run <shell command> on the login host;
    sync <folder> to the run's folder there; submit <script> [sbatch options] from the run's folder. Returns the output."""
    c = runtime()
    host, run = c["ssh_host"], f"{c['dir']}/runs/{c['run']}"
    if cmd == "run":
        argv = [*SSH, host, " ".join(args)]
    elif cmd == "sync":  # what the job made (its logs, the linked models) is excluded, so --delete leaves it alone
        subprocess.run([*SSH, host, f"mkdir -p {run}"], check=True, capture_output=True)
        argv = [
            "rsync",
            "-az",
            "--delete",
            "--exclude=__pycache__",
            "--exclude=*.out",
            "--exclude=/data/models",
            "-e",
            " ".join(SSH),
            f"{args[0]}/",
            f"{host}:{run}/",
        ]
    elif cmd == "submit":
        script = Path(args[0])
        argv = [*SSH, host, f"cd {run}/{script.parent} && sbatch --parsable {' '.join(args[1:])} {script.name}"]
    out = subprocess.run(argv, capture_output=True, text=True, cwd=ROOT)
    if out.returncode:
        raise RuntimeError(f"{cmd} on the cluster failed: {out.stderr.strip()[-500:]}")
    return out.stdout.strip()


def local_python():
    """The Python that runs live/server.py on this machine: the one with torch when there is one."""
    named = settings().get("local", {}).get("python")
    prep = ROOT / "prep" / ".venv" / "bin" / "python"
    return str(ROOT / named) if named else str(prep) if prep.exists() else sys.executable


listed = {}  # local_methods' last answer: {"at", "methods"}


def local_methods(max_age=30):
    """live/server.py's list_methods as the Python of a local session sees it (its packages count, not this one's)."""
    if time.time() - listed.get("at", 0) > max_age:
        out = subprocess.run([local_python(), "live/server.py", "--list"], capture_output=True, text=True, cwd=ROOT)
        listed.update(at=time.time(), methods=json.loads(out.stdout) if out.returncode == 0 else [])
    return [dict(m) for m in listed["methods"]]


checked = {}  # the cluster login's last check: {"at", "ok", "detail"}


def environments(fresh=False):
    """Where a session can run: [{"id", "title", "ready", "detail", "fix"}]. The cluster is ready when its settings are
    there and its ssh login answers; this machine always is. The cluster's entry also has "gpu_types", the kinds of GPU a
    session may ask for: runtimes.local.json's "gpu_types" when it names them, else what the tier's partition lists
    (sinfo, asked in the same ssh call as the login). The login is asked at most once a minute while it answers
    and once in ten minutes while it does not (a login host may lock out an address that keeps failing), or now with
    `fresh` (the page's "check again")."""
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        gpu = ""
    local = {
        "id": "local",
        "title": "This machine",
        "ready": True,
        "fix": "",
        "detail": gpu.splitlines()[0]
        if gpu
        else APPLE
        if sys.platform == "darwin" and platform.machine() == "arm64"
        else "No NVIDIA GPU: the models run on the CPU, slowly.",
    }
    cluster = {"id": "cluster", "title": "Cluster", "ready": False, "detail": "", "fix": ""}
    try:
        c = runtime()
    except RuntimeError as e:
        return [{**cluster, "detail": str(e), "fix": "cp runtimes.example.json runtimes.local.json"}, local]
    if fresh or time.time() - checked.get("at", 0) > (60 if checked.get("ok") else 600):
        part = next((o.split("=", 1)[1] for o in c["sbatch"][c["live_tier"]] if o.startswith("--partition=")), None)
        sinfo = f"sinfo -h -o %G{f' -p {shlex.quote(part)}' if part else ''} 2>/dev/null"
        out = subprocess.run([*SSH, c["ssh_host"], f"hostname; {sinfo}"], capture_output=True, text=True)
        lines = out.stdout.strip().splitlines()
        checked.update(
            at=time.time(),
            ok=out.returncode == 0 and bool(lines),
            detail=lines[:1] if out.returncode == 0 and lines else out.stderr.strip().splitlines()[-1:],
            gpu_types=gpu_types("\n".join(lines[1:])),
        )
    cluster["title"] = f"Cluster ({c['ssh_host']}, {c['live_tier']} tier)"
    cluster["gpu_types"] = [t for t in c.get("gpu_types", checked.get("gpu_types", [])) if GPU_TYPE.fullmatch(t)]
    if checked["ok"]:
        return [{**cluster, "ready": True, "detail": f"Logged in: {' '.join(checked['detail'])}"}, local]
    return [
        {
            **cluster,
            "detail": f"The login does not answer: {' '.join(checked['detail']) or 'no reason given'}",
            "fix": c.get("login", f"ssh {c['ssh_host']}"),
        },
        local,
    ]


def health(s, timeout=2):
    """The GPU program's /health through the forward, or None when it does not answer."""
    if not s.get("local_port") or not TOKEN.exists():
        return None
    req = urllib.request.Request(
        f"http://127.0.0.1:{s['local_port']}/health", headers={"Authorization": "Bearer " + TOKEN.read_text()}
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def alive(pid):
    try:
        if (
            os.waitpid(pid, os.WNOHANG)[0] == pid
        ):  # a process this one started and that has exited: the signal below would still reach it
            return False
    except (OSError, TypeError):  # not started by this process, or no pid
        pass
    try:
        os.kill(pid, 0)
        return True
    except (OSError, TypeError):
        return False


jobs = {}  # job id -> (time asked, state)


def job_state(job, max_age=0):
    """The job's state from sacct (PENDING, RUNNING, COMPLETED, CANCELLED, TIMEOUT, ...), which still answers after the job
    ended; None when the cluster gave no answer (sacct can lag a new job, the controller can time out). An answer up to
    max_age seconds old is reused."""
    if job not in jobs or time.time() - jobs[job][0] > max_age:
        try:
            out = helper("run", f"sacct -n -X -j {job} -o State%20")
        except RuntimeError:
            out = ""
        jobs[job] = (time.time(), out.split()[0] if out.split() else None)
    return jobs[job][1]


def status(s=None, max_age=0):
    """{"state": one of STATES, ...the session's facts, "minutes_left", "gpu"}. Marks a session that is gone as ended."""
    s = read() if s is None else s
    if not s:
        return {"state": "none"}
    if s.get("ended"):
        return {**s, "state": "ended"}
    h = health(s)
    if h:
        left = s["started"] + s["minutes"] * 60 - time.time()
        return {**s, "state": "connected", "gpu": h["gpu"], "minutes_left": max(0, round(min(left, h["left_s"]) / 60))}
    if s["mode"] == "local":
        gone = not alive(s.get("pid"))
        state = "running"
    elif not s.get("job"):  # start is still copying the files and submitting
        if alive(s.get("starter_pid")):
            return {**s, "state": "starting"}
        log = START_LOG.read_text().strip().splitlines() if START_LOG.exists() else []
        return {**end(s, f"the start failed: {log[-1] if log else 'no reason given'}"), "state": "ended"}
    else:
        js = job_state(s["job"], max_age)
        if js is None:  # no answer: keep what was last known, never call it ended
            js = "PENDING" if s.get("state") == "queued" else "RUNNING"
        if (
            js == "PENDING" and s.get("state") != "queued"
        ):  # it ran and is waiting again: requeued, nobody would be connected
            try:
                helper("run", f"scancel {s['job']}")
                js = "REQUEUED"
            except RuntimeError:  # try again on the next status; never call it ended while it may still be queued
                return {**s, "state": "running"}
        gone, state = js not in ("PENDING", "RUNNING"), "queued" if js == "PENDING" else "running"
    if gone:
        s = end(
            s,
            REASONS.get(js, f"the job ended ({js})") if s["mode"] == "cluster" else "the program is no longer running",
        )
        return {**s, "state": "ended"}
    return {**s, "state": state}


REASONS = {
    "COMPLETED": "the program exited (no browser for 10 minutes)",
    "TIMEOUT": "the time limit was reached",
    "CANCELLED": "the job was cancelled",
    "PREEMPTED": "bumped by a higher-priority job (free tier), not requeued",
    "REQUEUED": "requeued after being bumped, so cancelled",
    "FAILED": "the job failed: see its log",
    "NODE_FAIL": "the node failed",
    "OUT_OF_MEMORY": "the job ran out of memory",
}


def gone(s):
    """Why a session that does not answer never will, None while it still may: the program on this machine or the port
    forward has stopped, or the job is no longer running. Without an answer from the cluster the job counts as running."""
    if s["mode"] == "local":
        return None if alive(s.get("pid")) else f"the program stopped: see {LIVE / 'local' / 'server.log'}"
    if not alive(s.get("tunnel_pid")):
        return "the port forward to the node closed (ssh)"
    js = job_state(s["job"], max_age=10)
    return None if js in (None, "RUNNING") else REASONS.get(js, f"the job ended ({js})")


def end(s, reason):
    if alive(s.get("tunnel_pid")):
        os.kill(s["tunnel_pid"], signal.SIGTERM)
    s = {**s, "ended": time.time(), "reason": reason}
    write(s)
    TOKEN.unlink(missing_ok=True)
    return s


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_for(check, seconds, what):
    end_at = time.time() + seconds
    while time.time() < end_at:
        if v := check():
            return v
        time.sleep(1)
    raise RuntimeError(f"{what} did not come within {seconds} s")


BG_FILES = ("clip.json", "camera.json", "plate.png", "atlas.mp4", "movers/atlas.mp4")  # what the page reads, if present


def background_folder(name):
    """The folder of a background named as in the page's address: web/clips.json, then web/clips.local.json (the same name
    wins later), as web/main.js reads them. A name alone means data/clips/<name>/."""
    entries = {}
    for f in (ROOT / "web" / "clips.json", ROOT / "web" / "clips.local.json"):
        for e in json.loads(f.read_text()) if f.exists() else []:
            e = {"name": e} if isinstance(e, str) else e
            entries[e["name"]] = e.get("path", f"data/clips/{e['name']}")
    if name not in entries:
        sys.exit(f"{name} is not in web/clips.json or web/clips.local.json")
    return entries[name]


def copy_background(name, dest):
    """The background's BG_FILES that exist (symlinks followed) and background.json {"name", "source"} into dest."""
    source = background_folder(name)
    dest.mkdir(parents=True)
    for f in BG_FILES:
        if (ROOT / source / f).exists():
            (dest / f).parent.mkdir(exist_ok=True)
            shutil.copy(ROOT / source / f, dest / f)
    (dest / "background.json").write_text(json.dumps({"name": name, "source": source}))


def start(minutes, local, bg=None, gpu_type=None):
    st = status()
    if st["state"] not in ("none", "ended"):
        sys.exit(
            f"a session is already {st['state']} ({st.get('job') or 'local'}): stop it first with tools/live_session.py stop"
        )
    if not 1 <= minutes <= 120:
        sys.exit("--minutes: 1 to 120")
    if gpu_type and (local or not GPU_TYPE.fullmatch(gpu_type)):
        sys.exit("--gpu: a GPU type of the cluster (letters, digits, _ . -), not with --env local")
    TOKEN.unlink(missing_ok=True)
    try:
        connect(minutes, local, bg, gpu_type)
    except (RuntimeError, OSError, subprocess.CalledProcessError) as e:  # the website shows the reason
        if (s := read()) and not s.get("ended"):
            if s.get("job"):
                helper("run", f"scancel {s['job']}")
            elif alive(s.get("pid")):
                os.kill(s["pid"], signal.SIGTERM)
            end(s, f"the start failed: {e}")
        sys.exit(f"the start failed: {e}")


def connect(minutes, local, bg, gpu_type=None):
    if local:
        info_dir = LIVE / "local"
        shutil.rmtree(info_dir, ignore_errors=True)
        info_dir.mkdir(parents=True)
        if bg:
            copy_background(bg, info_dir / "background")
        log = (info_dir / "server.log").open("w")
        p = subprocess.Popen(
            [
                local_python(),
                "live/server.py",
                "--info-dir",
                str(info_dir),
                "--idle",
                str(IDLE_S),
                "--limit",
                str(minutes * 60),
                "--background",
                str(info_dir / "background"),
            ],
            cwd=ROOT,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        s = {"mode": "local", "pid": p.pid, "minutes": minutes, "submitted": time.time()}
        write(s)
        info = json.loads(
            wait_for(
                lambda: (info_dir / "info.json").exists() and (info_dir / "info.json").read_text(), 60, "the program"
            )
        )
        write_token((info_dir / "token").read_text())
        s.update(node=info["host"], port=info["port"], local_port=info["port"])
    else:
        s = start_cluster(minutes, bg, gpu_type)
    s.update(started=time.time(), bg=bg)
    write(s)  # status and the website work out the time left from it, even if no answer comes below
    print(
        f"{s['node']}: waiting for the program's first answer; it gives none while it loads its models (up to {ANSWER_S // 60} min)",
        flush=True,
    )

    def answer():
        if h := health(s):
            return h
        if why := gone(s):  # no use waiting the whole time
            raise RuntimeError(why)

    h = wait_for(answer, ANSWER_S, "the program's first answer")
    s.update(gpu=h["gpu"], state="connected")
    write(s)
    print(f"connected: {h['gpu']} on {s['node']}, {minutes} min (ends after {IDLE_S // 60} min without a browser)")


def start_cluster(minutes, bg=None, gpu_type=None):
    """gpu_type: the kind of GPU to ask for (GPU_TYPE); None takes whatever the tier's options give."""
    c = runtime()
    ssh_host, tier = c["ssh_host"], c["live_tier"]
    asked = {"gpu_type": gpu_type} if gpu_type else {}  # kept in the session's facts, so a restart asks for the same
    options = gres(c["sbatch"][tier], gpu_type) if gpu_type else c["sbatch"][tier]
    write(
        {
            "mode": "cluster",
            "tier": tier,
            **asked,
            "minutes": minutes,
            "submitted": time.time(),
            "starter_pid": os.getpid(),
        }
    )
    copy = LIVE / "run"  # the job's copy: the program, the normals stage's code and the clips' object frames
    shutil.rmtree(copy, ignore_errors=True)
    # symlinks stay links: live/compositor/source/data points at the models, which are on the cluster already (tools/setup.py)
    shutil.copytree(ROOT / "live", copy / "live", symlinks=True, ignore=shutil.ignore_patterns("__pycache__"))
    (copy / "live" / "env.sh").write_text(c["setup"] + "\n")  # live/session.sbatch sources it
    shutil.copytree(ROOT / "prep" / "normals", copy / "prep" / "normals", ignore=shutil.ignore_patterns("__pycache__"))
    for f in (
        "prep/models.py",
        "prep/contract.py",
        "tools/make_sheet.py",
    ):  # what prep/normals imports (the normals_* methods)
        (copy / f).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / f, copy / f)
    for folder in (ROOT / "data" / "clips").glob("*/object"):
        shutil.copytree(folder, copy / folder.relative_to(ROOT))
        shutil.copy(folder.parent / "clip.json", copy / folder.parent.relative_to(ROOT))
    if bg:  # live/session.sbatch passes data/live/background, from the copy's root
        copy_background(bg, copy / "data" / "live" / "background")
    helper("sync", str(copy))
    job = helper("submit", "live/session.sbatch", f"--time={minutes}", *options).splitlines()[-1]
    s = {"mode": "cluster", "tier": tier, **asked, "job": job, "minutes": minutes, "submitted": time.time()}
    s["state"] = "queued"
    write(s)
    # the website shows this line too (tools/serve.py keeps the output in start.log): the Ctrl+C hint is for a terminal only
    hint = " (Ctrl+C leaves it queued: status, stop)" if sys.stdout.isatty() else ""
    print(f"job {job} submitted ({tier} tier); waiting for {f'a {gpu_type} GPU' if gpu_type else 'a GPU'}{hint}")
    last = None
    while (js := job_state(job)) != "RUNNING":
        if js not in (None, "PENDING"):
            raise RuntimeError(
                f"job {job} ended before it ran ({js}): see ~/{c['dir']}/runs/{c['run']}/live/live-{job}.out"
            )
        if js and js != last:
            print(f"{time.strftime('%H:%M:%S')} {js}", flush=True)
            last = js
        time.sleep(15)
    info_dir = f"~/{c['dir']}/live/{job}"
    info = json.loads(
        wait_for(lambda: helper("run", f"cat {info_dir}/info.json 2>/dev/null || true"), 300, "the program on the node")
    )
    write_token(helper("run", f"cat {info_dir}/token"))
    local_port = free_port()
    tunnel = subprocess.Popen(
        [
            "ssh",
            "-N",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ControlPath=none",
            "-L",
            f"127.0.0.1:{local_port}:{info['host']}:{info['port']}",
            ssh_host,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    s.update(node=info["host"], port=info["port"], local_port=local_port, tunnel_pid=tunnel.pid, state="running")
    write(s)
    return s


def stop():
    s = read()
    if not s or s.get("ended"):
        print("no session")
        return
    if s["mode"] == "local":
        if alive(s.get("pid")):
            os.kill(s["pid"], signal.SIGTERM)
    elif s.get("job"):
        helper("run", f"scancel {s['job']}")
    elif alive(s.get("starter_pid")):  # still starting: nothing is submitted yet
        os.kill(s["starter_pid"], signal.SIGTERM)
    end(s, "stopped")
    print(f"stopped {s.get('job') or 'the local program'}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("start")
    a.add_argument("--minutes", type=int, default=30, help="time limit, 1 to 120 (default 30)")
    a.add_argument(
        "--env", choices=("cluster", "local"), default="cluster", help="where the program runs (default cluster)"
    )
    a.add_argument("--local", action="store_true", help="the same as --env local")
    a.add_argument("--gpu", help="the kind of GPU to ask the cluster for, such as nvidia_l40s (default: any)")
    a.add_argument("--bg", help="copy this background's files for the methods (a name as in the page's bg= address)")
    sub.add_parser("status")
    sub.add_parser("stop")
    sub.add_parser("environments")
    args = p.parse_args()
    if args.cmd == "start":
        start(args.minutes, args.local or args.env == "local", args.bg, args.gpu)
    elif args.cmd == "environments":
        for e in environments():
            print(
                f"{e['id']}: {'ready' if e['ready'] else 'not ready'}. {e['detail']}"
                + (f" Try: {e['fix']}" if e["fix"] else "")
            )
    elif args.cmd == "stop":
        stop()
    else:
        st = status()
        facts = {
            k: st[k] for k in ("mode", "tier", "job", "node", "gpu", "minutes_left", "reason") if st.get(k) is not None
        }
        print(st["state"], json.dumps(facts) if facts else "")


if __name__ == "__main__":
    main()
