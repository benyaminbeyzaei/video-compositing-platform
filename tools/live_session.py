"""A live GPU session (live/README.md): one batch job runs live/server.py on a cluster GPU, reached through an SSH port forward.

    .venv/bin/python tools/live_session.py start [--minutes 30] [--local] [--bg <name>]
    .venv/bin/python tools/live_session.py status
    .venv/bin/python tools/live_session.py stop

start submits the job (live/session.sbatch) with the helper and ssh host from runtimes.local.json ("cluster": {"helper",
"ssh_host", "live_tier"}: "paid", the default, or "free"), waits until it runs and connects; --local runs live/server.py on this machine's CPU instead, the same in every
other way. --bg <name> (a background as in the page's bg= address) copies its files for the methods (copy_background).
The session's facts go to data/live/session.json, its token to data/live/token (readable only by you).
"""
import argparse, json, os, shutil, signal, socket, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / 'data' / 'live'
SESSION, TOKEN = LIVE / 'session.json', LIVE / 'token'
IDLE_S = 600
RUN = 'live'  # the run's name on the cluster: ~/vc/runs/live
STATES = ('none', 'queued', 'running', 'connected', 'ended')
# The free tier: any lab member's GPUs, lent while idle. A higher-priority job can bump a session there at any time; the job
# is never requeued (live/session.sbatch: --no-requeue), so it ends and status says why.
TIERS = {'paid': [], 'free': ['--partition=ICF-Free', '--account=research', '--qos=research']}


def read():
    return json.loads(SESSION.read_text()) if SESSION.exists() else None


def write(s):
    LIVE.mkdir(parents=True, exist_ok=True)
    SESSION.write_text(json.dumps(s, indent=1))


def write_token(token):
    TOKEN.unlink(missing_ok=True)
    fd = os.open(TOKEN, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w') as f:
        f.write(token)


def runtime():
    conf = json.loads((ROOT / 'runtimes.local.json').read_text())['cluster']
    if 'ssh_host' not in conf:
        sys.exit('runtimes.local.json: "cluster" has no "ssh_host" (see runtimes.example.json)')
    tier = conf.get('live_tier', 'paid')
    if tier not in TIERS:
        sys.exit(f'runtimes.local.json: "live_tier" is "paid" or "free", not "{tier}"')
    return ROOT / conf['helper'], conf['ssh_host'], tier


def helper(*args):
    out = subprocess.run([str(runtime()[0]), *args], capture_output=True, text=True, cwd=ROOT)
    if out.returncode:
        raise RuntimeError(f'{runtime()[0].name} {args[0]} failed: {out.stderr.strip()[-500:]}')
    return out.stdout.strip()


def health(s, timeout=2):
    """The GPU program's /health through the forward, or None when it does not answer."""
    if not s.get('local_port') or not TOKEN.exists():
        return None
    req = urllib.request.Request(f"http://127.0.0.1:{s['local_port']}/health", headers={'Authorization': 'Bearer ' + TOKEN.read_text()})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except (OSError, ValueError):
        return None


def alive(pid):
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
            out = helper('run', f'sacct -n -X -j {job} -o State%20')
        except RuntimeError:
            out = ''
        jobs[job] = (time.time(), out.split()[0] if out.split() else None)
    return jobs[job][1]


def status(s=None, max_age=0):
    """{"state": one of STATES, ...the session's facts, "minutes_left", "gpu"}. Marks a session that is gone as ended."""
    s = read() if s is None else s
    if not s:
        return {'state': 'none'}
    if s.get('ended'):
        return {**s, 'state': 'ended'}
    h = health(s)
    if h:
        left = s['started'] + s['minutes'] * 60 - time.time()
        return {**s, 'state': 'connected', 'gpu': h['gpu'], 'minutes_left': max(0, round(min(left, h['left_s']) / 60))}
    if s['mode'] == 'local':
        gone = not alive(s.get('pid'))
        state = 'running'
    else:
        js = job_state(s['job'], max_age)
        if js is None:  # no answer: keep what was last known, never call it ended
            js = 'PENDING' if s.get('state') == 'queued' else 'RUNNING'
        if js == 'PENDING' and s.get('state') != 'queued':  # it ran and is waiting again: requeued, nobody would be connected
            try:
                helper('run', f"scancel {s['job']}")
                js = 'REQUEUED'
            except RuntimeError:  # try again on the next status; never call it ended while it may still be queued
                return {**s, 'state': 'running'}
        gone, state = js not in ('PENDING', 'RUNNING'), 'queued' if js == 'PENDING' else 'running'
    if gone:
        s = end(s, REASONS.get(js, f'the job ended ({js})') if s['mode'] == 'cluster' else 'the program is no longer running')
        return {**s, 'state': 'ended'}
    return {**s, 'state': state}


REASONS = {'COMPLETED': 'the program exited (no browser for 10 minutes)', 'TIMEOUT': 'the time limit was reached',
           'CANCELLED': 'the job was cancelled', 'PREEMPTED': 'bumped by a higher-priority job (free tier), not requeued',
           'REQUEUED': 'requeued after being bumped, so cancelled', 'FAILED': 'the job failed: see its log',
           'NODE_FAIL': 'the node failed', 'OUT_OF_MEMORY': 'the job ran out of memory'}


def end(s, reason):
    if alive(s.get('tunnel_pid')):
        os.kill(s['tunnel_pid'], signal.SIGTERM)
    s = {**s, 'ended': time.time(), 'reason': reason}
    write(s)
    TOKEN.unlink(missing_ok=True)
    return s


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def wait_for(check, seconds, what):
    end_at = time.time() + seconds
    while time.time() < end_at:
        if (v := check()):
            return v
        time.sleep(1)
    raise RuntimeError(f'{what} did not come within {seconds} s')


BG_FILES = ('clip.json', 'camera.json', 'plate.png', 'atlas.mp4', 'movers/atlas.mp4')  # what the page reads, if present


def background_folder(name):
    """The folder of a background named as in the page's address: web/clips.json, then web/clips.local.json (the same name
    wins later), as web/main.js reads them. A name alone means data/clips/<name>/."""
    entries = {}
    for f in (ROOT / 'web' / 'clips.json', ROOT / 'web' / 'clips.local.json'):
        for e in json.loads(f.read_text()) if f.exists() else []:
            e = {'name': e} if isinstance(e, str) else e
            entries[e['name']] = e.get('path', f"data/clips/{e['name']}")
    if name not in entries:
        sys.exit(f'{name} is not in web/clips.json or web/clips.local.json')
    return entries[name]


def copy_background(name, dest):
    """The background's BG_FILES that exist (symlinks followed) and background.json {"name", "source"} into dest."""
    source = background_folder(name)
    dest.mkdir(parents=True)
    for f in BG_FILES:
        if (ROOT / source / f).exists():
            (dest / f).parent.mkdir(exist_ok=True)
            shutil.copy(ROOT / source / f, dest / f)
    (dest / 'background.json').write_text(json.dumps({'name': name, 'source': source}))


def start(minutes, local, bg=None):
    st = status()
    if st['state'] not in ('none', 'ended'):
        sys.exit(f"a session is already {st['state']} ({st.get('job') or 'local'}): stop it first with tools/live_session.py stop")
    if not 1 <= minutes <= 120:
        sys.exit('--minutes: 1 to 120')
    TOKEN.unlink(missing_ok=True)
    if local:
        info_dir = LIVE / 'local'
        shutil.rmtree(info_dir, ignore_errors=True)
        info_dir.mkdir(parents=True)
        if bg:
            copy_background(bg, info_dir / 'background')
        log = (info_dir / 'server.log').open('w')
        p = subprocess.Popen([sys.executable, 'live/server.py', '--info-dir', str(info_dir), '--idle', str(IDLE_S),
                              '--limit', str(minutes * 60), '--background', str(info_dir / 'background')], cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
        s = {'mode': 'local', 'pid': p.pid, 'minutes': minutes, 'submitted': time.time()}
        write(s)
        info = json.loads(wait_for(lambda: (info_dir / 'info.json').exists() and (info_dir / 'info.json').read_text(), 30, 'the program'))
        write_token((info_dir / 'token').read_text())
        s.update(node=info['host'], port=info['port'], local_port=info['port'])
    else:
        s = start_cluster(minutes, bg)
    s.update(started=time.time(), bg=bg)
    write(s)  # status and the website work out the time left from it, even if no answer comes below
    h = wait_for(lambda: health(s), 30, 'an answer through the forward')
    s.update(gpu=h['gpu'], state='connected')
    write(s)
    print(f"connected: {h['gpu']} on {s['node']}, {minutes} min (ends after {IDLE_S // 60} min without a browser)")


def start_cluster(minutes, bg=None):
    _, ssh_host, tier = runtime()
    copy = LIVE / 'run'  # the job's copy: the program, the normals stage's code and the clips' object frames
    shutil.rmtree(copy, ignore_errors=True)
    shutil.copytree(ROOT / 'live', copy / 'live', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT / 'prep' / 'normals', copy / 'prep' / 'normals', ignore=shutil.ignore_patterns('__pycache__'))
    for f in ('prep/models.py', 'prep/contract.py', 'tools/make_sheet.py'):  # what prep/normals imports (the normals_* methods)
        (copy / f).parent.mkdir(exist_ok=True)
        shutil.copy(ROOT / f, copy / f)
    # the V-JEPA encoder's code (learned_hiding); its checkpoint stays in the cluster's $TORCH_HOME
    shutil.copytree(ROOT / 'prep' / 'camera' / 'vjepa', copy / 'prep' / 'camera' / 'vjepa', ignore=shutil.ignore_patterns('__pycache__', 'head.pt'))
    for f in ('prep/camera/__init__.py', 'prep/camera/vjepa_head.py'):
        shutil.copy(ROOT / f, copy / f)
    for folder in (ROOT / 'data' / 'clips').glob('*/object'):
        shutil.copytree(folder, copy / folder.relative_to(ROOT))
        shutil.copy(folder.parent / 'clip.json', copy / folder.parent.relative_to(ROOT))
    if bg:  # live/session.sbatch passes data/live/background, from the copy's root
        copy_background(bg, copy / 'data' / 'live' / 'background')
    helper('sync', RUN, str(copy))
    job = helper('submit', RUN, 'live/session.sbatch', f'--time={minutes}', *TIERS[tier]).splitlines()[-1]
    s = {'mode': 'cluster', 'tier': tier, 'job': job, 'minutes': minutes, 'submitted': time.time(), 'state': 'queued'}
    write(s)
    print(f'job {job} submitted ({tier} tier); waiting for a GPU (Ctrl+C leaves it queued: status, stop)')
    last = None
    while (js := job_state(job)) != 'RUNNING':
        if js not in (None, 'PENDING'):
            end(s, f'the job ended before it ran ({js})')
            sys.exit(f'job {job} ended before it ran ({js}): see ~/vc/runs/{RUN}/live/live-{job}.out')
        if js and js != last:
            print(f'{time.strftime("%H:%M:%S")} {js}', flush=True)
            last = js
        time.sleep(15)
    info_dir = f'~/vc/live/{job}'
    info = json.loads(wait_for(lambda: helper('run', f'cat {info_dir}/info.json 2>/dev/null || true'), 120, 'the program on the node'))
    write_token(helper('run', f'cat {info_dir}/token'))
    local_port = free_port()
    tunnel = subprocess.Popen(['ssh', '-N', '-o', 'BatchMode=yes', '-o', 'ExitOnForwardFailure=yes',
                               '-L', f"127.0.0.1:{local_port}:{info['host']}:{info['port']}", ssh_host],
                              stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    s.update(node=info['host'], port=info['port'], local_port=local_port, tunnel_pid=tunnel.pid, state='running')
    write(s)
    return s


def stop():
    s = read()
    if not s or s.get('ended'):
        print('no session')
        return
    if s['mode'] == 'local':
        if alive(s.get('pid')):
            os.kill(s['pid'], signal.SIGTERM)
    else:
        helper('run', f"scancel {s['job']}")
    end(s, 'stopped')
    print(f"stopped {s.get('job') or 'the local program'}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('start')
    a.add_argument('--minutes', type=int, default=30, help='time limit, 1 to 120 (default 30)')
    a.add_argument('--local', action='store_true', help="run the program on this machine's CPU")
    a.add_argument('--bg', help="copy this background's files for the methods (a name as in the page's bg= address)")
    sub.add_parser('status')
    sub.add_parser('stop')
    args = p.parse_args()
    if args.cmd == 'start':
        start(args.minutes, args.local, args.bg)
    elif args.cmd == 'stop':
        stop()
    else:
        st = status()
        facts = {k: st[k] for k in ('mode', 'tier', 'job', 'node', 'gpu', 'minutes_left', 'reason') if st.get(k) is not None}
        print(st['state'], json.dumps(facts) if facts else '')


if __name__ == '__main__':
    main()
