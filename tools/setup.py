"""Sets a new checkout up so the website and the live methods run: Python environments, the starter set, the models.

    python3 tools/setup.py                    everything for this machine
    python3 tools/setup.py --from <file>      take the starter zip from a file instead of downloading it
    python3 tools/setup.py --cluster          also put the models and the Python environment on the cluster
    python3 tools/setup.py --check            only say what is there and what is missing

Steps, each skipped when already done:
  1. .venv (the website's back end and the tools) and prep/.venv (torch and the models, for live methods on this machine
     and for preparing videos; --no-models leaves it out).
  2. The one zip named in tools/starter.json (tools/make_starter.py made it) into data/downloads/, checked by SHA-256.
     A Google Drive share link works as its "url".
  3. Unpacked over the checkout: the starter data (data/, web/clips*) and data/models/compositor/, where the V-JEPA
     compositor (live/methods/vjepa_compositor.py) looks for its heads, V-JEPA 2.1 and DINOv3-B.
  4. --cluster: with your own ssh login (runtimes.local.json, copied from runtimes.example.json), the models go to
     <dir>/models on the cluster and tools/cluster_env.sh makes the Python environment there.
  5. A check: every live method with what it still misses, and the environments a session can run in.
Needs Python 3.12, and uv or pip. Nothing here asks for a password.
"""

import argparse, hashlib, json, re, shutil, subprocess, sys, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOWNLOADS = ROOT / "data" / "downloads"
COMPOSITOR = ROOT / "data" / "models" / "compositor"


def run(*argv, **kw):
    print("$", " ".join(str(a) for a in argv), flush=True)
    subprocess.run([str(a) for a in argv], check=True, cwd=ROOT, **kw)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def environments(models):
    uv = shutil.which("uv")
    prep = ROOT / "prep" / "requirements.txt"
    if (
        sys.platform == "darwin"
    ):  # macOS wheels of torch have no "+cpu" builds and are on PyPI: the same versions, plainly named
        prep = ROOT / "data" / "requirements-mac.txt"
        prep.parent.mkdir(exist_ok=True)
        lines = (ROOT / "prep" / "requirements.txt").read_text().splitlines()
        prep.write_text("\n".join(line.replace("+cpu", "") for line in lines if not line.startswith("--")) + "\n")
    for env, extra in [(".venv", ["-r", "tools/requirements.txt"])] + (
        [("prep/.venv", ["-r", prep])] if models else []
    ):
        python = ROOT / env / "bin" / "python"
        if not python.exists():
            run(*(["uv", "venv", "--python", "3.12", env] if uv else [sys.executable, "-m", "venv", env]))
        # the pinned CPU build of torch is on PyTorch's own index, the rest on PyPI: both are named in the requirements
        run(
            *(
                ["uv", "pip", "install", "-q", "--index-strategy", "unsafe-best-match", "-p", env]
                if uv
                else [python, "-m", "pip", "install", "-q"]
            ),
            *extra,
        )


def direct(url):
    """A Google Drive share link as the address of the file itself; any other address as it is."""
    m = re.search(r"drive\.google\.com/(?:file/d/|open\?id=|uc\?id=)([\w-]+)", url)
    return f"https://drive.usercontent.google.com/download?id={m[1]}&export=download&confirm=t" if m else url


def fetch(source):
    """The starter zip of tools/starter.json in data/downloads/, with its SHA-256: the file `source`, or from its url."""
    f = json.loads((ROOT / "tools" / "starter.json").read_text())
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    dest = DOWNLOADS / f["name"]
    if dest.exists() and dest.stat().st_size == f["size"] and sha256(dest) == f["sha256"]:
        print(f"{f['name']}: already here")
        return dest
    if source:
        print(f"{f['name']}: from {source}")
        shutil.copy(source, dest)
    elif f["url"]:
        print(f"{f['name']}: downloading {f['size'] / 1e6:.0f} MB", flush=True)
        with urllib.request.urlopen(direct(f["url"])) as r, dest.open("wb") as out:
            shutil.copyfileobj(r, out, 1 << 20)
    else:
        sys.exit(f"tools/starter.json has no url yet; use --from <path to {f['name']}>")
    if sha256(dest) != f["sha256"]:
        sys.exit(
            f"{f['name']}: the SHA-256 does not match tools/starter.json. If the link gives a web page and not the file, fix the url."
        )
    return dest


def unpack(archive):
    marker = DOWNLOADS / f"{archive.name}.unpacked"
    digest = json.loads((ROOT / "tools" / "starter.json").read_text())["sha256"]
    if not marker.exists() or marker.read_text() != digest:
        print(f"unpacking {archive.name}")
        with zipfile.ZipFile(archive) as z:
            z.extractall(ROOT)  # zipfile keeps every member inside ROOT
        marker.write_text(digest)
    link = ROOT / "live" / "compositor" / "source" / "data"  # the renderer looks for its weights beside its code
    if COMPOSITOR.exists() and not link.exists():
        link.symlink_to("../../../data/models/compositor")


def cluster():
    sys.path.insert(0, str(ROOT / "tools"))
    import live_session

    c = live_session.runtime()
    host, base = c["ssh_host"], c["dir"]
    ssh = live_session.SSH  # one shared connection
    run(*ssh, host, f"mkdir -p {base}/models {base}/setup")
    # the models, links followed: the V-JEPA code and checkpoint may be links into a shared cache here
    # macOS ships openrsync (rsync 2.6.9's options), which has no --info: there, the older per-file --progress
    version = subprocess.run(["rsync", "--version"], capture_output=True, text=True).stdout
    progress = "--progress" if "openrsync" in version or "version 2." in version else "--info=progress2"
    run(
        "rsync",
        "-azL",
        progress,
        "--exclude=downloads",
        "-e",
        " ".join(ssh),
        f"{ROOT}/data/models/",
        f"{host}:{base}/models/",
    )
    run(
        "rsync",
        "-az",
        "-e",
        " ".join(ssh),
        "prep/requirements.txt",
        "prep/requirements-cluster.txt",
        "tools/cluster_env.sh",
        f"{host}:{base}/setup/",
    )
    env = (
        c["setup"].split("source ")[1].split("/bin/activate")[0] if "/bin/activate" in c["setup"] else "~/vc/envs/prep"
    )
    run(
        *ssh,
        host,
        f"cd {base}/setup && mkdir -p prep tools && mv -f requirements*.txt prep/ && mv -f cluster_env.sh tools/ && LIVE_ONLY=1 bash tools/cluster_env.sh {env}",
    )


def check():
    sys.path.insert(0, str(ROOT / "tools"))
    import live_session

    print("\nLive methods on this machine:")
    for m in live_session.local_methods():
        print(
            f"  {m['title']:42} {'ready' if not m['missing'] else 'missing: ' + '; '.join(m['missing'][:3]) + (' …' if len(m['missing']) > 3 else '')}"
        )
    print("Where a session can run:")
    for e in live_session.environments():
        print(
            f"  {e['title']:42} {'ready' if e['ready'] else 'not ready'}. {e['detail']}"
            + (f" Try: {e['fix']}" if e["fix"] else "")
        )
    catalog = ROOT / "data/catalog/catalog.json"
    print(f"Catalogue: {'there' if catalog.exists() else 'missing (the starter data brings one)'}")
    print("\nStart the website:  .venv/bin/python tools/serve.py --port 8000   then open http://127.0.0.1:8000/app/")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--from", dest="source", help="the starter zip as a file on this machine")
    p.add_argument("--cluster", action="store_true", help="also set up the cluster named in runtimes.local.json")
    p.add_argument(
        "--no-models", action="store_true", help="skip prep/.venv (torch): the website and cluster sessions only"
    )
    p.add_argument("--check", action="store_true", help="change nothing, only report")
    args = p.parse_args()
    if not args.check:
        environments(not args.no_models)
        unpack(fetch(args.source))
        if args.cluster:
            cluster()
    if (ROOT / ".venv/bin/python").exists() and Path(sys.prefix) != ROOT / ".venv":
        subprocess.run([ROOT / ".venv/bin/python", __file__, "--check"])  # the check needs the back end's packages
    else:
        check()


if __name__ == "__main__":
    main()
