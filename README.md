# video-compositing

Interactive video compositing: an object walks on a background video, live in the browser, with its shadow, hidden behind things in the scene, and lit by the scene's light or by a light you turn with keys. Everything about a clip is prepared once offline and frozen; the browser composites each frame in one WebGL 2 shader.

The report, with results, limits and what was not checked: [`docs/REPORT.md`](docs/REPORT.md). The full results table: [`docs/results.md`](docs/results.md).

## Set-up (once)

Ubuntu or macOS with Chrome, Node 24, [uv](https://docs.astral.sh/uv/) and ffmpeg. From the repository root:

```bash
npm ci
uv venv && uv pip install -r tools/requirements.txt
uv venv prep/.venv --python 3.12
uv pip install --python prep/.venv/bin/python --index-strategy unsafe-best-match -r prep/requirements.txt
```

Every checkout (a clone, the main checkout, a worktree) needs its own set-up. The tests, from the repository root (the page check needs the server below and the clips in `data/`):

```bash
.venv/bin/python -m pytest tools -q
for t in prep/test_*.py; do prep/.venv/bin/python "$t" || break; done      # each prints ok
node tools/check_page.mjs --obj park-v1 --bg park-v1 --port 8000
```

The rendered test clips live in `data/clips/` (not in git; `render/README.md` says how to render them with Blender).

## The demo on a rendered clip

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Open `http://127.0.0.1:8000/web/?obj=park-v1&bg=park-v1` in Chrome. W, A, S, D walk, `;` `'` `9` `0` turn the light, O and B switch object and background, H shows the numbers. All keys: `web/README.md`.

To look around rather than test, open the studio client at `http://127.0.0.1:8000/app/` after building its catalogue once with `.venv/bin/python tools/build_catalog.py`: previews of every background and object, how each was made step by step, and a stage with labelled controls ([`app/README.md`](app/README.md)).

## A live object

The object can also come live from a camera or a video in front of a green backdrop, cut out in the browser on every frame and composited on any prepared background with its place, size, shadow, occlusion and the background's light: `http://127.0.0.1:8000/web/?bg=park-v1&live=camera` (the camera needs `localhost` or `127.0.0.1`), or `&live=<video address>`. The key's settings, how to add another cut-out method and the measured accuracy and frame times: `web/README.md`, Live object.

## From two video files

A background video (fixed camera, flat ground) and an object video (the object in front of a plain backdrop):

```bash
prep/.venv/bin/python prep/pair.py background.mp4 object.mp4 --name mine --object-height 1.75
```

It prints the address to open (the server as above). The first run downloads several GB of model weights into `data/weights/`, needs 9 to 14 GB of memory (plans 010, 017) and took 22 to 39 minutes on this laptop's CPU (plan 013: 1349 to 2311 s); a second run skips every finished step, except that the G-buffer and the depth are made again when the camera changed (a saved set-up). Reusing a `--name` for other videos stops with a message (`--force` replaces it). Then set the horizon, size and field of view with the keys (`web/README.md`, Set-up of a pair).

Underneath, the preparation is cut into stages (plate, camera, light, rows, shadow, gbuffer, depth for the background; matte, normals for the object), each with a fixed output written in [`docs/CONTRACTS.md`](docs/CONTRACTS.md), and each way of doing a stage is one file `prep/<stage>/<method>.py`. One stage alone, checked against its contract:

```bash
prep/.venv/bin/python prep/stage.py <stage> <method> --in name=path ... --out <folder> [--params '<json>']
```

The stage table and how to add a method: [`prep/README.md`](prep/README.md).

## Folders

| Folder | What |
|---|---|
| `render/` | Blender scripts for the test clips with exact ground truth |
| `prep/` | from plain videos to page-ready clips: background, cut-out object, depth, normals |
| `web/` | the live page |
| `tools/` | capture, measure, checks, benchmark, the results table and the demo videos |
| `docs/` | the report and the results table |
