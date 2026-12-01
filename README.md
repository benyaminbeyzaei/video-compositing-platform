# video-compositing

Walk an object around a background video in the browser, with shadows, occlusion and lighting. The prepared Stage uses data computed from two videos and composites each frame in a WebGL 2 shader. The ICF Stage displays finished frames from a separate GPU worker and sends the user's controls back to it. A university project.

## Run the standalone ICF demo

The `compositor-demo-media` branch includes Stage, the worker renderer and trained heads, eight presets, and eight foreground actors with matching masks. The demo uses single-frame V-JEPA and DINOv3-B for 720p compositing, foreground relighting, and ground shadows. Git LFS delivers the verified DINOv3-B checkpoint with the branch. Bootstrap downloads the public V-JEPA checkpoint and the pinned worker runtime once before submission. [Clone, package, submit, and connect](docs/ICF_COMPOSITOR.md#checkout-and-local-setup)

With the local web service and worker relay running, open `http://127.0.0.1:8000/app/#stage/icf`. The **Scene** and **Foreground actor** menus control the two inputs independently. Presenter camera requests browser access for video input.

## Start the prepared-video studio

Ubuntu or macOS with Chrome, Node 24, [uv](https://docs.astral.sh/uv/) and ffmpeg. From the repository root:

```bash
npm ci
uv venv && uv pip install -r tools/requirements.txt
uv venv prep/.venv --python 3.12
uv pip install --python prep/.venv/bin/python --index-strategy unsafe-best-match -r prep/requirements.txt
```

Every checkout (a clone, a worktree) needs its own set-up. The prepared-video studio uses `data/`, which is not in git: copy it from a team member or link to a shared copy (`ln -s <folder> data`); what is in it and what can be rebuilt: [`CONTRIBUTING.md`](CONTRIBUTING.md), Sharing data. Then:

```bash
npm run check                                   # full tests with prepared clips and model weights available
.venv/bin/python tools/build_catalog.py           # the website's catalogue; about a minute the first time
.venv/bin/python tools/serve.py --port 8000       # the files, plus the live GPU session's status and stream
```

Open `http://127.0.0.1:8000/app/` in Chrome: the website, with every background and object, how each config processed it with its camera and hiding scores, and a stage to walk the object around and compare configs by eye ([`app/README.md`](app/README.md)). The bare page is `http://127.0.0.1:8000/web/?obj=park-v1&bg=park-v1`: W, A, S, D walk, H shows the numbers, all keys in [`web/README.md`](web/README.md).

`python3 -m http.server 8000 --bind 127.0.0.1` still works for everything but the GPU session: the header then says the live back end is not running.

**A live GPU session** (plan 042, [`live/README.md`](live/README.md)): `.venv/bin/python tools/live_session.py start` submits one batch job to the cluster that runs `live/server.py` on a GPU, waits until it runs and connects it through an SSH port forward; `status` and `stop` do what they say, and the job ends by itself after 10 minutes without a browser or at its time limit (`--minutes`, default 30). `start --local` runs the same program on this machine's CPU, to try the path without the cluster. While a session is connected, every view's header says so and the Stage offers its methods as "Online (GPU)" objects: an object made on the GPU and composed in the browser (the first method, `given_mask`, sends a clip's true mask; no model yet), or whole frames made on the GPU. A new live method is one file in `live/methods/`.

The browser check, with the server running:

```bash
node tools/check_app.mjs --port 8000
```

Your own two videos: [`prep/README.md`](prep/README.md), From two video files to the demo.

## Read next

- [`CONTRIBUTING.md`](CONTRIBUTING.md): how the parts fit, which folder to change for what, walk-throughs, the rules.
- [`docs/CONTRACTS.md`](docs/CONTRACTS.md): the fixed output of every preparation stage.
- [`docs/EVALUATION.md`](docs/EVALUATION.md): the benchmark and its scores, kept as the record of a try that did not work out. Scoring whole approaches with it was tried and we decided not to move forward with it, because an approach can score badly on the benchmark while what is drawn on the screen looks good (and the other way round); the approaches are compared by eye. The camera and occlusion (hiding behind things) scores are kept because they proved useful. The result files are in `results/`.

A generative experiment is in progress on a separate branch and is not merged yet.

## Folders

| Folder | What |
|---|---|
| `prep/` | from plain videos to page-ready runs: the stages, their methods and the runner ([`prep/README.md`](prep/README.md)) |
| `configs/` | one file per config: which method each stage uses |
| `web/` | the live page, and in `web/live/` the client for objects streamed from a GPU ([`web/README.md`](web/README.md)) |
| `app/` | the website over the page ([`app/README.md`](app/README.md)) |
| `bench/`, `results/` | the frozen benchmark and each config's scores on it (a try that did not work out, `docs/EVALUATION.md`) |
| `tools/` | evaluation, capture, measurement, checks, demo videos ([`tools/README.md`](tools/README.md)) |
| `render/` | Blender scripts for the test clips with exact ground truth ([`render/README.md`](render/README.md)) |
| `docs/` | contracts, evaluation, results, report |

## Licence

No licence has been chosen for this code yet. The models it downloads have their own licences, two of them non-commercial (Depth Anything V2 Base and Large, CC-BY-NC-4.0) and one under Apple's own terms (DepthPro; Depth Pro 2 on the cluster is research-only): the full list is in [`prep/README.md`](prep/README.md), Models and licences, and Cluster methods. The downloaded scene files and their licences: [`render/ASSETS.md`](render/ASSETS.md).

The bundled DINOv3-B snapshot is distributed under the [DINOv3 licence](icf_demo/encoders/dinov3-vitb16/LICENSE.md).
