# video-compositing

Interactive video compositing: an object walks on a background video, live in the browser, with its shadow, hidden behind things in the scene, and lit by the scene's light or by a light you turn with keys. Everything about a clip is prepared once offline from two plain videos and frozen; the browser composites each frame in one WebGL 2 shader. The object can also come picture by picture from a program on a GPU (below). A university project.

## Start

Ubuntu or macOS with Chrome, Python 3.12, Node 24, [uv](https://docs.astral.sh/uv/) and ffmpeg. From the repository root:

```bash
python3 tools/setup.py                        # Python environments, the starter set (2.5 GB from Hugging Face), a final check
npm ci && npm run check                       # the fast tests
.venv/bin/python tools/serve.py --port 8000   # the website and its back end
```

The starter set is one zip, public on Hugging Face as the dataset [`benyaminbeyzaei/video-compositing-starter`](https://huggingface.co/datasets/benyaminbeyzaei/video-compositing-starter); `tools/setup.py` downloads it from the address in [`tools/starter.json`](tools/starter.json) and checks its SHA-256.

Open `http://127.0.0.1:8000/app/` in Chrome. The site is four stages and a Connections page ([`docs/PLATFORM.md`](docs/PLATFORM.md)):

- **Ground truth**: a rendered scene with Blender's exact data, nothing estimated.
- **Prepared**: a background and an object, each as a config prepared it from a plain video; the two configs may differ.
- **Live object**: a live method makes the object picture by picture; the browser composes it.
- **Live frames**: a live method makes whole frames, such as the V-JEPA compositor.
- **Connections**: start, stop and check the session the two live stages need, on the cluster (your own login, `runtimes.local.json`) or on this machine.

`tools/setup.py --cluster` puts the models and the Python environment on the cluster once. Every checkout (a clone, a worktree) needs its own set-up; `data/` is not in git. The whole data of the project, beyond the starter set: [`CONTRIBUTING.md`](CONTRIBUTING.md), Sharing data; after adding to it, `.venv/bin/python tools/build_catalog.py` rebuilds the catalogue. The bare page is `http://127.0.0.1:8000/web/?obj=park-v1&bg=park-v1` ([`web/README.md`](web/README.md)).

The browser check, with the server running:

```bash
node tools/check_app.mjs --port 8000
```

Your own two videos: [`prep/README.md`](prep/README.md), From two video files to the demo.

### Try real-time subject lighting

Open **Prepared**, pick **Person on a green screen** (or another object), then choose **Light → Light source → Point light**. Drag **Left / right**, **Height** or **Distance from camera** to move the lamp. Leave the lamp still and press **WASD** to move the subject through its light. Select **Scene sunlight** to return to the scene’s lighting. With the starter assets installed, [open the person in the park locally](http://127.0.0.1:8000/app/#prepared/depthpro-dav2.park-v1/depthpro-dav2.person-v1-obj).

The browser uses the current foreground frame and its surface normals. Prepared clips already include these assets. The same controls work in **Live object** when a session supplies an object layer. [Lighting details](web/README.md#point-light)

## Read next

- [`CONTRIBUTING.md`](CONTRIBUTING.md): how the parts fit, which folder to change for what, walk-throughs, the rules.
- [`docs/PLATFORM.md`](docs/PLATFORM.md): the stages, the back end's API, environments, the channel to a live method, how to add one.
- [`docs/CONTRACTS.md`](docs/CONTRACTS.md): the fixed output of every preparation stage.
- [`docs/EVALUATION.md`](docs/EVALUATION.md): the benchmark and its scores, kept as the record of a try that did not work out. Scoring whole approaches with it was tried and we decided not to move forward with it, because an approach can score badly on the benchmark while what is drawn on the screen looks good (and the other way round); the approaches are compared by eye. The camera and occlusion (hiding behind things) scores are kept because they proved useful. The result files are in `results/`.

A generative experiment is in progress on a separate branch and is not merged yet.

## Folders

| Folder               | What                                                                                                                                                                |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `prep/`              | from plain videos to page-ready runs: the stages, their methods and the runner ([`prep/README.md`](prep/README.md))                                                 |
| `configs/`           | one file per config: which method each stage uses                                                                                                                   |
| `web/`               | the client's compose mode (the live page; `web/live/`: objects streamed from a live method) and, in `web/frame/`, its frame mode ([`web/README.md`](web/README.md)) |
| `live/`              | the program a session runs, its methods, and the V-JEPA compositor ([`live/README.md`](live/README.md))                                                             |
| `app/`               | the website over the page ([`app/README.md`](app/README.md))                                                                                                        |
| `bench/`, `results/` | the frozen benchmark and each config's scores on it (a try that did not work out, `docs/EVALUATION.md`)                                                             |
| `tools/`             | evaluation, capture, measurement, checks, demo videos ([`tools/README.md`](tools/README.md))                                                                        |
| `render/`            | Blender scripts for the test clips with exact ground truth ([`render/README.md`](render/README.md))                                                                 |
| `docs/`              | contracts, evaluation, results, report                                                                                                                              |

## Licence

No licence has been chosen for this code yet. The models it downloads have their own licences, two of them non-commercial (Depth Anything V2 Base and Large, CC-BY-NC-4.0) and one under Apple's own terms (DepthPro; Depth Pro 2 on the cluster is research-only): the full list is in [`prep/README.md`](prep/README.md), Models and licences, and Cluster methods. The downloaded scene files and their licences: [`render/ASSETS.md`](render/ASSETS.md).
