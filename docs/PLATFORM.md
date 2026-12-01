# The platform: stages, the back end and live methods

The website is four stages and one Connections page. A stage says **where the layers of the picture come from** and **who composes them**:

| Stage        | Background                                | Object                                | Composed by                                                  |
| ------------ | ----------------------------------------- | ------------------------------------- | ------------------------------------------------------------ |
| Ground truth | Blender's exact data for a rendered scene | Blender's exact data                  | the browser's shader (`web/`)                                |
| Prepared     | a config's run of a plain video (`prep/`) | a config's run; its config may differ | the browser's shader                                         |
| Live object  | a prepared or rendered background         | a live method, picture by picture     | the browser's shader                                         |
| Live frames  | made by the live method                   | made by the live method               | the live method; the browser shows the frames (`web/frame/`) |

So the client has two modes. **Compose** (`web/index.html`, `web/main.js`): one WebGL 2 shader reads named layers (colour, alpha, normals, depth, rows, G-buffer, camera) whose format is fixed in [`CONTRACTS.md`](CONTRACTS.md); because every layer is metric and in world axes, a background by one config and an object by another go together. **Frame** (`web/frame/`): shows finished frames and sends the user's input.

```
browser: app/ (the stages, Connections) ── web/ (compose) or web/frame/ (frame)
   │  HTTP and one WebSocket, same origin
tools/serve.py on 127.0.0.1: the back end. Files, catalogue, environments, the session, the relay
   │  the session's token; for the cluster an SSH port forward over your own login
live/server.py in the session: on a cluster GPU (one batch job) or on this machine ── live/methods/<name>.py
```

The client decides nothing: it shows what the back end answers and calls it.

## The back end's API (`tools/serve.py`)

| Call                    | Answer                                                                                                                                                                                                                                                                                                                                                                                    |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `GET /api/catalog`      | the catalogue (`tools/build_catalog.py`), with only the versions whose folder is on this disk                                                                                                                                                                                                                                                                                             |
| `GET /api/environments` | where a session can run: `[{"id": "cluster" or "local", "title", "ready", "detail", "fix"}]`. The cluster is ready when `runtimes.local.json` names it and its ssh login answers; `fix` is the command to type when it does not                                                                                                                                                           |
| `GET /api/session`      | `{"state": none, starting, queued, running, connected or ended, "mode", "gpu", "minutes_left", "reason", "log", "methods"}`; `methods` is one entry per live method: `{"name", "kind", "title", "choices", "state", "detail"}` with `state` ready, loading, missing or failed as the running session reports it, or offline or missing (checked against this machine's files) without one |
| `POST /api/session`     | `{"env": "cluster" or "local", "minutes": 1..120}` starts a session in the background                                                                                                                                                                                                                                                                                                     |
| `DELETE /api/session`   | stops it                                                                                                                                                                                                                                                                                                                                                                                  |
| `WS /api/live/stream`   | relayed to the session's program (below)                                                                                                                                                                                                                                                                                                                                                  |

One session at a time. Only this site's own pages may start, stop or use it (the `Origin` header is checked), and the back end listens on 127.0.0.1 only.

## Environments

- **Cluster**: `runtimes.local.json` (copy `runtimes.example.json`; not in git) names your ssh alias (`ssh_host`), the folder on the cluster (`dir`, default `vc`), the line that activates the Python environment there (`setup`), the tier and its `sbatch` options (your account and QOS), and optionally `login`, the command shown when the login does not answer. Everyone uses their own login; nothing here stores or asks for a password. A start copies `live/` and the clips' object frames to `<dir>/runs/<run>`, submits `live/session.sbatch` and forwards a port to the node.
- **This machine**: the same program started with `prep/.venv/bin/python` (or `"local": {"python"}`). With an NVIDIA GPU the models run on it. On a Mac with Apple silicon the two normals methods run on its GPU (slower than the cluster, `live/README.md`, Measurements) and the V-JEPA compositor on the CPU; on any other machine everything runs on the CPU, slowly.

`tools/live_session.py start --env cluster|local`, `status`, `stop` and `environments` do the same from a terminal.

## The channel to a live method

One WebSocket. Up, as JSON: `open` (`method`, `request`: the method's options), `keys` (the keys held, on every change), `state` (compose mode: the background's name and frame, the object's place, the camera in use), `event` (frame mode: a click on the picture, a size step), `ping`. Down: `hello` (the kind, the frame rate, the panels of an object picture, and what the method's `open` returned), `loading`, `error`, `pong`, and per picture one binary message: a JSON header line, a newline, a JPEG.

In compose mode the browser owns the object's place: keys act locally and `state` tells the method where it stands. In frame mode the method owns it: keys and clicks go up and the method answers with frames.

## A live method (`live/methods/<name>.py`)

One file, found by its name. Full contract: [`../live/README.md`](../live/README.md), Live methods. In short:

| Part                                 | Meaning                                                                                                                                                |
| ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `KIND`                               | `'object_layer'` (Live object) or `'frame'` (Live frames)                                                                                              |
| `TITLE`, `VERSION`, `FPS`, `OPTIONS` | the name shown, a version, the frame rate, the request keys it reads                                                                                   |
| `check()`                            | what is missing on this machine (files, packages), `[]` when it can run. Shown on Connections; an `open` is refused with it                            |
| `choices()`                          | what the page lets the user pick: `{"<option>": {"label", "default", "options": [{"id", "label"}]}}`                                                   |
| `preload()`                          | load a model when the session starts; its outcome is the method's state                                                                                |
| `open(request[, background])`        | start; returns facts for the `hello`                                                                                                                   |
| `step(t, keys[, state])`             | the next picture and its timings; `None` when there is nothing new; `bytes` are sent as a ready JPEG; `timings['meta']` goes into the picture's header |
| `event(message)`, `close()`          | a click or size step from frame mode; the stream ended                                                                                                 |

### The V-JEPA compositor (`vjepa_compositor`)

Guolong's renderer, unchanged, in `live/compositor/source/`, run as a child process by `live/compositor/runtime.py`. A frozen V-JEPA 2.1 model reads the background; trained heads give the camera, the hiding and the light; DINOv3-B reads the rough composite for depth, normals and materials; the renderer places, relights and shadows the object and returns 1280 x 720 frames. Scenes and actors are listed in `live/compositor/presets.json`; its weights and media are in `data/models/compositor/` (from the starter set, `tools/setup.py`). It needs a GPU to be live: on a laptop CPU a frame takes seconds.

## A new machine

```bash
python3 tools/setup.py                 # environments, the starter set, the models; ends with a check
cp runtimes.example.json runtimes.local.json   # then fill in your cluster login and account
python3 tools/setup.py --cluster       # the models and the Python environment on the cluster, once
.venv/bin/python tools/serve.py --port 8000
```

The starter set (one zip, 2.5 GB, public on Hugging Face as the dataset [`benyaminbeyzaei/video-compositing-starter`](https://huggingface.co/datasets/benyaminbeyzaei/video-compositing-starter); `tools/make_starter.py` builds it, `tools/starter.json` holds its size, checksum and link, and `tools/setup.py` downloads, checks and unpacks it): the empty lawn, the park with a tree and a bench, the park with a rolling ball and a second fox, the garden filmed by hand; the walking block figure, the fox walking towards you, the person on a green screen; every config's run of them, remade on one NVIDIA L40S (`prep/README.md`, Preparation times on the L40S; `camera-vjepa` keeps its earlier runs and has none of the garden and the person); each one's input video in `data/inputs/`, so a new config can be run on it; the V-JEPA compositor's heads, media and encoders.
