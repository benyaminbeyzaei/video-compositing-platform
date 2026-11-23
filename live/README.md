# live: a program on a GPU that streams pictures to the page

One command gets a GPU on the cluster that stays connected for a while (plan 042). A program on it, `live/server.py`, runs one **live method** and sends its pictures frame by frame; the website's back end `tools/serve.py` relays them to the page, which composes them live. The first method needs no model: it measures the path itself. Plan 043 adds the first two that compute something per frame: the object's surface directions (normals), so the page lights the streamed object per surface.

```
browser (app/, web/live/remote.js)
   │  WebSocket /api/live/stream, same origin
tools/serve.py on 127.0.0.1 (this machine)
   │  WebSocket with the session's token, through an SSH port forward via the login host (mlp)
live/server.py on the GPU node, one batch job ─ live/methods/<name>.py
```

## A session

From the repository root, with `.venv` set up as in the top-level `README.md` (it needs `aiohttp`, in `tools/requirements.txt`):

```bash
.venv/bin/python tools/serve.py --port 8000                   # the website and the live API; leave it running
.venv/bin/python tools/live_session.py start [--minutes 30]   # submits the job, waits for a GPU, connects
.venv/bin/python tools/live_session.py status                 # none, queued, running, connected or ended
.venv/bin/python tools/live_session.py stop                   # cancels the job
.venv/bin/python tools/live_session.py start --local          # the same program on this machine's CPU, no cluster
```

- **`start`** copies `live/` and every clip's `object/` frames and `clip.json` into `data/live/run/`, syncs it to the run `live` on the cluster with the helper named in `runtimes.local.json` (`"cluster": {"helper": ..., "ssh_host": "mlp", "live_tier": "paid"}`, see `runtimes.example.json`), submits `live/session.sbatch` (1 L40S, 4 CPUs, 16 GB, `--time` from `--minutes`, 1 to 120, default 30) and waits until it runs. Ctrl+C while it waits leaves the job queued; `status` and `stop` still work. When the job runs, `live/server.py` writes its address to `~/vc/live/<job>/info.json` and a random token to `~/vc/live/<job>/token` (readable only by you, deleted when the job ends); `start` reads both over SSH, opens `ssh -N -L 127.0.0.1:<free port>:<node>:<port> mlp` in the background and ends with `connected: <GPU> on <node>`.
- **The tier**: `"live_tier": "paid"` (the default) submits to the paid priority tier as the helper does; `"free"` adds `--partition=ICF-Free --account=research --qos=research`, the free tier, for when the paid allowance is full. A free-tier job can be bumped at any time by a higher-priority job. The job is never requeued (`#SBATCH --no-requeue`; a requeued session would restart with nobody connected), so a bumped session ends and `status` says `ended` with the reason `bumped by a higher-priority job`. If a job is ever found waiting again after it ran, `status` cancels it.
- **A second `start`** while a session is queued, running or connected refuses and says to stop it first.
- **The session ends by itself** after 10 minutes without a connected browser (the program exits, so the job ends) and at the job's time limit. `status` (and the website) then says `ended`.
- **The facts** go to `data/live/session.json` (mode, job, node, port, local port, GPU, start time, time limit, the forward's process id, and why it ended); the token goes to `data/live/token` (mode 600). Neither is in git; the token is never printed or logged.
- **`--local`** starts `live/server.py` on this machine (127.0.0.1, any free port) with the same token, files, idle limit and time limit, and no SSH. The GPU name then reads `CPU (<host>)`. Everything else, the website included, behaves as with a cluster session, so the whole path can be built and tested without the cluster.
- **`tools/serve.py`** serves the checkout's files as `python3 -m http.server` does (with range requests, for the videos), and adds `GET /api/live/status`, the WebSocket `/api/live/stream` and `POST /api/live/stop`. It listens on 127.0.0.1 only, refuses the stream and stop to pages of another site (their `Origin` header; browsers let any site open a WebSocket or POST to 127.0.0.1), and never starts a session. A queued or starting cluster session is looked up with `sacct` at most every 30 seconds (one SSH call); only an end state (completed, cancelled, timed out, failed) counts as ended, and no answer keeps the last known state. A connected session is asked directly through the forward.

## The website

Every view's header shows "GPU connected: <GPU>, <minutes> min left", "GPU session waiting in the queue", "GPU session starting…", "No GPU session" with a button that copies the start command, or "Live back end not running" (the site served by a plain file server). The Stage's object list ends with **Online (GPU)**: one entry per method in `live/methods/`, enabled only while a session is connected. Under the picture it shows the pictures per second received, the GPU node's time per picture, the round trip of a small message, the delay from a key to the first picture made after it, and the bytes per picture. A second line splits the GPU node's time into the method's own parts, the rest of its step and the JPEG (means over the last 60 pictures, so they add up), says whether the method holds 30 pictures per second (at least 95 % of them received) and how many frames were dropped because a step took longer than a frame, and how long the method took to open. The bare page takes `?live=gpu:<method>` (`web/README.md`, Live object).

## Live methods

A live method is one file, `live/methods/<name>.py` (lowercase, digits, underscores), found by name: nothing else to register. It declares `VERSION` and `KIND`, optionally `FPS` (default 30), and offers:

- `open(request)`: load what it needs (models, frames). `request` is a dict from the page (empty today). It may return a dict that goes to the page with the hello, such as `{"object_height": 0.6}` (the object's real height in metres, for an `object_layer` method; without it the page assumes 1.7 m) and `"normals": true` (its steps send normals, below). An exception is shown to the user as the reason. The program adds `open_ms`, how long opening took.
- `step(t, keys)`: the picture for time `t` (seconds since `open`) with `keys` held (`KeyboardEvent.code` values such as `"KeyW"`), and a dict of its own timings in ms (may be empty), such as `{"model_ms": 15.6}`. The program adds `step_ms` (the whole step, its own parts included) and `encode_ms` (packing and JPEG). An `object_layer` method may return a third value: the normals, a 512 x 512 x 3 uint8 array, `n * 0.5 + 0.5` in world coordinates (X right, Y up, Z away from the camera) as in a prepared normal sheet, but not premultiplied; values outside the mask may be anything smooth.
- Heavy imports (torch, scipy) go inside `open`: `tools/serve.py` lists the methods by importing them, and its `.venv` has neither.

Two kinds:

| `KIND` | `step` returns | the page |
|---|---|---|
| `object_layer` | a 512 x 512 RGBA picture of the object, standing in the tile as in a prepared sheet (`docs/CONTRACTS.md`) | composes it with the prepared background in its shader: W A S D, the shadow and hiding behind things stay in the browser and stay instant |
| `frame` | a finished frame, RGB, any size (1280 x 720 for the test) | shows it over the canvas and sends the keys up |

Template (`live/methods/my_method.py`):

```python
# Live method: <what it does, in one line>.
from PIL import Image

VERSION = 1             # raise it when the pictures change
KIND = 'object_layer'   # or 'frame'
FPS = 30
model = None


def open(request):
    global model
    model = ...         # load once; runs on the GPU node, from the run's copy (cwd is the copy's root)
    return {'object_height': 1.7}


def step(t, keys):
    picture = Image.new('RGBA', (512, 512))
    return picture, {'model_ms': 0.0}
```

`given_mask` (object_layer): a clip's `data/clips/<clip>/object/NNNN.png` (default `park-v1`, the fox), looped at 30 frames per second, with the height from its `clip.json`. No model. `test_frame` (frame): a flat colour at 1280 x 720 with the frame number and the keys held.

`normals_inflate` and `normals_model` (object_layer, plan 043): `given_mask`'s pictures plus their normals, computed frame by frame as each picture is made, as if the video arrived live; nothing about the object is computed when the method opens. They reuse the normals stage's functions (`prep/normals/`), so `start` copies `prep/normals/`, `prep/models.py`, `prep/contract.py` and `tools/make_sheet.py` along, and the job sets `HF_HOME` to the cluster's model cache. The normals are turned to world coordinates with the clip's camera tilt, as the prepared stage does.

- `normals_inflate`: the stage's `inflate` method on the frame's alpha (a rounded surface from the mask alone). Timing `normals_ms`.
- `normals_model`: the stage's `model` method: Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`, Apache 2.0) on the frame's colour over mid-grey on the GPU (`model_ms`), then `from_depth` and a running mean on the CPU (`normals_ms`). The prepared method averages each interior pixel over the frame before, itself and the frame after; live, the mean can only look back: the last `WINDOW` = 3 pictures made (`"window"` in the request). Opening loads the model once per program and runs it three times on a grey picture, so the first frame does not pay for that.

Local mode with these methods needs torch and scipy: run `start --local` with `prep/.venv/bin/python` (its requirements include `aiohttp` for the program).

**On the wire** (one WebSocket): up, JSON `{"type": "open", "method", "request"}`, `{"type": "keys", "keys", "t"}` (sent on every change, `t` the browser's clock), `{"type": "ping", "t"}`; down, JSON `{"type": "hello", "kind", "version", "fps", "open_ms", ...open's dict}`, `{"type": "pong", "t"}`, `{"type": "error", "message"}`, and one binary message per picture: a JSON header line `{"frame", "sent", "key_t", "timings"}`, a newline, a JPEG (quality 85). An `object_layer` picture is packed side by side into one 1024 x 512 JPEG: premultiplied colour on the left, alpha as grey on the right; with normals a third panel, 1536 x 512 in all, so the normals can never be out of step with their picture. The frame number follows the clock: the program makes the newest frame, waits until the previous one is sent, and so skips frames when the path is slow instead of queueing them. `key_t` is the `t` of the last key change the picture saw, which gives the delay from key to picture. A new connection replaces the old one (one viewer at a time).

## Measurements

`live/measure.py --port <serve.py's port>` measures the path the browser uses (through `tools/serve.py`) and prints JSON: the round trip of a small message (100 pings), per method the pictures per second received, frames skipped and bytes per picture over 10 s, and for `frame` methods the delay from a key change to the first picture made after it (30 changes). Browser figures come from the Stage's line (`web/live/remote.js` `stats()`), read with Chrome on the laptop's graphics chip (`--use-angle=vulkan`, as `tools/bench.mjs`; headless Chrome without it draws in software, and then its main thread stalls about 130 ms per tick and the numbers say nothing about the path).

**On the cluster** (2026-11-23, free tier, job 3747126: NVIDIA L40S on scotia03, 4 CPUs; reached from the laptop through `mlp`):

| | round trip ms (median / p95) | pictures/s received (of 30) | bytes per picture (median) | GPU node ms per picture: making + JPEG (median / p95) | key to picture ms (median / p95) |
|---|---|---|---|---|---|
| `live/measure.py` | 4.3 / 10.6 | given_mask 30.1, 0 skipped; test_frame 30.0, 0 skipped | given_mask 12 475; test_frame 1280 x 720: 27 386 | given_mask 15.2 / 15.8; test_frame 8.5 / 9.0 | test_frame 32.7 / 38.3 |
| the Stage in Chrome (Intel Arc, Vulkan) | 5 to 8 | given_mask 30.1; test_frame 30.2 | 12 475; 26 137 | 12.2; 8.5 | given_mask 46; test_frame 55 (median of 20) |

Both test methods make their pictures on the node's CPU (PIL and JPEG), not on the GPU, so the "GPU node ms" is CPU time; a real model's GPU time comes on top. The connection to the node was tested first with Python's `http.server` on scotia02 (job 3747120): reached through `ssh -N -L <port>:<node>:<port> mlp` with the short and the full host name, about 50 to 60 ms per fetch with a new connection each time; the session keeps one connection open, hence the 4 ms round trip.

**Local mode** (2026-11-23, `start --local`: `live/server.py` on the laptop's CPU, Intel Core Ultra 5 235U, 14 threads, load about 1.4; no network in between):

| | round trip ms (median / p95) | pictures/s received (of 30) | bytes per picture (median) | GPU node ms per picture: making + JPEG (median / p95) | key to picture ms (median / p95) |
|---|---|---|---|---|---|
| `live/measure.py` | 0.4 / 0.6 | given_mask 29.9, 0 skipped; test_frame 29.9, 0 skipped | given_mask 12 475; test_frame 1280 x 720: 27 300 | given_mask 15.5 / 20.2; test_frame 9.0 / 13.7 | test_frame 32.2 / 36.1 |
| the Stage in Chrome (Intel Arc, Vulkan) | 2 | given_mask 29.9; test_frame 29.9 | 12 475; 27 811 | 12.4; 9.9 | given_mask 40; test_frame 38 (median of 20) |

The key-to-picture delay is mostly the wait for the next frame tick (33 ms at 30 frames per second); the round trip shows the relay and the WebSocket add well under a millisecond here. At 30 frames per second the object layer needs about 3 Mbit/s and a 1280 x 720 frame about 6.5 Mbit/s. On the cluster the SSH hops through the gateway and the login host come on top.

### The surface-direction methods (plan 043)

**On the cluster** (2026-11-23, free tier, job 3747161: NVIDIA L40S on scotia04, 4 CPUs; `live/measure.py --seconds 10`, ms as median / p95):

| method | pictures/s received (of 30) | frames dropped in 10 s | model ms (GPU) | normals ms (CPU) | step ms | JPEG ms | bytes per picture |
|---|---|---|---|---|---|---|---|
| `given_mask` | 29.9 | 0 | | | 0.6 / 0.6 | 12.4 / 12.8 | 12 475 |
| `normals_inflate` | 22.7 | 71 | | 30.0 / 57.5 | 30.4 / 57.7 | 5.3 / 9.6 | 18 055 |
| `normals_model` | 12.6 | 173 | 15.6 / 19.1 | 49.5 / 76.8 | 65.8 / 96.5 | 5.8 / 8.9 | 27 306 |

- **Neither holds 30 pictures per second, and the GPU is not the reason.** Depth Anything V2 Small takes 15.6 ms per frame on the L40S, half a frame. What does not fit is the normals from the depth, the prepared stage's `from_depth` and the running mean, which run on the node's CPU (scipy: three distance transforms, a Gaussian blur and a gradient over 512 x 512): 50 ms, and the inflate method alone 30 ms. Half precision or a smaller model input would only shorten the 15.6 ms part, so they were not tried. To hold 30 per second the normals from the depth would have to move to the GPU (torch) or run beside the model on the next frame; neither is built.
- **Opening:** the first `normals_model` open on a freshly started job took 80.5 s (importing torch and transformers from the cluster's network-mounted environment, loading the weights, the warm-up), and its first frame 1.3 s; every later open in the same job took 0.6 to 0.9 s (then each open still loaded the weights again, from memory; since the review the model is kept for the program's life, `functools.cache` on `prep/normals/model.py`'s `depth_model`, and a later open only reads the frames and warms up). While the first open runs, other methods' opens wait for it (Python's import lock). The page waits for the hello meanwhile.
- **The Stage** (Chrome, headless, through the same session; the parts were then medians, now means) showed for `normals_model` "model 18.7 ms + normals 76.8 ms + other 0.7 ms = step 96.2 ms, then JPEG 8.9 ms · does not hold 30 pictures/s · 84 of the last 129 frames dropped"; for `normals_inflate` "normals 31.4 ms + other 0.2 ms = step 31.6 ms, then JPEG 5.6 ms · does not hold 30 pictures/s: 37.2 ms per picture"; for `given_mask` "holds 30 pictures/s".
- **Compared with the prepared normals** (the `model` method run as a stage on the same 30 frames of park-v1's fox, mean angle inside the mask): the live method frame by frame on the CPU, raw arrays, differs by 0.74 degrees without the running mean and by 1.28 degrees with it (window 3): the prepared mean is centred, the live one lags by a frame. Through the stream from the L40S (JPEG, and the running mean over the pictures that were made, about every third frame) the difference is 3.65 degrees. For scale: the model's own flicker between neighbouring frames is 2.54 degrees, 1.80 after the prepared mean.
- **Lit per surface:** with the light turned 90 degrees (`setTurn(90, 0)`, lawn-sunmove-v1, background relighting and shadow off so only the object changes), `given_mask` does not change at all (one gain per channel, the ambient part only), while both normals methods darken the side turned away from the new sun: the ratio of new to old brightness over the fox has a spread of 0.10 (`normals_model`) and 0.10 (`normals_inflate`) around a mean of 0.77 and 0.78.
- **The page takes the normals as a prepared sheet's:** lawn-sunmove-v1's prepared model normals (tile 0) sent through the stream come out of the page's normal tile within 2.3 degrees on average (the JPEG), and the drawn frame differs from the prepared object's by 3.5 levels of 255 on the object's pixels (14.8 without normals; the rest is the foot found from the alpha, 0.9 px off).

Screenshots: `data/out/p043-shots/` (`l40s-turn-compare.png`: rows given_mask, normals_inflate, normals_model, the scene's light left and turned right; `l40s-stage-given_mask.png`; `local-stage-normals_*.png`, the Stage with a local session). GPU time used for these figures: 16 min 40 s on the free tier (jobs 3747161, 3747176, 3747178).

## Limits

- One session and one viewer at a time; a second browser replaces the first.
- JPEG, one picture per message, is not a video stream: about twice the bytes of a video codec, and no smoothing of network jitter. A proper stream (WebRTC) is out of scope for now.
- The idle limit counts a connected browser, not one that is watching: a tab left open on the Stage keeps the GPU. Close it, or `stop`.
- `start` copies all the clips' object frames (about 12 MB) and the normals stage's code on every start; rsync sends only what changed.
- The normals methods do not hold 30 pictures per second on an L40S (Measurements); the first `normals_model` open in a job takes over a minute.
- The forward runs as a background `ssh` that `stop` (or a detected end) kills. If the laptop sleeps, the forward may drop: the website then shows "GPU session starting…" until the job ends; `stop` and `start` again.

## Tests

`tools/test_live.py` (part of `npm run check`) runs, without the cluster: `live/server.py` with both methods (token required, pictures with rising frame numbers and the right sizes, an unknown method refused, the program exits when idle), `start --local` / `status` / a refused second `start` / `stop` with the session file and the token's mode, the five states with a made-up cluster session (`queued`, `running`, `connected`, `ended`, and `none`), and `tools/serve.py`'s files and status. `prep/test_live_normals.py` (also in `npm run check`, in `prep/.venv` since it needs torch and scipy) checks the normals' packing and unpacking through the JPEG, the running mean (looks back, only inside the mask, drops the oldest) and both normals methods on two frames on the CPU. `node tools/check_app.mjs --port <port>` checks the header status on every view against `/api/live/status` and, with a connected session (`--local` will do), the Stage's streamed object, the two normals methods (lit by their normals, the time per part shown) and the frame method.
