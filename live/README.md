# live: a program on a GPU that streams pictures to the page

One command gets a GPU on the cluster that stays connected for a while (plan 042). A program on it, `live/server.py`, runs one **live method** and sends its pictures frame by frame; the website's back end `tools/serve.py` relays them to the page, which composes them live. The first method needs no model: it measures the path itself. Plan 043 adds the first two that compute something per frame: the object's surface directions (normals), so the page lights the streamed object per surface.

**The platform around it** (the four stages, the back end's API, the Connections page that starts and stops a session on the cluster or on this machine, and the V-JEPA compositor that makes whole frames): [`../docs/PLATFORM.md`](../docs/PLATFORM.md). This file keeps the details of the program, the method contract and the measurements. What changed with the platform:

- A session is started from the website's Connections page (`POST /api/session`) or, as before, by `tools/live_session.py start`; `--env local` is the older `--local`. The cluster is reached with the settings in `runtimes.local.json` alone (`ssh_host`, `dir`, `run`, `setup`, `live_tier`, `sbatch`): no helper script.
- A method may also offer `TITLE`, `check()` (what is missing on this machine), `choices()` (what the page may pick), `event(message)` (a click or size step from frame mode) and `close()`. `step` may return `None` (nothing new), ready JPEG `bytes`, and `timings['meta']`, a dict that goes into the picture's header.
- `/health` lists every method with its state; frame mode has its own page, `web/frame/`, which the Live frames stage embeds.
- `vjepa_compositor` (frame): Guolong's renderer in `live/compositor/`, described in `docs/PLATFORM.md`.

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
.venv/bin/python tools/live_session.py start --bg depth-fit.park-v1  # also copies that background for the methods
```

- **`start`** copies `live/` and every clip's `object/` frames and `clip.json` into `data/live/run/`, syncs it to the run `live` on the cluster with the helper named in `runtimes.local.json` (`"cluster": {"helper": ..., "ssh_host": "mlp", "live_tier": "paid"}`, see `runtimes.example.json`), submits `live/session.sbatch` (1 L40S, 4 CPUs, 16 GB, `--time` from `--minutes`, 1 to 120, default 30) and waits until it runs. Ctrl+C while it waits leaves the job queued; `status` and `stop` still work. When the job runs, `live/server.py` writes its address to `~/vc/live/<job>/info.json` and a random token to `~/vc/live/<job>/token` (readable only by you, deleted when the job ends); `start` reads both over SSH, opens `ssh -N -L 127.0.0.1:<free port>:<node>:<port> mlp` in the background and ends with `connected: <GPU> on <node>`. Before that last line it waits up to 3 minutes for the program's first answer through the forward: the program answers nothing while it loads its models. It stops waiting at once, with the reason, when the job is no longer running or the forward has closed.
- **The GPU type** (optional): `start --gpu <type>`, or the "GPU type" list beside the cluster's Start button on the Connections page (`POST /api/session` with `"gpu"`), asks for one GPU of that kind: `--gres=gpu:<type>:1` in place of any `--gres=gpu…` among the tier's options. Without it nothing changes: the job takes whatever the tier's options give (`--gres=gpu:1` from `live/session.sbatch` when they name none). The list is what the tier's partition has (`sinfo -h -o %G`, asked in the same ssh call as the login check), or `"gpu_types": [...]` in `runtimes.local.json`'s `"cluster"` when that names them. A type is letters, digits, `_`, `.` and `-` only, since it goes into the submit command; a type the cluster does not have makes the submit fail, and the page shows the reason. The session's facts keep it (`gpu_type`), so Restart asks for the same kind; a named type can mean a longer wait in the queue.
- **The tier**: `"live_tier": "paid"` (the default) submits to the paid priority tier as the helper does; `"free"` adds `--partition=ICF-Free --account=research --qos=research`, the free tier, for when the paid allowance is full. A free-tier job can be bumped at any time by a higher-priority job. The job is never requeued (`#SBATCH --no-requeue`; a requeued session would restart with nobody connected), so a bumped session ends and `status` says `ended` with the reason `bumped by a higher-priority job`. If a job is ever found waiting again after it ran, `status` cancels it.
- **A second `start`** while a session is queued, running or connected refuses and says to stop it first.
- **The session ends by itself** after 10 minutes without a connected browser (the program exits, so the job ends) and at the job's time limit. `status` (and the website) then says `ended`.
- **`--bg <name>`** (optional; a background named as in the page's `bg=` address, looked up in `web/clips.json` then `web/clips.local.json`) copies that background's `clip.json`, `camera.json`, `plate.png`, `atlas.mp4` and `movers/atlas.mp4` (each only if present, symlinks followed) and a written `background.json` `{"name", "source"}` into `data/live/run/data/live/background/` (the job's `data/live/background/`; `live/session.sbatch` always passes `--background data/live/background`), or `data/live/local/background/` with `--local`. A prepared run adds 4 to 12 MB per start (`depth-fit.park-v1`: 4.5 MB); a rendered clip only its `clip.json` and `atlas.mp4`. An unknown name ends `start` with `<name> is not in web/clips.json or web/clips.local.json`. The frames are the atlas video as the page plays it; decoding it is the method's job.
- **The facts** go to `data/live/session.json` (mode, job, node, port, local port, GPU, start time, time limit, the forward's process id, `bg`, and why it ended); the token goes to `data/live/token` (mode 600). Neither is in git; the token is never printed or logged.
- **`--local`** starts `live/server.py` on this machine (127.0.0.1, any free port) with the same token, files, idle limit and time limit, and no SSH. The GPU name then reads `CPU (<host>)`, or `Apple GPU (<host>)` on a Mac with Apple silicon, where the two normals methods run on its GPU. Everything else, the website included, behaves as with a cluster session, so the whole path can be built and tested without the cluster.
- **`tools/serve.py`** serves the checkout's files as `python3 -m http.server` does (with range requests, for the videos), and adds `GET /api/live/status`, the WebSocket `/api/live/stream` and `POST /api/live/stop`. It listens on 127.0.0.1 only, refuses the stream and stop to pages of another site (their `Origin` header; browsers let any site open a WebSocket or POST to 127.0.0.1), and never starts a session. A queued or starting cluster session is looked up with `sacct` at most every 30 seconds (one SSH call); only an end state (completed, cancelled, timed out, failed) counts as ended, and no answer keeps the last known state. A connected session is asked directly through the forward.

## The website

Every view's header shows "GPU connected: <GPU>, <minutes> min left", "GPU session waiting in the queue", "GPU session starting…", "No GPU session" with a button that copies the start command, or "Live back end not running" (the site served by a plain file server). The Stage's object list ends with **Online (GPU)**: one entry per method in `live/methods/`, enabled only while a session is connected. Under the picture it shows the pictures per second received, the GPU node's time per picture, the round trip of a small message, the delay from a key to the first picture made after it, and the bytes per picture. A second line splits the GPU node's time into the method's own parts, the rest of its step and the JPEG (means over the last 60 pictures, so they add up), says whether the method holds 30 pictures per second (at least 95 % of them received) and how many frames were dropped because a step took longer than a frame, and how long the method took to open. The bare page takes `?live=gpu:<method>` (`web/README.md`, Live object).

## Live methods

A live method is one file, `live/methods/<name>.py` (lowercase, digits, underscores), found by name: nothing else to register. It declares `VERSION` and `KIND`, optionally `FPS` (default 30) and `OPTIONS`, and offers:

- `OPTIONS`: a tuple of the request keys it reads (`given_mask` and `normals_inflate` `('clip',)`, `normals_model` `('clip', 'window', 'half')`, `test_frame` `()`); without it a method accepts none. The page's address sets them with `live_opt=key=value,key=value` (for example `?live=gpu:normals_model&live_opt=window=1,half=true`; a value is JSON when it parses, else text). The program refuses an open with another key: `live method <name>: unknown option '<key>' (known: <keys or none>)`.
- `open(request)` or `open(request, background)`: load what it needs (models, frames). `request` is the options from the page. `background` is the folder `start --bg` copied (a `Path`, or `None` without `--bg`); the program passes it only to an `open` that takes two parameters. It may return a dict that goes to the page with the hello, such as `{"object_height": 0.6}` (the object's real height in metres, for an `object_layer` method; without it the page assumes 1.7 m) and `"panels"` (below). An exception is shown to the user as the reason. The program adds `open_ms`, how long opening took, and `background`, the copied background's name or `null` (the page warns in the console when it differs from the background it shows).
- `panels` (`object_layer` only): the names of the picture's square panels left to right. Known names: `colour` (premultiplied), `alpha` (as grey), `normals`; `colour` and `alpha` must be there. Default `["colour", "alpha"]` (what the program packs from a PIL picture); `normals_inflate` and `normals_model` return `["colour", "alpha", "normals"]`. The program refuses a picture whose width is not the number of panels times its height. The page binds the panels by name and warns once in the console for each name it does not know, then ignores that panel, so a new layer is a new name.
- `step(t, keys)` or `step(t, keys, state)`: the picture for time `t` (seconds since `open`) with `keys` held (`KeyboardEvent.code` values such as `"KeyW"`) and, for a `step` that takes three parameters, `state`: the page's latest state message without `type`, or `None` before the first, and a dict of its own timings in ms (may be empty), such as `{"model_ms": 9.5}`. The program adds `step_ms` (the whole step, its own parts included) and `encode_ms` (the JPEG, with the packing of a PIL picture). The picture is a PIL picture (the table below), or an array already packed as it goes on the wire (`object_layer`: one 512 x 512 panel per name in `panels`, for the normals methods 512 x 1536 x 3 uint8, premultiplied colour | alpha as grey | normals as `n * 0.5 + 0.5` in world coordinates, X right, Y up, Z away from the camera, as in a prepared normal sheet but not premultiplied), sent as it is.
- **The state** the page sends, at most once per drawn frame and only when it changed:

  ```json
  {
    "type": "state",
    "bg": "depth-fit.park-v1",
    "frame": 42,
    "x": 0.0,
    "z": 8.0,
    "foot_px": [640.0, 512.3],
    "px_per_m": 150.2,
    "object_height": 1.7,
    "camera": { "f": 2174.0, "theta_deg": 5.37, "h": 1.65, "cx": 640.0, "cy": 360.0 }
  }
  ```

  `bg`: the background's name in the address; `frame`: the background frame drawn (its time is `frame / fps` of that background's `clip.json`); `x`, `z`: the object's place on the ground in metres; `foot_px`: its foot's pixel in the background picture (u right, v down); `px_per_m`: picture pixels per metre at the object (`f / zc`, `zc = h sin(theta) + z cos(theta)`); `object_height`: the object's height in metres as set on the page; `camera`: the camera in use (`f`, `theta_deg` as the user corrected them, `h`, `cx`, `cy` from the background's `clip.json`).

- Optionally `preload()`: load a model when the program starts (below, Opening), so the first open does not wait for it.
- Heavy imports (torch, scipy) go inside `open` and `preload`: `tools/serve.py` lists the methods by importing them, and its `.venv` has neither.

**The rule for a method that calculates (Benyamin's): every calculation on the pictures runs on the GPU.** The job's CPU cores are only for packing the picture (the JPEG) and the network. So: no numpy, scipy or PIL work on a picture in `step`; the frames go up to the GPU once, in `open` (reading them from disk there is fine), and each picture comes down once, already packed, for the JPEG; a part of `step` that waits for the GPU calls `_normals_gpu.sync()` (`torch.cuda.synchronize()`, or Apple's) before its timing, so the timings say where the time goes. `given_mask` and `test_frame` calculate nothing and stay as they are. What still runs on the CPU per frame, per method, is listed under Measurements.

Two kinds:

| `KIND`         | `step` returns                                                                                            | the page                                                                                                                                  |
| -------------- | --------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------- |
| `object_layer` | a 512 x 512 RGBA picture of the object, standing in the tile as in a prepared sheet (`docs/CONTRACTS.md`) | composes it with the prepared background in its shader: W A S D, the shadow and hiding behind things stay in the browser and stay instant |
| `frame`        | a finished frame, RGB, any size (1280 x 720 for the test)                                                 | shows it over the canvas and sends the keys up                                                                                            |

Template (`live/methods/my_method.py`):

```python
# Live method: <what it does, in one line>.
from PIL import Image

VERSION = 1  # raise it when the pictures change
KIND = "object_layer"  # or 'frame'
FPS = 30
model = None


OPTIONS = ()  # the request keys it reads, such as ('clip',)
model = None


def open(request):  # or open(request, background): the folder start --bg copied, or None
    global model
    model = ...  # load once; runs on the GPU node, from the run's copy (cwd is the copy's root)
    return {"object_height": 1.7}  # and 'panels' for a packed array, such as ['colour', 'alpha', 'normals']


def step(t, keys):  # or step(t, keys, state): the page's latest state, None before the first
    picture = Image.new("RGBA", (512, 512))
    return picture, {"model_ms": 0.0}
```

`given_mask` (object_layer): a clip's `data/clips/<clip>/object/NNNN.png` (default `park-v1`, the fox), looped at 30 frames per second, with the height from its `clip.json`. No model. `test_frame` (frame): a flat colour at 1280 x 720 with the frame number and the keys held.

`normals_inflate` and `normals_model` (object_layer, plan 043): `given_mask`'s pictures plus their normals, computed frame by frame as each picture is made, as if the video arrived live; nothing about the object is computed when the method opens. They run the normals stage's calculation (`prep/normals/`) in torch on the GPU, in `live/methods/_normals_gpu.py` (the leading `_`: a helper, not a method); the stage's own code and results are unchanged. `start` copies `prep/normals/`, `prep/models.py`, `prep/contract.py` and `tools/make_sheet.py` along (the stage's constants and the model's name), and the job sets `HF_HOME` to the cluster's model cache. The normals are turned to world coordinates with the clip's camera tilt, as the prepared stage does. Timings: `model_ms`, `normals_ms`, `pack_ms` (the picture composed on the GPU and copied down).

- `normals_inflate`: the stage's `inflate` method on the frame's alpha (a rounded surface from the mask alone).
- `normals_model`: the stage's `model` method: Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`, Apache 2.0) on the frame's colour over mid-grey, then the normals from its depth. The prepared method averages each interior pixel over the frame before, itself and the frame after; live, the mean can only look back: the last `WINDOW` = 3 pictures made (`"window"` in the request). `"half": true` in the request runs the model in half precision (default off: no faster, Measurements). The model is loaded once per program (`preload`); each open runs it three times on a grey picture, so the first frame does not pay for that.

How the torch versions differ from the stage's CPU functions (checked on park-v1's fox in `prep/test_live_normals.py`):

- The distance from the mask's edge (scipy's `distance_transform_edt`) is exact: each inside pixel's distance to the nearest outside pixel, found with `torch.cdist` among the outside pixels that touch the mask (the nearest one always does). The same for the nearest inside pixel that fills the outside (`fill_outside`), but only within 12 px of the mask, all the blur (8 px) and slope reach for pixels the page draws; farther out the mean inside. Interior (`> 3 px` from the edge) is a disc test, exact.
- The blur is scipy's Gaussian (sigma 2, truncate 4) as two convolutions; `torch.gradient` is `np.gradient`. Only the picture's own border is mirrored differently, far from the object.
- The model's input is resized to 518 px with torch's bicubic instead of PIL's (a slightly different kernel), and normalized on the GPU.
- Mean angle inside the mask, torch against the CPU functions on the same frames: inflate 0.007 degrees, the normals from the same depth 0.39 degrees (ties in the nearest inside pixel, float32), the whole model path 0.85 degrees (the resize).

Local mode with these methods needs torch: run `start --local` with `prep/.venv/bin/python` (its requirements include `aiohttp` for the program). torch on the laptop's CPU is slower than the stage's scipy code (normals_model about 1.4 pictures per second); the methods are made for the GPU.

**Opening.** When the program starts it runs every method's `preload()` (normals_model: torch, transformers and the model's weights onto the GPU): first in a separate process, so the files come into the node's OS cache, then in the program, from the cache. Done directly in the program, the first import of torch from the cluster's network-mounted environment held Python's lock for 220 s on a cold node, and the program answered nothing meanwhile (`start` gave up waiting for it). An open that comes while the preload runs waits for it; the page then shows "GPU: loading the model on the GPU…" over the picture until the hello.

**On the wire** (one WebSocket): up, JSON `{"type": "open", "method", "request"}` (`request`: the options), `{"type": "keys", "keys", "t"}` (sent on every change, `t` the browser's clock), `{"type": "state", ...}` (above), `{"type": "ping", "t"}`; down, JSON `{"type": "hello", "kind", "version", "fps", "open_ms", "background", "panels" (object_layer), ...open's dict}`, `{"type": "pong", "t"}`, `{"type": "error", "message"}`, `{"type": "loading", "message"}` (an open waits for the preload), and one binary message per picture: a JSON header line `{"frame", "sent", "key_t", "timings"}`, a newline, a JPEG (quality 85). An `object_layer` picture is its square panels side by side in one JPEG, in the order of the hello's `panels`: 1024 x 512 for colour | alpha, 1536 x 512 for colour | alpha | normals, so the layers can never be out of step with their picture. The frame number follows the clock: the program makes the newest frame, waits until the previous one is sent, and so skips frames when the path is slow instead of queueing them. `key_t` is the `t` of the last key change the picture saw, which gives the delay from key to picture. A new connection replaces the old one (one viewer at a time).

## Measurements

`live/measure.py --port <serve.py's port>` measures the path the browser uses (through `tools/serve.py`) and prints JSON: the round trip of a small message (100 pings), per method the pictures per second received, frames skipped and bytes per picture over 10 s, and for `frame` methods the delay from a key change to the first picture made after it (30 changes). Browser figures come from the Stage's line (`web/live/remote.js` `stats()`), read with Chrome on the laptop's graphics chip (`--use-angle=vulkan`, as `tools/bench.mjs`; headless Chrome without it draws in software, and then its main thread stalls about 130 ms per tick and the numbers say nothing about the path).

**On the cluster** (2026-11-23, free tier, job 3747126: NVIDIA L40S on scotia03, 4 CPUs; reached from the laptop through `mlp`):

|                                         | round trip ms (median / p95) | pictures/s received (of 30)                            | bytes per picture (median)                       | GPU node ms per picture: making + JPEG (median / p95) | key to picture ms (median / p95)            |
| --------------------------------------- | ---------------------------- | ------------------------------------------------------ | ------------------------------------------------ | ----------------------------------------------------- | ------------------------------------------- |
| `live/measure.py`                       | 4.3 / 10.6                   | given_mask 30.1, 0 skipped; test_frame 30.0, 0 skipped | given_mask 12 475; test_frame 1280 x 720: 27 386 | given_mask 15.2 / 15.8; test_frame 8.5 / 9.0          | test_frame 32.7 / 38.3                      |
| the Stage in Chrome (Intel Arc, Vulkan) | 5 to 8                       | given_mask 30.1; test_frame 30.2                       | 12 475; 26 137                                   | 12.2; 8.5                                             | given_mask 46; test_frame 55 (median of 20) |

Both test methods make their pictures on the node's CPU (PIL and JPEG), not on the GPU, so the "GPU node ms" is CPU time; a real model's GPU time comes on top. The connection to the node was tested first with Python's `http.server` on scotia02 (job 3747120): reached through `ssh -N -L <port>:<node>:<port> mlp` with the short and the full host name, about 50 to 60 ms per fetch with a new connection each time; the session keeps one connection open, hence the 4 ms round trip.

**Local mode** (2026-11-23, `start --local`: `live/server.py` on the laptop's CPU, Intel Core Ultra 5 235U, 14 threads, load about 1.4; no network in between):

|                                         | round trip ms (median / p95) | pictures/s received (of 30)                            | bytes per picture (median)                       | GPU node ms per picture: making + JPEG (median / p95) | key to picture ms (median / p95)            |
| --------------------------------------- | ---------------------------- | ------------------------------------------------------ | ------------------------------------------------ | ----------------------------------------------------- | ------------------------------------------- |
| `live/measure.py`                       | 0.4 / 0.6                    | given_mask 29.9, 0 skipped; test_frame 29.9, 0 skipped | given_mask 12 475; test_frame 1280 x 720: 27 300 | given_mask 15.5 / 20.2; test_frame 9.0 / 13.7         | test_frame 32.2 / 36.1                      |
| the Stage in Chrome (Intel Arc, Vulkan) | 2                            | given_mask 29.9; test_frame 29.9                       | 12 475; 27 811                                   | 12.4; 9.9                                             | given_mask 40; test_frame 38 (median of 20) |

The key-to-picture delay is mostly the wait for the next frame tick (33 ms at 30 frames per second); the round trip shows the relay and the WebSocket add well under a millisecond here. At 30 frames per second the object layer needs about 3 Mbit/s and a 1280 x 720 frame about 6.5 Mbit/s. On the cluster the SSH hops through the gateway and the login host come on top.

### The surface-direction methods (plan 043)

**On the cluster** (2026-11-23, free tier, NVIDIA L40S, 4 CPUs; `live/measure.py`, ms as median / p95). Before: round 1 (job 3747161, scotia04), the normals from the depth with the stage's scipy code on the CPU, the model through the transformers processor. After: round 2 (job 3747203, scotia02, `--seconds 15`), everything on the GPU (`_normals_gpu.py`), one copy down per picture.

| method            |        | pictures/s (of 30) | frames dropped | model ms          | normals ms        | pack ms   | step ms     | JPEG ms     | bytes per picture |
| ----------------- | ------ | ------------------ | -------------- | ----------------- | ----------------- | --------- | ----------- | ----------- | ----------------- |
| `normals_model`   | before | 12.6               | 173 in 10 s    | 15.6 / 19.1 (GPU) | 49.5 / 76.8 (CPU) | in JPEG   | 65.8 / 96.5 | 5.8 / 8.9   | 27 306            |
| `normals_model`   | after  | **29.9**           | 0 in 15 s      | 9.5 / 10.0        | 8.1 / 9.1         | 0.5 / 0.5 | 18.4 / 19.8 | 3.2 / 4.6   | 19 740            |
| `normals_inflate` | before | 22.7               | 71 in 10 s     |                   | 30.0 / 57.5 (CPU) | in JPEG   | 30.4 / 57.7 | 5.3 / 9.6   | 18 055            |
| `normals_inflate` | after  | **30.0**           | 0 in 15 s      |                   | 9.2 / 10.2        | 0.5 / 0.5 | 10.1 / 11.1 | 3.1 / 3.3   | 19 298            |
| `given_mask`      | after  | 29.9               | 0              |                   |                   |           | 0.4 / 0.4   | 11.6 / 12.3 | 12 475            |
| `test_frame`      | after  | 30.0               | 0              |                   |                   |           | 3.7 / 3.9   | 4.9 / 5.4   | 27 497            |

- **Both normals methods hold 30 pictures per second.** normals_model needs 21.6 ms of the 33.3 ms a frame lasts (step 18.4 + JPEG 3.2), normals_inflate 13.2 ms. The JPEG is no longer in the way: with the colour premultiplied and the panels joined on the GPU, PIL encodes the 1536 x 512 picture in 3.2 ms (before, the "JPEG" time held that numpy packing too). PIL is the fastest encoder installed (on the laptop: PIL 1.6 ms, PIL forced 4:2:0 1.3 ms, torchvision's `encode_jpeg` on the CPU 4.7 ms; no OpenCV, simplejpeg or turbojpeg), so no other was tried.
- **Half precision:** the model takes 9.46 ms in half and 9.42 ms in full precision at one picture per step (its time is in launching many small GPU kernels, not in arithmetic); half differs from full by 0.46 degrees (window 1, same frames). Full precision is the default.
- **What is left per picture:** the model 9.5 ms, the normals 8.1 ms (mostly the two `cdist` nearest-pixel searches and the blur), packing and the copy 0.5 ms, the JPEG 3.2 ms; 12 ms to spare.
- **What still runs on the CPU per frame:** normals_model and normals_inflate: only the JPEG (3.2 and 3.1 ms) and Python launching the GPU's work (inside the other timings). given_mask (calculates nothing, exempt): premultiplying in numpy and the JPEG, 11.6 ms. test_frame (exempt): drawing the text with PIL 3.7 ms and the JPEG 4.9 ms.
- **On a Mac's GPU** (2026-11-30, `live/server.py` started on an Apple M5 Pro, torch 2.8 "mps", 10 s per method, park-v1's fox): normals_inflate 20.4 pictures per second (step 47.0 ms, JPEG 1.2), normals_model 10.8 (model 42.4 ms, normals 47.7, JPEG 1.2); on the same laptop's CPU 2 and 1.5 (normals_model: model 170 ms, normals 455). Neither holds 30: the nearest-edge search (`inflated_height`, `fill_outside`) takes most of the normals time there. Two things are for Apple's GPU alone, both in `_normals_gpu.py`: `warm` runs every frame once when a method opens (each new mask size is compiled when first met: 157 ms a picture on the first pass through the clip, 45 after), and `LOCK` lets one thread at a time use the GPU (two at once, as when the page opens another method during a step, crash the program). With an NVIDIA GPU neither does anything. The angle to the CPU's normals on the same frame: 0.013 degrees.
- **Opening:** before, the first normals_model open on a fresh job took 80.5 s (scotia05) and the program answered nothing while torch loaded; the same first load took 220.9 s on scotia02. After: the program answers at once (`start` connected 49 s after submitting, the queue wait included), the preload ran 20.3 s in the separate process and 18.4 s in the program (scotia02, its files partly cached from an earlier job; a cold node takes longer and the page says it is loading). Later opens: 0.1 s for normals_model once loaded (the Stage's "opened in 0.1 s"), 4.6 s for a model in the other precision.
- **The Stage** (headless Chrome drawing in software at about 12 frames per second, so it shows the picture; the GPU driver mode captured black frames): normals_model "model 9.5 ms + normals 8.1 ms + pack 0.5 ms + other 0.6 ms = step 18.6 ms, then JPEG 3.2 ms · holds 30 pictures/s · opened in 0.1 s"; normals_inflate "normals 9.1 ms + pack 0.5 ms + other 0.5 ms = step 10.1 ms, then JPEG 3.2 ms · holds 30 pictures/s". It also says about a third of the frames were dropped: the slow software browser reads the stream late and the program skips frames rather than queue them; `measure.py` reading at full speed drops none.
- **Compared with the prepared normals** (the `model` method run as a stage on the same 30 frames of park-v1's fox, mean angle inside the mask): the live method frame by frame (round 1, CPU, raw arrays) differs by 0.74 degrees without the running mean and 1.28 with it (window 3): the prepared mean is centred, the live one lags by a frame. Through the stream from the L40S: before 3.65 degrees (the running mean over the pictures made, about every third frame); after 2.99 (every frame is made), 2.57 without the running mean. The rest is the JPEG (about 2 degrees) and the torch path (0.85). For scale: the model's own flicker between neighbouring frames is 2.54 degrees, 1.80 after the prepared mean.
- **Lit per surface:** with the light turned 90 degrees (`setTurn(90, 0)`, lawn-sunmove-v1, background relighting and shadow off so only the object changes), `given_mask` does not change at all (one gain per channel, the ambient part only), while both normals methods darken the side turned away from the new sun: the ratio of new to old brightness over the fox has a spread of 0.10 around a mean of 0.76 (`normals_model`) and 0.78 (`normals_inflate`), in both rounds.
- **The page takes the normals as a prepared sheet's:** lawn-sunmove-v1's prepared model normals (tile 0) sent through the stream come out of the page's normal tile within 2.3 degrees on average (the JPEG), and the drawn frame differs from the prepared object's by 3.5 levels of 255 on the object's pixels (14.8 without normals; the rest is the foot found from the alpha, 0.9 px off).

Screenshots: `data/out/p043-shots/`: `l40s-r2-stage-normals_model.png`, `l40s-r2-stage-normals_inflate.png`, `l40s-r2-stage-given_mask.png` (the Stage on the L40S, round 2), `l40s-r2-turn-compare.png` and `l40s-turn-compare.png` (rows given_mask, normals_inflate, normals_model; the scene's light left, turned right). Raw figures: `measure-l40s*.json`, `half-vs-fp32-l40s.json`. GPU time for these figures: 28 min on the free tier (round 1: jobs 3747161, 3747176, 3747178, 16 min 40 s; round 2: 3747197, 3747203, 11 min 20 s).

## Limits

- One session and one viewer at a time; a second browser replaces the first.
- JPEG, one picture per message, is not a video stream: about twice the bytes of a video codec, and no smoothing of network jitter. A proper stream (WebRTC) is out of scope for now.
- The idle limit counts a connected browser, not one that is watching: a tab left open on the Stage keeps the GPU. Close it, or `stop`.
- `start` copies all the clips' object frames (about 12 MB) and the normals stage's code on every start; rsync sends only what changed.
- The first `normals_model` load in a job takes from about 40 s to a few minutes (a cold node); the program keeps answering meanwhile and the page says the model is loading.
- The forward runs as a background `ssh` that `stop` (or a detected end) kills. If the laptop sleeps, the forward may drop: the website then shows "GPU session starting…" until the job ends; `stop` and `start` again.

## Tests

`tools/test_live.py` (part of `npm run check`) runs, without the cluster: `live/server.py` with both methods (token required, pictures with rising frame numbers and the right sizes, an unknown method refused, the program exits when idle), the options (an unknown key refused with its message, a known one reaching `open`), the hello's `panels` (`given_mask` `["colour", "alpha"]`, none for `test_frame`), a picture that does not match its panels refused, the state and the background reaching a made-up method that asks for them (`step` gets `None`, then the state sent; `open` gets the folder), `copy_background` (the files and `background.json`, an unknown name refused), `start --local` / `status` / a refused second `start` / `stop` with the session file and the token's mode, the five states with a made-up cluster session (`queued`, `running`, `connected`, `ended`, and `none`), and `tools/serve.py`'s files and status. `prep/test_live_normals.py` (also in `npm run check`, in `prep/.venv` since it needs torch and scipy) checks the packed picture through the JPEG, the running mean (looks back, only inside the mask, drops the oldest), the torch versions against the stage's CPU functions on two frames of park-v1's fox (exact distances, the angles above), and both normals methods on two frames (torch on the CPU), the model loaded once. `node tools/check_app.mjs --port <port>` checks the header status on every view against `/api/live/status` and, with a connected session (`--local` will do), the Stage's streamed object, the two normals methods (lit by their normals, the time per part shown) and the frame method.
