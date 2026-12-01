# web: the live page

This is the client's **compose mode**. Its **frame mode** is `web/frame/` (`index.html`, `frame.js`): it shows whole frames made by a live method of the `frame` kind and sends the keys held, clicks on the picture and size steps; address `web/frame/?method=<name>&<option>=<value>`. Both: [`../docs/PLATFORM.md`](../docs/PLATFORM.md).

Draws an object walking on a background video, with its shadow, in one WebGL 2 fragment shader. Object and background are picked separately from the clips listed in `web/clips.json` (written by hand: a name means the folder `data/clips/<name>/`, `{"name": "lawn-v1-prepared", "path": "data/prepared/lawn-v1", "kind": "background"}` names another folder), so any object can stand on any background. `"kind"` is `"clip"` (object and background, the default), `"background"` or `"object"`. A git-ignored `web/clips.local.json` of the same form, written by `prep/run.py`, is added to the list (an entry there replaces one of the same name), so prepared pairs never touch the committed list. Only clips with an object sheet are offered as objects.

- **Background:** `<folder>/atlas.mp4` (layout in `render/README.md`), rows 0 to 719 and the frame code. This video is the only clock. Its object tiles are ignored. Camera, sun, size and frame count come from the background's `clip.json`, the walk for the benchmark and the capture from its `track.json`, and the shadow darkness from `web/clips/<bg>.json` (a rendered clip's, measured) or else from `clip.json` (a prepared background's, estimated by the shadow stage).
- **Object:** `<folder>/object_sheet.png`, the object's loop as one picture (premultiplied colour, exact alpha), loaded once into a texture. Background frame i shows object frame i mod the loop length. Foot point, pixels per metre and the sun it was lit by come from the object's `clip.json`.

The object is drawn as a flat card facing the camera. Its shadow uses the same picture on a second card that stands on the foot point and faces the background's sun, so the shadow has the object's full width. The shadow darkens each colour channel by the ratio in `web/clips/<bg>.json`, measured from the reference with `tools/shadow_ratio.py` (below), and its edge gets softer with height above the ground. A prepared background's sun and darkness are estimated from the shadows already in its picture (`prep/README.md`, Shadow from the scene): `"sun"` and, with `"shadow_source": "estimated"`, `"shadow"` in its `clip.json`; the H overlay then says "shadow: estimated from the scene's shadows" with the confidence. A saved set-up (`web/clips/<bg>.json` or the browser's, P) always wins over the estimate. A background whose `clip.json` has `"sun": null` and no saved sun gets a default sun (45° high, from the upper left behind the camera), and one without a measured or estimated darkness gets 0.65; the H overlay then says "shadow: default", and when the shadow stage looked and found no direction, "shadow direction: not visible in this scene, set it with ; and '". The studio gets the same as `setup.sun_from` (`"estimated"`, `"not visible"` or null) and `setup.sun_confidence` in its state message. For a prepared background the overlay says the camera is estimated and lists the `warnings`.

An object lit by one sun on a background lit by another has its bright side on the wrong side; the H overlay shows the angle between the two suns. A missing or broken input file shows its error in the overlay.

## Add a clip

Make the object sheet once per clip (it also writes the `"object_sheet"` entry into the clip's `clip.json`), then add the name to `web/clips.json`:

```bash
.venv/bin/python tools/make_sheet.py data/clips/meadow-v1/object data/clips/meadow-v1/object_sheet.png
```

A rendered clip with `object_normal/` (the changing-light clips) also gets a normal sheet, so its object is shaded per pixel when the light changes (Changing light, below):

```bash
.venv/bin/python tools/make_sheet.py data/clips/lawn-cloud-v1/object_normal data/clips/lawn-cloud-v1/object_normal_sheet.png
```

## Start

From the repository root (the page loads `data/clips/`, see `render/README.md`):

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Open `http://127.0.0.1:8000/web/` in Chrome. (Another port, such as 8011, works the same; the tools take `--port`.)

## Keys

| Key       | Action                                                                                                                                                                                    |
| --------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| W / S     | move away from / towards the camera, 2 m/s                                                                                                                                                |
| A / D     | move left / right, 2 m/s (also 2 m/s with two keys held)                                                                                                                                  |
| O / B     | next object / next background in `web/clips.json`                                                                                                                                         |
| `;` / `'` | the light turns left / right around the vertical, 5° (Shift: 0.5°): shadow, object shading and the background's shading and cast shadows follow (The user's light, below)                 |
| `9` / `0` | the light lower / higher, 2°, kept between 2° and 89°                                                                                                                                     |
| L         | the light back to the clip's own                                                                                                                                                          |
| H         | show or hide the clip names, X, Z, frames per second, the foot pixel, the angle between the two suns, the set-up values, and whether the shadow or the camera is a default or an estimate |

The two lists under the picture pick the object and the background too. On a switch the object keeps its ground position if its foot is inside the new picture; otherwise it goes to the background's first walk position (`track.json` frame 0). The object starts at X = 0, Z = 8 m and stays inside X from −6 to 6 and Z from 4 to 30. Speed is 2 m/s of real time. Each new video frame is uploaded once, when the video presents it; the picture is drawn on every screen refresh where something changed (a new video frame, the object moved, the light turned, a set-up key), so the keys respond at the display's rate (60 Hz here) even on a 25 fps clip. The video stays the only clock for what is shown: frame i always shows background frame i and its light.

## Set-up of a pair

Estimation gets the horizon, the object's size, the field of view and the sun wrong, so they are corrected once per background and object, then frozen. The keys work while the video plays and are listed under the picture; Shift gives steps ten times smaller. Values: estimate < `"setup"` and `"objects"` in `web/clips/<bg>.json` < the browser's `localStorage` (written by P). A prepared background with a `"version"` above 1 in `clip.json` (an older folder made again from another video) ignores values the browser saved for an older version.

| Keys      | Changes                                                                                                                                      | Step   |
| --------- | -------------------------------------------------------------------------------------------------------------------------------------------- | ------ |
| `[` / `]` | horizon up / down (camera tilt θ); a red line shows the horizon for 1.5 s                                                                    | 1 px   |
| `-` / `=` | object height H, so the ratio H / h (camera height)                                                                                          | 0.01 m |
| `,` / `.` | f down / up (wider / narrower view); θ follows so the horizon row stays                                                                      | 10 px  |
| `7` / `8` | shadow darker / lighter: the same step on all three channel ratios, 0.3 to 0.99 (at 1 no sun would be left to split an estimated light into) | 0.02   |
| P         | save: keeps the values in `localStorage` and shows them as text with a copy button; a turned light becomes the pair's sun                    |        |
| R         | back to the estimates (P saves that)                                                                                                         |        |

1. Open the pair, for example `http://127.0.0.1:8000/web/?obj=lawn-v1&bg=lawn-v1-prepared`, and press H.
2. `[` `]` until the red line lies on the horizon (where the flat ground would meet the sky).
3. `-` `=` until the object has the right size next to something of known size; `,` `.` until it moves the right distance when walking with W and S.
4. The light keys `;` `'` and `9` `0` until the shadow points like the shadows in the video (P makes the turned light the set-up sun); `7` `8` until it is as dark.
5. P, copy, then `.venv/bin/python tools/save_setup.py <bg>`, paste, Ctrl+D: merges the text into `web/clips/<bg>.json` to be committed.

## Modes

| Address                                                      | What it does                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `/web/`                                                      | the live page, object and background `lawn-v1`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `/web/?obj=meadow-v1&bg=park-v1`                             | a chosen pair; the address follows every switch, so it can be copied and linked                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `/web/?noobject=1`                                           | the background only                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| `/web/?shadow=0`                                             | no cast shadow                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `/web/?mask=hard`                                            | the object's alpha thresholded at 0.5 (a hard cut-out edge)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `/web/?obj=lawn-cloud-v1&bg=lawn-cloud-v1&light=off`         | frame 0's light in every frame, as if the clip had no `light.json` (no relighting); also ignores a prepared background's estimated `light.json`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `/web/?shadow=0&mask=hard&occlusion=0&light=off`             | the plain composite, the baseline of `tools/evaluate.py`: segmentation plus alpha compositing, nothing else                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| `/web/?obj=park-v1&bg=park-v1&occlusion=0`                   | occlusion off (the object is drawn over everything). A prepared background with usable ground rows (`depth/rows.json`) uses the ground-row test whatever its camera confidence; one without them and with `"occlusion": "off"` (camera confidence low, `prep/README.md`) starts with occlusion off and opens the H overlay with a hint; `&occlusion=1` turns the metric test on                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| `&occlusion=metric`                                          | the metric test (depth picture against the object's zc) even where ground rows exist, for comparison                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `/web/?bg=park-v1&band=0.03`                                 | a wider occlusion edge (share of the depth, default 0.015)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `/web/?obj=lawn-sunmove-v1&bg=lawn-sunmove-v1&normals=model` | the object's normals for shading: `exact` (the engine's `object_normal_sheet.png`, the default), `inflate` or `model` (the normals stage, from the object's pictures only); an object without that sheet is shaded without normals (one gain per channel) and the overlay says so                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| `/web/?obj=park-v1&bg=park-v1&shade=foot`                    | the object in the background's shadows: `foot` dims the whole object by the shadow at its foot, `0` not at all; default per pixel (The object in the background's shadows)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |
| `/web/?obj=park-v1&bg=park-v1&turn=60,0&bgrelight=0`         | the light keys leave the background as filmed (the page before plan 018)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| `/web/?obj=park-v1&bg=park-v1&turn=60,0&gbuffer=exact`       | relight the background from the rendered clip's exact depth (`gbuffer/depth_exact.png`) instead of the estimated one, for comparison                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `/web/?turn=90,0`                                            | starts with the light turned 90° around the vertical and 0° higher (what the keys do), for captures and the benchmark                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| `/web/?embed=1`                                              | the picture alone, as wide as its frame, for the studio client (`app/README.md`): no lists, help or overlay, O and B do nothing (the studio switches pairs with `window.switchTo(obj, bg)`, which returns a promise that settles when every queued switch is done; then `window.bg.name` and `window.obj.name` say what is on screen, the old pair if the switch failed, and `window.bg.dir` and `window.obj.dir` the folders they were loaded from). The page posts `{type: "state", ...}` to its parent (position, frame, fps, light turn, set-up values, switches, what is estimated, any error) at most five times a second while the picture changes and after each switch, never while a switch is queued (a report already on its way can still name the old pair, so the studio reads the outcome of a switch from `switchTo`, not from reports), and `window.setSwitch({shadow: "0", ...})` sets address switches (`null` removes one) with one reload of the background, keeping the set-up. Without `embed=1` the page is unchanged                                                  |
| `/web/?bg=park-v1&live=gpu:normals_model`                    | the object streamed from a live method on a GPU (Live object, below)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| `/web/?bench=1`                                              | replays the background's walk from `track.json` for 600 frames, then shows the median, 95th percentile and maximum time between new video frames, the skipped and repeated video frames, the same three numbers for the screen refreshes meanwhile (`display_median`, `display_p95`, `display_max` in `window.benchResult`: the browser's refresh clock, on which the page draws whenever the picture changes), the graphics renderer, and a text box with `{"fps_target", "frame_ms", "display_ms", "renderer"}` for `measure.py --times` (which reads `frame_ms`, the video frames). A red warning means software rendering (SwiftShader or llvmpipe): the times then say nothing about the graphics chip. `window.benchLog` holds `[video frame, time in ms, presentedFrames, callback delay, upload ms, first draw ms, GPU ms of upload and first draw]` per presented video frame (CPU-side times; GPU ms from `EXT_disjoint_timer_query_webgl2` where offered, else null), to see where frames were skipped and where the time goes. Benchmark with `tools/bench.mjs` (Benchmark, below). |

## Live object

`?live=gpu:<method>` (with `tools/serve.py` and a connected session, `live/README.md`) takes the object from a live method running on a GPU instead of a prepared sheet, through `/api/live/stream`, with the page module `web/live/remote.js`. The background is any prepared one, chosen as usual with `bg=`.

```
http://127.0.0.1:8000/web/?bg=park-v1&live=gpu:normals_model
```

- **What stays on:** place and size (W, A, S, D and the set-up keys, `-` `=` for the object's real height, default 1.7 m unless the method sends one), hiding behind things, the cast shadow, the background's changing light and the light keys. O does nothing; the object list holds only `live`. The H overlay adds a line `live object: <source>, method remote, height <px> tile px`.
- **To the shader a live object is a sheet of one tile** (512 px), so drawing, shadow and occlusion run the same code as for a prepared object. With no `live` value the page is exactly as before.
- **Foot and height** are found from the picture's alpha five times a second: the tile's 64 px mipmap level is read back, the lowest and highest rows with an average alpha over 0.1 give the foot row and the height (refined by how much of the edge row is covered), the alpha's centre gives the foot column, smoothed over time (30 % of each new value). Pixels per metre = height in tile pixels / the real height.

For an `object_layer` method each picture is the object's tile (the method may send the object's real height when it opens, else 1.7 m). The hello's `panels` name the picture's square panels left to right (`colour`, `alpha`, and `normals` for `normals_inflate` and `normals_model`); `remote.js` binds them by name, refuses a hello without `colour` or `alpha`, and warns once in the console for each name it does not know (that panel is ignored). With `normals` it draws them, premultiplied by the picture's alpha, into a second 512 px tile on the normals texture unit, which the shader reads as a prepared object's normal sheet of one tile, so the streamed object is lit per surface exactly like a prepared one (the same picture through the stream differs from the prepared object by the JPEG's error); a method without normals gets one gain per colour channel, like a prepared object without a normal sheet. While the GPU program is still loading its model it says so, and the page shows "GPU: loading the model on the GPU…" over the picture until the method opens; for a `frame` method each picture is a finished frame shown over the canvas. The keys held are sent up in both.

- **Options:** `live_opt=key=value,key=value` (for example `&live_opt=window=1,half=true`) goes to the method as its request when it opens; a value is JSON when it parses (numbers, `true`, `false`, `null`), else text; a part without `=` fails the page. The GPU program refuses a key the method does not list in its `OPTIONS`, and the page shows its message.
- **State up:** right after each frame it draws, the page sends `{"type": "state", "bg", "frame", "x", "z", "foot_px", "px_per_m", "object_height", "camera": {"f", "theta_deg", "h", "cx", "cy"}}` (the background's name, the background frame drawn, the object's place in metres, its foot pixel, pixels per metre at the object, its height, the camera in use; exact meaning in `live/README.md`), only when it differs from the last one sent. A method with `step(t, keys, state)` gets the latest.
- **Background:** the hello's `background` names the background `start --bg` copied for the method (or `null`); when it is set and differs from `bg=`, the page writes a console warning.

The page's own `state` message (`?embed=1`, to the studio) carries `live: {source, method, found, stats}`; `stats` holds what arrives (pictures per second, GPU time, round trip, key to picture delay, bytes, the mean of each timing the GPU program sent, frames it dropped, how long the method took to open).

A new live method is one file in `live/methods/` (`live/README.md`); nothing changes here.

## Capture and measure

The page has `window.renderFrame(i)`: it seeks to frame i, places the object at walk position i of the background, draws, and rejects if the frame code in the picture is not i. `tools/capture.mjs` calls it for every frame of the background through the installed Chrome (Node 24, no browser download). It refuses `--frames` into a folder that already holds other frames. Leave the server running in another terminal, then:

```bash
npm install
node tools/capture.mjs lawn-v1-page                                # all frames to data/out/lawn-v1-page/
node tools/capture.mjs lawn-v1-noobject --query noobject=1         # the background only
node tools/capture.mjs test --frames 0,45,100                      # some frames
node tools/capture.mjs test --port 8005                            # server on another port
node tools/capture.mjs pair --query "obj=meadow-v1&bg=park-v1"     # a pair
node tools/capture.mjs prep --query "obj=eval-park-obj&bg=eval-park-bg" --track walk.json  # a walk {"frames": [{"x", "z"}, ...]}
```

Measure against the reference (set up `.venv` as `tools/README.md` says):

```bash
.venv/bin/python tools/measure.py --out data/out/lawn-v1-page --ref data/clips/lawn-v1/reference \
    --track data/clips/lawn-v1/track.json --json data/out/lawn-v1-page.json
```

To add frame times, open `?bench=1`, copy the text box into a file, for example `data/out/lawn-v1-bench.json`, and add `--times data/out/lawn-v1-bench.json`.

## Benchmark

`tools/bench.mjs` opens the page in a fresh Chrome, waits (up to 30 min) until no Blender or `prep/` job runs and the 1-minute load average is under 1.5, measures an empty `requestAnimationFrame` loop for 10 s in the same window (what the window itself can do), then runs `?bench=1` and prints one JSON line per run: the window, the load, the empty loop's median interval and share of missed refreshes, the bench numbers, the median and 95th percentile of the callback delay, upload, draw and GPU time, and `slow_at`, the presented frames that took over 1.5 video frames. Server running, from the repository root:

```bash
node tools/bench.mjs --window headless --query "obj=lawn-sunmove-v1&bg=park-v1&turn=30,10" --runs 5 --port 8000
node tools/bench.mjs --window visible --args=--ozone-platform=wayland --runs 3 --port 8000
```

`--window`: `headless` (no display; Chrome's own 60 Hz clock, drawing on the graphics chip through Vulkan), `visible` (Chrome started by Playwright, which already adds the three switches that stop background throttling). Plan 015's diagnostic windows `plain` and `manual` and `--bare` were removed in plan 020. Run the visible window from a terminal of the desktop session with the screen unlocked: on a locked GNOME screen an XWayland window (Chrome's default here) gets one refresh per second, so pass `--args=--ozone-platform=wayland`. The query above is every feature at once: occlusion (park-v1), relighting with per-pixel normals (lawn-sunmove-v1, light turned), object and shadow.

Results on the development laptop (Intel Arc integrated graphics, Chrome 155), 2026-11-13, five runs each, every feature on, 1-minute load 0.16 to 1.34 (each run's load and empty-loop numbers are in its JSON line):

| pair                           | window                          | median ms       | 95th pct ms | worst ms  | skipped of 600     |
| ------------------------------ | ------------------------------- | --------------- | ----------- | --------- | ------------------ |
| lawn-v1 on lawn-v1             | headless                        | 33.3 (all runs) | 33.4 (all)  | 67 to 84  | 0, 1, 0, 0, 0      |
| lawn-sunmove-v1 on park-v1     | headless                        | 33.3 (all)      | 33.4 (all)  | 83 to 117 | 2, 1, 1, 1, 0      |
| plain-obj on plain-bg (25 fps) | headless                        | 33.4 (all)      | 50.1 (all)  | 83 to 100 | 0, 0, 0, 0, 1      |
| lawn-v1 on lawn-v1             | visible, Wayland, screen locked | 33.3 to 37.1    | 33.4 to 54  | 50 to 61  | 120, 3, 107, 2, 84 |
| lawn-sunmove-v1 on park-v1     | visible, Wayland, screen locked | 33.3 to 37      | 50 to 54    | 50 to 57  | 41, 105, 3, 92, 1  |
| plain-obj on plain-bg (25 fps) | visible, Wayland, screen locked | 33.4 to 37.2    | 54 to 67    | 67 to 117 | 1, 0, 0, 2, 1      |

- The page costs about 0.5 ms of CPU to upload the video frame and 0.2 ms to draw, and 0.8 ms (window) to 3.5 ms (headless) of GPU time per frame; switching off the object, occlusion or relighting changes nothing measurable.
- The worst headless frames are at the video's loop point (presented frames 150, 300, 450, 600): restarting the video costs one or two refreshes.
- A 25 fps clip on a 60 Hz display alternates 2 and 3 refreshes (33.3 and 50 ms), so its 95th percentile is 50 ms by design and misses the 40 ms target, which is written for 30 fps clips; its mean is 40 ms, and the limit is the 60 Hz display, not the page.
- The visible window either runs clean or drops one video frame in about five from the start, run by run. A bare `<video>` of the same atlas with no WebGL at all (plan 015's `--bare`, since removed) did the same in that window (3 to 43 skipped) and not headless (0 to 2), so the drops are Chrome's video presentation in this window, not the page. Not yet checked with the screen unlocked.

Since plan 016 the page draws on screen refreshes (Keys, above), and the bench reports both clocks. Headless, every feature on, 2026-11-13, load 0.13 to 0.87 (`data/out/p016-bench/headless-final.jsonl`; the last two park runs after the final page edit):

| pair                              | runs | screen refresh median / 95th pct / worst ms | video frame median / 95th pct ms | skipped of 600            |
| --------------------------------- | ---- | ------------------------------------------- | -------------------------------- | ------------------------- |
| lawn-v1 on lawn-v1                | 3    | 16.7 / 16.7 / 16.8                          | 33.3 / 33.4                      | 0, 0, 0                   |
| lawn-sunmove-v1 on park-v1        | 9    | 16.7 / 16.7 to 16.8 / 16.8 to 33.3          | 33.3 / 33.4 (one run 50)         | 0, 1, 0, 1, 1, 0, 0, 1, 1 |
| plain-obj on p017-garden (25 fps) | 3    | 16.7 / 16.7 to 16.8 / 16.8 to 33.3          | 33.4 / 50.1 (25 fps cadence)     | 0, 1, 0                   |

Drawing on _every_ refresh, even with nothing new, made late video frames more common (95th percentile 50 ms in 4 of 9 runs, against 0 of 6 for the old page in the same session, `headless.jsonl` and `headless-main.jsonl`), so the page draws only when the picture would change. One run of 12 on the 30 fps clips still shows a 50 ms 95th percentile; the old page had none in 6 runs that day and none in 15 in plan 015.

Plan 018 (the background relit, light turned so it is on), headless, 3 runs each, 2026-11-13, `obj=lawn-sunmove-v1&bg=park-v1&turn=30,10` (`data/out/p018-bench/`):

| page                                                                         | load         | video frame median / 95th pct ms | screen refresh median / 95th pct ms | GPU ms median (upload + draw) | skipped of 600 |
| ---------------------------------------------------------------------------- | ------------ | -------------------------------- | ----------------------------------- | ----------------------------- | -------------- |
| before plan 018 (main checkout)                                              | 0.87 to 1.46 | 33.3 / 33.4                      | 16.7 / 16.7 to 16.8                 | 3.17 to 3.33                  | 2, 0, 0        |
| plan 018, `&bgrelight=0`                                                     | 1.28 to 1.38 | 33.3 / 33.4                      | 16.7 / 16.7 to 16.8                 | 3.28 to 3.36                  | 1, 0, 1        |
| plan 018                                                                     | 0.28 to 0.72 | 33.3 / 33.4                      | 16.7 / 16.7 to 16.8                 | 3.63 to 3.66                  | 5, 1, 0        |
| `bg=lawn-sunmove-v1`, `&bgrelight=0`                                         | 0.33 to 0.54 | 33.3 / 33.4                      | 16.7 / 16.7                         | 3.16 to 3.22                  | 0, 0, 0        |
| `bg=lawn-sunmove-v1` (the clip's sun moves: the light pass runs every frame) | 1.01 to 1.30 | 33.3 / 33.4                      | 16.7 / 16.7                         | 5.68 to 5.76                  | 2, 0, 0        |

Relighting adds about 0.4 ms of GPU time per frame (two lookups in the cached light pass); the light pass itself runs once per light change, about 40 to 65 ms on the park (`tools/light_circle.mjs`'s `ms_light_turned` minus `ms_same_light`). The first run's 5 skipped frames and one 66.7 ms refresh include the start, where the first light pass runs. On a clip whose `light.json` moves the sun the pass runs every frame: 2.5 ms more on the empty lawn, where every ray finds nothing; a moving-sun clip with things near the camera (none exists) would pay the park's 40 to 65 ms every frame and drop below 30 fps. Holding a light key runs the pass on every key repeat (about 30 per second), so on the park the picture follows a held key at roughly 15 to 25 updates per second; the video keeps its 30 fps clock.

## Occlusion

A background whose `web/clips/<bg>.json` has a `"depth"` entry hides the object behind things that stand on the ground (park-v1: the tree trunk and the bench). Its depth is one frozen picture, `<folder>/depth/0000.png`, so it cannot flicker: for each pixel `1/zc` (render/README.md) as 16 bits, high byte in red, low in green, scaled by `"inv_zc_max"`. Rules, in the shader:

- The object is a flat card, so it has one depth: `zc` of its foot point.
- Visible share = `smoothstep(-band, band, zc_background - zc_object)` with the band `band * zc_object`; it multiplies the object's colour and alpha.
- The ground never hides the object: where the background's `zc` is within the band of the ground's `zc` at that pixel (`h / (q cos θ + sin θ)`, from the camera), the test is skipped, so noise never eats the feet. The cast shadow is drawn only there too, never on the occluders.

Make the depth PNG from a rendered clip's exact depth, or from a prepared background with the depth stage (`prep/README.md`, Depth for occlusion):

```bash
.venv/bin/python tools/make_depth_png.py data/clips/park-v1/depth/0000.exr data/clips/park-v1/depth/0000.png park-v1
```

Walk the fox behind the trunk: `http://127.0.0.1:8000/web/?obj=park-v1&bg=park-v1`, then W to about Z 9.6 and A / D along the trunk (H shows X and Z; the trunk stands at X 1.2, Z 9.0, the bench at X −1.7, Z 6.7).

### The ground-row test (plan 024, backgrounds from plain videos)

A prepared background whose `depth/rows.json` says `"rows_ok": true` is tested by ground row instead (`prep/README.md`, Ground rows for occlusion): `depth/rows.png` holds for each pixel the image row at which the flat ground is as far away as that pixel (row × `scale` + 1 in 16 bits, red high byte; 0 = beyond the ground). The object's ground row is the screen row of its foot. Rows against rows, so no focal length, tilt or camera height enters, and `"occlusion": "off"` in `clip.json` (a guard for the metric test on an uncertain camera) does not apply; the H overlay says "hiding behind things: by ground row".

- Visible share = `smoothstep(-b, b, foot row - ground row)` with the band `b` = 3 rows, or 1 % of the distance from the foot row to the horizon row where that is larger.
- The ground never hides the object: where a pixel's ground row is within its own band of its own row (`b` at that row), the test is skipped. The cast shadow is drawn only there.
- `?occlusion=0` turns it off, `?occlusion=metric` forces the metric test. Rendered clips have no rows: unchanged, pixel for pixel.

On `eval-park-bg` (park-v1's background prepared as a plain video, camera confidence low, nothing set by hand), with the foot on the screen rows of the true passes (`tools/occlusion_pass.mjs --screen --truth park-v1`; truth: the exact depth and camera with the metric test, at the same screen positions):

| pass (true position)                    | flips: rows, truth   | visible share min: rows, truth | mean difference to the truth | feet share min               |
| --------------------------------------- | -------------------- | ------------------------------ | ---------------------------- | ---------------------------- |
| behind the trunk (Z 9.6, X 0.2 → 2.2)   | 2, 2                 | 0.577, 0.566                   | 0.004                        | 0.166 (truth hides them too) |
| in front of the trunk (Z 8.4)           | 0, 0                 | 1.000, 1.000                   | 0.000                        | 1.000                        |
| behind the bench (Z 7.3, X −3.2 → −0.2) | 6, 6 (legs and gaps) | 0.215, 0.217                   | 0.007                        | 0.000 (behind the seat)      |
| in front of the bench (Z 6.1)           | 0, 0                 | 1.000, 1.000                   | 0.000                        | 1.000                        |

It cannot handle ground that is not flat or not visible, things that do not touch the ground inside the picture (a branch from above), things whose ground in front is hidden (moving things: below) or a moving camera; and sparse leaves come out of the depth models as one solid shape.

### Moving things (plan 041)

A prepared background whose `clip.json` has `"movers": {"path": "frame_diff", ...}` (the movers stage, `prep/README.md`,
Moving things) carries, for every frame, a layer of the things that move. It is packed into the black band of the atlas
video: the page plays `movers/atlas.mp4`, a copy of the plate's atlas with the layer in its band, instead of
`atlas.mp4`. Its picture rows decode bit for bit as the plate's atlas does (all 150 frames of park-movers-v1), so only
the band differs. So nothing new is fetched beside the video (the copy is 2 % larger: 4.03 against 3.95 MB on
park-movers-v1), there is no second video to keep in sync (each frame's layer arrives with that frame and its frame
code), and the shader reads one more texel per pixel from the texture it already has.

- **Packing**: the layer is the picture shrunk by `scale` (2 for 1280 × 720: 640 × 360 at `layer` = `[0, 720, 640, 360]`,
  left of the frame code), one grey value per layer pixel: `offset + round(span * row / rows)` with offset 64, span 191,
  rows = height − 1, where `row` is the moving thing's ground row (the picture row where it touches the ground); black
  (below 32) is nothing moving. The shader reads green with `texelFetch` at `layer.xy + floor(pixel / scale)`.
- **Precision**: one grey level is 3.8 rows at 720 lines. Through H.264 (`render/encoding.py` `ENCODE`) the read value is
  off by 1 level at the median and by up to 7 levels for 1 % of the layer pixels (5 levels 2 px inside the blobs), on
  park-movers-v1; no layer pixel is lost, 246 of 3.3 million band pixels outside the layer read as moving. The outline is
  2 px coarse.
- **The test**: where a moving thing shows, the ground-row test above with its ground row (and its own band `b` of the
  object's foot), and the pixel is not ground (no cast shadow drawn on the thing). It runs with either occlusion test,
  and also when the background has neither.
- `?movers=0` and `?occlusion=0` play the same copy with the test off, so the picture is otherwise identical. With
  `"path": "none"` (or no `movers`), the page loads `atlas.mp4` and nothing else, exactly as before. The H overlay says
  which path the video took.
- **Cost**: on this laptop (headless Chrome, Intel graphics through Vulkan, `tools/bench.mjs --window headless --runs 3`)
  park-movers-v1's page has a median of 33.3 ms and a 95th percentile of 33.4 ms between new video frames with the layer,
  with `?movers=0` and with the `none` path alike: the 30 fps budget (33.3 ms, plus the 1 ms clock jitter the verdict
  allows) is met.

## Shadow darkness

`web/clips/<clip>.json` is written by a script, not by hand. It averages the reference-to-background ratio per colour channel in the shadow next to the feet, leaving out the object itself (its alpha from `object/`, scaled and placed at the foot pixel), and prints the number of shadow pixels per frame. Pick frames where the object stands near X = 0, where the flat tile matches its outline:

```bash
.venv/bin/python tools/shadow_ratio.py data/clips/lawn-v1 0 45 100 149 > web/clips/lawn-v1.json
.venv/bin/python tools/shadow_ratio.py data/clips/meadow-v1 45 60 75 100 > web/clips/meadow-v1.json
.venv/bin/python tools/shadow_ratio.py data/clips/park-v1 30 45 120 135 > web/clips/park-v1.json
```

## The user's light

The light keys turn one light direction, on top of the clip's own light (the set-up sun, or `light.json` frame by frame), and it drives the shadow and the object's shading together, on any pair, while the video plays. The circle in the bottom right corner shows the light seen from above (middle: straight overhead, rim: on the horizon, up: away from the camera); it turns yellow while the light is turned. `window.setTurn(compass, height)` does the same from a script, in degrees.

- The shading is a ratio, as in Changing light below: picture x shading(turned light) / shading(clip's light), per pixel with the object's normals. A raised or lowered light also changes the ambient part, which follows the ground's brightness.
- Untouched, the page draws exactly what it drew before (same uniforms, the shading branch off unless `light.json` is there): captures of `lawn-v1`, `park-v1` and `lawn-sunmove-v1` frames 0, 60, 149 differ by 0 from the page before this feature.
- Normals: `?normals=exact|inflate|model`. `inflate` and `model` come from the object's pictures (colour and alpha) and the tilt in its `clip.json`, made by the normals stage (`prep/README.md`). For a prepared object (`prep/run.py`) all of that is estimated from its plain video; for a rendered clip the alpha and the tilt are the engine's, only the shape comes from the pictures; an object without any normal sheet gets the ambient gain only, so turning the light then moves only its shadow.

```bash
prep/.venv/bin/python prep/stage.py normals model --in matte=data/clips/lawn-sunmove-v1 --out data/clips/lawn-sunmove-v1
prep/.venv/bin/python prep/stage.py normals inflate --in matte=data/prepared/park-v1-obj --out data/prepared/park-v1-obj
```

How good each normal source is, on `lawn-sunmove-v1` with the sun turning 60° from `light.json` (object-box error against `reference/`, 0-255, and the extra flicker `tools/measure.py` measured until plan 047; the page as above, only `?normals=` changes):

| normals                     | box, all frames | box, frames 120-149 | extra flicker mean / max |
| --------------------------- | --------------- | ------------------- | ------------------------ |
| none (one gain per channel) | 4.260           | 5.172               | 0.744 / 2.283            |
| `exact`                     | 3.715           | 4.155               | 0.476 / 1.512            |
| `inflate`                   | 3.777           | 4.219               | 0.567 / 1.627            |
| `model`                     | **3.538**       | **3.923**           | 0.445 / 1.455            |

Limits for the object: nothing in the scene casts a shadow on the object except the dimming at its foot (The object in the background's shadows, below), and the object casts none on itself; no reflections or highlights move (a highlight in the object's picture stays where it was filmed); the object's shadow is still its picture on a card facing the light, so a light far round the side gives a thin shadow.

### The background follows the light (plan 018)

A background with `gbuffer/` (the gbuffer stage, `prep/README.md`: per pixel its depth and its world normal, **estimated from the colour picture** with Depth Anything V2 and frozen; ground pixels are exactly flat) is relit by the same keys. Untouched, nothing of this runs, so the picture is identical: captures of `lawn-v1`, `park-v1` and `lawn-sunmove-v1` frames 0, 60, 149 differ by 0 from the page before plan 018. Everything is a ratio against the clip's own light, in linear values:

- **Shading and cast shadows together:** the picture is multiplied by (sky + sun x sun reaching the surface under the turned light) / (the same under the clip's light), per colour channel, clamped to 0.4 to 2.5. Sky and sun parts are the ones the object uses (the shadow darkness, and per frame `light.json`'s strengths or estimated gain). "Sun reaching the surface" = max(0, n · L) x lit(L).
- **lit(L), cast shadows from the depth:** from the pixel's world point, 96 steps over 10 m towards the light; a step that projects onto a pictured surface nearer than itself by 2 to 4 % of its depth, but by less than 0.3 to 0.6 m (things are taken as 0.3 m thick), is in shadow. Off the picture: lit. Old shadows brighten away, new ones darken, from the same depth.
- **The picture vetoes false old shadows:** on the ground, a shadow the march finds under the clip's light counts only where the picture really is dark there (the brightness over the lit ground's at that row, stored in `normal.png`'s alpha). Monocular depth finds shadows that are not there, and brightening those gave green blotches.
- **Cached:** the march runs only when the light (or the camera set-up) changes, at half size (one texel per 2 x 2 pixels) into a texture every frame reads; a clip whose `light.json` moves the sun redoes it every frame. One light change costs about 40 to 65 ms here (`tools/light_circle.mjs`); a frame costs about 0.4 ms more GPU time (Benchmark, below).
- **The object and its shadow agree:** the object's shadow is not drawn a second time inside the background's new shadow, and the object's foot dimming follows the turned light (The object in the background's shadows, below).

```bash
C=data/clips/park-v1
prep/.venv/bin/python prep/stage.py gbuffer from_depth --in plate=$C --in camera=$C --out $C                          # estimated ($C/gbuffer/)
prep/.venv/bin/python prep/stage.py gbuffer from_depth --in plate=$C --in camera=$C --out $C --params '{"exact": true}'  # from the rendered depth, for ?gbuffer=exact
node tools/light_circle.mjs p018-circle-park --query "obj=eval-park-obj&bg=eval-park-bg&normals=model" --port 8000  # writes result.json there
```

Scores (the former `tools/score_relight.py`, removed in plan 047: mean absolute difference 0-255 to the rendered truth, whole picture and over the pixels that changed between the input and the truth, against "do nothing", the page's unrelit picture). On the park, with the rendered depth, it beats doing nothing on every still; with the estimated depth it does too, whole and changed (4.461 against 4.567 over the whole picture at 60°); before plan 022 the estimated G-buffer lost 0.06 to 0.18 over the whole picture (it was 0.1 better on the changed pixels at 15°: 10.928 against 11.034 now). On the empty lawn it is exactly a tie: the ground is flat, so a sun turning at the same height changes nothing a Lambertian model can see (the truth gets up to 5 % brighter: grass reflects more towards the sun).

**Limits** (what cannot be done from one picture): things outside the picture cast no shadow, so park-v1's tree crown, mostly above the picture, leaves its old shadow as a ghost and its new shadow is only the visible branches, dotted; the back sides of things are unknown (taken 0.3 m thick), so long shadows get the wrong shape; where the estimated depth disagrees with the real shape the old shadow stays or the new one is wrong; the sky and the far backdrop (beyond 12 m) do not change; reflections and bounce light are ignored; old shadows on the ground are read from one picture (frame 0 or the plate), so moving shadows in the video are not removed. With the depth before plan 021 the bench and leaves got speckles and green edges where the normals were noisy (49.6° from the true ones on park-v1's tree and bench); with the current depth (29.4°, plan 022) they are mostly gone in the light demo.

### The object in the background's shadows

On a background with `gbuffer/` the object dims where a shadow of the background falls on it, with the light untouched too (before, only a turned light dimmed it, and all of it at once). The object's picture is taken as filmed in full sun.

- **The cue is the picture:** a ground point's brightness over the lit ground's at its row (`normal.png`'s alpha, the gbuffer stage), from a full shadow's brightness (the shadow ratio) to halfway to lit, gives how much of the sun reaches it. No depth is marched, so it works the same with estimated depth. Dark ground that is not a shadow (dense dark grass clumps) counts as shadow too. Ground points outside the picture, not ground, or whose G-buffer depth is not the ground's there (something nearer shows) are not known.
- **Per pixel (the default):** for each pixel of the object's card, the sun's ray through that point meets the ground where the point's own shadow falls. A thing on the sun's side that shades that ground shades the point too. A thing behind the object shades that ground and not the point, so the ground straight below the point must be in the shadow as well: the brighter of the two counts. Each is read at 3 x 3 points, spread 0.05 m plus 0.03 m per metre of height; a point that is not known takes the foot's value. The pixel is multiplied by a factor from the shadow ratio (no sun) to 1.
- **By the foot (`?shade=foot`):** one factor for the whole object, from 3 x 3 ground points 0.15 m apart around its foot. A thin shadow that crosses only part of the object darkens all of it.
- **With the light turned** the picture's shadows are no longer where the light puts them, so the foot's value is used, times how the turned light changes the ground at the foot (the light pass: shadow ratio to 1 by the sun reaching it now, over the same under the clip's light), never above 1: the object brightens again where the light takes the shadow away.
- **`?shade=0`** turns it off (the page before this rule). A background without `gbuffer/`, or `?bgrelight=0`, has none.
- **Not covered:** shadows of moving things; a low thing on the sun's side whose shadow reaches the ground under a point but not the point itself; shading by the object's surface directions (the factor is the same for a side facing the sun and one facing away).

Checked on park-v1 (2026-12-01, captures on and off over a grid of ground positions): the fox dims in the tree's and the bench's shadows with the rendered clip's G-buffer and with depthpro-dav2's estimated one, its changed pixels to 0.67 to 0.96 of their brightness, and nowhere on lit lawn; with the estimated one it also dims among the dark grass clumps near the camera. On the clip's own walk the changed pixels are no nearer the rendered reference than without the rule (mean difference 16.3 of 255 per pixel, 16.3 by the foot, 16.3 off, over the 21 frames either changes): the page's fox is a flat card some pixels away from the rendered one, which outweighs the shading.

## Changing light

A background with `light.json` (`render/README.md`: per frame the sun's direction and the sun's and sky's strength, relative to frame 0) lights its frame i with entry i. The light depends only on the frame number, so the same frame always looks the same; nothing is estimated live. A background without `light.json` looks exactly as before. All sums below are in linear values: the sRGB ratios go through a 2.2 power first.

- **Shadow.** The frame-0 shadow ratio r from `web/clips/<bg>.json` is sky / (sky + sun x cos) per channel on flat ground, so the sun-to-sky part is q = 1/r − 1. Frame i: the shadow card faces that frame's sun, and the ratio is sky_i / (sky_i + sun_i x q x cos_i / cos_0). With `light.json` the light keys turn each frame's sun from the file; `7` `8` still change the frame-0 darkness.
- **Object.** Its picture keeps its detail and is multiplied per pixel by (shading now / shading at frame 0), shading = ambient + sun x max(0, normal · sun direction), with the sun-to-sky part from the shadow ratio and the normal from `object_normal_sheet.png`. The ambient part follows the ground's brightness, because the object's unlit side also gets light bounced off the ground. An object without a normal sheet gets the ambient part only: one gain per colour channel.
- The object is assumed to be lit like the background's frame 0 (true for an object and a background from the same clip).
- **A prepared background** gets its `light.json` from the light stage (`prep/light/ground_ratio.py`), from the video alone (`prep/README.md`, Light over time). It holds per frame the ground's gain per colour channel (`{"gain": [r, g, b]}`), no sun: the sun is the set-up sun, the same in every frame, so the light keys and P work as without the file. The page splits each gain by a rule, since brightness cannot: the sky stays and the sun changes, k = (G (1 + q) − 1) / q per channel with q from the current shadow darkness (a gain below the sky's own share, k < 0, dims the sky to G (1 + q) with no sun). The shadow fades with k and the object follows the ground's colour and brightness. It is used without any switch; the H overlay says "light: estimated from the video" with the current gain. A file with `"constant": true` has no frames and changes nothing.

```bash
.venv/bin/python tools/shadow_ratio.py data/clips/lawn-cloud-v1 0 1 148 149 > web/clips/lawn-cloud-v1.json
.venv/bin/python tools/shadow_ratio.py data/clips/lawn-sunmove-v1 0 45 100 149 > web/clips/lawn-sunmove-v1.json
```
