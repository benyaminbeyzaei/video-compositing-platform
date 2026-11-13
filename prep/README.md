# prep: a background from a plain video

`prep/background.py` takes nothing but a video file and writes everything the live page needs for it into `data/prepared/<name>/`. It never reads a truth file.

| File | What |
|---|---|
| `atlas.mp4` | the video (short side scaled down to 720 if larger, never below, even sizes; at most its first 4096 frames) on the top rows, a black band of 512 rows below it, and the frame code (twelve 32 × 32 squares, MSB first; `code_bits: 12` in `clip.json`, rendered clips have 8) at the right end of the band; same settings as `render/README.md` |
| `plate.png` | the clean plate: per-pixel median over 30 evenly spaced frames |
| `clip.json` | the same shape as a rendered clip's, plus `"prepared": true`, `"input"` (the video's path, size and modification time), `"version"` (one more each time `--force` replaced the folder with another video), `"camera"` (estimated once from the plate, then frozen), `"confidence"`, `"horizon_spread_px"`, `"occlusion": "off"` when the confidence is low, `"camera_motion_px"`, `"estimates"` (every single estimate), `"scale_source"`, `"warnings"` and `"sun": null` |
| `light.json` | how the light changes over the video (Light over time, below): per frame the ground's gain per colour channel relative to frame 0, or `"constant": true` with no frames |
| `cache/` | the depth models' outputs on the plate (`depthpro-<hash of the plate>.npz`, `dav2-….npz`), so a second run on the same video takes seconds |

## Models and licences

Read on 2026-11-13 from each model's Hugging Face card and, where the card says nothing, the upstream repository (`data/weights/` holds only the weights, no licence files).

| model | weights from | licence, as stated | what we use it for |
|---|---|---|---|
| BiRefNet (general, ONNX export) | `onnx-community/BiRefNet-ONNX` (an export of `ZhengPeng7/BiRefNet`) | MIT (model card) | cutting the object out of its video (`prep/object.py`) |
| Apple DepthPro | `apple/DepthPro-hf` | Apple's own terms, not an open-source licence: the card's text says "Apple-ASCL", its metadata tag `apple-amlr`; the upstream `apple/ml-depth-pro` README puts the weights under its `LICENSE` file (Apple sample-code terms). Read that file before any use beyond the course | focal length, tilt, camera height and a horizon row from the clean plate (`prep/background.py`) |
| Depth Anything V2 Metric Outdoor Base | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf` | CC-BY-NC-4.0, **non-commercial**: the card states no licence; the upstream `DepthAnything/Depth-Anything-V2` README says the Base, Large and Giant models are CC-BY-NC-4.0 | a horizon row, the depth for occlusion and the background's G-buffer (`prep/background.py`, `prep/depth.py`, `prep/gbuffer.py`) |
| Depth Anything V2 Small | `depth-anything/Depth-Anything-V2-Small-hf` | Apache-2.0 (model card; the upstream README agrees) | the object's normals (`prep/normals.py --method model`) |

The SAM 2.1 weights in `data/weights/` (`facebook/sam2.1-hiera-large`, Apache 2.0) are no longer used since plan 020.

## Set-up

From the repository root:

```bash
uv venv prep/.venv --python 3.12
uv pip install --python prep/.venv/bin/python --index-strategy unsafe-best-match -r prep/requirements.txt
prep/.venv/bin/python prep/test_background.py        # prints ok
prep/.venv/bin/python prep/test_pair.py              # prints ok
```

Model weights (about 2.2 GB) download into `data/weights/hf/` on the first run.

**Limits of the input.** A background video is cut to its first 4096 frames (the 12-bit frame code counts only to 4096: 2 min 16 s at 30 fps, 68 s at 60 fps), with a printed warning; its frames are streamed through ffmpeg, so memory does not grow with the length: on a 400-frame 1280 × 720 video, reading the frames, writing the atlas and checking all 400 frame codes peak at 318 MB; the whole run peaks at 8.9 GB (DepthPro) and took 702 s (plan 020). With the depth models cached, the plane fit's full SVD still takes 6.2 GB (a follow-up). The picture must be at least 384 px wide (twelve code squares). A picture whose short side is above 720 is scaled down to 720 lines (2560 × 1080 becomes 1706 × 720); a smaller one is kept as it is. An object video is used for its first 300 frames (10 s at 30 fps) with a printed warning (`prep/pair.py`, below): the page holds the object's loop as one picture, and the cut-out takes about 17 s per frame.

## Run

```bash
prep/.venv/bin/python prep/background.py <video> <name>
prep/.venv/bin/python prep/score_background.py <name>   # only for our rendered clips, one line per name (below)
```

A rendered clip's input video, if `preview/background.mp4` is not the full clip:

```bash
ffmpeg -framerate 30 -start_number 0 -i data/clips/lawn-v1/background/%04d.png -c:v libx264 -crf 16 \
    -pix_fmt yuv420p data/prepared/inputs/lawn-v1.mp4
```

Time on this laptop's CPU: DepthPro about 7 min alone (12 min while other jobs use the CPU), Depth Anything 10 s, the rest a few seconds.

## The estimates

All on the clean plate, camera conventions as in `render/README.md` (horizon row `v = cy − f·tan θ`, `cx, cy` = picture centre):

| Key | Method | Gives |
|---|---|---|
| `depthpro_plane` | Apple DepthPro (metric depth and focal length); RANSAC plane through the 3D points of the lower 40% of the picture | f, θ, roll, h, horizon row, inlier share |
| `depthpro_line` | on flat ground 1/depth is linear in the row and zero at the horizon: line through DepthPro's 1/depth per row | horizon row |
| `dav2_line` | the same line fit on Depth Anything V2 (metric, outdoor) | horizon row |
| `sky_edge` | the row where the row-mean colour changes most, among rows whose change spans at least 60 % of the width (16 column blocks; a block agrees when its own change within 3 rows is at least half the row's), ignoring the top and bottom 4 % of rows and dark one-colour rows (letterbox bars); how many times stronger it is than any other row change (0 when no row spans the width) | horizon row |

**Confidence** (`"confidence"` in `clip.json`): `high` when the sky edge is clear (strength ratio at least 3) and a depth-based row lies within 25 px of it, or when the depth-based rows agree within 25 px; otherwise `low`. `"horizon_spread_px"` is the distance between the highest and the lowest horizon estimate.

Combining rule, confidence high: f is the median of the f estimates (only DepthPro gives one), replaced by a 55° horizontal field of view when it is outside 35° to 80° (with a warning). The horizon is `sky_edge` when it is clear, otherwise the median of the depth-based rows; θ follows from that row and f. h is DepthPro's plane distance when it lies between 0.2 and 50 m, otherwise 1.6 m (`scale_source` says which). A warning is written when the horizon estimates differ by more than 15 px, when the roll is above 1°, when h was not measured, and when the background moves more than 3 px against the plate (`"camera_motion_px"`: largest shift of any frame, phase correlation; nothing is stabilised).

Confidence low: no single doubtful number is used. The start is the median of all horizon rows, 55°, h = 1.6 m, and `"occlusion": "off"`, so a depth fitted to a wrong ground cannot hide the object (`?occlusion=1` forces it on). The page opens the H overlay with "camera uncertain: press [ and ] to set the horizon": put the red line on the horizon with `[` `]`, then size and field of view as in "From two video files to the demo" below.

No second opinion on f could be added: no single-image calibration model installs from PyPI with plain weights (GeoCalib, PerspectiveFields, MoGe, AnyCalib and DeepCalib are not on PyPI; DepthPro is the only model in `transformers` 5.22 that gives a focal length), and depth alone cannot give f: a flat ground unprojected with any f is still a flat plane with the same horizon row.

`score_background.py` finds the truth from the prepared video's name (`data/prepared/inputs/lawn-v1.mp4` scores against `data/clips/lawn-v1/`), or else from the prepared name, and prints per name the horizon row, f, θ and object height errors, h_est / h_true, how far the walk lands from the true foot pixel (mean / max over the frames), and the confidence. Plan 017's results (prepared as `data/prepared/p017-<clip>/`):

| clip | horizon | f | θ | object height | walk lands mean / max | confidence |
|---|---|---|---|---|---|---|
| lawn-v1 | +0.9 px | −1.6 % | +0.08° | 1.6 % | 4.5 / 7.6 px | high |
| meadow-v1 | +0.6 px | **+80.7 %** | −2.69° | 81.7 % | 261.4 / 473.0 px | high |
| park-v1 | +13.9 px | −1.2 % (was +74.7 %) | −0.51° | 1.2 % | 10.8 / 11.6 px (was 244.5 / 328.2) | low |
| lawn-cloud-v1 | +0.9 px | −9.4 % | +0.78° | 9.4 % | 30.5 / 48.8 px | high |
| lawn-sunmove-v1 | +0.9 px | +1.4 % | −0.15° | 1.4 % | 5.4 / 8.0 px | high |

meadow's f (39° field of view) is inside the limits, so it is still 1.8 times too long and the confidence says high: the confidence speaks about the horizon only. The limits and the 25 px are tuned on our own renders, which share similar lenses.

A video does not show absolute scale: only the ratio of object height to camera height is visible. `score_background.py` therefore scores h as `h_est / h_true` and scales the true path and object by it before projecting.

MoGe-2 and GeoCalib, the plan's first choices, are installed only from GitHub source, which was not allowed on this machine; DepthPro and Depth Anything come from PyPI's `transformers`.

## Light over time

`prep/light.py <prepared name>` (run by `background.py` at its end, and by `pair.py` for a background prepared before it) reads the prepared `atlas.mp4`, `plate.png` and the camera in `clip.json`, nothing else, and writes `light.json`. A few seconds.

- **What is estimated: brightness and colour over time.** The ground is every pixel from 2 % of the height below the estimated horizon down, leaving out plate pixels darker than 0.01 (linear). Each frame is divided by the clean plate pixel by pixel, in linear values (sRGB through a 2.2 power), and the median over the ground is taken per colour channel, so things that move, or grass in wind, do not pull it; divided by frame 0's, this is the ground's gain G per channel. A warmer or bluer light therefore tints the object. A centred 5-frame mean smooths it: it cannot lag (measured lag 0 frames on the cloud clip), a sudden change is spread over 2 frames either side. If every frame and channel stays within ±3 % of 1, the file says constant light and has no frames, so a steady clip cannot make the object flicker from noise, and the page draws exactly what it draws without the file.
- **Sun against sky is a rule, not a measurement.** Brightness alone cannot separate them. Lit ground is sky + sun; the page assumes the sky stays and the sun changes, with the split from the shadow darkness r (per channel: sun / sky on the ground q = 1/r^2.2 − 1, measured for rendered clips, 0.65 by default, `7` `8` on the page): G = (1 + k q) / (1 + q) gives the sun strength k. A gain below the sky's own share dims the sky too, with no sun left. A weaker sun gives a fainter shadow. The page does the split, so the darkness the user sets is the one used.
- **What is not estimated: the sun's direction.** It is set once with the light keys and saved, and stays the same over the clip. Tried (plan 019): looking for a strong cast shadow on the plate's ground (a dark region with the ground's colour tone) whose edge angle could be followed over time. None of the cloud, moving-sun and garden plates has one (0 %, 0 % and scattered dark leaves, the largest region 0.34 % of the ground), and no clip with a turning shadow exists to test it on, so it was not kept. A sun that turns without dimming changes the ground's brightness a little and is read as a stronger sun (below).

`prep/score_light.py <prepared name> <clip> [capture folders]` (only for our rendered clips) turns the gain into k with the clip's measured darkness and prints the largest difference to the true `light.json` and the lag, and for each capture folder the object-box error over all frames and frames 60 to 90 and the extra flicker. Plan 019 prepared each rendered background's video as a plain one (`data/prepared/p019-cloud-bg/`, `p019-sunmove-bg/`, `p019-lawn-bg/`):

| clip | light.json | largest difference in sun strength | lag |
|---|---|---|---|
| lawn-cloud-v1 (sun 1.0 → 0.25 → 1.0) | changing | 0.026 at frame 104 (mean 0.013) | 0 frames |
| lawn-sunmove-v1 (turns 60°, strength constant) | changing, read as up to 1.29 | 0.292 at frame 149 | |
| lawn-v1 (steady) | constant | | |

The old estimator (`tools/estimate_light.py`, plan 008, removed) got 0.007 on the cloud clip from the lossless PNG frames; on the re-encoded video a plain mean of the lower half gives 0.016 to 0.022, so most of the gap is the video encoding. On the garden video, the darkened copy below aside, the light really changes: the whole picture gets 17 % brighter (linear) between frames 0 and 60, and the estimate follows it (gain up to 1.15).

A darkened copy of the garden video tests a real recording: every frame's sRGB values times 0.75 + 0.25 cos(2π i / 149), 1 → 0.5 → 1:

```bash
ffmpeg -i data/prepared/inputs/plain-garden.mp4 -vf "format=gbrp,geq=r='r(X,Y)*(0.75+0.25*cos(2*PI*N/149))':g='g(X,Y)*(0.75+0.25*cos(2*PI*N/149))':b='b(X,Y)*(0.75+0.25*cos(2*PI*N/149))',format=yuv420p" \
    -c:v libx264 -crf 16 data/prepared/inputs/p019-garden-dark.mp4
prep/.venv/bin/python prep/pair.py data/prepared/inputs/p019-garden-dark.mp4 data/prepared/inputs/plain-obj.mp4 --name p019-gdark
```

Its estimated gain is within 0.026 (linear; 0.019 as an sRGB factor) of the darkening times the garden's own gain, at every frame.

## Depth for occlusion

`prep/depth.py <prepared name> <page name>` runs Depth Anything V2 on `plate.png`, fits its unknown scale and offset so that the ground agrees with the camera in `clip.json` (`1/zc_ground = a / d + b` over the lower 40 % of the picture, away from depth edges, refitted without outliers), prints the ground's leftover error, and writes `data/prepared/<prepared name>/depth/0000.png` and its scale into `web/clips/<page name>.json` (see `web/README.md`, Occlusion). About 20 s on the CPU.

The camera is the one in `clip.json`, with `f` and `theta_deg` from `"setup"` in `web/clips/<page name>.json` when the set-up was saved there. It is stored in `depth/0000.json`; `pair.py --depth` runs `depth.py` again whenever that differs from the current camera (a saved set-up, a new `--camera-height`). The depth model's output on the plate is cached in `cache/` (the same file `background.py` wrote), so the model does not run again. Add the background to `web/clips.json` first (for example `{"name": "park-v1-prepared", "path": "data/prepared/park-v1"}`), then:

```bash
prep/.venv/bin/python prep/depth.py park-v1 park-v1-prepared
```

Monocular depth is softer than a rendered depth pass, so use a wider edge on the page, `&band=0.06`. Plan 012 compared bands on `data/prepared/park-v1-exactcam/` (the rendered park-v1's `clip.json`, `atlas.mp4` and `track.json` with the prepared plate), so the camera there is exact and only the depth is estimated.

## G-buffer for relighting the background

`prep/gbuffer.py <clip or prepared name> [--exact]` (run by `pair.py`) writes into `<folder>/gbuffer/` what the page needs to relight the background when the light keys turn the light (`web/README.md`, The background follows the light). `<folder>` is `data/clips/<name>/` if it exists, else `data/prepared/<name>/`. About 20 s on the CPU.

| File | What |
|---|---|
| `depth.png` | zc per pixel in the depth PNG format (`tools/make_depth_png.py`): Depth Anything V2 on `plate.png` (or a rendered clip's `background/0000.png`), fitted to the ground as `depth.py` does; ground pixels set to the flat ground's depth; sky and far pixels infinitely far, so they cast no shadow |
| `normal.png` | world normals as n × 0.5 + 0.5 (X right, Y up, Z forward) from the depth's slope after a 5 px median, each slope taken from the neighbour on the side of the smaller step so it never reaches across a depth edge; ground exactly (0, 1, 0). Alpha 0: no surface to light (sky, beyond 12 m); otherwise 1 + 254 × the picture's brightness over the lit ground's at that row (75th percentile, 9 px median), so the page can tell a real shadow from a false one |
| `gbuffer.json` | per kind (`estimated`, `exact`) the depth scale and file names |
| `depth_exact.png`, `normal_exact.png` | with `--exact`: the same from a rendered clip's `depth/0000.exr`, for comparison (`?gbuffer=exact`) |

- **What is estimated:** the depth and the normals, from the colour picture alone (plus the estimated camera). Nothing else: no albedo (the page relights by ratios).
- **Ground:** below the horizon, and zc within 5 % of the flat ground's, or 1/zc rising up the picture at least 0.35 times as fast as the flat ground's. The second rule is needed because Depth Anything squeezes far ground nearer (on park-v1 its median error is 0.8 % in the lowest rows, 11 % in the middle, 60 % near the horizon) but it still recedes, and a standing thing does not. Against the exact depth's ground on park-v1 (5 % rule), the slope rule alone finds 94.5 % of it.
- **Far:** beyond 12 m there is nothing to relight: park-v1's backdrop comes out at about 13 m from the estimate, the tree at 7 to 9 m.
- **How good the normals are:** on park-v1, over the 30,468 pixels that both the estimated and the exact G-buffer call neither ground nor sky (the tree and the bench), the estimated normals are 50.8° from the exact ones on average (median 47.2°). A larger median (9, 15, 25 px) changed that by at most 2.3°. Shapes are blobby: the bench is one rounded slab.

The G-buffer is made with the camera of the moment (`clip.json`, with `f` and `theta_deg` from a saved set-up in `web/clips/<name>.json`), stored as `"camera"` in `gbuffer.json`. `pair.py` makes it again whenever that differs from the current camera; a set-up changed on the page but not saved does not reach it, so save (P, `tools/save_setup.py`) and rerun `pair.py` after correcting the camera.

`prep/test_gbuffer.py` checks that a tilted plane seen by a known camera gives its own normal (within 0.5°), and that flat ground gives exactly (0, 1, 0) and sky no normal.

## On the page

To try a prepared background on the page, add `{"name": "<name>", "path": "data/prepared/<name>", "kind": "background"}` to `web/clips.local.json` (or `web/clips.json` to commit it) and open `/web/?bg=<name>` (`prep/pair.py` does this for you). With `"sun": null` the page uses its default shadow and says so in the H overlay. Its `light.json` is used without any address switch; the H overlay says "light: estimated from the video" with the current gain, and `?light=off` ignores the file.

# From two video files to the demo

One command takes a background video (fixed camera, flat ground) and an object video (the object in its own scene, fixed camera) and prints the address of the page with the object standing in the background, moved with W, A, S, D. Set-up as above; from the repository root:

```bash
prep/.venv/bin/python prep/pair.py <background video> <object video> --name mypair --object-height 1.75
python3 -m http.server 8000 --bind 127.0.0.1      # then open the printed address in Chrome
```

It runs `background.py` (which writes `light.json`), `gbuffer.py` (so the light keys relight the background too), `object.py`, `normals.py --method model` (so the light keys shade the object by direction; open the printed address, which carries `&normals=model`) and, with `--depth` (add it once the camera is set up, see below), `depth.py` one after another into `data/prepared/<name>-bg/` and `data/prepared/<name>-obj/`, prints each step's time, and lists the two in `web/clips.local.json` (git-ignored, merged into `web/clips.json` by the page). A step whose output exists is skipped (`--force` runs it again), except that the G-buffer and the depth are made again when the camera they were made with is not the current one (the depth whenever it exists, even without `--depth`). A replaced object video also removes that set-up file (it holds the object's saved size) and raises the background's `"version"`. A folder made before plan 020 has no record; `pair.py` warns that it cannot check it. A name already made from other video files (another path, size or modification time in `clip.json`'s `"input"`) stops the run with a message naming both files: use another `--name`, or `--force`, which also removes the saved set-up `web/clips/<name>-bg.json` and raises `"version"` in `clip.json`, so the page ignores set-up values the browser saved for the old video. `--object-height` and `--camera-height` (metres) are applied whenever they are given; without them the values already there are kept (first run: 1.0 and the estimate). The page shows object frame i on background frame i, so an object video that is not square at the tile size, longer than 300 frames or at another frame rate than the background is first converted to the background's frame rate, padded to a square with black, scaled to 512 × 512 (384 × 384 for a loop over 150 frames, so the sheet stays near 160 MB on the graphics chip) and cut to its first 300 frames (`data/prepared/inputs/<name>-obj.mp4`). It prints the expected cut-out time first (BiRefNet with the edge-colour step, about 17 s per frame on this laptop's CPU: 2574 s for 150 frames, plan 020). It prints a note when the camera estimate's confidence is low. It reads nothing but the two videos. `depth.py` and `save_setup.py` write the pair's settings into `web/clips/<name>-bg.json`, which git ignores.

What to correct by hand on the page (keys in `web/README.md`, Set-up of a pair), press H first:

1. `[` `]`: the red line onto the horizon (where the flat ground would meet the sky).
2. `-` `=`: the object's size next to something of known size.
3. `,` `.`: the field of view, until walking with W and S covers the right distance.
4. `;` `'` and `9` `0`: the shadow's direction and length like the shadows in the video; `7` `8` its darkness.
5. P, copy, `.venv/bin/python tools/save_setup.py <name>-bg`, paste, Ctrl+D; then run the same `pair.py` command again (with `--depth` if you use it): the G-buffer and the depth follow the corrected camera.

With `--depth` and a badly estimated camera the object can vanish behind the ground (the depth was fitted to the wrong ground): add `&occlusion=0` to the address, correct the set-up, save it and run `pair.py --depth` again. A background whose camera confidence is low starts with occlusion off already; add `&occlusion=1` once the set-up is saved and the depth refitted.

# prep: an object from a plain video

`prep/object.py` takes nothing but an object video (the object in its own scene, fixed camera, no mask) and cuts the object out for the live page into `data/prepared/<name>/`. It never reads a truth file. The video is taken as one loop.

| File | What |
|---|---|
| `object/0000.png` … | the cut-out per frame: colour with the old backdrop colour removed at the edge, soft alpha; straight alpha like a rendered clip's `object/` |
| `object_sheet.png` | the same frames packed by `tools/make_sheet.py` (premultiplied colour, exact alpha, 8 columns) |
| `clip.json` | `loop`, `object_height` (1.0 m and `"height_source": "default"` unless `--height` is given: a video does not show real size), `tile.foot` (middle of the lowest mask row, median over the frames, so it cannot wobble), `tile.px_per_m` (median mask height in px / `object_height`), `object_sheet`, `"sun": null`, and the method used |

## Run

Set-up as above (`prep/requirements.txt` has everything). From the repository root:

```bash
prep/.venv/bin/python prep/object.py data/clips/meadow-v1/object_backdrop.mp4 meadow-v1-obj      # BiRefNet, the default
prep/.venv/bin/python prep/object.py data/clips/meadow-v1/object_backdrop.mp4 meadow-v1-obj-key --method key
prep/.venv/bin/python prep/test_object.py               # prints ok
prep/.venv/bin/python prep/score_object.py meadow-v1     # only for our rendered clips: scores every data/prepared/meadow-v1-obj*/
```

Options: `--method key|birefnet`, `--height <m>`. Model runs use at most 6 CPU threads (`THREADS`). BiRefNet's weights (0.9 GB) download into `data/weights/hf/` on the first run. BiRefNet takes about 17 s per frame with the edge-colour step (plan 020: 2574 s for 150 frames, 513 s for 30, nothing else running; 14 GB peak memory).

## The methods

| `--method` | How | Time on this laptop's CPU (a Blender render running beside it) |
|---|---|---|
| `key` | backdrop = a quadratic surface per colour channel fitted to the per-pixel median over time, above and below the wall-floor edge, refitted without outliers; alpha from the colour distance to it. A pixel darker than the backdrop (ratio 0.38 to 1) is judged only by its colour tone, so the shadow drops out; holes inside the mask are filled | 10 s |
| `birefnet` | BiRefNet (general weights, ONNX export `onnx-community/BiRefNet-ONNX`, MIT) per frame at 1024 × 1024 | about 17 s per frame (plan 020, nothing else running; plan 011 measured 18 min for 30 frames beside a render) |

Then for every method `pymatting`'s `estimate_foreground_ml` removes the old backdrop colour from the edge pixels.

## Scores and the choice (history: plan 011)

The `sam2` method, the time filter and the option to keep the video's edge colours lost this comparison and were removed in plan 020; the rows stay as the record of why. `sam2` was SAM 2.1 large (`facebook/sam2.1-hiera-large`, Apache 2.0) tracking the object from a box around the key's mask in frame 0; the time filter made each edge-band pixel the median of itself and its two neighbours in time.

`prep/score_object.py` against the exact object of our two rendered clips (30 frames each). alpha: mean |alpha error| (0-255) over the tile; a.edge: the same in the edge band (true alpha strictly between 0 and 255, widened by 3 px); flick: mean change of the alpha error between neighbouring frames (lower is steadier); colour, c.edge: error of the premultiplied colour (0-255); foot: px from the true `tile.foot`; shadow: share of the true shadow area kept.

| clip | method | alpha | a.edge | flick | colour | c.edge | foot | shadow |
|---|---|---|---|---|---|---|---|---|
| meadow-v1 | key | 1.13 | 43.97 | 0.712 | 0.61 | 18.74 | 25.3 | 0.0% |
| meadow-v1 | **birefnet** | 0.22 | **12.07** | **0.216** | 0.40 | **10.90** | 26.0 | 0.1% |
| meadow-v1 | birefnet + time filter | 0.26 | 14.05 | 0.248 | 0.41 | 11.37 | 26.0 | 0.1% |
| meadow-v1 | sam2 + time filter | 0.25 | 13.74 | 0.299 | 0.49 | 15.71 | 27.5 | 0.0% |
| park-v1 | key | 1.25 | 67.38 | 0.439 | 0.42 | 19.23 | 16.6 | 0.0% |
| park-v1 | **birefnet** | 0.19 | **13.39** | 0.167 | 0.26 | **9.90** | 18.0 | 0.4% |
| park-v1 | birefnet + time filter | 0.20 | 13.75 | 0.156 | 0.26 | 9.94 | 17.7 | 0.2% |
| park-v1 | sam2 + time filter | 0.28 | 20.13 | 0.276 | 0.35 | 16.03 | 18.7 | 0.0% |

**Default: `birefnet` without the time filter.** It has the lowest edge error on both clips and the lowest flicker on meadow; on park the time filter lowers flicker a little (0.156 against 0.167) but raises the edge error, and on meadow it makes both worse, because the legs move fast and the median lags behind them. SAM 2.1 alone tracks the whole object, but its edge is a mask's, coarser than BiRefNet's. The planned video method was SAM 2.1 followed by MatAnyone 2 for the soft edge, on the cluster GPU. MatAnyone 2 is installable only from GitHub source (not on PyPI), which is not allowed on this machine, so it was not tried; without it nothing needs a GPU, so SAM 2.1 ran on the CPU. These numbers say nothing about MatAnyone 2. The key is fast and drops the shadow, but it also drops the grey parts of the fox (legs, chest, tail tip), which look like shadow in colour.

The foot is 18 to 26 px from the rendered clip's `tile.foot` for every method: that point is the projection of the object's ground position (between the feet), while the mask's lowest row is the front foot nearer the camera. Removing the old backdrop colour (`estimate_foreground_ml`) lowers the edge colour error of BiRefNet from 14.56 to 11.37 (meadow) and from 12.35 to 9.94 (park); for the key, whose alpha is the larger problem, from 19.0 to 18.8.

Memory: the BiRefNet ONNX run peaks at about 14 GB; run one at a time on a shared machine.

## On the page

List a prepared object as `{"name": "<name>", "path": "data/prepared/<name>", "kind": "object"}` in `web/clips.local.json` (`prep/pair.py` does this for you), then `?obj=<name>&bg=lawn-v1`. Before plan 013 the page could not list prepared objects; the table below was measured from a mirror folder that linked `data/clips/<name>-obj` to the prepared one.

Measured with `tools/measure.py` against each clip's `reference/` (150 frames; prepared with `--height 0.6`, the true size):

| clip | object | error, object box | extra flicker, mean |
|---|---|---|---|
| meadow-v1 | exact (rendered) | 7.65 | 0.224 |
| meadow-v1 | prepared (birefnet) | 9.04 | −1.486 |
| park-v1 | exact (rendered) | 4.67 | −0.050 |
| park-v1 | prepared (birefnet) | 5.88 | −0.562 |

On meadow the prepared object is drawn about 10% smaller than the rendered one (181.7 px/m against 162.8): its pixels per metre come from the mask's height, the rendered clip's from the 3D model. On park the two scales agree (152.5 against 152.3), so there the higher box error comes mostly from the foot point, 18 px from the true one (see above), which shifts the whole object. Why the prepared object's extra flicker is lower than the exact one's on both clips is not explained; a smaller or shifted object inside the fixed box is a guess.

# prep: the object's normals for relighting

`prep/normals.py <folder> --method inflate|model` reads only `<folder>/object/` (the object's colour pictures with alpha, a rendered clip's or one cut out by `prep/object.py`) and writes `<folder>/object_normal_<method>_sheet.png`, laid out like `object_sheet.png`, normals as `n × 0.5 + 0.5` in world coordinates. The page uses it with `?normals=<method>` (`web/README.md`, The user's light). For an object prepared by `prep/object.py` everything it reads (colour, the alpha BiRefNet cut, no tilt) comes from the plain video; for a rendered clip the alpha and the tilt (`camera.theta_deg`) are the engine's. When the folder also has the engine's `object_normal/` (our rendered clips), it prints the mean angle to it; that is never used for the output.

```bash
prep/.venv/bin/python prep/normals.py data/clips/lawn-sunmove-v1 --method inflate      # a few seconds
prep/.venv/bin/python prep/normals.py data/clips/lawn-sunmove-v1 --method model        # about 1.5 min for 30 frames on the CPU
prep/.venv/bin/python prep/test_normals.py                                             # prints ok
```

| `--method` | How |
|---|---|
| `inflate` | the mask blown up like a balloon: height = a sphere's profile over the distance to the mask's edge (radius = the largest distance), smoothed, normals from its slope. No model. |
| `model` | Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf` in `transformers`, plain weights, Apache 2.0, about 100 MB) on each picture over mid-grey gives relative inverse depth; its unknown scale is set so its spread inside the mask equals the inflated surface's; normals from its slope; then each pixel more than 3 px inside the mask becomes the mean of its frame and the two neighbours (the loop wraps). `--no-smooth` skips that. |

The card faces the camera, so normals are turned by the camera's tilt from `clip.json` (`camera.theta_deg`; a prepared object has none and is taken as level).

On `lawn-sunmove-v1` (mean angle to the engine's normals inside the mask; flicker = mean angle between neighbouring frames, inside the mask's interior; the engine's own normals change 1.30° per frame because the robot walks):

| normals | mean angle | flicker |
|---|---|---|
| flat card facing the camera | 41.10° | |
| `inflate` | 23.42° | |
| `model`, no time mean | 29.58° | 1.09° |
| `model` | 29.57° | 0.73° |

Tried and not kept: the metric Depth Anything V2 (Outdoor Base, the one `background.py` uses) with its depth in metres, 67° (its depth inside the cut-out spans about 1 m, far too steep; 38.7° at best with a hand-picked scale); a dedicated normal model (the ones known to work, such as StableNormal or Marigold, need GitHub code or a diffusion run per frame, minutes on the CPU).
