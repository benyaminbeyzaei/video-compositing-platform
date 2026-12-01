# Stage contracts

The preparation in `prep/` is cut into stages. Each stage has a fixed output, written here; every way of doing a stage
is one method file `prep/<stage>/<method>.py` with `VERSION` and `run(inputs, out, params)`, and `check(folder)` in
`prep/<stage>/__init__.py` raises `contract.ContractError` when an output breaks this page. `prep/stage.py` runs one
method and then its check:

```bash
prep/.venv/bin/python prep/stage.py <stage> <method> --in name=path ... --out <folder> [--params '<json>']
```

`inputs` names the video or the output folders of earlier stages; `params` are settings, all optional. `prep/run.py`
runs every stage with `--out` set to its own folder in the store, `data/store/<stage>/<key>/` (`prep/README.md`, Configs
and the store), with `cache` set to `data/store/models` and, for shadow, gbuffer and depth, `setup` set to the video's
saved set-up; it writes the record `stage.json` beside the stage's files. No stage writes another stage's file.
`prep/assemble.py` links the stages' files side by side into the run folder `data/runs/<config>/<video>/` and builds the
one file the page reads that no stage owns, `clip.json`, from the stages' JSON files. A param a config may set is
declared with its default in the method's `PARAMS`.

Conventions for every stage (`render/README.md`): pixels with `v` down and `(0, 0)` the top left corner, pixel centres at
`+ 0.5`; world X right, Y up, Z forward, metres; the camera at `(0, h, 0)` tilted down by `theta`, no roll; sRGB colours
in 8-bit pictures; "linear" means sRGB through a 2.2 power. The model outputs are kept in `<folder>/cache/` (see Cache).

## Background

### plate

Method: `median`. Inputs: `video` (a video file). Params: none.

| Output       | Format                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `atlas.mp4`  | H.264 (`render/encoding.py` `ENCODE`), `atlas.width` x `atlas.height`: the video scaled so its short side is 720 if larger (never below, both sides even), at most its first 4096 frames at its own frame rate, on rows `0 .. height-1`; a black band of 512 rows below; the frame code (12 squares of 32 x 32 px, MSB first) at the band's right end                                                                                                                                                      |
| `plate.png`  | RGB, `width` x `height`: the per-pixel median of 30 evenly spaced frames                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| `plate.json` | `source` (the video's file name), `input` (`path`, `size` in bytes, `mtime` in s since 1970), `width`, `height` (px), `fps`, `frames` (frame count after the frame-rate conversion, all frame codes read back), `camera_motion_px` (largest shift of a frame against the plate, px), `warnings` (list of text: the camera moves more than 3 px), `atlas` (`width`, `height`, `background` = `[0, 0, width, height]`, `frame_code` = `[x, y, w, h]` of the code area, `code_bits` = 12, `code_square` = 32) |

Read by: light (`atlas.mp4`, `plate.png`, `plate.json`), movers (`plate.png`, `plate.json`), camera, rows, shadow, gbuffer, depth (`plate.png`), assemble (all of `plate.json`), the page (`atlas.mp4`; the rest through `clip.json`).
Check: every key, `plate.png` of `width` x `height`, `atlas.mp4` of `atlas.width` x `atlas.height`, `fps` in 1..240,
`frames` in 1..4096.

### camera

Methods: `sky_and_depth`; `moge2`, `depthpro2` (the same with MoGe-2 or Depth Pro 2 in DepthPro's place: their
estimates are keyed `moge2_plane`, `moge2_line` or `depthpro2_plane`, `depthpro2_line`; params `model` or `size`) and
`geocalib` (estimates: `geocalib` `{f, up, gravity_uncertainty, focal_uncertainty, theta_deg, roll_deg, horizon_v}`;
param `weights`) and `vjepa_head` (a frozen V-JEPA video model and a trained head read the plate's `atlas.mp4`, with
`plate.json`; estimates: `vjepa_head` `{y, y_per_clip, roll_deg, horizon_v, model_view, step, clip_starts}`: the head's
four numbers `[(v0 - H/2) / H, roll in rad, log(f / H), log h]` averaged and per clip, `model_view` `[x0, y0, w, h]` the
plate's part the model saw, `step` the frame step, `clip_starts` in kept frames; no params; `cache` ignored), the last
four cluster only. Inputs: `plate`. Params: `cache` (default `<out>/cache`).

| Output        | Format                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| ------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `camera.json` | `camera`: `f` (focal length, px), `cx`, `cy` (principal point, px), `h` (camera height, m), `theta_deg` (tilt down, degrees); `confidence`: `"high"` or `"low"` (information only: the camera is the method's own estimate either way, plan 036; folders made before it may also have `occlusion`: `"off"`); `horizon_spread_px` (spread of the horizon rows, px); `scale_source` (text: where `h` came from); `estimates` (every single estimate by method: `depthpro_plane` `{f, theta_deg, roll_deg, h, horizon_v, inlier_share}`, `depthpro_line` `{horizon_v, slope}`, `dav2_line` `{horizon_v}` (files made before `sky_and_depth` version 3 also have `sky_edge` `{horizon_v, strength_ratio, span}`); rows in px, angles in degrees); `warnings` (list of text) |

A video's `camera_height` (`data/inputs/<video>.json`) makes `prep/run.py` replace `camera.h` here, set `scale_source`
to `"given"` and drop the warning that starts with "camera height not measured": the user's correction of this stage's
output, part of its key.
Read by: light (the horizon), shadow, gbuffer, depth (through `metric_depth.camera`, which takes `f` and `theta_deg` from
the saved set-up: the `setup` param, else `web/clips/<page name>.json` `setup` when there is one), assemble.
Check: every key, `f` in 1..10^6, `cx`, `cy` in 0..10^5, `h` in 0.001..10^4 m, `theta_deg` in -90..90, `confidence`
high or low.

### light

Method: `ground_ratio`. Inputs: `plate`, `camera`. Params: none.

| Output       | Format                                                                                                                                                                                                                                                             |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `light.json` | `source`: `"estimated"`; either `constant: true` and `frames: []` (every gain within 3 % of 1), or `frames`: one `{"gain": [r, g, b]}` per atlas frame, the ground's linear brightness relative to frame 0 (frame 0 is exactly `[1, 1, 1]`), rounded to 5 decimals |

Read by: the page (the light over time). Check: `source` and `frames`, constant with no frames or frames with three
gains each in 0..100.

### movers

Methods: `none` (nothing moves: today's path, the page loads nothing extra), `frame_diff` (per frame against the plate)
and `auto` (the default: measures how much moves and takes one of the two). Inputs: `video` (the background video),
`plate`, `light`. Params: none. CPU only, no model.

| Output               | Format                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `movers/movers.json` | `path`: `"none"` or `"frame_diff"`; `method`: the method that ran; `reason` (text: why this path); `measured` (`frame_diff` and `auto`; `auto` only when it measured): `frames_share` (share of frames with a moving blob, 0..1), `pixel_share` (mean share of pixels in moving blobs, 0..1). With `frame_diff` also `atlas` (`width`, `height`: the plate's atlas size), `layer` (`[x, y, w, h]` in atlas pixels: the layer's place in the band, `y` = the picture's height), `scale` (the picture shrunk by this for the layer, at least 2), `row_code` (`offset`, `span`, `rows`: a layer pixel's grey `g` is `offset + round(span * row / rows)` with `row` the moving thing's ground row in picture pixels; `g` below `offset / 2`: nothing moves) |
| `movers/atlas.mp4`   | `frame_diff` only: the plate's atlas made again from the video (the same frames, size, encoding and frame code), with the layer of each frame in its band at `layer`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `movers/movers.png`  | `frame_diff` only: RGB, the layer's size: the frame with the most moving pixels, its moving things tinted red                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |

A moving thing is a blob of pixels that differ from the plate (times the light stage's gain for the frame) by more
than noise and are not shadow-like (darker with the ground's colour); its ground row is the row of its lowest pixel.
Read by: assemble (all of `movers.json`, as `clip.json` `movers`), the page (`movers/atlas.mp4` instead of `atlas.mp4`
when the path is `frame_diff`).
Check: `path`, `method`, `reason`; `path` none or frame_diff; `measured` shares in 0..1; with frame_diff every key,
`movers/atlas.mp4` of `atlas.width` x `atlas.height` holding `layer`, and `movers/movers.png`.

### rows

Methods: `depth_models`; `depthpro2` (Depth Pro 2 in DepthPro's place, param `size`; cluster only). Inputs:
`plate`. Params: `cache`.

| Output            | Format                                                                                                                                                                                                                                                                                          |
| ----------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `depth/rows.png`  | RGB, the plate's size: per pixel its ground row (the image row at which the flat ground is as far away), stored as `row * scale + 1` in 16 bits (high byte red, low byte green, blue 0); 0 = beyond the found ground (sky, far backdrop)                                                        |
| `depth/rows.json` | `recipe` (`{"method": "rows", "version": 1}`), `scale` (16), `rows_ok` (true when usable), `reason` (text, empty when usable), `leftover_rows` (each model's median leftover on the ground, rows, or null when it found no ground), `ground_share` (share of the picture found as ground, 0..1) |

Read by: shadow (both files), the page (`rows_ok`, `scale` and the picture, for hiding the object behind things by
ground row), `tools/build_catalog.py`.
Check: every key, `scale` in 1..256, `ground_share` in 0..1, `rows_ok` true or false, `depth/rows.png` RGB.

### shadow

Method: `scene`. Inputs: `plate`, `camera`, `rows`. Params: `setup` (`{f, theta_deg}` of the saved set-up), else `page` (the
page name for a saved set-up's camera in `web/clips/`, default the out folder's name), `cache`.

| Output                  | Format                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ----------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `shadow.json`           | `sun` (unit vector from the ground towards the sun, world axes, or null when not found), `sun_source` (`"estimated"` or `"default"`), `sun_confidence` (`"high"`, `"medium"`, `"low"` or null), `sun_reason` (text, only when the sun is null), `shadow` (shadowed over lit per colour channel, sRGB, 0..1; `[0.65, 0.65, 0.65]` by default), `shadow_source` (`"estimated"` or `"default"`), `sun_estimates` (the cues: `shadow_share_of_ground`, `march` `{azimuth, elevation, match, peak}`, `base` `{azimuth, elevation, height_m, length_m}` or null, `chosen`, `darkness_from`; angles in degrees, compass 0 = +Z, 90 = +X), `shadow_warnings` (list of text), `shadow_recipe` (`{"method": "shadow", "version": 1, "camera": {f, theta_deg, h}}`) |
| `depth/shadow_mask.png` | mode `1` (one bit), the plate's size: the dark ground regions found                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      |

Read by: assemble (all of `shadow.json` into `clip.json`), `tools/build_catalog.py` (the mask).
Check: every key but `sun_reason`, `sun` a unit vector with Y > 0 or null exactly when `sun_source` is default, three
`shadow` values in 0..1, the recipe's camera plausible, the mask of mode `1`.

### gbuffer

Method: `from_depth`. Inputs: `plate` (a folder with `plate.png`, or a rendered clip with `background/0000.png`),
`camera` (a folder with `camera.json`, or a rendered clip's `clip.json`). Params: `depth_method` (`"agree"` or `"fit"`,
default agree), `exact` (default false; true: a rendered clip's exact depth `depth/0000.exr` instead of the estimate),
`setup` or `page` (as shadow), `cache`.

| Output                                    | Format                                                                                                                                                                                                       |
| ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `gbuffer/depth.png` (`depth_exact.png`)   | RGB, the plate's size, the depth PNG of `tools/make_depth_png.py`: `1/zc` scaled to 0..65535 (0 = infinitely far) in 16 bits, high byte red, low byte green; `1/zc = (256 red + green) / 65535 * inv_zc_max` |
| `gbuffer/normal.png` (`normal_exact.png`) | RGBA, same size: world normal as `n * 0.5 + 0.5`; alpha 0 = nothing to relight (sky, farther than 12 m), else `1 + 254 x` the ground pixel's brightness over the lit ground's at its row (1 off the ground)  |
| `gbuffer/gbuffer.json`                    | per kind, `"estimated"` and/or `"exact"`: `inv_zc_max` (1/m), `depth`, `normal` (the file names), `camera` (`{f, theta_deg, h}` it was made with), `recipe` (`{"method", "version"}`, estimated only)        |

Read by: the page (relighting the background), `tools/build_catalog.py`.
Check: at least one kind; per kind `inv_zc_max` positive, the camera plausible, the depth RGB and the normals RGBA of the
same size.

### depth

Methods: `agree`, `fit`; `depthpro2` (agree with Depth Pro 2 in DepthPro's place, recipe `agree2`, param `size`;
cluster only). Inputs: `plate`, `camera`. Params: `setup` or `page` (as shadow), `cache`.

| Output            | Format                                                                                                                                                                                                                                                                |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `depth/0000.png`  | the depth PNG (as `gbuffer/depth.png`), the plate's size                                                                                                                                                                                                              |
| `depth/0000.json` | `camera` (`{f, theta_deg, h}` it was made with), `recipe` (`{"method": "agree", "agree2" or "fit", "version": 1}`), `inv_zc_max` (the picture's scale, 1/m; `prep/run.py` merges it as `depth: {"inv_zc_max"}` into `web/clips/<page>.json`, where the page reads it) |

Read by: the page (the metric depth test), `prep/run.py` (`inv_zc_max`), `tools/build_catalog.py`.
Check: the picture RGB, every key, the camera plausible, a known method, `inv_zc_max` positive.

## Object

### matte

Method: `birefnet`. Inputs: `video` (a square video, taken as one loop; `prep/run.py` pads and scales it to 512 px,
384 px for loops over 150 frames, at the background's frame rate). Params: `height` (the object's real height, m;
default 1.0).

| Output             | Format                                                                                                                                                                                                                                                                                                                                                            |
| ------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `object/NNNN.png`  | RGBA, `tile.size` square, one per frame from `0000`: the object's colour with straight alpha, 0 outside the mask                                                                                                                                                                                                                                                  |
| `object_sheet.png` | RGBA, `columns x tile` by `rows x tile`: the frames row-major, colour premultiplied by alpha (`tools/make_sheet.py`)                                                                                                                                                                                                                                              |
| `matte.json`       | `source` (the video's file name), `method` (`"birefnet"`), `loop` (frame count), `object_height` (m), `height_source` (`"given"` or `"default"`), `tile`: `size` (px), `foot` (`[x, y]` of the middle of the lowest mask row, px, median over the frames), `px_per_m` (object height in px over `object_height`); `object_sheet`: `{columns, rows, frames, tile}` |

`prep/run.py` passes a video's `object_height` (`data/inputs/<video>.json`) as `height`. Read by: normals (`object/`, `object_sheet` layout), assemble, the page (the sheet, the foot, the
size). Check: every key, `object_height` and `px_per_m` positive, the foot inside the tile, the layout fits `loop` tiles,
every frame RGBA of the tile size, the sheet of the layout's size.

### normals

Methods: `inflate`, `model`. Inputs: `matte` (a folder with `object/` and `matte.json`, or a rendered clip with
`clip.json`). Params: `smooth` (model only, default true: each interior pixel's normal averaged with the frames before
and after).

| Output                             | Format                                                                                                                                                                           |
| ---------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `object_normal_<method>_sheet.png` | RGBA, laid out like `object_sheet.png`: world normals as `n * 0.5 + 0.5` (X right, Y up, Z away from the camera; a prepared object is taken as seen level), alpha = the object's |

Read by: the page (`?normals=model`), `tools/build_catalog.py`. Check: a sheet exists, RGBA, of the matte layout's size
when `matte.json` is in the folder.

## Assembled for the page: `clip.json`

Built by `prep/assemble.py` only, every time `prep/run.py` builds a run.

| Folder     | Keys, in order, and where they come from                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| background | `name` (the folder's name), `prepared: true`, plate.json's `source`, `input`, `version` (1 from `prep/run.py`; older folders in `data/prepared/` may have more), plate.json's `width`, `height`, `fps`, `frames`, camera.json's `camera`, `confidence`, `horizon_spread_px`, `occlusion`, plate.json's `camera_motion_px`, camera.json's `scale_source`, `estimates`, `warnings` (camera.json's, then plate.json's), `sun` (null until the shadow stage ran), plate.json's `atlas`, then every key of shadow.json, then `movers` (all of movers/movers.json, once the movers stage ran) |
| object     | `name`, `prepared: true`, every key of matte.json but `object_sheet`, `sun: null`, `object_sheet`, `input` (the original object video's record, `prep/run.py`; left out for a folder made before records whose cut-out was not made again)                                                                                                                                                                                                                                                                                                                                              |

The page, `app/` (through `tools/build_catalog.py`) and the tools read these keys; their meaning is the stage's.

## Cache

`prep/models.py` keeps the depth models' outputs on a plate in `<cache>/<model>-<first 8 hex digits of the SHA-1 of the
plate's pixels>.npz` (`prep/run.py`: `data/store/models/`) (float32 arrays): `depthpro-…` (depth in m, focal length in px), `dav2-…` (Depth Anything V2
Metric Outdoor Base, m), `depth-anything-v2-large-hf-…` (relative inverse depth). Any stage may read or add to it; it is
never an input of the page. `<cache>` is the `cache` param, by default `<out>/cache`.
