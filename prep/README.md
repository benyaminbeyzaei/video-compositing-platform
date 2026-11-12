# prep: a background from a plain video

`prep/background.py` takes nothing but a video file and writes everything the live page needs for it into `data/prepared/<name>/`. It never reads a truth file.

| File | What |
|---|---|
| `atlas.mp4` | the video (long side scaled down to 1280 if larger, even sizes) on the top rows, a black band of 512 rows below it, and the frame code (eight 32 × 32 squares, MSB first) at the right end of the band; same settings as `render/README.md` |
| `plate.png` | the clean plate: per-pixel median over 30 evenly spaced frames |
| `clip.json` | the same shape as a rendered clip's, plus `"prepared": true`, `"camera"` (estimated once from the plate, then frozen), `"estimates"` (every single estimate), `"scale_source"`, `"warnings"` and `"sun": null` |

## Set-up

From the repository root:

```bash
uv venv prep/.venv --python 3.12
uv pip install --python prep/.venv/bin/python --index-strategy unsafe-best-match -r prep/requirements.txt
prep/.venv/bin/python prep/test_background.py        # prints ok
```

Model weights (about 2.2 GB) download into `data/weights/hf/` on the first run.

## Run

```bash
prep/.venv/bin/python prep/background.py <video> <name>
prep/.venv/bin/python prep/score_background.py <name>   # only for our rendered clips: compares with data/clips/<name>/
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
| `sky_edge` | the row where the row-mean colour changes most, and how many times stronger it is than any other row | horizon row |

Combining rule: f is the median of the f estimates (only DepthPro gives one). The horizon is `sky_edge` when its strength ratio is at least 3, otherwise the median of the depth-based rows; θ follows from that row and f. h is DepthPro's plane distance when it lies between 0.2 and 50 m, otherwise 1.6 m (`scale_source` says which). A warning is written when the horizon estimates differ by more than 15 px, when the roll is above 1°, or when h was not measured.

A video does not show absolute scale: only the ratio of object height to camera height is visible. `score_background.py` therefore scores h as `h_est / h_true` and scales the true path and object by it before projecting.

MoGe-2 and GeoCalib, the plan's first choices, are installed only from GitHub source, which was not allowed on this machine; DepthPro and Depth Anything come from PyPI's `transformers`.

## On the page

`web/main.js` still loads `data/clips/lawn-v1/` and needs the object tiles of a rendered atlas, so a prepared camera is tried on the page by serving a folder that looks like that path (all inside `data/prepared/<name>/page/`): `web` linked to the repository's `web/`, and `data/clips/lawn-v1/` holding the rendered `atlas.mp4` and `track.json` and a `clip.json` that is the rendered one with `"camera"` replaced by the prepared one. Serve that folder with `python3 -m http.server <port>` and capture with a copy of `tools/capture.mjs` that uses that port.
