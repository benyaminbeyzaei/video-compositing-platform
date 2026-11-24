# measure.py

Compares the frames our compositor produced with reference frames and prints consistency numbers, plus a frame-time summary.

## Set-up

From the repository root:

```bash
uv venv
uv pip install -r tools/requirements.txt
.venv/bin/python -m pytest tools -q
```

## Example

Make a test clip with the test helpers (a reference and an output shifted 3 px), then measure it:

```bash
rm -rf /tmp/clip
.venv/bin/python -c "
import sys, json, numpy as np; from pathlib import Path; sys.path.insert(0, 'tools')
from test_measure import clip, save
d = Path(sys.argv[1]); d.mkdir(parents=True); frames, track = clip()
save(d / 'ref', frames); save(d / 'out', [np.roll(f, 3, axis=1) for f in frames])
(d / 'track.json').write_text(json.dumps({'frames': track}))
(d / 'times.json').write_text(json.dumps({'fps_target': 30, 'frame_ms': [33.3] * 97 + [100] * 3}))
" /tmp/clip
.venv/bin/python tools/measure.py --out /tmp/clip/out --ref /tmp/clip/ref \
    --track /tmp/clip/track.json --times /tmp/clip/times.json --json /tmp/clip/numbers.json
```

Frames are `0000.png`, `0001.png`, ... with the same size and count in both folders. The object box comes from the track: a square around the object from its head to its foot, with half its size added on every side. Without `--track` it is the whole picture.

`--mask data/clips/park-v1/occluders/0000.png` adds the error inside the part of the object box that the mask (white: an occluder) covers, over the frames where they overlap.

`--detail data/clips/park-v1` adds the **detail** number: the mean brightness-gradient strength inside the object in the output divided by the same in the reference (1.0: as sharp as the truth; below 1: blurrier). The object is the reference's: its alpha tile from `object/` (above half) placed and scaled at the track's foot pixel, shrunk by 2 px so the outline against the background does not count. On meadow-v1 the flat tile matches the walking fox's outline only near X = 0 (about 80 % of the mask is on the fox at frames 0 and 120).

## The results table

`evaluate.py --config <name>` scores one config on the frozen benchmark `bench/v3.json` and writes
`results/<name>.v3.json`; `--compare <a> <b>` prints two side by side with the better side marked, and `--table` writes
`docs/results.md` from the result files. Server running; captures are kept in `data/out/p029-eval/` and reused. What
every score means, the real-time verdict, and how to add a case: `docs/EVALUATION.md`.

```bash
.venv/bin/python tools/evaluate.py --config depthpro-dav2 --port 8000
.venv/bin/python tools/evaluate.py --compare depthpro-dav2 depth-fit
.venv/bin/python tools/evaluate.py --table
```

## Demo videos

`demo.mjs` records the seven demo videos into `data/out/demo/` (1280 × 720, H.264, one caption `.txt` each); `side-by-side` uses `evaluate.py`'s park-v1 captures. Server running:

```bash
node tools/demo.mjs --port 8000
```

## Occlusion tools

- `make_depth_png.py <exr> <png> <bg>`: writes a depth picture for the page and its scale into `web/clips/<bg>.json` (`web/README.md`, Occlusion). Needs `OpenEXR` (in `requirements.txt`).
- `occlusion_pass.mjs`: walks the object along straight lines on the page (server running), with the video and the walk frame held still, and prints the visible share of the object and of its feet per step and the number of visibility flips (a pass behind something gives 2):

```bash
node tools/occlusion_pass.mjs --obj park-v1 --bg park-v1 --port 8000 --pass=0.2,9.6,2.2,9.6 --pass=0.2,8.4,2.2,8.4
```

  With `--screen` a pass is the foot's screen pixels `u0,v0,u1,v1`, turned into metres with the page's camera, so a background prepared with an estimated camera is walked over the same picture positions as its render; `--truth <rendered clip>` also prints the true visible share at those positions, from that clip's exact depth and camera (plan 024, `web/README.md`, The ground-row test):

```bash
node tools/occlusion_pass.mjs --obj eval-park-obj --bg eval-park-bg --port 8000 --screen --truth park-v1 --pass=665.5,360.9,920.8,360.9
```

## Light estimate

Moved to the light stage, `prep/light/ground_ratio.py` (plan 019; plan 026 made it a stage), where plain videos are prepared: `prep/README.md`, Light over time. `estimate_light.py` and `?light=estimated` are gone.

## Studio client

`build_catalog.py` writes `data/catalog/` for the studio client (`app/README.md`): the facts and small media for every item listed in `app/catalog.config.json`; it reads only `data/clips/` and `data/prepared/` and skips media that are up to date. `check_app.mjs` checks the client in Chrome (keyboard, Stage controls and switches, no console errors), or with `--shots <folder>` takes screenshots of every view at two widths in both themes.

`build_article.py` remakes the pictures and loops of the story article (`app/article.html`) in `app/article/`, which are committed: the park pair's stage pictures from the catalogue (run `build_catalog.py` first), the two input videos and the final picture as short loops, and the evaluation pictures, drawn from `tools/evaluate.py`'s captured frames with `measure.py`'s box and difference; it stops if a number it draws differs from the result file's (about 3 minutes). Rerun it when the results change.

## What the numbers mean

Colour differences are mean absolute differences on a 0-255 scale over the three colour channels.

- **error, whole picture**: how far each output frame is from its reference; a high value means the background or the object is off.
- **error, object box**: the same inside the object box; higher than the whole-picture error means the object is placed or blended wrongly.
- **extra flicker, mean**: how much more the object box changes from frame to frame in the output than in the reference; above about 0 means steady flicker.
- **extra flicker, max**: the worst single frame-to-frame jump beyond the reference; a high value means at least one visible pop.
- **flicker spike frames**: frames whose extra flicker is more than three standard deviations above the mean; any entry is a frame to look at, but "none" does not prove there is no flicker: the rule needs more than about 11 frames and misses flicker that repeats often.
- **frame time, median / fps**: the typical time between presented frames; a median above the target frame time means the page is too slow.
- **frame time, 95th percentile and max**: the slow frames; values far above the median mean stutter.
- **frames over 1.5x target**: the share of frames that took more than 1.5 times the target frame time; anything above a few percent is visible stutter.
