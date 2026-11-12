# web: the live page

Plays the test clip `lawn-v1` and draws the object on the lawn, with its shadow, in one WebGL 2 fragment shader. Everything comes from one video, `data/clips/lawn-v1/atlas.mp4` (layout in `render/README.md`), so the background, the object and its shadow always come from the same decoded frame. Plain HTML and JavaScript: no build step.

The object is drawn as a flat card facing the camera. Its shadow uses the same picture on a second card that stands on the foot point and faces the sun, so the shadow has the object's full width. The shadow darkens each colour channel by the ratio in `web/clips/lawn-v1.json`, measured from the reference with `tools/shadow_ratio.py` (below), and its edge gets softer with height above the ground.

## Start

From the repository root (the page loads `data/clips/lawn-v1/`, which must exist; see `render/README.md`):

```bash
python3 -m http.server 8000
```

Open `http://localhost:8000/web/` in Chrome.

## Keys

| Key | Action |
|---|---|
| W / S | move away from / towards the camera, 2 m/s |
| A / D | move left / right, 2 m/s (also 2 m/s with two keys held) |
| H | show or hide X, Z and frames per second |

The object starts at X = 0, Z = 8 m and stays inside X from −6 to 6 and Z from 4 to 30. Speed follows the video's clock, not the screen's frame rate.

## Modes

| Address | What it does |
|---|---|
| `/web/` | the live page |
| `/web/?noobject=1` | the background only |
| `/web/?bench=1` | replays the walk from `track.json` for 600 frames, then shows the median, 95th percentile and maximum time between frames, the skipped and repeated video frames, the graphics renderer, and a text box with `{"fps_target", "frame_ms", "renderer"}` for `measure.py --times`. A red warning means software rendering (SwiftShader or llvmpipe): the times then say nothing about the graphics chip. `window.benchLog` holds `[video frame, time in ms, presentedFrames]` per presented frame, to see where frames were skipped. |

## Capture and measure

The page has `window.renderFrame(i)`: it seeks to frame i, places the object at walk position i, draws, and rejects if the frame code in the picture is not i. `tools/capture.mjs` calls it for every frame through the installed Chrome (Node 24, no browser download). Leave the server running in another terminal, then:

```bash
npm install
node tools/capture.mjs lawn-v1-page                                # all 150 frames to data/out/lawn-v1-page/
node tools/capture.mjs lawn-v1-noobject --query noobject=1         # the background only
node tools/capture.mjs test --frames 0,45,100                      # some frames
node tools/capture.mjs test --port 8005                            # server on another port
```

Measure against the reference (set up `.venv` as `tools/README.md` says):

```bash
.venv/bin/python tools/measure.py --out data/out/lawn-v1-page --ref data/clips/lawn-v1/reference \
    --track data/clips/lawn-v1/track.json --json data/out/lawn-v1-page.json
```

To add frame times, open `?bench=1`, copy the text box into a file, for example `data/out/lawn-v1-bench.json`, and add `--times data/out/lawn-v1-bench.json`.

## Shadow darkness

`web/clips/lawn-v1.json` is written by a script, not by hand. It averages the reference-to-background ratio per colour channel in the shadow next to the feet:

```bash
.venv/bin/python tools/shadow_ratio.py data/clips/lawn-v1 0 45 100 149 > web/clips/lawn-v1.json
```
