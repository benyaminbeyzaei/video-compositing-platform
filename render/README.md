# render: test clips with exact ground truth

| Clip               | Level             | Script                                    | What it looks like                                                                                                                   | Full render time                                    |
| ------------------ | ----------------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------- |
| `lawn-v1`          | 1                 | `render/lawn_v1.py`                       | procedural lawn, plain sky, block figure                                                                                             | 56 min 48 s                                         |
| `meadow-v1`        | 1                 | `render/meadow_v1.py`                     | photographed grass, HDRI sky and light, walking fox                                                                                  | 78 min 15 s                                         |
| `park-v1`          | 2                 | `render/park_v1.py`                       | as meadow-v1, plus a tree and a bench the fox passes behind and in front of                                                          | 67 min 45 s                                         |
| `lawn-cloud-v1`    | 1, changing light | `render/lawn_light_v1.py --light cloud`   | lawn-v1 while a cloud passes over the sun                                                                                            | 2 h 03 min 41 s (CPU shared)                        |
| `lawn-sunmove-v1`  | 1, changing light | `render/lawn_light_v1.py --light sunmove` | lawn-v1 while the sun turns 60°                                                                                                      | 1 h 29 min 25 s (CPU shared)                        |
| `park-movers-v1`   | 3                 | `render/moving_v1.py --scene movers`      | park-v1 with a ball rolling in front of the fox's path and a second fox walking behind it                                            | 41 min 23 s for all three at once, one L40S (below) |
| `park-dolly-v1`    | 4                 | `render/moving_v1.py --scene dolly`       | park-v1's layout 1.5 m further away and a pole; the camera moves 3 m forward                                                         | (same job)                                          |
| `park-pullback-v1` | 4                 | `render/moving_v1.py --scene pullback`    | park-v1 with a crate for the bench; the camera moves back and right, a fox walks behind the crate, a ball rolls out of view and back | (same job)                                          |
| `park-sunturn-v1`  | 2, five stills    | `render/park_v1.py --sunturn`             | park-v1 with the sun turned 0° to 60° in 15° steps, empty and with the fox                                                           | about 3.5 min                                       |

All the scripts take the same options (below) and write the same files; the code they share is in `render/common.py`. `meadow_v1.py` and `park_v1.py` read downloaded CC0 files from `data/assets/`, listed with their sources in `render/ASSETS.md`.

## lawn-v1

```bash
blender -b -P render/lawn_v1.py -- --out data/clips/lawn-v1
```

This builds the scene from nothing (no `.blend` file, no downloads), renders every frame with Cycles on the CPU and encodes the videos. Measured on the development laptop (14 CPU threads, 32 samples with OpenImageDenoise): about 10 s per background or reference frame and 6 s per object frame. The lawn-v1 frames took 56 min 48 s in total (rendered in two parts), and the encoding about 5 s. Blender prints harmless "cannot change mount namespace" lines.

Options, for tests and partial runs:

| Option                                 | Effect                                                                                     |
| -------------------------------------- | ------------------------------------------------------------------------------------------ |
| `--frames N`                           | only frames 0 to N−1                                                                       |
| `--frame-list 0,60,130`                | only these frames                                                                          |
| `--scale S`                            | resolution × S (for example 0.5 gives 640 × 360)                                           |
| `--only background\|reference\|object` | render one layer only                                                                      |
| `--only markers`                       | coordinate check: render five marker spheres, print measured and predicted pixel positions |
| `--only encode`                        | write `clip.json` and `track.json` and encode both videos from frames already on disk      |

`clip.json`, `track.json` and the videos are written automatically only by a full run (all 150 frames, scale 1, no `--only`).

### Output in `data/clips/lawn-v1/`

| File                               | What                                                                                                                                                                  |
| ---------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `background/0000.png` … `0149.png` | the lawn without the object, 1280 × 720 RGB                                                                                                                           |
| `reference/0000.png` … `0149.png`  | the same scene with the object walking the path and casting its shadow, 1280 × 720 RGB                                                                                |
| `object/0000.png` … `0029.png`     | the object alone at (0, 0, 8), transparent, no ground or shadow, a 512 × 512 tile with straight alpha; the animation loops every 30 frames                            |
| `atlas.mp4`                        | 1280 × 1232 H.264: background on rows 0–719; below it the colour premultiplied by alpha (columns 0–511), the alpha as grey (512–1023), and the frame code (1024–1279) |
| `reference.mp4`                    | the reference frames, 1280 × 720                                                                                                                                      |
| `clip.json`                        | every scene value: picture, camera, sun, atlas rectangles `[x, y, width, height]`, loop length, object height, tile origin, foot pixel and pixels per metre           |
| `track.json`                       | one entry per frame: true ground position `x`, `z` and the pixels `foot` and `head` (the object height above the foot), computed by Blender                           |

Both videos: 30 fps, 150 frames, `yuv420p`, bt709 limited range, CRF 14, a key frame every 15 frames, no B-frames, `+faststart`. The frame code is eight 32 × 32 squares starting at (1024, 720): white for 1, black for 0, most significant bit first.

The walk path, at 2 m/s (1/15 m per frame): frames 0–29 Z from 8 to 10 at X = 0; frames 30–59 X from 0 to 2 at Z = 10; frames 60–119 Z from 10 to 6 at X = 2; frames 120–149 X from 2 to 0 at Z = 6. The object never turns.

## meadow-v1 and park-v1

```bash
blender -b -P render/meadow_v1.py -- --out data/clips/meadow-v1
blender -b -P render/park_v1.py -- --out data/clips/park-v1
```

The render times in the table were measured while another job shared the CPU (12–36 s per frame; about 11–18 s on an idle machine). Same outputs as lawn-v1, with these differences (every value is also in each `clip.json`):

|                                       | meadow-v1                                                                                                                              | park-v1                                                         |
| ------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------- |
| Camera                                | h = 1.4 m, θ = 6°, lens 28 mm, f = 995.56 px                                                                                           | h = 1.7 m, θ = 10°, lens 35 mm, f = 1244.44 px                  |
| Sky and light                         | HDRI `meadow_2`, turned 120° so the sun is behind-left of the camera                                                                   | HDRI `green_point_park`, turned 25°, sun behind-right           |
| Ground                                | `leafy_grass` texture (2 m repeat) with its normal map, tinted green at grazing angles; 300 low grass clumps 2.9–4.6 m from the camera | the same, clumps 3.4–4.6 m                                      |
| Object                                | Quaternius fox, 0.6 m tall, walk cycle stretched to 30 frames, heading 45° (away and right)                                            | the same fox, heading 156° (towards the camera, a little right) |
| Walk path (x, z), 2 m/s               | (−2.6, 5.0) → (2.0, 9.6) → (5.5, 9.6)                                                                                                  | (−2.1, 9.75) → (2.55, 9.55) → (−0.85, 5.4)                      |
| Occluders                             | none                                                                                                                                   | tree trunk at (1.2, 9.0), bench centre at (−1.7, 6.7)           |
| Reference position of the object tile | z = 6                                                                                                                                  | z = 8                                                           |

- **Sun:** the HDRI pixels brighter than 50 (the sun disk) are clamped away and replaced by a sun lamp pointing at their energy-weighted centre, with the same irradiance. `clip.json` `sun` is that lamp's direction (ground towards the sun).
- **The fox never turns,** so that the object tile matches the reference at every frame. So it walks at an angle to its heading (meadow: 0° then 45°; park: 63° on both stretches).
- **park-v1 path:** walking right behind the bench (about frames 0–12: the fox starts hidden behind it and walks out) and behind the trunk (about 45–57), then forward-left in front of the trunk (about 94–118) and in front of the bench (about 146–149). The frame ranges are where a 1.2 m × 0.3 m box around the fox overlaps the occluder in the picture. 10 m of walking only fits all four passes with the occluders 0.3 m closer together than the first sketch, (1.5, 9) and (−2, 7).
- **Background:** nothing in these scenes moves, so `background/0000.png` is rendered once and copied to the other 149 frames.
- **`object_backdrop.mp4`:** the object's 30-frame loop at the reference position in front of a mid-grey floor and wall (sRGB 128), with its shadow, 512 × 512, the same encoding as the other videos. It shows what an object video looks like without an exact matte.
- **park-v1 only:** `depth/0000.exr`, one float channel, the distance along the camera axis (`zc`, metres) of the background at each pixel centre (sky: 1e10), from Cycles' depth pass with one ray per pixel centre; and `occluders/0000.png`, white where the tree (trunk and leaves) or the bench is. A full run prints a depth check on five ground pixels against the formula. `--only depth` makes just these two files.
- **Options** as for lawn-v1, plus `--only backdrop` (and `--only depth` for park-v1).

## park-movers-v1, park-dolly-v1, park-pullback-v1 (things move, plan 038)

```bash
blender -b -P render/moving_v1.py -- --scene movers   --out data/clips/park-movers-v1
blender -b -P render/moving_v1.py -- --scene dolly    --out data/clips/park-dolly-v1
blender -b -P render/moving_v1.py -- --scene pullback --out data/clips/park-pullback-v1
```

park-v1's scene, sky, sun, camera height, tilt and lens, and the same fox walking park-v1's path (the dolly: the path
and the layout 1.5 m further away). The scene list is `SCENES` in `render/moving_v1.py`; every value is also in each
`clip.json` (`movers` lists each moving thing's size and its ground position at frames 0, 30, …, 149).

| Clip               | Camera                                                                    | What moves or hides                                                                                                                                                                                                                                                                                                                         |
| ------------------ | ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `park-movers-v1`   | fixed, as park-v1                                                         | a ball (0.2 m radius, red and white) rolls left to right at z = 6.2 m over frames 30–140, in front of the fox about frame 100; a second fox 0.9 m tall walks right to left at z = 12 m, behind the fox about frame 51                                                                                                                       |
| `park-dolly-v1`    | moves 3 m forward (z 0 → 3 m) at constant speed                           | a pole 3 m tall at (2.6, 7.0) leaves the picture on the right (gone from frame 112), the grass clumps leave it at the bottom; tree at (1.2, 10.5), bench at (−1.7, 8.2)                                                                                                                                                                     |
| `park-pullback-v1` | moves 2.5 m back and 1.2 m right ((0, 0) → (1.2, −2.5)) at constant speed | a crate (1.8 × 1.2 × 1.5 m, 0.8 m above the ground) stands in the bench's place, because the bench's open seat would show what is behind it; a fox 0.6 m tall walks left to right at z = 7.8 m, fully hidden behind the crate in frames 24–39 and shown again; a ball rolls right out of the picture (out of view in frames 47–86) and back |

What is different from park-v1:

- **The camera of every frame**: `track.json` frames have `"camera": {"x", "z"}`, the camera's ground position (the camera
  only slides: height, tilt and lens never change and it never turns). `clip.json` `camera` is frame 0's, at (0, 0) as
  in every clip, with `"moves"` saying so. The pinhole formula below takes X − camera x and Z − camera z.
- **Every background frame is rendered** (`static_background` is off), and the full run writes `depth/NNNN.exr` and
  `occluders/NNNN.png` for all 150 frames (static occluders and movers), plus **`movers/NNNN.png`**: white where a moving
  scene object is. `--only depth` makes these three folders.
- `object/`, `object_backdrop.mp4` and the tile use frame 0's camera, so the object video is park-v1's.
- **GPU**: with `RENDER_DEVICE=OPTIX` (or `CUDA`) in the environment Cycles renders on the GPU; without it on the CPU as
  before. `render/cluster_render.sbatch` renders all three clips on one cluster L40S (test frame first; Blender 5.3
  unpacked in `~/vc/tools`, the cluster's own is 4.0). Job 3745123: the three full runs side by side on one L40S took
  41 min 23 s (6 to 9 s per frame each, about 2.5 s per frame for the three together, 32 samples with denoising), then
  about 10 min to copy the 2 GB of frames to the laptop.
- **Checks**: `--only markers --frame-list 149` on the dolly measures the markers with frame 149's camera: worst error
  0.26 px; the pull-back on frame 120: 0.21 px (both PASS, half size).
- The pull-back's grass clumps end at the sides of the picture once the camera has moved back: they are placed only where
  park-v1's camera sees them.

## park-sunturn-v1 (five stills, the sun turned)

Truth for relighting the background (`web/README.md`, The background follows the light): park-v1's scene with its sun turned 0°, 15°, 30°, 45° and 60° about the vertical, same height and strengths. Three runs, about 21 s per still on an idle machine:

```bash
blender -b -P render/park_v1.py -- --sunturn --out data/clips/park-sunturn-v1 --frames 5 --only background
blender -b -P render/park_v1.py -- --sunturn --out data/clips/park-sunturn-v1 --frames 5 --only reference
blender -b -P render/park_v1.py -- --sunturn --out data/clips/park-sunturn-v1 --frames 5 --only sunturn_files
```

- `background/0000.png` … `0004.png`: the scene without the fox; the tree's shadow swings from left-behind the trunk to right of it. Still 0 is park-v1's background (largest difference 2, mean 0.0003, Cycles' own noise).
- `reference/0000.png` … `0004.png`: the same with the fox standing at park-v1's frame-51 place (behind the trunk), in walk pose k (as the page shows object frame k on frame k).
- `clip.json` and `track.json` like park-v1's, cut to 5 frames (the fox's place in every frame), plus `"sunturn_deg"`; `light.json` with each still's sun. No `atlas.mp4`: the tests use park-v1's background on the page with `?turn=`.
- Without `--sunturn` `park_v1.py` renders as before: a 2-frame half-size background differs from the old script's by at most 1 on 280 pixels, less than two runs of the old script differ from each other (1 on 357 pixels).

## depth-test-v1 (stills with exact depth, plan 021)

Test pictures for the background's depth estimate (`prep/score_rows.py`; plan 021's bake-off, `prep/README.md`, Depth for occlusion): park-v1's scene with other occluders or another camera, one background frame each. About 15 to 22 s per still on an idle machine:

```bash
for s in two-trunks bench-box pole-bush low-wide; do
  blender -b -P render/park_v1.py -- --depthtest $s --out data/clips/depth-test-v1/$s --only depthtest
done
```

| scene        | camera                                        | occluders `(model, x, z, turn°, scale)`                                                                   |
| ------------ | --------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `two-trunks` | as park-v1                                    | the tree at (0.2, 6.5), the tree turned 70° at (1.0, 11.5): the near trunk partly in front of the far one |
| `bench-box`  | as park-v1                                    | the bench turned 90° (end-on) at (−1.2, 7.0), a 60 × 50 × 40 cm box at (0.9, 4.6)                         |
| `pole-bush`  | as park-v1                                    | a pole 3 m tall and 8 cm thick at (0.8, 7.5), the tree scaled 0.4 at (−1.2, 6.5) as a leafy bush          |
| `low-wide`   | h = 1.0 m, θ = 4°, lens 20 mm (f = 711.11 px) | the tree at (−4.0, 6.5) and the bench turned 30° at (2.6, 4.5), near the picture's edges                  |

Each folder has `background/0000.png`, `depth/0000.exr`, `occluders/0000.png` (as park-v1's) and `clip.json` (the true camera, `"frames": 1`, `"depth_test"` and the occluder list). `data/clips/depth-test-v1/park-v1/` is a copy of park-v1's still, depth, mask and `clip.json`; `garden/` holds the garden recording's plate and its estimated `clip.json` (no truth). The depth check on low-wide prints FAIL: its five fixed check pixels land on grass clumps with this camera; prep/depth.py's ground formula agrees with the depth pass to 0.002 % on a bare ground pixel of every still. Without `--depthtest` the script renders exactly as before (a half-size background differs from the old script's by at most 1 on 387 pixels, Cycles' own noise).

## lawn-cloud-v1 and lawn-sunmove-v1 (changing light)

```bash
blender -b -P render/lawn_light_v1.py -- --light cloud --out data/clips/lawn-cloud-v1
blender -b -P render/lawn_light_v1.py -- --light sunmove --out data/clips/lawn-sunmove-v1
```

Everything is as in lawn-v1 (scene, camera, figure, path, outputs, options). Only the light changes from frame to frame. Both full renders ran while another worker's jobs shared the CPU (12–40 s per frame instead of about 6.5 s on an idle machine, which would be about 75 min for both clips).

| Clip              | Light over frames 0–149                                                                                                                                                                                                                                                                       |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lawn-cloud-v1`   | Sun direction fixed. Sun strength 0.625 + 0.375 · cos(2π f / 149): 1.0 at frame 0, 0.25 at frame 74.5, 1.0 at frame 149. The sky stays the same, so in the middle shadows are weaker and bluer. The lit lawn is 1.75 times darker at frame 75 than at frame 0.                                |
| `lawn-sunmove-v1` | Sun strength fixed. The sun turns about the vertical at constant speed, 60° from frame 0 to 149, height unchanged: the shadow swings from pointing right-back to pointing right-front (towards the camera). A stress test for the shadow's direction; a real 5-second video does not do this. |

What is different from lawn-v1:

- **`light.json`**: `{"frames": [{"sun": [x, y, z], "sun_strength": k, "sky_strength": s}, …]}`, one entry per frame. `sun` is the unit vector from the ground towards the sun in project coordinates; the strengths are relative to frame 0 (1.0 and 1.0 there). `clip.json` `light_frame0` holds frame 0's absolute Blender values (sun 4.0 W/m², sky background 0.8).
- **`clip.json` `complexity`** has `"light": "changing"`. A clip without that field has fixed light.
- **`object/`** shows the object under frame 0's light only (what an object video gives: the object under some other, fixed light); `reference/` shows it under the changing light.
- **`object_albedo/`** (only in clips rendered before plan 020): the diffuse colour pass; nothing reads it, so it is no longer written.
- **`object_normal/0000.png` … `0029.png`**: its shading normal from Cycles' normal pass, in project coordinates (X right, Y up, Z away from the camera), stored as n · 0.5 + 0.5, with the object's alpha. The figure's parts are smooth-shaded, so the box faces bend near their edges. Both are exact engine values, the "known-correct input" for comparing estimates; they are not an input the course bonus allows.
- **More options**: `--only light` writes `light.json`; `--only passes` renders `object_normal/`. Both run in a full run.
- The shared code reads the light from `Clip(light=…)`, a function from frame number to (sun, sun strength, sky strength); clips without it are unchanged.

Preview (pictures in each clip's `preview/`: background 0 and 75, reference 0, 75 and 149, and `reference_1s.mp4` of frames 60–89):

```bash
k=cloud  # or sunmove
blender -b -P render/lawn_light_v1.py -- --light $k --out data/clips/tmp/prev-$k --only background --frame-list 0,75
blender -b -P render/lawn_light_v1.py -- --light $k --out data/clips/tmp/prev-$k --only reference --frame-list 0,$(seq -s, 60 89),149
T=data/clips/tmp/prev-$k; P=data/clips/lawn-$k-v1/preview; mkdir -p $P
for f in 0000 0075; do cp $T/background/$f.png $P/background_$f.png; done
for f in 0000 0075 0149; do cp $T/reference/$f.png $P/reference_$f.png; done
ffmpeg -v error -y -framerate 30 -start_number 60 -i $T/reference/%04d.png -frames:v 30 \
  -vf scale=out_color_matrix=bt709:out_range=tv,format=yuv420p -c:v libx264 -crf 14 -g 15 -bf 0 \
  -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 -color_range tv \
  -movflags +faststart $P/reference_1s.mp4
```

### Coordinates

X right, Y up, Z forward away from the camera, in metres. The ground is Y = 0. The camera is at (0, h, 0), pitched down by θ, with no roll and no turn. Pixel (u, v): u right, v down, origin at the top-left corner of the picture. Coordinates are continuous, so pixel (i, j) covers [i, i+1) × [j, j+1) and its centre is (i + 0.5, j + 0.5). A point (X, Y, Z) lands on:

```
yc = (h − Y)·cos θ − Z·sin θ
zc = (h − Y)·sin θ + Z·cos θ
u  = cx + f·X / zc
v  = cy + f·yc / zc
```

lawn-v1: h = 1.6 m, θ = 8°, f = 35 × 1280 / 36 = 1244.44 px, cx = 640, cy = 360. Blender has Z up, so the script maps (X, Y, Z) to Blender (X, Z, Y). The `--only markers` check confirms the mapping: the worst error is 0.14 px.

### Complexity level

Each clip states how hard it is to composite into, so results are compared like with like. lawn-v1 is level 1: `"complexity": {"level": 1, "ground": "flat", "occluders": "none", "camera": "fixed"}`.

| Level | Scene                                                    | What it adds for the compositor                           |
| ----- | -------------------------------------------------------- | --------------------------------------------------------- |
| 1     | Empty flat ground, fixed camera                          | Nothing can be in front of the object: no occlusion       |
| 2     | Static things on the ground (trunk, bench), fixed camera | The object can pass behind something that does not move   |
| 3     | Moving occluders or uneven ground, fixed camera          | Occlusion changes over time; feet do not follow one plane |
| 4     | Moving camera                                            | Every per-clip value becomes per-frame                    |
