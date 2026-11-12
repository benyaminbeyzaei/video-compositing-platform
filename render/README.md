# render: test clips with exact ground truth

## lawn-v1

```bash
blender -b -P render/lawn_v1.py -- --out data/clips/lawn-v1
```

This builds the scene from nothing (no `.blend` file, no downloads), renders every frame with Cycles on the CPU and encodes the videos. Measured on this machine (14 CPU threads, 32 samples with OpenImageDenoise): about 10 s per background or reference frame and 6 s per object frame. The lawn-v1 frames took 56 min 48 s in total (rendered in two parts), and the encoding about 5 s. Blender prints harmless "cannot change mount namespace" lines.

Options, for tests and partial runs:

| Option | Effect |
|---|---|
| `--frames N` | only frames 0 to N−1 |
| `--frame-list 0,60,130` | only these frames |
| `--scale S` | resolution × S (for example 0.5 gives 640 × 360) |
| `--only background\|reference\|object` | render one layer only |
| `--only markers` | coordinate check: render five marker spheres, print measured and predicted pixel positions |
| `--only encode` | write `clip.json` and `track.json` and encode both videos from frames already on disk |

`clip.json`, `track.json` and the videos are written automatically only by a full run (all 150 frames, scale 1, no `--only`).

### Output in `data/clips/lawn-v1/`

| File | What |
|---|---|
| `background/0000.png` … `0149.png` | the lawn without the object, 1280 × 720 RGB |
| `reference/0000.png` … `0149.png` | the same scene with the object walking the path and casting its shadow, 1280 × 720 RGB |
| `object/0000.png` … `0029.png` | the object alone at (0, 0, 8), transparent, no ground or shadow, a 512 × 512 tile with straight alpha; the animation loops every 30 frames |
| `atlas.mp4` | 1280 × 1232 H.264: background on rows 0–719; below it the colour premultiplied by alpha (columns 0–511), the alpha as grey (512–1023), and the frame code (1024–1279) |
| `reference.mp4` | the reference frames, 1280 × 720 |
| `clip.json` | every scene value: picture, camera, sun, atlas rectangles `[x, y, width, height]`, loop length, object height, tile origin, foot pixel and pixels per metre |
| `track.json` | one entry per frame: true ground position `x`, `z` and the pixels `foot` and `head` (1 m above the foot), computed by Blender |

Both videos: 30 fps, 150 frames, `yuv420p`, bt709 limited range, CRF 14, a key frame every 15 frames, no B-frames, `+faststart`. The frame code is eight 32 × 32 squares starting at (1024, 720): white for 1, black for 0, most significant bit first.

The walk path, at 2 m/s (1/15 m per frame): frames 0–29 Z from 8 to 10 at X = 0; frames 30–59 X from 0 to 2 at Z = 10; frames 60–119 Z from 10 to 6 at X = 2; frames 120–149 X from 2 to 0 at Z = 6. The object never turns.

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

| Level | Scene | What it adds for the compositor |
|---|---|---|
| 1 | Empty flat ground, fixed camera | Nothing can be in front of the object: no occlusion |
| 2 | Static things on the ground (trunk, bench), fixed camera | The object can pass behind something that does not move |
| 3 | Moving occluders or uneven ground, fixed camera | Occlusion changes over time; feet do not follow one plane |
| 4 | Moving camera | Every per-clip value becomes per-frame |
