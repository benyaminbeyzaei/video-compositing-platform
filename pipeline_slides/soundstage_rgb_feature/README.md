# Soundstage, second version: RGB + features in pass 2

The pages of [`../soundstage`](../soundstage/README.md), with two changes:

1. **Every clip is recorded again with the RGB + features dense head in pass 2.** Depth, normals
   and materials (the G-buffer) on all pages come from the head that reads the 720p frame together
   with the frozen DINOv3-B features of it
   (`data/heads/shared/checkpoints/shared_geometry_bc_dinov3_b_720p.pt`, 1,072,626 parameters).
2. **Pages 9 and 10 set that head against an RGB-only head** (the same decoder with the encoder
   input taken out, trained on the same 12,048 CARLA frames for the same 15 epochs;
   `data/heads/shared/checkpoints/shared_geometry_bc_rgb_only_720p.pt`, 692,722 parameters) to show
   what the frozen features add.

Open `index.html` in Chrome; a double-click is enough, no server. **Keys:** Right arrow next, Left
arrow back, F full screen. Nothing on screen can be clicked. Fonts and media are bundled.

**Where this folder comes from.** The deck as it runs is `index.html`, `deck.css`, `deck.js`,
`fonts/` and `media/`; nothing outside the folder is used. It was built in the research repository
(`video-compositing`, branch `carla-dataset-batch01`, folder `pipeline_slides/`). Paths below that
start with `../soundstage`, `tools/` or `data/` are in that repository: a copy of this folder
elsewhere (a pack, the platform repository) carries the deck without them.

## State on 2026-12-02: the RGB-only head is in, its places are filled

The matched run `rgb_only_geometry_20261201` landed on 2026-12-02 (weights, held-out evaluation,
evaluation on the outside sets). Its numbers and its frames of the three filmed clips are on pages
9 and 10. A second run, `rgb_only_independent_20261201`, had not landed and is not shown.

| Set | Depth error, RGB only | Depth error, RGB + features | Change | Normals, RGB only | Normals, RGB + features |
|---|---:|---:|---:|---:|---:|
| CARLA held out (training domain), 144 frames | 4.36 m | 2.80 m | -35.8 % | 28.09 deg | 23.72 deg |
| KITTI, 436 frames | 8.38 m | 3.72 m | -55.6 % | no ground truth | no ground truth |
| TartanGround, 240 frames | 12.55 m | 8.08 m | -35.6 % | 43.51 deg | 22.85 deg |
| DIODE indoor, 325 images | 12.36 m | 3.50 m | -71.7 % | 56.67 deg | 46.36 deg |
| DIODE outdoor, 446 images | 9.97 m | 9.28 m | -6.9 % | 47.75 deg | 37.14 deg |

Mean absolute depth error and mean normal error, ground truth 0.5 to 100 m, no scale fitting.

The pages draw these from `DECK.pass2` in `media/data.js`. A value that does not exist is drawn as
a reserved place, not as a number: with `RGB_ONLY = None` in `tools/build_media.py` the split
picture shows a green screen marked "RGB-only head, no frames yet" and the bars become dashed,
hatched tracks. To show another run instead, name it in `RGB_ONLY`, point `CHECKPOINTS['rgbonly']`
in `tools/heads_on_film.py` at its weights, and run the two steps given below.

## What differs from the first version, page by page

| # | Page | Change |
|---|---|---|
| - | Title, closing | the same two plain pages without a number: "Tencent mini project" first, "Live demo, Q&A" last |
| 1 | The clip | the same clip (`../soundstage/tools/set_opener.py` sets it in both versions with one command) |
| 2, 4 to 8, 11 | Cover, place, hide, light, surfaces, track, finale | the same pages; all clips recorded again with the RGB + features head in pass 2 |
| 3 | Pipeline | a sign for the dense decoder where two cables meet: the composite itself (pixels) and its DINOv3 features; both run on, side by side, to depth, normals and base colour. Frame time 27.6 ms |
| 7 | Surfaces | text: the decoder reads the features together with the frame |
| 9 | Features help | RGB-only head (left) against RGB + features head (right) on three filmed clips, normals then depth, a sweeping split and a loupe on each side; both read the frame, one reads the tokens |
| 10 | How much the features help | paired bars per data set with the change stamped, normals, the two heads; one sentence of result counted from the data |

Art direction, type and colour are those of the first version ([DESIGN.md](../soundstage/DESIGN.md)).

## How the media was made

Renderer and tools are those of the first version (`../soundstage/tools`); only the pass-2 head is
swapped, the way the platform benchmark of 2026-12-01 does it
(`pipeline.heads.add('geometry_materials', head.predict_frame)`).

```sh
repo=$(git rev-parse --show-toplevel)                # the research repository
work=/some/scratch/renderer
bash ../soundstage/tools/setup_renderer.sh $work     # git archive 3bb8610 icf_demo, link the two frozen encoders
source $work/env.sh
out=$repo/data/heads/shared/demos/pipeline_slides_soundstage_rgb_feature_20261201
OUT=$out/renders RECORD_ARGS="--pass2 $repo/data/heads/shared/checkpoints/shared_geometry_bc_dinov3_b_720p.pt" \
    bash ../soundstage/tools/render_all.sh           # the same 34 clips, about 13 minutes
(cd $RENDERER && $PY $OLDPWD/../soundstage/tools/feature_maps.py $out/renders/park_trunk_layers)
$PY tools/build_media.py --bundle $M                 # atlases, probes, data.js into media/
node ../soundstage/tools/check_deck.mjs --deck .     # headless Chrome check
```

The two heads on the filmed clips of page 9 (both on the same frames, one depth range per clip),
then the comparison page and the numbers:

```sh
(cd $repo && PYTHONPATH=$repo .venv-semantic-eval/bin/python \
    pipeline_slides/soundstage_rgb_feature/tools/heads_on_film.py)
$PY tools/build_media.py --bundle $M --only features data
```

- Every receipt (`renders/*.json`) names the head that ran in pass 2 (`pass2`: checkpoint, what it
  reads, parameters). Placement, visibility, light and shadow code are untouched, so camera,
  foot track and frame counts are the same as in the first version; shading, shadow and the
  passes differ because they are computed from this head's depth, normals and materials.
- `tools/heads_on_film.py` runs with the project's own `compositor` package, which knows the
  RGB-only head. The RGB + features frames it writes are identical to the ones computed on
  2026-12-01 with the renderer's copy of the code (compared frame by frame).
- Numbers on page 10: RGB + features from
  `data/heads/depth_normals/tests/dinov3_b_external_20261128/results.json` and
  `data/heads/shared/tests/dinov3_20261127/geometry_b/evaluation.json`; RGB only from
  `data/heads/depth_normals/tests/rgb_only_geometry_20261201/results.json` and
  `data/heads/shared/tests/rgb_only_geometry_20261201/evaluation.json`. The same frames and masks
  on both sides (the build stops if the frame counts differ).
- The 27.6 ms on page 3 is the mean of the four median worker times with the RGB + features head
  in pass 2 (28.0, 27.7, 27.6, 27.2 ms; RTX PRO 6000, 720p, joint preset,
  `data/heads/shared/tests/platform_rgb_pass2_icf_20261201/results.json`).

## What the pages do not hide

- One training run per head. The gap is large on four of the five sets; on DIODE outdoor it is
  7 %, which one run does not settle.
- The RGB-only head's validation depth error stopped falling after about epoch 8 while its
  training loss kept falling (`data/heads/shared/tests/rgb_only_geometry_20261201/history.json`).
- Page 9 shows three filmed clips without ground truth: the pictures illustrate, the numbers of
  page 10 measure.
- On film the RGB + features head's normals follow the texture of the picture (leaves, bark,
  paving) as well as the surfaces. Page 7 says so.
- The caveats of the first version hold here too: the visibility matte is soft on film,
  relighting on film is a plausible tone and not a measured match, Town02 is the town held out
  whole, the moving-camera scene is CARLA with its poses supplied.

## Check

`node ../soundstage/tools/check_deck.mjs --deck . [--shots DIR] [--pages 9,10] [--no-motion]`
runs the first version's check on this deck (order and numbering of the pages, pages come up on
the arrow keys, videos play, the clip plays once with its sound and stops, nothing clickable, no
errors, no jump in the pipeline page) and two things more: no page and no file of this version
uses a word listed in `check.json`, and the places of the RGB-only head match the data (a value in
the data is drawn, a missing one is marked as reserved, never the other way round).

Credits: as in the first version.
