# Evaluation

**A try that did not work out.** Scoring whole approaches (configs) with this benchmark was tried, and we decided not to
move forward with it: an approach can score badly on the benchmark while what is drawn on the screen looks good, and the
other way round (the story article, section 6, shows a fox that looks right and scores worse than a fox that is missing
from its box). The approaches are compared by eye, on the Stage. The camera scores (`camera.*`) and the scores for hiding
behind things (`rows.order_pct`, `end_to_end.occlusion_share_error`) are kept because they proved useful; they are the
only scores the website shows. The benchmark, its result files and the tools below stay in the repository as the record
of the try.

One command scores one config (`configs/<name>.json`, `prep/README.md`, Configs and the store) on a frozen benchmark
and writes one result file, `results/<config>.<bench>.json`. Two result files compare line by line. The results table
`docs/results.md` is written from the result files.

## Run and compare

A page server from the repository root on a free port, then:

```bash
python3 -m http.server 8000 --bind 127.0.0.1 &
.venv/bin/python tools/evaluate.py --config depthpro-dav2 --port 8000         # results/depthpro-dav2.v3.json
.venv/bin/python tools/evaluate.py --compare depthpro-dav2 depth-fit          # side by side, better side marked
.venv/bin/python tools/evaluate.py --table                              # docs/results.md from results/*.v3.json
```

The command prepares what is missing with `prep/run.py` (the runs
`data/runs/<config>/<video>/`; outputs another config already made are reused from the store), captures the page
headless, runs every score and writes the result. Captures and their numbers are kept in `data/out/p029-eval/` and
reused: the exact clips' under `exact/`, a prepared pair's under `runs/<hash of its runs' store keys>/`, so two configs
with the same outputs share them, and a changed stage gives a new folder. To measure again, delete the folder.

A first run of the config depthpro-dav2, with every stage output already in the store, took about 40 minutes on the development laptop,
nearly all of it captures; a run whose captures exist takes a few minutes (the shadow stills, about 10 minutes, are
also kept per method). A config with a new method runs that stage first (times in `prep/README.md`).

Every prepared config runs its model stages on the cluster's GPU (one NVIDIA L40S type, plan 036), so their stage costs
compare; the command then needs `runtimes.local.json` (`prep/README.md`, Runtimes), or the store already holding those
outputs (plan 036 made them in one job with `tools/cluster_batch.py`). The camera scores and the final picture rate the
same camera: each method's own estimate, never a standard camera put in its place (up to plan 035 a low confidence did
that, so the end-to-end scores of five configs on park-v1 came from one shared camera).

The page benchmark runs without waiting for an idle machine (`tools/bench.mjs --no-wait`), so a busy machine gives
slower page times; the result keeps the load beside them.

## The benchmark

`bench/v3.json` lists the cases; it is the only version kept (Earlier versions, below, says why the first two were not
enough). Each case names its inputs, its truth folder, the walk where there is one, the page variants and which scores
apply:

| inputs | cases | what is scored |
|---|---|---|
| `exact` | lawn-v1, meadow-v1, park-v1, lawn-cloud-v1, lawn-sunmove-v1 | the rendered clip itself on the page, in the seven variants (bare background, plain composite, each feature off, ours); the same for every config, kept as the page's reference |
| `videos` | park-v1 and meadow-v1 from two videos; lawn-v1, lawn-cloud-v1, lawn-sunmove-v1 from a background video; park-movers-v1, park-dolly-v1, park-pullback-v1 from a background video with park-v1's object video | the config's runs of the clip's background frames encoded as a video (and its `object_backdrop.mp4` with the true height 0.6 m): camera, light, shadow, cut-out, final picture, cost; on park-movers-v1 also the moving-things score |
| `stills` | the five depth-test scenes; the five park-sunturn stills and four depth-test scenes | the config's depth method and ground rows on still pictures with exact depth; the shadow method on stills with a known sun |

Plan 045 removed the live green-screen case, together with the live config it scored; no other config's result used it.

### The clips where things move

park-movers-v1 (a ball and a second fox move, fixed camera), park-dolly-v1 (the camera moves 3 m closer) and
park-pullback-v1 (the camera moves back and sideways, things hide and come back), `render/README.md`. Each is scored only
on what has truth that fits a moving scene:

- **camera**: height, tilt and lens never change in these clips, so `horizon_px`, `tilt_deg` and `f_pct` compare with
  the one true value. `walk_px` projects the true walk with the one estimated camera against the true foot pixel of
  every frame, which follows the moving camera: it shows directly how far a fixed camera is off on a moving shot.
- **final picture** (`plain`, `ours`): box, flicker and the overlap error against the rendered reference. The overlap
  uses `occluders/NNNN.png` of every frame when the truth has one per frame (static occluders and movers), else
  `occluders/0000.png`.
- Not scored: shadow and light (no measured darkness for these clips), the occlusion passes (they place the object
  against one fixed depth picture), the cut-out (the same object video as park-v1's case).

The pipeline assumes a fixed camera (one clean plate as a median over time, one camera per video), so bad numbers on
the dolly and pull-back are the expected result, not a bug. How it shows (plan 038's first runs): on park-movers-v1
every config's final-picture box is within 3 % of its park-v1 number, since the median removes the movers; on the dolly and pull-back
the clean plate smears the tree and the bench, the camera errors grow, and depthpro-dav2's overlap error goes from 4.2 to 6.2 (dolly) and
13.1 (pull-back). The plate's camera-motion check does not warn: it finds whole-picture shifts (phase correlation), and a dolly
or a sideways move with parallax gives at most 2.2 px of shift.

### Moving things in front and behind (plan 041)

The `movers` score, on park-movers-v1 only (the one clip with moving things and a fixed camera; park-pullback-v1 has
moving things too, but its camera moves, which the movers stage does not handle), answers: where a moving thing
overlaps the object, is the right one in front?

- **The walk**: park-movers-v1's own walk barely meets the movers on the page, because the estimated camera is far off
  (focal length 2164 px against the true 1244). So the case has a walk of its own, `bench/v3-park-movers-walk.json`, in
  the clip's true metres with the true foot pixel per frame: frames 0-59 at z = 10 m beside the second fox (z = 12 m, so
  the object is in front), 60-89 forward, 90-149 at z = 7 m over the rolling ball (z = 6.2 m, so the ball is in front).
  It is walked with the foot on its true screen pixel, turned into metres with the page's own camera
  (`tools/evaluate.py` `screen_walk`), so the overlaps happen where the truth has them.
- **The score**: three captures along that walk without the cast shadow: the page (`shadow=0`), with hiding off
  (`shadow=0&occlusion=0`: the object over everything) and without the object (`noobject=1`). The object is drawn where
  the second differs from the third; it is shown where the page is nearer the second than the third. Overlap pixels:
  drawn and inside the truth's `movers/NNNN.png`. The truth has the object in front where its distance along the
  camera axis (its card at its true position) is smaller than the exact depth `depth/NNNN.exr` there. `movers_right_pct`
  is the share of overlap pixels shown the right way round; the result also splits it into the pixels where the object
  is truly in front and truly behind.

### Earlier versions

The first version had only scenes where nothing moves and the camera stands still, so it could not show what happens
when things move. The second added the three clips where things move, but had no score for whether a moving thing and
the object hide each other correctly, so the work on moving things could not be measured. The third added that score
and is the one kept; the first two and their result files were removed (plan 046). camera-geocalib's result carries
over its second-version numbers, because its lawn cases need the cluster; its file says so (`carried_over`). As the top of this page says,
scoring whole approaches was given up: only the camera and hiding scores are still used.

## The result file

Top level: `config` and `resolved` (the config with every stage filled in), `bench`, `versions` (each stage method's
`VERSION`), `date`, `machine` (CPU, cores, memory, GPU of the machine that ran the scores). Then `cases` (per case:
`stages`, `end_to_end`, `cost`, and the `runs` used; `cost.stages` has one row per stage of each run: the video, seconds,
seconds per frame where it applies, memory, device and machine), `summary` (one number per score below, over the cases) and
`real_time`. A case from videos also has `movers`: the background's movers record (the path it took, `none` or
`frame_diff`, and why). A case whose runs `prep/run.py` cannot make (a method's own output that breaks a later stage) keeps only
`error` and adds nothing to the summary, so that config's means are over fewer cases.

## The scores

Lower is better unless the table says higher. This table is `BETTER` in `tools/evaluate.py`, which `--compare` reads.

| score | better | what it means |
|---|---|---|
| `camera.horizon_px` | lower | how many pixels the estimated horizon row is off the true one (mean of absolute values over the five clips) |
| `camera.tilt_deg` | lower | how many degrees the estimated downward tilt of the camera is off |
| `camera.f_pct` | lower | how many percent the estimated focal length is off; the field of view follows from it (a longer focal length is a narrower view) |
| `camera.walk_px` | lower | how far, in pixels, the true walk lands from the true foot pixel when projected with the estimated camera (scale by the estimated over the true camera height, which a video cannot show) |
| `depth.order_pct` | higher | for an object placed every 0.25 m from 3 to 15 m, the share of occluder pixels the depth puts on the correct side (in front or behind); the number that matters most for hiding behind things |
| `depth.edge_px` | lower | mean distance in pixels between the outline of what the depth hides and the outline the exact depth hides |
| `rows.order_pct` | higher | the same ordering for the ground rows the page uses on a prepared background (an occluder pixel is in front when its ground row is below the object's foot row) |
| `cutout.alpha` | lower | mean absolute alpha error of the cut-out tile, 0 to 255 |
| `cutout.alpha_edge` | lower | the same in the band around the true edge (where the true alpha is between 0 and 255, widened 3 px) |
| `cutout.alpha_flicker` | lower | how much the alpha error changes from one frame to the next: an unsteady edge |
| `light.max_diff`, `light.mean_diff` | lower | the sun strength the estimated light gives (through the page's rule, with the clip's measured shadow darkness) against the true one per frame: largest and mean difference (1.0 = the sun of frame 0) |
| `shadow.stills_compass_deg`, `shadow.stills_height_deg` | lower | how many degrees the estimated sun's compass direction and height are off, on the nine stills with a known sun |
| `shadow.stills_darkness` | lower | how far the estimated shadow darkness (shadow over lit, per colour channel, mean) is from the measured one, on the park still |
| `shadow.video_*` | lower | the same three on the park background prepared from its video by the config |
| `end_to_end.box` | lower | mean colour difference (0 to 255) in a box around the object between the page's frames and the rendered reference, on the cases from videos; each case also has the plain composite (`plain`, the baseline: no shadow, hard mask, no hiding, no light) on the same runs |
| `end_to_end.flicker` | lower | how far the object box's change from frame to frame is from the reference's, as an absolute value: above 0 flickers, below 0 is stiller than the truth (a frozen or missing object) |
| `end_to_end.overlap` | lower | the colour difference where the object box overlaps the trees and bench of park-v1 |
| `end_to_end.occlusion_share_error` | lower | walking the object past the trunk and bench (four passes, `tools/occlusion_pass.mjs`), the mean difference between the visible share of the object on the page and the true visible share |
| `end_to_end.occlusion_flips_off` | lower | the summed difference between the page's and the truth's number of visibility flips (a pass behind something gives 2) |
| `end_to_end.movers_right_pct` | higher | where a moving thing overlaps the object on park-movers-v1 (bench v3), the share of those pixels where the right one is in front: the object over a thing behind it, the thing over the object when it is nearer (v3, above) |
| `cost.object_seconds_per_frame` | lower | seconds per frame of the object stages of a prepared config (the cut-out and the normals), from the run's records |
| `cost.page_frame_ms_p95` | lower | 95th percentile of the time between new video frames on the page, headless Chrome on the graphics chip (`?bench=1`) |

Each case keeps more than the summary: every stage scorer's full output (walk max, colour errors of the cut-out, the
light's lag, per-scene depth, per-still shadow), the worst frame of the box and flicker, the detail ratio, every variant,
every pass. Cost per stage: seconds, seconds per frame for the frame-by-frame stages, peak memory (on a GPU also `gpu_peak_mb` and `gpu_process_mb`), runtime, device and machine,
copied from the runs' records; for the page, median and 95th percentile of the video-frame and screen-refresh times.

## Real time

The budget is one frame of the video, 1 / frame rate (33.3 ms at 30 fps).

- Each frame-by-frame stage on the object side gets the frames per second it reached and `fast_enough` when its seconds
  per frame are under the budget: the cut-out and the normals (mean seconds per frame from the run's record).
- The page is `fast_enough` when the 95th percentile of its video-frame time is within the budget plus 1 ms: a frame
  presented on time reads 33.4 ms against 33.3 (`docs/REPORT.md`, Frame rate).
- Every config is prepared ahead: `real time: no (prepared ahead)`, with the numbers that show how far each stage is from the budget
  (`times_over_budget`).
- Background stages are prepared once per video and do not count against real time.
- The verdict holds for the machine named in the result only.

## Adding a case: a new bench version

Once merged a bench file never changes: copy `bench/v3.json` to `bench/v4.json`, change `name`, add or change cases,
set `BENCH` in `tools/evaluate.py` to `v4`, score every config again and delete the old bench and result files: only one
version is kept, and results of two versions are not compared.
A rendered case needs a truth folder in `data/clips/<clip>/` as the Blender scripts write it (`render/README.md`):

| score | files the truth folder needs |
|---|---|
| final picture | `atlas.mp4` and `clip.json` (the page plays them), `reference/NNNN.png` (the object really in the scene), `track.json` (the walk and the true foot and head pixels); `occluders/0000.png` (or one `occluders/NNNN.png` per frame where things move) adds the overlap error |
| from videos | `background/NNNN.png` (encoded into the background video) and `object_backdrop.mp4` (the object in front of a plain backdrop); `object/` (exact RGBA tiles) for the cut-out score |
| camera | `clip.json` `camera` and `object_height`, `track.json` (with a moving camera its foot pixels follow the camera of each frame) |
| light | `light.json` (true sun strength per frame) and the measured darkness in `web/clips/<clip>.json` |
| shadow | `clip.json` `sun`; the darkness in `web/clips/<clip>.json` |
| depth, rows, hiding | `depth/0000.exr` (exact depth) and `occluders/0000.png`; for the stills also the models' outputs, `prep/score_depth.py --run <model>` |
| occlusion passes | the passes in metres under `passes` in the bench file, and exact depth |

A case's `scores` names only the scores whose truth exists.

## Real footage later: cheap hand marks

There is no real footage yet; this is only a proposal. A real video has no rendered truth, but a person can mark three
things on one frame in a few minutes, enough for coarse versions of the camera, depth and light scores:

- **a horizon line**: two points on the horizon (or on the vanishing line of the flat ground). Scores the horizon row and
  the tilt, as `camera.horizon_px`.
- **"A is in front of B" pairs**: a few point pairs, each a point on a thing and a point on another thing or the ground,
  and which is nearer. Scores the depth and the ground rows as the share of pairs in the right order, as `depth.order_pct`.
- **a light direction**: a point at the base of a thing and the point where its shadow's tip lies, or "overcast". Scores
  the shadow's compass direction, as `shadow.video_compass_deg`.

Proposed file, `data/clips/<video>/marks.json` beside the video, pixels of frame `frame`:

```json
{
  "frame": 0,
  "horizon": [[12, 241], [1268, 236]],
  "in_front": [{"near": [655, 402], "far": [700, 300]}, {"near": [210, 520], "far": [230, 380]}],
  "light": {"base": [655, 470], "shadow_tip": [890, 520]},
  "marked_by": "initials", "date": "YYYY-MM-DD"
}
```

A bench case would then say `"truth": "data/clips/<video>"` with `"marks": true` and only the scores marks can give.
Two people marking the same frame show how far marks themselves disagree; a difference smaller than that says nothing.
