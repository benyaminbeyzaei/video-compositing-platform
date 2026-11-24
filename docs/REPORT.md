# Interactive video compositing: report

Every number comes from `results/depthpro-dav2.v1.json` (written by `tools/evaluate.py`, marked "results"; `docs/EVALUATION.md`), from `docs/results.md`'s further sections, or from a plan's `Result` section (marked "plan NNN").

## 1. The task and our approach

The task: insert an object into a background video so that it belongs there, consistently from frame to frame, while the user moves it in real time. Entries are ranked on consistency, then resolution and detail against a public compositing baseline, then frame rate, with a bonus for user-controlled light. Ours runs in Chrome; the object walks with W, A, S, D.

Approach: prepare once offline, freeze every per-clip value, composite live in one shader. Offline we estimate the background's camera, one depth picture and its light, and cut the object out of its video into one sheet of pictures with surface normals. Frozen values cannot flicker. One WebGL 2 fragment shader draws the video frame, the object as a flat card at its foot point, a cast shadow (the same picture on a card facing the sun), occlusion against the frozen depth, and shading by the scene's or the user's light.

To measure it we rendered five Blender clips with exact ground truth: `lawn-v1` (a robot), `meadow-v1` and `park-v1` (a fox; park has a tree and a bench), `lawn-cloud-v1` and `lawn-sunmove-v1` (changing light), each with a reference: the object rendered into the scene.

## 2. How to run it

The demo on a rendered clip, and from two video files (fixed-camera background; object in front of a plain backdrop):

```bash
python3 -m http.server 8000 --bind 127.0.0.1    # then http://127.0.0.1:8000/web/?obj=park-v1&bg=park-v1
prep/.venv/bin/python prep/run.py --config depthpro-dav2 --background mybg --object myobj   # videos in data/inputs/
```

`run.py` prints the page address. Set-up and keys: `README.md`, `web/README.md`. `tools/evaluate.py --prepare` makes the two pairs from plain videos (the runs `depthpro-dav2.meadow-v1`, `depthpro-dav2.park-v1` and their `-obj`; before plan 028 `eval-meadow`, `eval-park`: the rendered backgrounds encoded as videos and the objects' backdrop videos; 41 min), then `tools/evaluate.py` regenerates the results (a full run with `--force`: 36.0 min; every rendered-clip row came out identical to the previous run, plan 020); `tools/demo.mjs` records the seven demo videos into `data/out/demo/`.

## 3. Results

### Consistency and accuracy (results)

Object-box error: mean absolute colour difference (0 to 255) around the object against the reference, over 150 frames. Extra flicker: how much more that box changes between frames than in the reference; zero matches the reference, negative means it changes less (the bare background is the most negative). The **plain composite** is the baseline: segmentation plus alpha compositing, the object pasted with alpha cut at 0.5, no shadow, no occlusion, no relighting (`?shadow=0&mask=hard&occlusion=0&light=off`). Full table: `docs/results.md`.

| clip | bare background | plain composite | **ours** | ours from plain videos | extra flicker mean / max, plain → ours |
|---|---|---|---|---|---|
| lawn-v1 | 7.615 | 3.735 | **3.419** | | 0.310 / 1.401 → 0.412 / 1.384 |
| meadow-v1 | 8.572 | 7.857 | **7.648** | 9.588 | −0.032 / 1.627 → 0.224 / 1.591 |
| park-v1 | 5.256 | 4.862 | **4.416** | 6.148 | −0.237 / 3.744 → −0.315 / 0.927 |
| lawn-cloud-v1 | 6.825 | 4.143 | **3.115** | | 0.755 / 2.455 → 0.407 / 1.322 |
| lawn-sunmove-v1 | 7.110 | 4.503 | **3.715** | | 0.615 / 2.214 → 0.476 / 1.512 |

- Ours is below the plain composite on every clip, most where the light changes.
- Flicker: ours is closer to the reference on cloud and sunmove, **further from it on lawn-v1 and meadow-v1**. On lawn-v1 the shadow causes most of it: shadow off gives 0.207. On park-v1 the worst pop drops from 3.744 to 0.927 (the fox no longer pops out of the bench), while the mean moves slightly further from zero.
- On park-v1 the error where the object overlaps the tree and bench drops from 4.813 (occlusion off) to 3.068.
- **The "ours" rows use the renderer's exact camera, sun, depth, normals and light**, and a shadow darkness measured from the reference. They show the compositing, not the estimation. The "from plain videos" rows use none of that: `prep/` made both from two videos, given only the object's height.

Each feature's worth (ours with it off, minus ours): shadow +0.10 to +0.22 on all clips; soft edge +0.06 to +0.10 (the hard mask also raises flicker on every clip); occlusion +0.25 on park-v1; relighting +0.82 on cloud, +0.96 on sunmove.

### Resolution and detail (results)

The page draws at the background's size: 1280 × 720 for every rendered clip. Prepared backgrounds keep 720 lines on the short side and are never scaled up (plan 016).

Detail: mean brightness-gradient strength inside the reference's object mask, page over reference (1.0 = as sharp as the truth). It is valid only where the reference's object has the flat picture's outline, the robot clips: lawn-v1 0.872 (plain composite 0.899), lawn-cloud-v1 0.841, lawn-sunmove-v1 0.829, so 13 to 17 % less sharp. Relighting lowers the object's contrast too (off: cloud 1.103). On the fox clips the outline differs, so the number measures that mismatch and is not reported (park-v1 reads 1.25).

### Frame rate

A frame costs 0.4 to 0.6 ms of CPU for the video upload, 0.1 to 0.3 ms to draw, and 0.7 to 1.0 ms of GPU in a window or 3.2 to 3.9 ms headless (plan 015). With every feature on, **headless Chrome on the development laptop's Intel graphics** gave a video-frame median of 33.3 ms, 95th percentile 33.4 ms and 0 to 3 skipped of 600 in all 15 runs (plan 015). The page now also draws on screen refreshes where something changed, so the keys respond at 60 Hz even on a 25 fps clip: refreshes 16.7 ms, video frames 33.4 ms at the 95th percentile in 11 of 12 runs on 30 fps clips (one: 50 ms) (plan 016; details in `web/README.md`).

**These are headless numbers only.** The visible window was measured on a locked screen and is bimodal; a plain `<video>` without WebGL drops frames the same way there, so that is Chrome's video presentation, not the page (plan 015). **No visible window on an unlocked screen and no course GPU were measured.**

### Which estimate costs the most

The **focal length**. Correcting it lowered the object-box error on a prepared lawn from 5.136 to 3.912 (plan 011). On meadow-v1 it is 80.7 % too long, the walk lands 261.4 px from the true foot, and **the confidence still says "high"**: it judges only the horizon (plan 017). So "from plain videos" on meadow-v1 (9.588) is near the bare background: the fox is mostly outside the box. On park-v1 the field-of-view limits bring it to −1.2 % and 10.8 px, with confidence "low", so occlusion starts off (plan 017). The camera height is never measured: DepthPro's guess or 1.6 m, so the object's size is set by hand (plan 009).

### Background depth

The depth picture of a prepared background decides when the object goes behind things and feeds the relighting. Plan 021 chose its method by measurement on six stills: park-v1 and four new renders with exact depth (two trunks one partly in front of the other, a bench end-on with a low box, a thin pole and a small leafy tree, a low wide-angle camera with occluders at the edges), plus the real garden plate for looking at only (`prep/score_depth.py`, `data/clips/depth-test-v1/`). The main measures: **ordering**, the share of occluder pixels put on the correct side of an object placed every 0.25 m from 3 to 15 m; and **edge**, the distance between the page's hiding mask and the true one. Averaged over the five scenes with truth:

| depth | ordering % | edge px | occluder depth error, median | normals ° |
|---|---|---|---|---|
| old: Depth Anything V2 Metric Outdoor Base, scale and offset fitted to the ground | 90.5 | 23.48 | 15.0 % | 54.0 |
| best single model, Apple DepthPro, monotone remap to the ground | 94.2 | 8.05 | 6.8 % | 40.0 |
| **new: DepthPro and Depth Anything V2 Large, each remapped, mean 1/zc** | **94.1** | **4.37** | **4.6 %** | **36.5** |

Nine models were compared (Depth Anything V2 Small, Base, Large, Metric Outdoor Base and Large; DepthPro; ZoeDepth; DPT-Large; Marigold). The **monotone remap** maps a model's value to 1/zc through the ground's rows, which on flat ground the camera fixes exactly; it cut the ground's 90th-percentile error from about 27 % to 3 to 7 %. Tried and **not kept**, each with its numbers in `prep/README.md`: layering by ground contact (each standing thing set to the ground's depth where it touches it; better edges on some scenes, worse ordering on four of five), snapping depth edges to the picture's with a guided filter (worse at every setting), a third model in the agreement, and a wider occlusion band where the models disagree (no fewer flips). The new depth is better on ordering and edges in every scene. On the page: park-v1's pass behind the trunk now flips 2 times like exact depth (3 before); on the two-trunk scene the old depth hid a fox 12.5 m away behind the 6.5 m trunk (visible share 0.21 against 1.00 true), the new one does not (1.00). The scripted park-v1 walk hardly tells them apart (overlap-region error 3.146 old, 3.137 new, 3.068 exact). With the new depth, relighting park-v1's background beats doing nothing on the whole picture at every sun angle (at 60°: 4.461 against 4.567; the old depth lost, 4.746; `docs/results.md`, Background relighting, plan 022), and in the light demo the bench's speckles and the flecks around the trunk are gone. A remap that also depends on the image column (DepthPro's ground error drifts about 3 % from left to right on two scenes) was tried in plan 022 and **not kept**: ordering 94.1 → 94.2 %, but edges 4.37 → 4.44 px, and clearly worse edges on pole-bush (8.29 → 10.24 px) and bench-box (1.50 → 1.83 px) (`prep/README.md`). The results table (Consistency and accuracy) does not move with the depth: none of its rows reads the estimated depth (the rendered clips use the engine's depth, the pairs from plain videos have no depth picture, and the G-buffer is used only when the light is turned); rerun in plan 022, all 37 rows are identical.

**All of this was tuned and measured on our own renders only** (one lawn, one sky, the same tree and bench, 20 to 35 mm lenses): every number in this section, the relighting scores and the normals' angles; no real video with known depth was scored. On the garden recording the new depth separates the sapling, bed and fence from the lawn much more clearly, but puts the upper foliage too far: beyond the ground's range the remap can only continue a line (plan 021).

### Hiding behind things on any video (plan 024)

Until plan 024 the object went behind things only where the estimated camera was trusted, because the depth was tied to metres through that camera; most plain-video backgrounds, the park among them, started with hiding off. Now the comparison is made in **image rows**: on flat ground farther means higher in the picture, so each point gets the row at which the ground is as far away as it is. For the object that is the row of its foot on screen; for a background pixel the two depth models give it, after a monotone curve from model value to row fitted on ground pixels found without a camera (a lawn pixel gets its own row, a trunk the row where it meets the lawn). A background pixel hides the object when its row is nearer than the foot's by more than a soft band (3 rows, or 1 % of the distance to the horizon) and it is not ground itself. No focal length, tilt or height enters: a wrong camera draws the object at the wrong size, but it still goes behind the right things, and correcting the set-up needs nothing recomputed.

Ordering on the five test scenes (`prep/score_depth.py --table rows`): ground rows **94.4 %**, the metric test with the true camera 94.0 %, the metric test with a wrong camera (focal length × 1.8, horizon ±15 rows) 94.0 and 93.8 % while the page keeps that camera, but **51.2 and 60.1 %** once the camera is corrected on the page and the depth is not made again. On the park prepared from its plain video, with nothing set by hand, scripted passes at the true passes' screen positions against the truth from the exact depth: behind the trunk 2 flips (truth 2), mean visible-share difference 0.004; behind the bench 6 flips (truth 6: its legs and gaps), 0.007; in front of each the fox stays whole, feet included. In the results table the park's "from plain videos" row, where hiding used to be off, moved from 6.329 to 6.116 (object box), from 5.866 to 4.426 where the object overlaps the tree and bench, and its worst flicker pop from 3.732 to 0.942; the meadow's row has nothing to hide behind and kept its object-box error (9.588); no other row changed. With plan 025's estimated shadow the park's row is 6.148 and the meadow's whole-picture error 2.493 (below).

Its limits: ground that is not flat or not visible; things that do not touch the ground inside the picture (a branch from above gets the depth model's guess); things whose ground in front is hidden; moving things; a moving camera. On the real garden video the fox goes behind the young tree, but the models make its sparse leaves one solid shape, so the fox also disappears where lawn shows between the leaves (`data/out/p024-garden/`).

### The first shadow from the scene's own light (plan 025)

Until plan 025 a background prepared from a plain video started with a made-up sun (45° high, from the upper left behind the camera) and darkness 0.65, which usually contradicted the shadows already in the picture. The shadow stage (`prep/shadow/scene.py`) now estimates both once from the clean plate: it outlines ground that is darker than the lit ground beside it with a similar tone, tries suns every 5° of compass and height (then every degree), casts the scene's standing things' shadows for each through the estimated depth with the page's own march, and keeps the sun whose shadows best match the dark ground (precision × √recall, so dark soil or tufts no sun explains do not decide). A second cue, the shadow at a standing thing's foot, sets the confidence. The darkness is measured across the edges of the shadows the found sun explains. No direction found: the default stays and the page says "not visible in this scene".

On the rendered stills with a known sun and the true camera (`prep/README.md`, Shadow from the scene: nine distinct stills, as the depth-test park still is the first sun-turn still), the compass is within 15° on 7 of the 9 (16.8° on one) and the height within 10° on 8; on low-wide a row of dark low plants won (75° off, confidence low). From the park's plain video, estimated camera, nothing set by hand: 19.8° compass and 0.6° height off, darkness 0.654 0.663 0.763 against the fox's measured 0.585 0.595 0.686. In the page along the scripted walk, the fox's shadow points in the picture 26° (median) from the reference's, against 128° with the default sun (19° with the true sun and darkness set by script: the measure's own noise). The object-box error does not show it: 6.148 against 6.116 with the default, 6.158 with the truth, because the estimated camera puts the fox a few pixels off, so a correctly pointing shadow inside the box is paid twice. The meadow reports "not found" and keeps the default direction; its darkness, 0.569 0.597 0.582, is measured on the dark gaps between grass tufts, as the plan allows when any dark ground is found, so its row moved a little: object box 9.588 unchanged, whole picture 2.485 → 2.493 (`results/depthpro-dav2.v1.json`; the fox's real shadow there is 0.444 0.519 0.600, the default 0.65). On the garden a direction is found with low confidence (the cues disagree by 105°) and cannot be checked; the shadow there is pale and points towards the camera.

Limits: no standing thing means nothing to explain a dark patch (not found); shadows from things outside the picture, overcast light and dark ground that is not shadow mislead it or leave nothing; one sun outdoors; every threshold was set on our own renders.

## 4. The bonus: light the user controls

`;` `'` turn the light around the vertical, `9` `0` lower and raise it. The shadow and the object's shading follow together, on any pair, while the video plays (plan 014). The shading is the object's own picture times (shading under the turned light / shading under the clip's light), per pixel, from surface normals. **The background follows too** (plan 018): its shading and its cast shadows change with the same light, and the object agrees with them (its shadow is not drawn twice inside a background shadow, and it dims where the turned light puts its foot in one).

- **Estimated G-buffer, for every background:** the gbuffer stage (`prep/gbuffer/from_depth.py`, run by `prep/run.py`) estimates per pixel the depth (the same as for occlusion, plan 021) and the world normal from the colour picture, once, and freezes them. The page multiplies the picture by (sky + sun × max(0, n · L) × lit(L)) under the turned light over the same under the clip's light, where lit(L) marches towards the light across the depth picture; on the ground a shadow found for the clip's light counts only where the picture really is dark. Untouched, nothing of this runs: three clips at three frames are pixel-identical to the page before (plan 018). The march runs only when the light changes, at half size: about 40 to 65 ms per change, 0.4 ms more GPU time per frame (plan 018, `web/README.md`).
- **Scores** (`docs/results.md`, Background relighting): on the park with the sun turned 15° to 60°, with the rendered depth relighting beats doing nothing on every still (whole picture 4.397 against 4.567 at 60°; changed pixels 11.513 against 12.683); with the estimated depth (plan 021's, G-buffer remade in plan 022) it beats it too, at every still, whole and changed (4.461 against 4.567 and 11.739 against 12.683 at 60°). With the depth before plan 021 it lost on the whole picture (4.746 at 60°): the estimated normals of the bench and leaves were 49.6° off on park-v1 and showed as speckles; now 29.4°. On the empty lawn it is a tie: flat ground under a sun turning at the same height looks the same to a Lambertian model.

- **Estimated from the colour video, for a prepared object** (`prep/run.py` makes them; `&normals=model`): the mask (BiRefNet) and the normals (Depth Anything V2 Small on the cut-out pictures; 29.6° from the engine's normals on lawn-sunmove-v1, plan 014). **Only normals and depth are estimated as shape data; no albedo** (the ratio needs none).
- **Estimated for a prepared background:** the camera, one depth picture (DepthPro and Depth Anything V2 Large tied to the ground, plan 021), and how the light changes over the video: `prep/run.py` freezes the ground's brightness and colour per frame into `light.json` (median ratio to the clean plate below the horizon, per colour channel, a centred 5-frame mean, constant when within 3 %), and the page uses it with no switch: the object and its shadow follow a cloud, dusk or a warmer light. On the cloud clip prepared as a plain video, with camera and sun set to the truth, the object-box error is 3.309 with the estimate, 3.310 with the true light and 4.135 with none; the sun strength is at most 0.026 off with 0 frames lag (plan 019, `docs/results.md`). A steady clip gives constant light and an identical picture. On a garden recording darkened 1 → 0.5 → 1 the curve is within 0.026 (plan 019).
- **A rule, not a measurement:** brightness cannot separate sun from sky; the page assumes the sky stays and the sun changes, split by the shadow darkness, so a weaker sun gives a fainter shadow (plan 019).
- **Estimated once, then constant:** the sun's direction and the shadow darkness in a prepared background, from the plate's own shadows (plan 025, above); the default 45° sun and 0.65 only where none is found. Following a turning sun from a cast shadow's edge over time was tried (plan 019): no test clip has a turning one, so it was not kept. A sun that turns without dimming is read as a brighter sun, which makes the moving-sun clip worse than no light file (5.149 against 4.920, plan 019); the object video's tilt (taken as level). On rendered clips normals, light and darkness are the engine's or measured from the reference.
- Normals on lawn-sunmove-v1: exact 3.715, inflated mask 3.777, model 3.538 (plan 014). **That the model beats the exact normals is not explained** (smoothing the exact ones did not reproduce it), so it is not claimed as a win.

## 5. Limits

- **Flat card.** Seen from the side the outline is wrong (the fox walking at an angle, plans 004, 006); the shadow has the front view's outline (plan 005); one depth hides a near leg too early (plan 012).
- **Shadow and light.** Shadow only on flat ground, weaker on low grass near the camera (plan 012). No shadows on the object except the dimming at its foot, none on itself, highlights fixed (plan 014). The object is assumed lit like the background's first frame (plan 006).
- **Relighting the background from one picture** (plan 018): things outside the picture cast no shadow (park-v1's crown is mostly above it: its old shadow stays as a ghost, its new one is only the visible branches); the back sides of things are unknown (taken 0.3 m thick), so long shadows get the wrong shape; where the estimated depth is wrong the old shadow stays or the new one is misplaced; the sky and anything beyond 12 m never change; no reflections or bounce light; old shadows are read from one picture, so moving shadows in the video are not removed.
- **Camera.** Focal length from one model, 81 % off on meadow-v1 with confidence "high"; scale unknown. Without sky the horizon is a guess (247 px spread on the garden video), and the object floats until the user sets it (plans 013, 017).
- **No moving camera** (the garden drifts 6.1 px, plan 017). **No moving occluders** (one frozen depth).
- **Objects tested only on plain backdrops**; the cut-out's foot point is 15 to 26 px off (plans 010, 013).
- **Length.** A background is cut to its first 4096 frames (2 min 16 s at 30 fps: a 12-bit frame code), and the page holds its whole atlas in memory; an object loop to its first 300 frames (10 s at 30 fps; 384 px tiles above 150 frames), because the loop is one texture and the cut-out takes about 17 s per frame on the CPU (2574 s for 150 frames) (plan 020: a 400-frame background and a 150-frame object played in full).
- **Estimated depth**: two models tied to the flat ground (plan 021; before it the trunk was 10.3 % too far, plan 012); still a 6 % edge band; leaves and thin branches are missed (most remaining ordering errors lie within 2 px of an occluder's edge); far things beyond the ground's range are guessed by a straight line. Hiding on plain-video backgrounds compares ground rows (plan 024), so it no longer depends on the camera, but it needs flat, visible ground that the occluders stand on inside the picture, and sparse leaves come out as one solid shape; where the rows are not usable the metric test returns, and with it the rule that low confidence starts with occlusion off (plans 013, 017).
- sRGB blending, not linear; the same walk limits (X ±6 m, Z 4 to 30 m) for every background; the fox's drawn top is about 0.63 m against its nominal 0.6 m (plan 006).
- **Unexplained:** extra flicker rose from 0.348 to 0.412 when the object moved from the video tile to an exact sheet (plan 006); the prepared object's lower extra flicker (plan 010).

## 6. Not done, not checked

- **GenCompositor was not run**: the brief's baseline is segmentation plus alpha compositing, which the plain composite covers (milestone review).
- No visible window on an unlocked screen, no course GPU, Chrome on one laptop only (plan 015).
- Keys were driven by scripts, never pressed by hand; demo 1's walk is scripted positions.
- The "from plain videos" rows have no hand set-up; set-up pairs were measured only in plans 011 and 013.
- The 4096-frame cut itself was not run (a 400-frame video was); the 384 px tiles of a loop over 150 frames were checked on a 180-frame loop cut with the `key` method, not with BiRefNet (plan 020).
- The garden pair's person is in no demo (his licence page was never checked); the garden video is CC BY-SA 4.0, attributed in `render/ASSETS.md`. Depth Anything V2 Metric Base and Large are non-commercial and DepthPro is under Apple's own terms (Models and licences, below).

## 7. Models and licences

Read on 2026-11-13 from each model's Hugging Face card and, where the card says nothing, the upstream repository (`data/weights/` holds only the weights, no licence files; plan 020).

| model | weights from | licence, as stated | what we use it for |
|---|---|---|---|
| BiRefNet (general, ONNX export) | `onnx-community/BiRefNet-ONNX` (an export of `ZhengPeng7/BiRefNet`) | MIT (model card) | cutting the object out of its video (matte stage, `birefnet`) |
| Apple DepthPro | `apple/DepthPro-hf` | Apple's own terms, not an open-source licence: the card's text says "Apple-ASCL", its metadata tag `apple-amlr`; the upstream `apple/ml-depth-pro` README puts the weights under its `LICENSE` file (Apple sample-code terms). Read that file before any use beyond the course | focal length, tilt, camera height and a horizon row from the clean plate (camera stage); half of the depth for occlusion and the G-buffer (depth and gbuffer stages, plan 021) |
| Depth Anything V2 Metric Outdoor Base | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf` | CC-BY-NC-4.0, **non-commercial**: the card states no licence; the upstream `DepthAnything/Depth-Anything-V2` README says the Base, Large and Giant models are CC-BY-NC-4.0 | a horizon row (camera stage); the depth stage's `fit` method |
| Depth Anything V2 Large | `depth-anything/Depth-Anything-V2-Large-hf` | CC-BY-NC-4.0, **non-commercial** (model card, read 2026-11-14) | half of the depth for occlusion and the G-buffer (plan 021) |
| Depth Anything V2 Small | `depth-anything/Depth-Anything-V2-Small-hf` | Apache-2.0 (model card; the upstream README agrees) | the object's normals (normals stage, `model` method) |

The SAM 2.1 weights in `data/weights/` (`facebook/sam2.1-hiera-large`, Apache 2.0) are no longer used since plan 020.
