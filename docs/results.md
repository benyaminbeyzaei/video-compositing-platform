# Results

Written by `tools/evaluate.py --table` from the result files `results/<config>.v3.json` (`docs/EVALUATION.md` says what
every score means and how to run it). The table below is the config depthpro-dav2 on bench v3: every row is the live page
captured frame by frame with `tools/capture.mjs` along the clip's scripted walk and measured against the clip's
`reference/` with `tools/measure.py`; each row's page address is in the result file.

- **object box**: mean absolute colour difference (0-255) in a box around the object, mean and worst frame.
- **extra flicker**: how much more the object box changes from frame to frame than in the reference (0-255); negative
  when the box changes less than the reference (for example with no object at all).
- **overlap region**: the error where the object box overlaps the trees and bench of `park-v1` (its occluder mask).
- **detail**: mean brightness-gradient strength inside the object (the reference's object mask, shrunk 2 px) in the
  page's frames divided by the reference's; 1.0 is as sharp as the truth, below 1 blurrier. Valid only where the
  reference's object has the outline of the flat picture the page draws (`docs/REPORT.md`, Resolution and detail).
- **ours from plain videos**: background and object prepared by `prep/` with the config depthpro-dav2 from two videos with
  only the object's height given; the walk is scaled by the estimated camera height over the true one. Where the
  estimated camera puts the object far from the true box, the box error mostly measures background (`docs/REPORT.md`).

| clip | variant | object box mean / max | extra flicker mean / max | overlap region mean / max | detail |
|---|---|---|---|---|---|
| lawn-v1 | bare background (no object) | 7.615 / 8.513 | -2.758 / 0.371 | - | 0.419 |
| lawn-v1 | plain composite (baseline) | 3.735 / 4.528 | 0.310 / 1.401 | - | 0.899 |
| lawn-v1 | ours, no shadow | 3.643 / 4.464 | 0.207 / 1.217 | - | 0.872 |
| lawn-v1 | ours, hard mask | 3.512 / 4.278 | 0.516 / 1.569 | - | 0.899 |
| lawn-v1 | ours, no occlusion | 3.419 / 4.215 | 0.412 / 1.384 | - | 0.872 |
| lawn-v1 | ours, no relighting | 3.419 / 4.215 | 0.412 / 1.384 | - | 0.872 |
| lawn-v1 | ours | 3.419 / 4.215 | 0.412 / 1.384 | - | 0.872 |
| meadow-v1 | bare background (no object) | 8.572 / 13.458 | -6.530 / -4.805 | - | 0.404 |
| meadow-v1 | plain composite (baseline) | 7.857 / 12.133 | -0.032 / 1.627 | - | 0.959 |
| meadow-v1 | ours, no shadow | 7.751 / 12.042 | -0.148 / 1.528 | - | 0.959 |
| meadow-v1 | ours, hard mask | 7.745 / 12.043 | 0.349 / 1.690 | - | 0.958 |
| meadow-v1 | ours, no occlusion | 7.648 / 11.955 | 0.224 / 1.591 | - | 0.958 |
| meadow-v1 | ours, no relighting | 7.648 / 11.955 | 0.224 / 1.591 | - | 0.958 |
| meadow-v1 | ours | 7.648 / 11.955 | 0.224 / 1.591 | - | 0.958 |
| meadow-v1 | ours from plain videos | 9.584 / 14.569 | -5.868 / -3.609 | - | 0.403 |
| park-v1 | bare background (no object) | 5.256 / 6.994 | -3.781 / -0.084 | 3.849 / 14.172 | 0.535 |
| park-v1 | plain composite (baseline) | 4.862 / 6.619 | -0.237 / 3.744 | 4.424 / 11.638 | 1.254 |
| park-v1 | ours, no shadow | 4.596 / 6.540 | -0.556 / 0.882 | 3.061 / 11.638 | 1.250 |
| park-v1 | ours, hard mask | 4.479 / 6.383 | -0.231 / 1.011 | 3.086 / 11.570 | 1.249 |
| park-v1 | ours, no occlusion | 4.668 / 6.308 | -0.050 / 3.827 | 4.813 / 11.570 | 1.255 |
| park-v1 | ours, no relighting | 4.416 / 6.308 | -0.315 / 0.927 | 3.068 / 11.570 | 1.250 |
| park-v1 | ours | 4.416 / 6.308 | -0.315 / 0.927 | 3.068 / 11.570 | 1.250 |
| park-v1 | ours from plain videos | 5.267 / 6.857 | -3.756 / -0.053 | 4.226 / 14.258 | 0.535 |
| lawn-cloud-v1 | bare background (no object) | 6.825 / 8.165 | -2.259 / 0.392 | - | 0.460 |
| lawn-cloud-v1 | plain composite (baseline) | 4.143 / 4.989 | 0.755 / 2.455 | - | 1.133 |
| lawn-cloud-v1 | ours, no shadow | 3.278 / 4.257 | 0.273 / 1.161 | - | 0.841 |
| lawn-cloud-v1 | ours, hard mask | 3.197 / 4.011 | 0.498 / 1.502 | - | 0.870 |
| lawn-cloud-v1 | ours, no occlusion | 3.115 / 3.943 | 0.407 / 1.322 | - | 0.841 |
| lawn-cloud-v1 | ours, no relighting | 3.935 / 4.902 | 0.837 / 2.383 | - | 1.103 |
| lawn-cloud-v1 | ours | 3.115 / 3.943 | 0.407 / 1.322 | - | 0.841 |
| lawn-sunmove-v1 | bare background (no object) | 7.110 / 7.505 | -2.445 / 0.401 | - | 0.453 |
| lawn-sunmove-v1 | plain composite (baseline) | 4.503 / 5.920 | 0.615 / 2.214 | - | 0.976 |
| lawn-sunmove-v1 | ours, no shadow | 3.862 / 4.775 | 0.245 / 1.260 | - | 0.829 |
| lawn-sunmove-v1 | ours, hard mask | 3.813 / 4.638 | 0.587 / 1.683 | - | 0.880 |
| lawn-sunmove-v1 | ours, no occlusion | 3.715 / 4.553 | 0.476 / 1.512 | - | 0.829 |
| lawn-sunmove-v1 | ours, no relighting | 4.670 / 6.382 | 0.726 / 2.210 | - | 0.946 |
| lawn-sunmove-v1 | ours | 3.715 / 4.553 | 0.476 / 1.512 | - | 0.829 |

## Every config on bench v3

Ranking whole configs by these scores was given up (`docs/EVALUATION.md`, top): the configs are compared by eye; only the
camera and hiding-behind-things rows are still used. One column per result file: the summary scores (`docs/EVALUATION.md`, The scores, says which way is better for each) and
the real-time verdict, which holds only for the machine named in the file. Compare two with
`.venv/bin/python tools/evaluate.py --compare <config> <config>`.

| score | better | camera-geocalib | camera-moge2 | depth-fit | depthpro-dav2 | depthpro2 | movers-frame-diff | movers-none |
|---|---|---|---|---|---|---|---|---|
| kind | | prepared | prepared | prepared | prepared | prepared | prepared | prepared |
| camera.horizon_px | lower | 8.4676 | 13.6747 | 13.1369 | 13.1369 | 23.0414 | 13.1369 | 13.1369 |
| camera.tilt_deg | lower | 1.8915 | 1.3488 | 2.5428 | 2.5428 | 2.1219 | 2.5428 | 2.5428 |
| camera.f_pct | lower | 25.7552 | 11.1937 | 38.1381 | 38.1381 | 43.1466 | 38.1381 | 38.1381 |
| camera.walk_px | lower | 88.2102 | 55.7180 | 146.6064 | 146.6064 | 150.2924 | 146.6064 | 146.6064 |
| depth.order_pct | higher | 94.1483 | 94.1483 | 90.5075 | 94.1483 | - | 94.1483 | 94.1483 |
| depth.edge_px | lower | 4.3737 | 4.3737 | 23.4803 | 4.3737 | - | 4.3737 | 4.3737 |
| rows.order_pct | higher | 94.4184 | 94.4184 | 94.4184 | 94.4184 | - | 94.4184 | 94.4184 |
| cutout.alpha | lower | 0.1988 | 0.1988 | 0.1988 | 0.1988 | 0.1988 | 0.1988 | 0.1988 |
| cutout.alpha_edge | lower | 13.1289 | 13.1289 | 13.1289 | 13.1289 | 13.1289 | 13.1289 | 13.1289 |
| cutout.alpha_flicker | lower | 0.1765 | 0.1765 | 0.1765 | 0.1765 | 0.1765 | 0.1765 | 0.1765 |
| light.max_diff | lower | - | 0.1062 | 0.1062 | 0.1062 | 0.1062 | 0.1062 | 0.1062 |
| light.mean_diff | lower | - | 0.0384 | 0.0384 | 0.0384 | 0.0384 | 0.0384 | 0.0384 |
| shadow.stills_compass_deg | lower | 18.4228 | 18.4228 | 18.4228 | 18.4228 | 18.4228 | 18.4228 | 18.4228 |
| shadow.stills_height_deg | lower | 6.1237 | 6.1237 | 6.1237 | 6.1237 | 6.1237 | 6.1237 | 6.1237 |
| shadow.stills_darkness | lower | 0.0793 | 0.0793 | 0.0793 | 0.0793 | 0.0793 | 0.0793 | 0.0793 |
| shadow.video_compass_deg | lower | 6.7610 | 16.7610 | 7.2389 | 7.2389 | 4.7610 | 7.2389 | 7.2389 |
| shadow.video_height_deg | lower | 1.5773 | 4.4227 | 9.5773 | 9.5773 | 0.5773 | 9.5773 | 9.5773 |
| shadow.video_darkness | lower | 0.0713 | 0.0713 | 0.0713 | 0.0713 | 0.0793 | 0.0713 | 0.0713 |
| end_to_end.box | lower | 7.7456 | 7.6472 | 7.3176 | 7.4928 | 8.1891 | 7.4792 | 7.4928 |
| end_to_end.flicker | lower | 1.1079 | 1.4107 | 3.3900 | 3.1646 | 0.8644 | 3.1698 | 3.1646 |
| end_to_end.overlap | lower | 6.5286 | 5.7440 | 6.8708 | 7.2169 | 6.6111 | 7.0465 | 7.2169 |
| end_to_end.occlusion_share_error | lower | 0.0025 | 0.0025 | 0.0027 | 0.0027 | 0.0015 | 0.0027 | 0.0027 |
| end_to_end.occlusion_flips_off | lower | 0.0000 | 2.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| end_to_end.movers_right_pct | higher | - | 98.9600 | 99.0100 | 99.0100 | 98.9400 | 99.0100 | 14.7900 |
| cost.object_seconds_per_frame | lower | 2.7890 | 2.7890 | 2.7890 | 2.7890 | 2.7890 | 2.7890 | 2.7890 |
| cost.page_frame_ms_p95 | lower | 33.4000 | 33.4000 | 33.4000 | 33.4000 | 33.4000 | 33.4000 | 33.4000 |
| **real time** | | no (prepared ahead) | no (prepared ahead) | no (prepared ahead) | no (prepared ahead) | no (prepared ahead) | no (prepared ahead) | no (prepared ahead) |

## Light estimated from a plain video (plan 019)

Not written by `tools/evaluate.py`: `prep/score_light.py` on the captures in `data/out/p019/` (commands in `prep/README.md`, Light over time; output in `data/out/p019/cloud-score.txt` and `sunmove-score.txt`). The background is the rendered clip's video prepared as a plain one by `prep/background.py`, which never reads `light.json`; the object is the rendered clip's own (the robot has no object video). (a) no light file (`?light=off`), (b) the estimated `light.json`, (c) the true `light.json` in place of the estimate.

- **camera and sun set**: the true camera, sun direction, walk and measured shadow darkness written into a copy of the prepared folder, so only the light is estimated.
- **nothing set**: the prepared folder as `prep/` left it (estimated camera, default 45° sun, darkness 0.65; the true walk, scaled by h_est / h_true = 1.0). (c) here also takes the true sun direction from the true file.

| clip | set-up | light | object box, all frames | object box, frames 60-90 | extra flicker mean |
|---|---|---|---|---|---|
| lawn-cloud-v1 | camera and sun set | (a) none | 4.135 | 4.761 | 0.846 |
| lawn-cloud-v1 | camera and sun set | (b) estimated | **3.309** | **2.991** | 0.434 |
| lawn-cloud-v1 | camera and sun set | (c) true | 3.310 | 3.005 | 0.416 |
| lawn-cloud-v1 | nothing set | (a) none | 8.015 | 8.484 | 0.251 |
| lawn-cloud-v1 | nothing set | (b) estimated | 7.661 | 7.644 | -0.059 |
| lawn-cloud-v1 | nothing set | (c) true | 7.703 | 7.583 | -0.086 |
| lawn-sunmove-v1 | camera and sun set | (a) none | 4.920 | 4.868 | 0.719 |
| lawn-sunmove-v1 | camera and sun set | (b) estimated | 5.149 | 5.049 | 0.803 |
| lawn-sunmove-v1 | camera and sun set | (c) true | 3.970 | 3.994 | 0.468 |

Sun strength from the estimate against the truth: cloud largest difference 0.0265 at frame 104, mean 0.0126, lag 0 frames; sunmove (strength truly constant, the sun turns) read as up to 1.29, largest difference 0.292. On the moving-sun clip the estimate is worse than no file (5.149 against 4.920): a turn is read as brightening. With nothing set the cloud errors are high for every light because the estimated focal length is 9.4 % short and the object lands away from the true box (`prep/README.md`, plan 017); the light still lowers them.

## Background relighting (plans 018, 022)

Not written by `tools/evaluate.py`: `.venv/bin/python tools/score_relight.py --fox` (captures in `data/out/relight/`). The light keys turn the light; the page relights the background from its G-buffer (`web/README.md`, The background follows the light) and is compared with the rendered truth under that light. "Do nothing" is the page's own unrelit picture, so the video encoding's error is in both. Whole picture, and "changed": only the pixels that change between the rendered input and the rendered truth (8 x 8 blocks whose mean change is above 8), the moved shadows and shading; "changed share" is their share of the picture. Mean absolute difference, 0-255; lower is better.

- **lawn-sunmove-v1:** frame 0's background relit to the sun of frames 50, 100, 149 (the sun turns 60° at the same height); the truth is that frame's background.
- **park-sunturn-v1:** park-v1's background relit to the suns of stills 1 to 4 (15° steps), with the rendered depth (`?gbuffer=exact`) and with the depth estimated from the picture (the default; the estimated G-buffer remade with plan 021's depth in plan 022, the old one in `data/out/p022-old-gbuffer/`); the truth is `render/park_v1.py --sunturn`. "With the fox": the fox standing at its frame-51 place behind the trunk, against `reference/`.

| test | relit, whole | do nothing, whole | relit, changed | do nothing, changed | changed share |
|---|---|---|---|---|---|
| lawn-sunmove-v1 frame 0 to 50 (20.1 deg), estimated | 3.517 | 3.517 | 6.887 | 6.887 | 19.2 % |
| lawn-sunmove-v1 frame 0 to 100 (40.3 deg), estimated | 3.892 | 3.892 | 6.896 | 6.896 | 22.3 % |
| lawn-sunmove-v1 frame 0 to 149 (60.0 deg), estimated | 6.155 | 6.155 | 9.369 | 9.369 | 51.5 % |
| park-sunturn-v1 still 0 to 1 (15 deg), exact | 2.673 | 2.705 | 10.749 | 11.778 | 7.0 % |
| park-sunturn-v1 still 0 to 2 (30 deg), exact | 3.294 | 3.429 | 9.992 | 11.539 | 14.2 % |
| park-sunturn-v1 still 0 to 3 (45 deg), exact | 3.880 | 4.060 | 10.670 | 12.057 | 19.3 % |
| park-sunturn-v1 still 0 to 4 (60 deg), exact | 4.397 | 4.567 | 11.513 | 12.683 | 21.7 % |
| park-sunturn-v1 still 0 to 1 (15 deg), estimated | 2.698 | 2.705 | 11.034 | 11.778 | 7.0 % |
| park-sunturn-v1 still 0 to 2 (30 deg), estimated | 3.343 | 3.429 | 10.320 | 11.539 | 14.2 % |
| park-sunturn-v1 still 0 to 3 (45 deg), estimated | 3.919 | 4.060 | 10.868 | 12.057 | 19.3 % |
| park-sunturn-v1 still 0 to 4 (60 deg), estimated | 4.461 | 4.567 | 11.739 | 12.683 | 21.7 % |
| park-sunturn-v1 with the fox, still 1, exact | 2.732 | 2.770 | 10.998 | 11.969 | 7.2 % |
| park-sunturn-v1 with the fox, still 2, exact | 3.335 | 3.464 | 10.159 | 11.647 | 14.4 % |
| park-sunturn-v1 with the fox, still 3, exact | 3.935 | 4.107 | 10.835 | 12.171 | 19.6 % |
| park-sunturn-v1 with the fox, still 4, exact | 4.456 | 4.651 | 11.632 | 12.860 | 22.1 % |
| park-sunturn-v1 with the fox, still 1, estimated | 2.757 | 2.770 | 11.278 | 11.969 | 7.2 % |
| park-sunturn-v1 with the fox, still 2, estimated | 3.383 | 3.464 | 10.479 | 11.647 | 14.4 % |
| park-sunturn-v1 with the fox, still 3, estimated | 3.973 | 4.107 | 11.025 | 12.171 | 19.6 % |
| park-sunturn-v1 with the fox, still 4, estimated | 4.523 | 4.651 | 11.859 | 12.860 | 22.1 % |

- With the rendered depth it beats doing nothing on all four stills, whole and changed. With the estimated depth (plan 021's) it now does too: whole picture 2.698, 3.343, 3.919, 4.461 against 2.705, 3.429, 4.060, 4.567, changed pixels 11.034, 10.320, 10.868, 11.739 against 11.778, 11.539, 12.057, 12.683; with the fox 4.523 against 4.651 at still 4. Before plan 022 (the old depth, `--method fit`) it lost 0.06 to 0.18 on the whole picture (2.772, 3.488, 4.155, 4.746) and was better on the changed pixels at 15° only (10.928 now 11.034). The estimated normals of the tree and bench are 29.4° from the exact ones on park-v1 (49.6° before, plan 022); in the light demo (`tools/demo.mjs`, light) the speckles on the bench and the green flecks around the trunk's foot are gone, and the bench casts a soft shadow.
- The empty lawn is exactly a tie: its ground is flat, so the shading model sees nothing change when the sun turns at the same height. The truth does change (up to 5 % brighter by frame 149): grass reflects more towards the sun, which a Lambertian model cannot do.
- What the stills show (still 4, 60°): the tree's crown is mostly above the picture, so its old shadow stays as a ghost on the left and its new shadow on the right is only the trunk's line and the visible branches, dotted; the bench's new shadow is faint. These two cover most of the "changed" pixels, so the remaining error there is large.
- The fox placed in the turned trunk shadow (`data/out/p018-fox-in-shadow-turn60/`, X 1.83, Z 10.37) is 5 to 6 % darker per channel than with `?bgrelight=0`: its foot lands in the dotted, partly lit part of the new shadow.
- Light turned a full circle in 5° steps on the prepared park pair (`node tools/light_circle.mjs p018-circle-park --query "obj=park-v1-pair-obj&bg=p017-park-v1&normals=model"`, which writes `data/out/p018-circle-park/result.json`): the picture's mean brightness stays between 75.33 and 76.30 and changes by at most 0.20 per key press (at the first press, 0° to 5°), under the bound of 0.5 (of 255) set here for "no flash": no flash.
