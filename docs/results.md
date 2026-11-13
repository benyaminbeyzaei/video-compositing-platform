# Results

Written by `tools/evaluate.py`. Every row is the live page captured frame by frame with `tools/capture.mjs` along the clip's scripted walk and measured against the
clip's `reference/` with `tools/measure.py`; all numbers are also in `docs/results.json`, with each row's page address.

- **object box**: mean absolute colour difference (0-255) in a box around the object, mean and worst frame.
- **extra flicker**: how much more the object box changes from frame to frame than in the reference (0-255); negative
  when the box changes less than the reference (for example with no object at all).
- **overlap region**: the error where the object box overlaps the trees and bench of `park-v1` (its occluder mask).
- **detail**: mean brightness-gradient strength inside the object (the reference's object mask, shrunk 2 px) in the
  page's frames divided by the reference's; 1.0 is as sharp as the truth, below 1 blurrier. Valid only where the
  reference's object has the outline of the flat picture the page draws (`docs/REPORT.md`, Resolution and detail).
- **ours from plain videos**: background and object prepared by `prep/` from two videos with only the object's height
  given; the walk is scaled by the estimated camera height over the true one. Where the estimated camera puts the
  object far from the true box, the box error mostly measures background (`docs/REPORT.md`).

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
| meadow-v1 | ours from plain videos | 9.588 / 14.584 | -5.866 / -3.602 | - | 0.403 |
| park-v1 | bare background (no object) | 5.256 / 6.994 | -3.781 / -0.084 | 3.849 / 14.172 | 0.535 |
| park-v1 | plain composite (baseline) | 4.862 / 6.619 | -0.237 / 3.744 | 4.424 / 11.638 | 1.254 |
| park-v1 | ours, no shadow | 4.596 / 6.540 | -0.556 / 0.882 | 3.061 / 11.638 | 1.250 |
| park-v1 | ours, hard mask | 4.479 / 6.383 | -0.231 / 1.011 | 3.086 / 11.570 | 1.249 |
| park-v1 | ours, no occlusion | 4.668 / 6.308 | -0.050 / 3.827 | 4.813 / 11.570 | 1.255 |
| park-v1 | ours, no relighting | 4.416 / 6.308 | -0.315 / 0.927 | 3.068 / 11.570 | 1.250 |
| park-v1 | ours | 4.416 / 6.308 | -0.315 / 0.927 | 3.068 / 11.570 | 1.250 |
| park-v1 | ours from plain videos | 6.328 / 7.603 | -0.446 / 3.732 | 5.866 / 14.816 | 1.103 |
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
