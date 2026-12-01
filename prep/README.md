# prep: a background from a plain video

`prep/` prepares a background video and an object video for the live page, reading nothing but the two videos (never a truth file). `prep/run.py` (below, From two video files to the demo) runs the whole preparation with a named **config**; underneath, it is cut into **stages**, each with a fixed output written in `docs/CONTRACTS.md`, and each way of doing a stage is one **method** file `prep/<stage>/<method>.py`.

| Side       | Stage     | What it makes                                                                             | Methods                                                                                                |
| ---------- | --------- | ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------ |
| background | `plate`   | clean plate, atlas video with frame code, size, frame rate, frame count, camera motion    | `median`                                                                                               |
| background | `camera`  | focal length, principal point, height, tilt, confidence, the single estimates, warnings   | `sky_and_depth`; `moge2`, `geocalib`, `depthpro2`, `vjepa_head` (cluster only: Cluster methods, below) |
| background | `light`   | gain per frame and channel                                                                | `ground_ratio`                                                                                         |
| background | `movers`  | things that move, per frame, with the ground row where each touches the ground; or "none" | `auto` (default), `none`, `frame_diff`                                                                 |
| background | `rows`    | ground row per pixel, for going behind things without a camera                            | `depth_models`; `depthpro2` (cluster only: Cluster methods, below)                                     |
| background | `shadow`  | sun direction, shadow darkness per channel, shadow mask                                   | `scene`                                                                                                |
| background | `gbuffer` | depth and normals for relighting the background                                           | `from_depth`                                                                                           |
| background | `depth`   | metric depth picture (used only where the ground rows are not)                            | `agree`, `fit`; `depthpro2` (cluster only: Cluster methods, below)                                     |
| object     | `matte`   | frames with alpha, the picture sheet, foot point and height                               | `birefnet`                                                                                             |
| object     | `normals` | sheet of surface directions                                                               | `inflate`, `model`                                                                                     |

Shared code: `prep/models.py` (DepthPro, Depth Anything V2, Depth Pro 2, MoGe-2 and their cache; each on the GPU when there is one), `prep/cluster.py` (the cluster runtime: Runtimes, below), `prep/metric_depth.py` (the metric depth tied to the camera's ground, used by shadow, gbuffer and depth), `prep/contract.py` (helpers for the checks). `prep/assemble.py` builds the folder the page reads: links to the stages' files and `clip.json`, the only file no stage owns, made from the stages' JSON files; nothing else writes it.

**One stage.** `prep/stage.py` runs one method and checks its output against the contract (it stops with the file and what is wrong):

```bash
prep/.venv/bin/python prep/stage.py <stage> <method> --in name=path ... --out <folder> [--params '<json>']
prep/.venv/bin/python prep/stage.py light ground_ratio --in plate=data/prepared/p026-park-bg --in camera=data/prepared/p026-park-bg --out /tmp/light
```

The inputs are the video (`video=`, read by plate and movers) or the folders of earlier stages (`plate=`, `camera=`, `rows=`, `matte=`); `docs/CONTRACTS.md` lists each stage's inputs, params and outputs.

After stages run by hand, `prep/.venv/bin/python prep/assemble.py <folder>` builds the folder's `clip.json`.

**A new method.** Add `prep/<stage>/<method>.py` with `VERSION = 1` and `run(inputs, out, params)` that writes exactly the files of the stage's contract into `out`; `stage.py <stage> <method>` finds it by its file name and runs the stage's `check(out)` after it. No other file changes: the page reads the same files. To use it, name it in a config (Configs and the store, below). A param a config may set is declared with its default in the method's `PARAMS` dict (for example `PARAMS = {"smooth": True}`); a config naming any other param is refused.

## Configs and the store

A **config** is one JSON file `configs/<name>.json` (committed) that says which method, params and runtime each stage uses. `configs/depthpro-dav2.json` names today's method and settings for every stage; any other config lists only what differs:

```json
{
  "title": "Depth by scale fit",
  "description": "One sentence a visitor of the website understands.",
  "kind": "prepared",
  "stages": { "depth": { "method": "fit", "params": {} } }
}
```

A stage a config does not name, or names with depthpro-dav2's method, takes depthpro-dav2's entry; params left out take the method's `PARAMS` defaults; `runtime` is `local` or a runtime named in `runtimes.local.json` (Runtimes, below); any other is refused with what to create. A stage that names no runtime takes depthpro-dav2's for that stage, also with another method. **Every stage that loads a model runs on the cluster in every prepared config** (plan 036): depthpro-dav2 puts camera, rows, shadow, gbuffer, depth, matte and normals on `cluster`, and plate and light (no model) here, so the configs' costs are measured on one GPU type and compare.

**Without a cluster** (tests, contributors): `--runtime local` runs every stage of the config on this machine, for example `prep/.venv/bin/python prep/run.py --config depthpro-dav2 --background park-v1 --runtime local`. Its outputs have their own store keys (the runtime is part of the key), so they never mix with the GPU's, but the run folder `data/runs/<config>/<video>/` then links to them until the next run without `--runtime`. `"untested": true` marks a config whose methods have never run: `--list` and the run say so. An unknown key, stage, method or param is an error, not ignored. `kind` is `prepared`, the only kind. **To add a config**, copy `configs/depth-fit.json`, change the stages, then run it; `prep/test_run.py` loads every stage of depthpro-dav2.

**Videos.** Input videos are files in `data/inputs/` (or the older `data/prepared/inputs/`), each known by its file name without the ending (`park-v1`, `park-v1-obj`). What belongs to a video and not to a config lives beside it in `data/inputs/<name>.json`: `object_height` (m, the object's real height; default 1.0), `camera_height` (m; replaces the estimate in `camera.json`) and `setup` (a set-up saved from the page by `tools/save_setup.py`; its `f` and `theta_deg` are used by the shadow, gbuffer and depth stages). Any other key is an error. A replaced video keeps the saved values of its name (here and in the browser), so give a new video a new name.

**The store.** Each stage's output goes to `data/store/<stage>/<key>/`. The key is a hash of the stage, the method, its `VERSION`, its params (defaults filled in), the keys of the stages it reads, the content hash of the input video (plate and matte) and the video settings that stage reads (the camera: `camera_height`; shadow, gbuffer, depth: the set-up's `f` and `theta_deg`; matte: `object_height` and the background's frame rate the object video is converted to). Same key, same output: the stage is skipped. So two configs share every output they agree on, a changed param or setting makes that stage and the stages that read it again and nothing else, and a new `VERSION` of a method remakes its outputs. The depth models' outputs on a plate are kept once in `data/store/models/<model>-<hash of the plate's pixels>.npz` (the `cache` param of the camera, rows, shadow, gbuffer and depth stages). A stage runs into `<key>.tmp` and is renamed only after its contract check passed, so a failed run leaves nothing behind.

**The record.** Next to each output, `stage.json` holds the stage, method, version, params, the keys of its inputs (a video: its file name), the video settings it read, the runtime, the start time, `seconds` of wall time, `peak_mb` (the stage process's peak memory on the CPU side), on a GPU also `gpu_peak_mb` (torch's peak allocation; absent for a stage that uses no torch model on the GPU) and `gpu_process_mb` (the card's own count for the process, sampled by `nvidia-smi` once a second: with the CUDA context, and the only number for ONNX Runtime's BiRefNet), the `device` (`cuda` when the stage's machine has a GPU torch can use, which the models then use, else `cpu`) and the `machine` (`cpu` model, `cores`, `memory_mb`, `gpu` or null); for the frame-by-frame stages (`light`, `matte`, `normals`) also `frames` and `seconds_per_frame`.

**A run** is `data/runs/<config>/<video>/`, the folder the page reads, listed as `<config>.<video>` in `web/clips.local.json` (git-ignored, merged into `web/clips.json` by the page). It holds relative links into `data/store/` (never into a checkout) for every file of its stages, `clip.json` (`prep/assemble.py`) and `run.json`: the config as resolved, the key of every stage, and the cost table (every record, the summed `seconds` and the largest `peak_mb`). `cost.seconds` is the sum of the stages' own `seconds`: compute only, with each stage loading its models, and without the time a cluster job waited in the queue or the copying to and from the cluster. A stage two configs share is counted in both runs with the one record it has. Comparing the `keys` of two `run.json` files shows which outputs two configs share. A background run also writes the depth's scale and the video's saved set-up into `web/clips/<config>.<video>.json` (git-ignored), where the page reads them. A background run folder:

| File                                       | What                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `atlas.mp4`                                | the video (short side scaled down to 720 if larger, never below, even sizes; at most its first 4096 frames) on the top rows, a black band of 512 rows below it, and the frame code (twelve 32 × 32 squares, MSB first; `code_bits: 12` in `clip.json`, rendered clips have 8) at the right end of the band; same settings as `render/README.md`                                                                                                                          |
| `plate.png`                                | the clean plate: per-pixel median over 30 evenly spaced frames                                                                                                                                                                                                                                                                                                                                                                                                           |
| `plate.json`, `camera.json`, `shadow.json` | the plate, camera and shadow stages' own values (`docs/CONTRACTS.md`), from which `prep/assemble.py` builds `clip.json`                                                                                                                                                                                                                                                                                                                                                  |
| `clip.json`                                | the same shape as a rendered clip's, plus `"prepared": true`, `"input"` (the video's path, size and modification time), `"version"` (1), `"camera"` (estimated once from the plate, then frozen), `"confidence"`, `"horizon_spread_px"`, `"camera_motion_px"`, `"estimates"` (every single estimate), `"scale_source"`, `"warnings"`, and the shadow's direction and darkness estimated from the plate (`"sun"`, `"sun_source"`, `"shadow"`, ...: Shadow from the scene) |
| `light.json`                               | how the light changes over the video (Light over time, below): per frame the ground's gain per colour channel relative to frame 0, or `"constant": true` with no frames                                                                                                                                                                                                                                                                                                  |
| `depth/`, `gbuffer/`                       | the rows, shadow and depth stages' pictures; the G-buffer                                                                                                                                                                                                                                                                                                                                                                                                                |
| `run.json`                                 | the resolved config, the stage keys and the cost table                                                                                                                                                                                                                                                                                                                                                                                                                   |

The older folders in `data/prepared/<name>/` have the same files (made by the removed `prep/pair.py`, with the model outputs in `cache/`); they are kept as they are. `prep/run.py --import-caches` copied their `cache/*.npz` into `data/store/models/` once, so the default config did not run the models again.

## Runtimes

A stage's **runtime** is where its command runs. `local` runs `prep/stage.py` here. Any other name is a runtime set up in `runtimes.local.json` at the repository root (git-ignored; copy `runtimes.example.json`):

```json
{
  "cluster": {
    "helper": "../../.ai/bin/cluster.sh",
    "setup": "source ~/vc/envs/prep/bin/activate && export HF_HOME=~/.cache/huggingface TORCH_HOME=~/.cache/torch",
    "time": "01:00:00",
    "mem": "32G",
    "cpus": 8,
    "gpus": 1,
    "poll_s": 60
  }
}
```

`helper` is a script, relative to the repository root (from a worktree `../../../.ai/bin/cluster.sh`); `ssh_host` is the ssh name of the cluster's login host, used only by the live GPU session's port forward (`live/README.md`); `live_tier` is that session's tier, `paid` (the default) or `free` (`live/README.md`); `setup` is the shell line the job runs first (activate the environment, point the model caches at the downloaded weights); `time`, `mem`, `cpus`, `gpus` are the job's limits (the defaults shown); `poll_s` how often to look whether the job is done. Partition, account, quality of service and GPU type are the helper's business. With no settings file, a config that names a runtime stops with what to create.

**What the cluster runtime does** (`prep/cluster.py`). All the cluster stages of one `prep/run.py` call that can share a job go into one job, in stage order, so the queue is waited in once: a stage joins when each of its inputs is in the store or made earlier in the same job. Local stages run before the job when they can and after it when they read its outputs (`default`: plate here; camera, rows, shadow, gbuffer, depth, matte, normals in one job; then light here). For a job it makes the **run's copy** in `data/out/<runtime>/<name>/`: `prep/`, `tools/`, `render/`, the inputs the job does not make itself at the same paths under `data/`, and `jobs/<name>.json` (the stages) and `jobs/<name>.sbatch` (the job script: the limits, `--output`, the setup line, then `python prep/run.py --job jobs/<name>.json`, which runs each stage as a local run does and writes its record on the GPU node, so `device` and `machine` are the cluster's). It then calls the helper: `sync` the copy up, `submit` the script, `fetch` `jobs/<name>.done` (the job's exit status, written at its end) until it comes, then `fetch` each output and `data/store/models/` (the model outputs, so later local stages do not run a model again). Each output is renamed into `data/store/<stage>/<key>/` only after the job succeeded; a failed job prints its log's end and stores nothing. The record names the runtime (`"runtime": "cluster"`). A runtime other than local is part of the store key (plan 034): a GPU's output differs from the laptop's in rounding and has its own cost record, so a `--runtime local` run makes its own outputs beside the cluster's and never replaces them; the stages after a cluster stage get new keys too.

**A helper** is any executable taking four commands; another cluster needs only another small script:

| command                      | does                                                                                                       |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `check`                      | the login works (prints something, exit 0)                                                                 |
| `sync <name> <folder>`       | copies the folder to the run `<name>` on the cluster (replacing what was there)                            |
| `submit <name> <script>`     | submits the script (a path inside the run) from its folder and prints the job id                           |
| `fetch <name> <path> <dest>` | copies the file or folder `<path>` of the run into the local folder `<dest>`; fails when it does not exist |

`.ai/bin/cluster.sh` in the project root (outside this repository) is the helper for the MLP cluster. `tools/test_cluster_helper.sh` is a fake one for tests: the "cluster" is a local folder and `submit` runs the script with bash, on the CPU.

**Dry run.** `--dry-run [folder]` prints for every stage where it would run (`local`, the runtime's name, or `in store`), writes each job's `jobs/<name>.sbatch`, `jobs/<name>.json` and `jobs/<name>.commands.txt` (the copies and the helper calls) into the folder (default `data/out/dry/`), and runs and contacts nothing:

```bash
prep/.venv/bin/python prep/run.py --config depthpro-dav2 --background park-v1 --object park-v1-obj --force plate --force matte --dry-run
```

**The cluster's environment** is made once by `tools/cluster_env.sh`, run on the cluster's head node from a synced copy (`bash tools/cluster_env.sh`, about 15 minutes): a venv from `/usr/bin/python3.12` (the cluster's default `python3` is 3.14, newer than torch 2.8's wheels) with `prep/requirements.txt`'s versions in their CUDA 12.8 builds, plus `prep/requirements-cluster.txt` (onnxruntime-gpu 1.25.1, GeoCalib v1.0, MoGe and Depth Pro 2 at the commits installed in plan 034), and the weights downloaded into `~/.cache/huggingface` and `~/.cache/torch` (GPU nodes may have no internet). onnxruntime-gpu must be a CUDA 12 build: 1.31 needs CUDA 13, fails to load its CUDA library and quietly runs BiRefNet on the CPU, so `matte/birefnet.py` prints the provider it got.

**Many runs in one job** (plan 034). The runtime makes one job per `prep/run.py` call; `tools/cluster_batch.py` puts the cluster stages of many runs into one job, so the queue is waited in once and every run shares one GPU: `build <folder> <config>:<background>[:<object>] ...` makes the run's copy from each run's dry run, `tools/cluster_batch.sbatch` runs a smoke test (a GPU torch can use, every package, every weight, BiRefNet opened on CUDA, one cheap stage with its record; it ends the job at once when it fails), then the first run of each config, then the rest of each config whose first run passed, printing one `RUN` line per run and one `METHOD` line per config; `collect <folder>` moves the fetched outputs that the store does not have into it. After that, `prep/run.py` for each run finds the cluster stages in the store and runs the local ones here. The commands are in the script's first lines. `build` takes `prep/run.py`'s `--runtime <runtime>` (every stage on it) and `--force <stage>` (repeatable); a stage several runs share is made and timed once, by the first run of the job that gets to it (a later run leaves out what is already there, so a failed or skipped run never takes a shared stage with it); a forced stage is already in the store, so `collect --replace` puts the new output and its record in the old one's place.

Tests: `prep/test_cluster.py` runs the light stage of park-v1 here and through the runtime with the fake helper and compares the outputs; it also checks which stages share a job and the job script.

## Cluster methods

These methods cannot be installed on the development laptop (installing from source is blocked here), so they run only on the cluster. They first ran in plan 034, all on one NVIDIA L40S (48 GB) of the MLP cluster, on the five benchmark backgrounds; every run passed its contract check. `prep/test_cluster_methods.py` checks what each does with a model's output on made-up data.

| config            | stages and methods                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  | model, source (read 2026-11-21)                                                                                                                                 | licence                                                                                                                                                        | weights                                                                                                                                                                |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `camera-moge2`    | camera `moge2`: `sky_and_depth` with MoGe-2's metric depth and focal length (`intrinsics[0, 0]` is in image widths) in DepthPro's place                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Microsoft MoGe-2, `Ruicheng/moge-2-vitl` (param `model`; also `-vitl-normal`, `-vitb-normal`, `-vits-normal`), `github.com/microsoft/MoGe` at commit `74fbce05` | code MIT (DINOv2 part Apache 2.0); weights MIT (model cards)                                                                                                   | 1.31 GB (`model.pt`)                                                                                                                                                   |
| `camera-geocalib` | camera `geocalib`: focal length and gravity from one picture; tilt and roll from gravity, height not measured, so a stated 1.6 m (`scale_source`: `default 1.6 m (GeoCalib gives no height)`), the only constant any camera method uses; a horizon below the picture (no ground in view) is kept with a warning (VERSION 3; VERSION 2 of plan 034 put a level camera there); confidence high when the gravity uncertainty is at most 1 deg and the focal length's at most 10 % (guessed limits)                                                                                                                                                                                                                                                                     | GeoCalib `pinhole` weights (param `weights`: `pinhole` or `distorted`), `github.com/cvg/GeoCalib` tag v1.0                                                      | code Apache-2.0; weights CC-BY-4.0                                                                                                                             | 110 MB (`geocalib-pinhole.tar` in `$TORCH_HOME/hub/geocalib/`)                                                                                                         |
| `camera-vjepa`    | camera `vjepa_head` (plan 050): a frozen V-JEPA 2.1 video model reads every 8th frame of the plate's `atlas.mp4` (two clips of 16 such frames, the first and the last), a small head turns its features into the horizon, roll, focal length and camera height, averaged over the two clips; adapted from a teammate's standalone compositor; the head was trained on rendered street scenes only; roll is kept in `estimates` and warned about above 2 deg, not used; a picture that is not 16:9 is seen as its centre 16:9 crop; confidence high when the two clips' horizons are within 10 px, h in 0.3 to 7 m and the tilt in -5 to 40 deg (the head's training range; guessed limits). Also runs on the laptop's CPU with the weights in `data/weights/torch/` | V-JEPA 2.1 ViT-B/16 (86.8 M parameters, frozen) plus a 0.93 M-parameter head, `github.com/facebookresearch/vjepa2` at commit `204698b`                          | code MIT; weights listed in that repository (Meta's V-JEPA 2 model cards say MIT); the head (`prep/camera/vjepa/head.pt`) has no stated licence                | 1.66 GB checkpoint (`vjepa2_1_vitb_dist_vitG_384.pt` in `$TORCH_HOME/hub/checkpoints/`, code in `$TORCH_HOME/vjepa2`), plus the 3.9 MB `head.pt` in the repository     |
| `depthpro2`       | camera, rows and depth `depthpro2`: `sky_and_depth`, `depth_models` and `agree` with Depth Pro 2 in DepthPro's place (shadow and gbuffer keep DepthPro)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Apple Depth Pro 2, size `depthpro2-l` (param `size`; also `-s`, `-b`, `-h`), `github.com/apple-aiml-research/ml-depth-pro-2` at commit `aa389cbb`               | code: the repository's `LICENSE` (Apple); weights: Apple Machine Learning Research Model licence, research only, non-commercial (fits this university project) | 1.34 GB + 94 MB field-of-view estimator, from Apple's CDN into `$TORCH_HOME/hub/checkpoints/` (the presets do not load the Hub repos `apple/DepthPro2-L` and `-focal`) |

**Against depthpro-dav2** (`tools/evaluate.py --compare depthpro-dav2 <config>`, bench v3, plan 036: every method's own camera, all model stages on one NVIDIA L40S; lower is better except the order score; plan 047 removed the other scores from the table and the result files; bold: the best of the configs scored on every background; camera-vjepa from plan 050, on the free tier's L40S):

| score                   | default   | camera-moge2 | camera-geocalib | depthpro2  | camera-vjepa |
| ----------------------- | --------- | ------------ | --------------- | ---------- | ------------ |
| camera.horizon_px       | **13.14** | 13.67        | 8.47 \*         | 23.04      | 34.92        |
| camera.tilt_deg         | 2.54      | **1.35**     | 1.89 \*         | 2.12       | 1.99         |
| camera.f_pct            | 38.14     | 11.19        | 25.76 \*        | 43.15      | **7.74**     |
| camera.walk_px          | 146.6     | 55.7         | 88.2 \*         | 150.3      | **55.1**     |
| end_to_end.box          | 7.49      | 7.65         | 7.75            | 8.19       | **6.71**     |
| rows.order_pct (stills) | 94.4      | same         | same            | not scored | same         |

- **depth-fit** (not in the table) equals depthpro-dav2 in every camera and hiding score; it differs in the depth on the stills (order 90.5 % against 94.1, edge 23.5 px against 4.4) and in the final picture of park-dolly-v1 (box 5.95 against 6.82).
- **The default's own camera** is worse than the standard camera it used to fall back to: on park its focal length is 2174 (true 1244, 75 % off), where the old 55 deg start happened to give 1229. Its height on the three lawns is 0.01 to 0.07 m (true 1.6 m): the plane fit sees the lawn as a floor just below the lens. The lawn cases have no object, so the final picture does not show it.
- **Depth Pro 2**'s 1.5 % of plan 034 came from the field-of-view clamp: on the lawns it estimates a focal length of about 2200 (a 32 deg view, outside 35 to 80), which the clamp replaced by 55 deg, close to the truth. Without it the focal length is 43 % off and the height on the lawns 0.3 m. The final picture is about even with the default's (box 8.19 against 7.49, steadier). Its depth on the stills is not scored: the stills' model outputs live in `data/prepared/`.
- **MoGe-2** now gives the best camera over all eight backgrounds (focal length 11.2 %, walk 56 px), a slightly worse horizon, and two extra visibility flips on park; box 7.65.
- **V-JEPA head** (plan 050): the best focal length (7.7 % off) and walk (55 px) of all configs, a slightly better tilt than the default, and the worst horizon: on every background it puts the horizon too high, by 5 to 67 px. Its height is 1.5 to 1.9 times the truth on the parks and meadow and 0.25 to 0.36 times on the lawns (`h_ratio`; the walk score does not see absolute height). Roll is under 0.4 deg everywhere, so no roll warning. Every camera came out `high` (the guessed limits separate nothing here). Every background was made, the lawns too (unlike GeoCalib, the horizon stays in the picture); box 6.71. The head was trained on rendered street scenes only, and nothing was tuned. On the laptop's CPU (FP32) its numbers match the GPU's (FP16 autocast) within 0.3 px of focal length and 0.01 m of height on park-v1.
- **GeoCalib** (\* its camera scores are over park, meadow and the three clips where things move, the others' over eight backgrounds): on the three lawns its own camera looks about 33 deg up (no vertical lines to find gravity from), so the horizon is below the picture and there is no ground; the shadow stage then fails (`np.interp`: empty sample points), the lawn runs cannot be made, and its result file records the three cases as failed. On park and meadow its pictures are made: park f 1640, tilt 7.6 deg (true 1244, 10 deg); box 7.75, the steadiest of the four with MoGe-2 and Depth Pro 2.

**GPU costs** (from the records, NVIDIA L40S; seconds are the stage process's wall time, so the first stage of a kind on a fresh node includes about 1 minute of loading torch and the weights from the network home, the second number):

| stage, method                                              | seconds, warm to cold | per frame    | GPU memory: torch peak, process (MB) | laptop CPU                       |
| ---------------------------------------------------------- | --------------------- | ------------ | ------------------------------------ | -------------------------------- |
| camera `sky_and_depth` (DepthPro, DAV2 Metric Base)        | 11 to 75              |              | 3776, 6292                           | (its models came from the cache) |
| camera `moge2`                                             | 20 to 58              |              | 2910, 3756                           | not installable                  |
| camera `geocalib`                                          | 5 to 34               |              | 501, 626 to 1170                     | not installable                  |
| camera `depthpro2`                                         | 10 to 41              |              | 2952, 4630                           | not installable                  |
| camera `vjepa_head` (V-JEPA 2.1 ViT-B and head, two clips) | 84 to 445             |              | 549, 1260                            | 45 to 70 (14 cores, FP32)        |
| rows `depthpro2` (with DAV2 Large)                         | 7 to 50               |              | 1846, 2946                           | not installable                  |
| rows `depth_models` (models from the job's cache)          | 1 to 3                |              | none                                 | 1.6 to 18                        |
| matte `birefnet` (30 frames)                               | 17 to 61              | 0.55 to 2.04 | none (ONNX), 15812                   | 533 s, 17.8 per frame            |
| normals `model` (30 frames)                                | 22 to 23              | 0.74 to 0.77 | 209, 798                             | 30 s, 1.0 per frame              |

All three jobs of plan 034 together used 0.45 GPU-hours (about 27 minutes), smoke tests included. Plan 036 made every prepared config's model stages on the five backgrounds in one job of 0.47 GPU-hours (28 minutes, smoke test included; job 3745098 on an L40S); rows, matte and normals were reused from plan 034 by key. Outputs made on the GPU equal the laptop's up to rounding: DepthPro's depth has a median relative difference of 0.1 to 0.6 %, focal lengths agree within 1 px, the cut-out's alpha within 1 of 255 except a few edge pixels. Only the rows stage's ground threshold can tip: on lawn-cloud-v1 the laptop found no ground and the GPU 27.5 %.

## Preparation times on the L40S

Every run of five configs on every video the catalogue names, made again on 2026-12-01 with `prep/run.py --runtime cluster` and every stage forced (`tools/cluster_batch.py build --runtime cluster --force plate --force matte`), in one job on one NVIDIA L40S of the paid tier (job 3763850, node scotia02, 1 h 12 min with its smoke test). So every stage ran on the GPU node, plate, light and movers too, and every record says `device: cuda` and names the L40S. `camera-vjepa` was not made again: its runs keep their earlier records, with plate, light and movers timed on the laptop.

"Preparation" is the run's `cost.seconds`: the sum of its stages' own seconds. That is compute only, with each stage loading its models, and without the wait in the queue or the copying. Three things to know when reading it:

- A stage two configs share is made once and counted in both (`depth-fit` differs from `depthpro-dav2` only in its depth stage, so the two are almost equal; the object stages are the same in every config).
- The first use of a model on a fresh node reads its weights from the network home, which can take a minute. `depthpro-dav2` on `park-v1` ran first and paid for that: its camera took 128 s and its rows 73 s, against 21 s and 14 s on `lawn-v1` later in the same job.
- A depth model's output for a plate is kept (`data/store/models/`), so the first stage that needs it pays for it and the later stages of that video do not.

"Prepared frames per second" is frames / preparation seconds, to set beside the video's own frame rate: no config prepares as fast as the video plays.

| config                | video              | frames | video fps | preparation (s) | prepared frames per second | GPU         |
| --------------------- | ------------------ | ------ | --------- | --------------- | -------------------------- | ----------- |
| `camera-moge2`        | `lawn-cloud-v1`    | 150    | 30        | 64              | 2.4                        | NVIDIA L40S |
| `depth-fit`           | `lawn-cloud-v1`    | 150    | 30        | 71              | 2.1                        | NVIDIA L40S |
| `depthpro-dav2`       | `lawn-cloud-v1`    | 150    | 30        | 71              | 2.1                        | NVIDIA L40S |
| `depthpro2`           | `lawn-cloud-v1`    | 150    | 30        | 54              | 2.8                        | NVIDIA L40S |
| `camera-moge2`        | `lawn-sunmove-v1`  | 150    | 30        | 58              | 2.6                        | NVIDIA L40S |
| `depth-fit`           | `lawn-sunmove-v1`  | 150    | 30        | 70              | 2.1                        | NVIDIA L40S |
| `depthpro-dav2`       | `lawn-sunmove-v1`  | 150    | 30        | 71              | 2.1                        | NVIDIA L40S |
| `depthpro2`           | `lawn-sunmove-v1`  | 150    | 30        | 51              | 2.9                        | NVIDIA L40S |
| `camera-moge2`        | `lawn-v1`          | 150    | 30        | 66              | 2.3                        | NVIDIA L40S |
| `depth-fit`           | `lawn-v1`          | 150    | 30        | 69              | 2.2                        | NVIDIA L40S |
| `depthpro-dav2`       | `lawn-v1`          | 150    | 30        | 69              | 2.2                        | NVIDIA L40S |
| `depthpro2`           | `lawn-v1`          | 150    | 30        | 51              | 3                          | NVIDIA L40S |
| `camera-geocalib`     | `meadow-v1`        | 150    | 30        | 172             | 0.87                       | NVIDIA L40S |
| `camera-moge2`        | `meadow-v1`        | 150    | 30        | 189             | 0.79                       | NVIDIA L40S |
| `depth-fit`           | `meadow-v1`        | 150    | 30        | 208             | 0.72                       | NVIDIA L40S |
| `depthpro-dav2`       | `meadow-v1`        | 150    | 30        | 208             | 0.72                       | NVIDIA L40S |
| `depthpro2`           | `meadow-v1`        | 150    | 30        | 171             | 0.88                       | NVIDIA L40S |
| `camera-geocalib`     | `garden-dark-v1`   | 150    | 25        | 50              | 3                          | NVIDIA L40S |
| `camera-moge2`        | `garden-dark-v1`   | 150    | 25        | 78              | 1.9                        | NVIDIA L40S |
| `depth-fit`           | `garden-dark-v1`   | 150    | 25        | 50              | 3                          | NVIDIA L40S |
| `depthpro-dav2`       | `garden-dark-v1`   | 150    | 25        | 50              | 3                          | NVIDIA L40S |
| `depthpro2`           | `garden-dark-v1`   | 150    | 25        | 51              | 2.9                        | NVIDIA L40S |
| `camera-geocalib`     | `park-dolly-v1`    | 150    | 30        | 125             | 1.2                        | NVIDIA L40S |
| `camera-moge2`        | `park-dolly-v1`    | 150    | 30        | 129             | 1.2                        | NVIDIA L40S |
| `depth-fit`           | `park-dolly-v1`    | 150    | 30        | 123             | 1.2                        | NVIDIA L40S |
| `depthpro-dav2`       | `park-dolly-v1`    | 150    | 30        | 124             | 1.2                        | NVIDIA L40S |
| `depthpro2`           | `park-dolly-v1`    | 150    | 30        | 123             | 1.2                        | NVIDIA L40S |
| `camera-geocalib`     | `park-movers-v1`   | 150    | 30        | 132             | 1.1                        | NVIDIA L40S |
| `camera-moge2`        | `park-movers-v1`   | 150    | 30        | 140             | 1.1                        | NVIDIA L40S |
| `depth-fit`           | `park-movers-v1`   | 150    | 30        | 142             | 1.1                        | NVIDIA L40S |
| `depthpro-dav2`       | `park-movers-v1`   | 150    | 30        | 143             | 1.1                        | NVIDIA L40S |
| `depthpro2`           | `park-movers-v1`   | 150    | 30        | 123             | 1.2                        | NVIDIA L40S |
| `camera-geocalib`     | `park-pullback-v1` | 150    | 30        | 116             | 1.3                        | NVIDIA L40S |
| `camera-moge2`        | `park-pullback-v1` | 150    | 30        | 123             | 1.2                        | NVIDIA L40S |
| `depth-fit`           | `park-pullback-v1` | 150    | 30        | 140             | 1.1                        | NVIDIA L40S |
| `depthpro-dav2`       | `park-pullback-v1` | 150    | 30        | 142             | 1.1                        | NVIDIA L40S |
| `depthpro2`           | `park-pullback-v1` | 150    | 30        | 98              | 1.5                        | NVIDIA L40S |
| `camera-geocalib`     | `park-v1`          | 150    | 30        | 188             | 0.8                        | NVIDIA L40S |
| `camera-moge2`        | `park-v1`          | 150    | 30        | 220             | 0.68                       | NVIDIA L40S |
| `depth-fit`           | `park-v1`          | 150    | 30        | 302             | 0.5                        | NVIDIA L40S |
| `depthpro-dav2`       | `park-v1`          | 150    | 30        | 304             | 0.49                       | NVIDIA L40S |
| `depthpro2`           | `park-v1`          | 150    | 30        | 147             | 1                          | NVIDIA L40S |
| `camera-geocalib`     | `garden-v1`        | 150    | 25        | 47              | 3.2                        | NVIDIA L40S |
| `camera-moge2`        | `garden-v1`        | 150    | 25        | 51              | 2.9                        | NVIDIA L40S |
| `depth-fit`           | `garden-v1`        | 150    | 25        | 48              | 3.1                        | NVIDIA L40S |
| `depthpro-dav2`       | `garden-v1`        | 150    | 25        | 49              | 3.1                        | NVIDIA L40S |
| `depthpro2`           | `garden-v1`        | 150    | 25        | 50              | 3                          | NVIDIA L40S |
| every config (shared) | `meadow-v1-obj`    | 30     | 30        | 92              | 0.32                       | NVIDIA L40S |
| every config (shared) | `park-v1-obj`      | 30     | 30        | 143             | 0.21                       | NVIDIA L40S |
| every config (shared) | `person-v1-obj`    | 90     | 25        | 79              | 1.1                        | NVIDIA L40S |

Not made: `camera-geocalib` on `lawn-v1` failed again in its shadow stage (`ValueError: array of sample points is empty` from `np.interp` in `prep/metric_depth.py`): GeoCalib puts the horizon below the picture on the lawns, so there is no ground to measure (Cluster methods, above). `lawn-cloud-v1` and `lawn-sunmove-v1` failed the same way in plan 036 and were not tried again.

## Models and licences

Read on 2026-11-13 from each model's Hugging Face card and, where the card says nothing, the upstream repository (`data/weights/` holds only the weights, no licence files).

| model                                 | weights from                                                        | licence, as stated                                                                                                                                                                                                                                                             | what we use it for                                                                                                                                                                        |
| ------------------------------------- | ------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| BiRefNet (general, ONNX export)       | `onnx-community/BiRefNet-ONNX` (an export of `ZhengPeng7/BiRefNet`) | MIT (model card)                                                                                                                                                                                                                                                               | cutting the object out of its video (matte stage, `birefnet` method)                                                                                                                      |
| Apple DepthPro                        | `apple/DepthPro-hf`                                                 | Apple's own terms, not an open-source licence: the card's text says "Apple-ASCL", its metadata tag `apple-amlr`; the upstream `apple/ml-depth-pro` README puts the weights under its `LICENSE` file (Apple sample-code terms). Read that file before any use beyond the course | focal length, tilt, camera height and a horizon row from the clean plate (camera stage); half of the default depth (`prep/metric_depth.py`: depth and gbuffer stages) and the ground rows |
| Depth Anything V2 Metric Outdoor Base | `depth-anything/Depth-Anything-V2-Metric-Outdoor-Base-hf`           | CC-BY-NC-4.0, **non-commercial**: the card states no licence; the upstream `DepthAnything/Depth-Anything-V2` README says the Base, Large and Giant models are CC-BY-NC-4.0                                                                                                     | a horizon row (camera stage); the depth for occlusion and the G-buffer with the `fit` method                                                                                              |
| Depth Anything V2 Large               | `depth-anything/Depth-Anything-V2-Large-hf`                         | CC-BY-NC-4.0, **non-commercial** (model card, read 2026-11-14; the upstream README agrees)                                                                                                                                                                                     | half of the default depth for occlusion and the G-buffer (`prep/metric_depth.py`: depth and gbuffer stages) and the ground rows                                                           |
| Depth Anything V2 Small               | `depth-anything/Depth-Anything-V2-Small-hf`                         | Apache-2.0 (model card; the upstream README agrees)                                                                                                                                                                                                                            | the object's normals (normals stage, `model` method)                                                                                                                                      |

The SAM 2.1 weights in `data/weights/` (`facebook/sam2.1-hiera-large`, Apache 2.0) are no longer used since plan 020.

## Set-up

From the repository root:

```bash
uv venv prep/.venv --python 3.12
uv pip install --python prep/.venv/bin/python --index-strategy unsafe-best-match -r prep/requirements.txt
prep/.venv/bin/python prep/test_background.py        # prints ok
prep/.venv/bin/python prep/test_run.py               # prints ok
prep/.venv/bin/python prep/test_stage.py             # prints ok
prep/.venv/bin/python prep/test_cluster.py           # prints ok (the cluster runtime with a fake helper)
prep/.venv/bin/python prep/test_cluster_methods.py   # prints ok
```

Model weights (about 2.2 GB) download into `data/weights/hf/` on the first run.

**Limits of the input.** A background video is cut to its first 4096 frames (the 12-bit frame code counts only to 4096: 2 min 16 s at 30 fps, 68 s at 60 fps), with a printed warning; its frames are streamed through ffmpeg, so memory does not grow with the length: on a 400-frame 1280 × 720 video, reading the frames, writing the atlas and checking all 400 frame codes peak at 318 MB; the whole run peaks at 8.9 GB (DepthPro) and took 702 s (plan 020). With the depth models cached, the plane fit's full SVD still takes 6.2 GB (a follow-up). The picture must be at least 384 px wide (twelve code squares). A picture whose short side is above 720 is scaled down to 720 lines (2560 × 1080 becomes 1706 × 720); a smaller one is kept as it is. An object video is used for its first 300 frames (10 s at 30 fps) with a printed warning (`prep/run.py`, below): the page holds the object's loop as one picture, and the cut-out takes about 17 s per frame.

## Run

```bash
prep/.venv/bin/python prep/stage.py plate median --in video=<video> --out data/prepared/<name>
prep/.venv/bin/python prep/stage.py camera sky_and_depth --in plate=data/prepared/<name> --out data/prepared/<name>
prep/.venv/bin/python prep/assemble.py data/prepared/<name>        # clip.json from the stages' files
prep/.venv/bin/python prep/score_background.py <name>   # only for our rendered clips, one line per name (below)
```

The camera scorer (`score_background.py`) and the ground-rows scorer (`score_rows.py`) also return their numbers through `prep/score.py`, which `tools/evaluate.py` runs to score a whole config on the benchmark (`docs/EVALUATION.md`).

A rendered clip's input video, if `preview/background.mp4` is not the full clip:

```bash
ffmpeg -framerate 30 -start_number 0 -i data/clips/lawn-v1/background/%04d.png -c:v libx264 -crf 16 \
    -pix_fmt yuv420p data/prepared/inputs/lawn-v1.mp4
```

Time on the development laptop's CPU: DepthPro about 7 min alone (12 min while other jobs use the CPU), Depth Anything 10 s, the rest a few seconds.

## The estimates

All on the clean plate, camera conventions as in `render/README.md` (horizon row `v = cy − f·tan θ`, `cx, cy` = picture centre):

| Key              | Method                                                                                                                                                                                                                                                                                                                                                                               | Gives                                    |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------- |
| `depthpro_plane` | Apple DepthPro (metric depth and focal length); RANSAC plane through the 3D points of the lower 40% of the picture                                                                                                                                                                                                                                                                   | f, θ, roll, h, horizon row, inlier share |
| `depthpro_line`  | on flat ground 1/depth is linear in the row and zero at the horizon: line through DepthPro's 1/depth per row                                                                                                                                                                                                                                                                         | horizon row                              |
| `dav2_line`      | the same line fit on Depth Anything V2 (metric, outdoor)                                                                                                                                                                                                                                                                                                                             | horizon row                              |
| `sky_edge`       | the row where the row-mean colour changes most, among rows whose change spans at least 60 % of the width (16 column blocks; a block agrees when its own change within 3 rows is at least half the row's), ignoring the top and bottom 4 % of rows and dark one-colour rows (letterbox bars); how many times stronger it is than any other row change (0 when no row spans the width) | horizon row                              |

**Confidence** (`"confidence"` in `clip.json`): `high` when the sky edge is clear (strength ratio at least 3) and a depth-based row lies within 25 px of it, or when the depth-based rows agree within 25 px; otherwise `low`. `"horizon_spread_px"` is the distance between the highest and the lowest horizon estimate.

Combining rule (plan 036: the method's own camera, whatever the confidence): f is the median of the f estimates (only DepthPro gives one). The horizon is `sky_edge` when it is clear, otherwise the median of the depth-based rows; θ follows from that row and f. h is DepthPro's plane distance (`scale_source`: `depthpro plane fit (metric depth model)`). Confidence and warnings are information for the reader and the page; they change no value. A warning is written when the field of view is outside the usual 35° to 80°, when the confidence is low ("camera uncertain": check the horizon by hand), when the horizon estimates differ by more than 15 px, when the roll is above 1°, when h is outside 0.2 to 50 m, and when the background moves more than 3 px against the plate (`"camera_motion_px"`: largest shift of any frame, phase correlation; nothing is stabilised).

Up to plan 035 a low confidence threw the estimate away for a standard camera (the median of all horizon rows, 55°, h = 1.6 m, `"occlusion": "off"`), and a field of view outside 35° to 80° was replaced by 55°. On `park-v1` every method was low, so five configs used the same camera and the camera scores did not describe the pictures; both rules are gone. With a low confidence the page still opens the H overlay with "camera uncertain: press [ and ] to set the horizon": put the red line on the horizon with `[` `]`, then size and field of view as in "From two video files to the demo" below. Old prepared folders whose `clip.json` says `"occlusion": "off"` keep that guard on the page.

No second opinion on f could be added: no single-image calibration model installs from PyPI with plain weights (GeoCalib, PerspectiveFields, MoGe, AnyCalib and DeepCalib are not on PyPI; DepthPro is the only model in `transformers` 5.22 that gives a focal length), and depth alone cannot give f: a flat ground unprojected with any f is still a flat plane with the same horizon row.

`score_background.py` finds the truth from the prepared video's name (`data/prepared/inputs/lawn-v1.mp4` scores against `data/clips/lawn-v1/`), or else from the prepared name, and prints per name the horizon row, f, θ and object height errors, h_est / h_true, how far the walk lands from the true foot pixel (mean / max over the frames), and the confidence. Plan 017's results (prepared as `data/prepared/p017-<clip>/`):

| clip            | horizon  | f                    | θ      | object height | walk lands mean / max              | confidence |
| --------------- | -------- | -------------------- | ------ | ------------- | ---------------------------------- | ---------- |
| lawn-v1         | +0.9 px  | −1.6 %               | +0.08° | 1.6 %         | 4.5 / 7.6 px                       | high       |
| meadow-v1       | +0.6 px  | **+80.7 %**          | −2.69° | 81.7 %        | 261.4 / 473.0 px                   | high       |
| park-v1         | +13.9 px | −1.2 % (was +74.7 %) | −0.51° | 1.2 %         | 10.8 / 11.6 px (was 244.5 / 328.2) | low        |
| lawn-cloud-v1   | +0.9 px  | −9.4 %               | +0.78° | 9.4 %         | 30.5 / 48.8 px                     | high       |
| lawn-sunmove-v1 | +0.9 px  | +1.4 %               | −0.15° | 1.4 %         | 5.4 / 8.0 px                       | high       |

meadow's f (39° field of view) is inside the limits, so it is still 1.8 times too long and the confidence says high: the confidence speaks about the horizon only. The limits and the 25 px are tuned on our own renders, which share similar lenses.

A video does not show absolute scale: only the ratio of object height to camera height is visible. `score_background.py` therefore scores h as `h_est / h_true` and scales the true path and object by it before projecting.

MoGe-2 and GeoCalib, the plan's first choices, are installed only from GitHub source, which was not allowed on the development laptop; DepthPro and Depth Anything come from PyPI's `transformers`.

## Light over time

The light stage (`prep/light/ground_ratio.py`) reads the plate stage's `atlas.mp4`, `plate.png`, `plate.json` and the camera in `camera.json`, nothing else, and writes `light.json`. A few seconds.

- **What is estimated: brightness and colour over time.** The ground is every pixel from 2 % of the height below the estimated horizon down, leaving out plate pixels darker than 0.01 (linear). Each frame is divided by the clean plate pixel by pixel, in linear values (sRGB through a 2.2 power), and the median over the ground is taken per colour channel, so things that move, or grass in wind, do not pull it; divided by frame 0's, this is the ground's gain G per channel. A warmer or bluer light therefore tints the object. A centred 5-frame mean smooths it: it cannot lag (measured lag 0 frames on the cloud clip), a sudden change is spread over 2 frames either side. If every frame and channel stays within ±3 % of 1, the file says constant light and has no frames, so a steady clip cannot make the object flicker from noise, and the page draws exactly what it draws without the file.
- **Sun against sky is a rule, not a measurement.** Brightness alone cannot separate them. Lit ground is sky + sun; the page assumes the sky stays and the sun changes, with the split from the shadow darkness r (per channel: sun / sky on the ground q = 1/r^2.2 − 1, measured for rendered clips, 0.65 by default, `7` `8` on the page): G = (1 + k q) / (1 + q) gives the sun strength k. A gain below the sky's own share dims the sky too, with no sun left. A weaker sun gives a fainter shadow. The page does the split, so the darkness the user sets is the one used.
- **The sun's direction** is estimated once from the plate's own shadows (Shadow from the scene, below, plan 025), can be corrected with the light keys and saved, and stays the same over the clip. Tried before (plan 019): looking for a strong cast shadow on the plate's ground (a dark region with the ground's colour tone) whose edge angle could be followed over time. None of the cloud, moving-sun and garden plates has one (0 %, 0 % and scattered dark leaves, the largest region 0.34 % of the ground), and no clip with a turning shadow exists to test it on, so it was not kept. A sun that turns without dimming changes the ground's brightness a little and is read as a stronger sun (below).

The former `prep/score_light.py` (removed in plan 047) turned the gain into k with the clip's measured darkness and printed the largest difference to the true `light.json` and the lag, and for each capture folder the object-box error over all frames and frames 60 to 90 and the extra flicker. Plan 019 prepared each rendered background's video as a plain one (`data/prepared/p019-cloud-bg/`, `p019-sunmove-bg/`, `p019-lawn-bg/`):

| clip                                           | light.json                   | largest difference in sun strength | lag      |
| ---------------------------------------------- | ---------------------------- | ---------------------------------- | -------- |
| lawn-cloud-v1 (sun 1.0 → 0.25 → 1.0)           | changing                     | 0.026 at frame 104 (mean 0.013)    | 0 frames |
| lawn-sunmove-v1 (turns 60°, strength constant) | changing, read as up to 1.29 | 0.292 at frame 149                 |          |
| lawn-v1 (steady)                               | constant                     |                                    |          |

The old estimator (`tools/estimate_light.py`, plan 008, removed) got 0.007 on the cloud clip from the lossless PNG frames; on the re-encoded video a plain mean of the lower half gives 0.016 to 0.022, so most of the gap is the video encoding. On the garden video, the darkened copy below aside, the light really changes: the whole picture gets 17 % brighter (linear) between frames 0 and 60, and the estimate follows it (gain up to 1.15).

A darkened copy of the garden video tests a real recording: every frame's sRGB values times 0.75 + 0.25 cos(2π i / 149), 1 → 0.5 → 1:

```bash
ffmpeg -i data/inputs/garden-v1.mp4 -vf "format=gbrp,geq=r='r(X,Y)*(0.75+0.25*cos(2*PI*N/149))':g='g(X,Y)*(0.75+0.25*cos(2*PI*N/149))':b='b(X,Y)*(0.75+0.25*cos(2*PI*N/149))',format=yuv420p" \
    -c:v libx264 -crf 16 data/inputs/garden-dark-v1.mp4
prep/.venv/bin/python prep/run.py --config depthpro-dav2 --background garden-dark-v1 --object person-v1-obj
```

Its estimated gain is within 0.026 (linear; 0.019 as an sRGB factor) of the darkening times the garden's own gain, at every frame.

## Depth for occlusion

The depth stage (methods `agree` and `fit`, `prep/depth/`; the shared code is `prep/metric_depth.py`) estimates one depth picture of `plate.png`, ties it to the ground the camera in `camera.json` predicts, prints the ground's leftover error, and writes `depth/0000.png` into its out folder and its scale `inv_zc_max` into `depth/0000.json`; `prep/run.py` copies the scale into `web/clips/<page name>.json`, where the page reads it (see `web/README.md`, Occlusion).

- **`agree` (the default, plan 021):** Apple DepthPro (the output the camera stage already cached) and Depth Anything V2 Large (relative), each mapped onto the ground by a **monotone remap**, then the mean of the two `1/zc`. The remap: the ground pixels (found as the gbuffer stage finds them, on a first scale-and-offset fit) give, for each image row, the model's median value there and the flat ground's `1/zc` at that row; an isotonic regression (`scipy`) through those pairs maps any model value to `1/zc`, and beyond the ground's range the fit's straight line continues from the curve's ends. About 15 s with DepthPro cached (Large runs once, 12 s, cached in `cache/`); a background without the camera stage's cache runs DepthPro first, about 13 min.
- **`fit` (plans 012 to 020):** Depth Anything V2 Metric Outdoor Base, `1/zc_ground = a / d + b` over the lower 40 % of the picture, away from depth edges, refitted without outliers. About 20 s.

The camera is the one in `camera.json` (a rendered clip: `clip.json`), with `f` and `theta_deg` from the saved set-up: the `setup` param (`prep/run.py` passes the video's, from `data/inputs/<video>.json`), else `"setup"` in `web/clips/<page name>.json`. It is stored in `depth/0000.json` with the recipe (`"recipe": {"method": "agree", "version": 1}`; `VERSION` in `prep/metric_depth.py` goes up whenever a method's output changes). `prep/run.py` makes the depth again whenever its key changes: another method, a saved set-up, a new camera height. By hand, with the scale then copied into the page's settings yourself:

```bash
prep/.venv/bin/python prep/stage.py depth agree --in plate=data/prepared/park-v1 --in camera=data/prepared/park-v1 \
    --out /tmp/park-depth --params '{"page": "park-v1-prepared"}'
```

Monocular depth is softer than a rendered depth pass, so use a wider edge on the page, `&band=0.06` (plan 012, on `data/prepared/park-v1-exactcam/`: the rendered park-v1's `clip.json`, `atlas.mp4` and `track.json` with the prepared plate, so the camera is exact and only the depth is estimated).

### How the method was chosen (plan 021)

The bake-off script `prep/score_depth.py` (removed in plan 047; it is in the git history) scored depth candidates on still pictures with exact depth, `data/clips/depth-test-v1/<scene>/` (`background/0000.png`, `depth/0000.exr`, `occluders/0000.png`, `clip.json`; rendered by `render/park_v1.py --depthtest <scene>`, `render/README.md`): **park-v1** (a trunk at 9 m, a bench at 6.7 m); **two-trunks** (trunks at 6.5 m and 11.5 m, the near one partly in front of the far one); **bench-box** (a bench seen end-on, a low box at 4.6 m); **pole-bush** (an 8 cm pole, a small leafy tree); **low-wide** (camera 1.0 m high, 4°, 20 mm lens, a tree and a bench near the picture's edges); and **garden**, the real garden plate with no truth, for looking at only. Measures, each against the exact depth after the candidate's own alignment:

| measure                      | what                                                                                                                                                                                                                                                                                                      |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ordering %                   | for object depths every 0.25 m from 3 m to 15 m, the share of occluder pixels on the correct side (nearer or farther than the object), averaged: **the number that matters most**                                                                                                                         |
| edge px                      | for the same depths, the page's hiding mask at visibility 0.5 (nearer than the object and more than 1.5 × band off the ground, band 0.06) against the true one (occluders only, the grass tufts left out): mean distance between the two boundaries both ways, each capped at 50 px                       |
| occluder / ground med, p90 % | `                                                                                                                                                                                                                                                                                                         | z − z_true | / z_true` on occluder pixels and on true ground pixels |
| normal °                     | the gbuffer stage's normals from this depth against those from the exact depth, on occluder pixels                                                                                                                                                                                                        |
| pass share error, flips off  | a 0.4 × 0.6 m card walked 3 m along a line 0.6 m behind and 0.6 m in front of each occluder in 0.1 m steps, with the page's soft test: mean difference of the visible share to the truth's (exact depth, band 0.015), and the difference in visibility flips (counted as `tools/occlusion_pass.mjs` does) |

It cached each model's output on every still in `data/prepared/p021-depth-test/`, which `prep/score_rows.py` still reads for `rows.order_pct`. Marigold needed `diffusers` (never in `requirements.txt`).

**1. Models**, each with the old scale-and-offset fit, averaged over the five scenes (time per picture on the development laptop's CPU, 6 threads; peak memory of the whole run):

| model                                                   | ordering % | edge px  | occluder med / p90 % | ground med / p90 % | normal ° | pass share error | flips off | s per picture | peak GB |
| ------------------------------------------------------- | ---------- | -------- | -------------------- | ------------------ | -------- | ---------------- | --------- | ------------- | ------- |
| Depth Anything V2 Small                                 | 92.9       | 13.00    | 5.4 / 26.3           | 1.8 / 32.4         | 44.0     | 0.012            | 3.8       | 1.3           | 0.8     |
| Depth Anything V2 Base                                  | 93.5       | 12.70    | 5.5 / 22.8           | 1.8 / 27.4         | 40.5     | 0.009            | 3.8       | 3.6           | 1.4     |
| Depth Anything V2 Large                                 | 93.6       | 11.80    | 5.2 / 21.9           | 1.5 / 26.8         | 39.1     | 0.008            | 3.2       | 11.5          | 2.8     |
| Depth Anything V2 Metric Outdoor Base (the old default) | 90.5       | 23.48    | 15.0 / 34.7          | 2.7 / 52.6         | 54.0     | 0.064            | 3.6       | 4.9           | 1.4     |
| Depth Anything V2 Metric Outdoor Large                  | 91.0       | 19.79    | 14.2 / 34.3          | 1.9 / 45.3         | 52.8     | 0.023            | 3.2       | 12.0          | 2.8     |
| Apple DepthPro                                          | **94.4**   | **8.49** | 6.9 / 22.5           | 1.7 / 27.1         | 40.2     | 0.010            | 3.4       | 759           | 9.0     |
| ZoeDepth (`Intel/zoedepth-nyu-kitti`)                   | 91.9       | 20.96    | 14.3 / 26.2          | 3.6 / 30.7         | 56.4     | 0.056            | 3.2       | 5.9           | 2.6     |
| DPT-Large (`Intel/dpt-large`)                           | 90.0       | 17.72    | 10.5 / 36.8          | 2.1 / 44.6         | 51.4     | 0.018            | 4.4       | 2.4           | 2.4     |
| Marigold depth v1.1 (`diffusers`, 1 step, ensemble 1)   | 89.2       | 46.57    | 16.3 / 31.7          | 26.5 / 83.5        | 53.5     | 0.714            | 7.4       | 22.9          | 6.9     |

All nine loaded from plain weights; none was skipped. DPT-Large's loader reports one fusion layer's weights as missing (a layer the original DPT never uses). Marigold gives depth up to an unknown scale and offset (0 near, 1 far), not inverse depth, so neither alignment below suits it (with the monotone remap 1/depth explodes near the camera: ordering 68.1 %); it is out. The relative Depth Anything models beat the metric ones once tied to the ground.

**2. Alignment** on the best three (and Marigold): the monotone remap against the old fit.

| candidate          | ordering % | edge px | occluder med / p90 % | ground med / p90 % | normal ° | pass share error | flips off |
| ------------------ | ---------- | ------- | -------------------- | ------------------ | -------- | ---------------- | --------- |
| DepthPro, fit      | 94.4       | 8.49    | 6.9 / 22.5           | 1.7 / 27.1         | 40.2     | 0.010            | 3.4       |
| DepthPro, monotone | 94.2       | 8.05    | 6.8 / 23.9           | 0.8 / 6.5          | 40.0     | 0.012            | 3.4       |
| Large, fit         | 93.6       | 11.80   | 5.2 / 21.9           | 1.5 / 26.8         | 39.1     | 0.008            | 3.2       |
| Large, monotone    | 93.5       | 9.00    | 4.9 / 22.6           | 0.5 / 3.1          | 39.0     | 0.009            | 3.0       |
| Base, fit          | 93.5       | 12.70   | 5.5 / 22.8           | 1.8 / 27.4         | 40.5     | 0.009            | 3.8       |
| Base, monotone     | 93.3       | 8.90    | 5.5 / 24.9           | 0.5 / 2.5          | 40.3     | 0.008            | 3.4       |

The remap cuts the edge error by 5 to 30 % and the ground's 90th percentile from about 27 % to 3 to 7 %, at 0.1 to 0.2 points of ordering. **Kept**: the ground is what the page's ground rule tests against, and with the old fit Depth Anything's ground beside park-v1's trunk was 6 % too near (plan 012's third flip, gone below). A remap that also depends on the image column (variant iii) was not built in plan 021: after the remap the ground's error in the right third minus the left third is within ±1.9 % on every scene for Depth Anything, and for DepthPro −3.1 % and −3.0 % on two scenes, +0.1 to −1.3 % on the rest. Plan 022 tried it: each model's remapped depth times a factor linear in the image column, fitted by least squares to the flat ground's `zc` over the estimate (per column the median over the found ground), before the mean. It removes the trend (DepthPro −3.1 → +0.6 % on low-wide, −3.0 → 0.0 % on pole-bush) and on the recipe's average moves ordering 94.1 → 94.2 % but edges 4.37 → 4.44 px; per scene edges get worse on pole-bush (8.29 → 10.24 px) and bench-box (1.50 → 1.83 px, ordering 99.2 → 99.0 %), better on low-wide (6.51 → 4.55 px, ordering 93.7 → 94.2 %), unchanged on park-v1 and two-trunks. **Not kept**, the code removed.

**3. Layering by ground contact** (in the former `score_depth.py`, `regions()` and `layer()`): pixels whose aligned `1/zc` is more than 5 % above the flat ground's and nearer than 100 m, grouped into connected regions cut at 10 % steps in `1/zc`; each region's foot is its lowest pixel, walked down while the pixel below looks more like the thing than like the ground. A region or column takes the flat ground's depth at its foot. Guards found necessary on the stills: the pixel below the foot must be within 5 % of the ground's depth (otherwise sky between leaves and shadows became "things"); a contact more than 1.15 times off the region's median model depth is not believed (a bench behind a row of grass otherwise takes the grass's foot; 1.1 and 1.25 tried); and only pixels within 1.15 of the contact take it.

| candidate                            | ordering % | edge px | occluder med / p90 % | normal ° | pass share error | flips off |
| ------------------------------------ | ---------- | ------- | -------------------- | -------- | ---------------- | --------- |
| Large, monotone                      | 93.5       | 9.00    | 4.9 / 22.6           | 39.0     | 0.009            | 3.0       |
| + one depth per region               | 92.9       | 6.15    | 6.0 / 29.2           | 44.1     | 0.009            | 2.6       |
| + one depth per column               | 93.3       | 6.35    | 5.7 / 23.9           | 45.8     | 0.017            | 3.0       |
| + per region, minimum with the model | 93.3       | 10.37   | 5.4 / 23.5           | 44.5     | 0.009            | 3.0       |
| + per column, minimum with the model | 93.6       | 9.69    | 4.7 / 22.6           | 40.0     | 0.008            | 3.0       |
| DepthPro, monotone                   | 94.2       | 8.05    | 6.8 / 23.9           | 40.0     | 0.012            | 3.4       |
| + one depth per region               | 94.2       | 8.86    | 7.0 / 24.6           | 45.1     | 0.012            | 2.6       |
| + one depth per column               | 93.8       | 9.30    | 7.8 / 25.2           | 46.1     | 0.020            | 2.6       |

**Not kept.** Per region cuts Large's edge error by a third, but costs ordering on four of the five scenes and is worse on edges on bench-box and low-wide; on DepthPro it helps nothing. Most ordering errors are within 2 px of an occluder's edge (60 to 80 % of them, except bench-box), which contact depth does not touch, and the foot found is a little too high (the model blurs into the ground near it), so the contact depth comes out a few % too far. Per column breaks on park-v1's bench: the columns between its legs see the far ground under the seat. A control, each region flattened to its own median model depth, was much worse (Base: ordering 89.3 %, edges 17.2 px), so the contact itself is what helps the edges.

**4. Edges, 5. agreement:**

| candidate                                     | ordering % | edge px  | occluder med / p90 % | ground med / p90 % | normal ° | pass share error | flips off |
| --------------------------------------------- | ---------- | -------- | -------------------- | ------------------ | -------- | ---------------- | --------- |
| DepthPro, monotone                            | 94.2       | 8.05     | 6.8 / 23.9           | 0.8 / 6.5          | 40.0     | 0.012            | 3.4       |
| + guided filter r 2, eps 1e-4                 | 93.7       | 8.40     | 7.4 / 25.4           | 0.8 / 6.6          | 41.1     | 0.013            | 3.4       |
| + guided filter r 2, then layering per region | 93.7       | 9.39     | 7.4 / 26.1           | 0.8 / 6.6          | 46.2     | 0.013            | 3.0       |
| + guided filter r 4, eps 1e-3                 | 92.7       | 7.92     | 8.7 / 29.0           | 0.8 / 6.8          | 46.9     | 0.015            | 3.8       |
| + guided filter r 4, then layering per region | 92.7       | 9.09     | 9.2 / 29.6           | 0.8 / 6.8          | 50.3     | 0.015            | 3.4       |
| **mean 1/zc of DepthPro and Large, monotone** | 94.1       | **4.37** | 4.6 / 22.3           | 0.6 / 4.1          | **36.5** | 0.009            | 3.4       |
| median of DepthPro, Large and Base, monotone  | 93.8       | 8.63     | 4.8 / 21.2           | 0.4 / 2.5          | 38.5     | 0.008            | 3.0       |

The guided filter (on `1/zc`, the grey plate as the guide, box filters in `scipy`) is worse at every setting tried (on Large too: r 2 to 8, eps 1e-4 to 1e-2): it smooths the depth more than it snaps it. **Agreement of two models is kept**: against DepthPro alone it halves the edge error on average and is better or equal on edges in every scene (low-wide 22.0 → 6.5 px), with the best occluder error and normals; ordering is 0.1 points lower on average, 1.4 lower on low-wide, 0.8 on two-trunks and 0.6 on park-v1, 2.7 higher on pole-bush.

**6. A wider band where the two models disagree** (0.15 instead of 0.06 where their depths differ by more than 6 %), in the simulated passes: the flips are the same on every scene and the share error rises on bench-box (0.012 → 0.014) and low-wide (0.021 → 0.027). **Not kept**, so the page is unchanged.

**The default against the old method, per scene** (`--table final`):

| scene      | ordering %, old → new | edge px          | occluder med % | normal °    | pass share error | flips off |
| ---------- | --------------------- | ---------------- | -------------- | ----------- | ---------------- | --------- |
| bench-box  | 98.2 → 99.2           | 19.14 → 1.50     | 3.9 → 1.0      | 38.9 → 14.6 | 0.037 → 0.012    | 8 → 8     |
| low-wide   | 92.3 → 93.7           | 32.70 → 6.51     | 11.1 → 6.8     | 55.7 → 42.1 | 0.037 → 0.021    | 3 → 5     |
| park-v1    | 93.4 → 95.6           | 21.21 → 2.30     | 8.9 → 2.0      | 49.6 → 29.4 | 0.045 → 0.005    | 3 → 4     |
| pole-bush  | 83.6 → 94.0           | 19.05 → 8.29     | 27.9 → 5.7     | 66.9 → 50.4 | 0.004 → 0.002    | 0 → 0     |
| two-trunks | 85.1 → 88.2           | 25.30 → 3.27     | 23.1 → 7.7     | 59.1 → 46.0 | 0.196 → 0.006    | 4 → 0     |
| average    | 90.5 → **94.1**       | 23.48 → **4.37** | 15.0 → 4.6     | 54.0 → 36.5 | 0.064 → 0.009    | 3.6 → 3.4 |

Better on ordering and edges in every scene. In the simulated passes the flip count moves further from the truth on low-wide and park-v1 (the page's own passes on park-v1, below, went from 3 to 2 flips, as with exact depth).

**On the page** (`data/prepared/p021-*`, the camera set to the truth, `&band=0.06`; plan 012's commands):

| test                                                          | old (`--method fit`) | new              | exact depth  |
| ------------------------------------------------------------- | -------------------- | ---------------- | ------------ |
| park-v1 (prepared plate), overlap-region error over 91 frames | 3.146                | 3.137            | 3.068        |
| park-v1, pass behind the trunk (Z 9.6): flips                 | 3                    | **2**            | 2            |
| park-v1, pass in front (Z 8.4): visible share                 | 1.000 everywhere     | 1.000 everywhere | 1.000        |
| two-trunks, fox 0.15 → 0.25 m right at Z 7.1: visible share   | 0.738, 0.700         | 0.635, 0.588     | 0.634, 0.586 |
| the same at Z 9.5                                             | 0.746, 0.567         | 0.742, 0.554     | 0.742, 0.566 |
| the same at Z 12.5                                            | 0.214, 0.158         | 1.000, 0.752     | 1.000, 0.765 |

With the old depth the trunk at 6.5 m hid the fox at 12.5 m almost entirely; it should be fully visible at the first position. The scripted park-v1 walk is too easy to tell depths apart (the overlap error barely moves), as plan 012 found.

**What this means for a real video.** Every number above comes from our own renders: one grass texture, one park sky, our tree, bench, box and pole, and lenses of 20 to 35 mm. The thresholds (5 % ground tolerance, 0.35 slope rule) were tuned on them, and the choice among models was made on them. A real garden has no flat lawn edge to edge, leaves move and the camera is estimated, not known: on the garden plate (no truth) the new depth separates the sapling, the planting bed and the fence from the lawn far more clearly than the old one, but sends the upper foliage and fence too far (95th percentile 49 m), because beyond the ground's range the remap only continues a line, and that camera's confidence is low.

## Moving things (plan 041)

The clean plate is a median over time, so it has none of what moves, and every estimate made on it (rows, depth,
shadow) has none either: on its own, the page draws the object over a ball rolling in front of it. The movers stage finds
what moves, frame by frame, so it can hide the object. Two paths, chosen per video:

- **`none`**, the cheap path: nothing moves. Everything stays estimated once and the page loads nothing extra. Right for
  videos that hardly change.
- **`frame_diff`**: each frame (at half size: the layer's size) against the plate times the light stage's gain for that
  frame (relative to the plate: the gains over their median). A pixel moves where a channel differs by more than 0.1
  (sRGB, 0..1) and it is not shadow-like: a darker pixel whose colour (r, g, b over their sum) moved by less than 0.1 is a
  shadow, unless it is darker than 5 % of the expected brightness. The mask loses its specks (an opening), closes its holes
  (two closings, holes filled) and splits into blobs; blobs under 40 layer pixels go. Each blob's pixels get its ground
  row: the bottom edge of its lowest row. The layer rides in the black band of a copy of the plate's atlas
  (`movers/atlas.mp4`, made again from the video with the same frames, encoding and frame code; the plate's own atlas is
  left as it is), so the page plays one video as before and each frame's layer arrives with that frame. How it is packed
  and read: `web/README.md`, Moving things.
- **`auto`** (the default) measures the share of frames with a moving blob and the mean share of pixels in blobs, takes
  `frame_diff` from 25 % of frames up to 3 % of pixels, `none` otherwise, and `none` without measuring when the plate
  warns of a moving camera. Its measurement, choice and reason are in `movers/movers.json` and `clip.json`; the website's
  background page shows them. A config forces a path with `"movers": {"method": "none"}` or `"frame_diff"`.

The thresholds, from the benchmark clips: lawn-v1, meadow-v1, park-v1 and lawn-sunmove-v1 measure 0 % of frames;
lawn-cloud-v1 13 % (the cloud shadows, which the shadow rule mostly removes); park-movers-v1 100 % of frames and 0.95 % of
pixels (the second fox is in every frame); park-dolly-v1 and park-pullback-v1, whose camera moves without the plate
warning (1.0 and 2.2 px of shift), 100 % of frames but 4.6 % and 3.8 % of pixels: the whole picture drifts against the
plate. On park-movers-v1 the mask finds 87 % of the true movers' pixels (`movers/NNNN.png`, at half size) with 94 %
precision (every fifth frame); the ball's lowest row is within one layer row (2 px) of the truth's. The fox's shadow is left
out; the ball's dark contact shadow is partly kept, at the ball's own ground row.

Cost on this laptop (Intel Core Ultra, CPU only): `frame_diff` 17 s for 150 frames of 1280 × 720 (0.11 s per frame:
detection, writing and checking the atlas copy), peak 577 MB; `auto` 28 s when it takes `frame_diff` (it measures first,
then detects again while writing), a few seconds when it takes `none`; `none` nothing. The page: the same frame time with
and without the layer (`web/README.md`, Moving things).

**Limits** (stated, not solved):

- Things that do not touch the ground inside the picture: a bird, a ball in the air, a thing cut by the picture's lower
  edge. Their lowest pixel is taken as their ground row, which is wrong.
- Moving things that touch each other or a still thing of the same colour become one blob with one ground row, the
  lowest; the farther one can then wrongly hide the object.
- A moving camera: the plate is wrong anyway, and the whole picture differs from it. `auto` takes `none` there when the
  plate warns, or when more than 3 % of pixels move; a slow dolly under both limits would get a wrong layer.
- Shadows cast by moving things onto the object are not drawn, and shadows on the ground are dropped only as far as the
  colour rule allows (a strong coloured bounce light breaks it).
- A busy scene with many large movers (a crowd) passes 3 % of pixels and gets `none` under `auto`; force `frame_diff`.
- A thing that stands still for most of the video is in the plate; while it moves, the plate shows it in its resting
  place too, so both places differ and both become blobs.
- The layer is half size and the ground row is coded in 8 bits: about 4 rows per grey level, and the video coding adds
  1 level (median) to 7 (1 % of pixels); things whose ground rows are within about 20 rows of the object's foot row can
  be misjudged at some pixels.

## Ground rows for occlusion (plan 024)

The object goes behind things by comparing **image rows**, not metres, so it needs no camera. On flat ground, farther means higher in the picture, so every point of the scene can be described by the row at which the ground is as far away as that point: its _ground row_. For the object this is exactly the row of its foot on screen. For a background pixel it comes from the depth models: on ground pixels both the model's value and the pixel's own row are known, which gives a monotone curve from model value to row; applied to any pixel it gives a lawn pixel its own row and a tree trunk the row where it meets the lawn. The page hides an object pixel where the background's ground row lies below the object's foot row (nearer) by more than a soft band, and the background pixel is not ground itself; a wrong camera then draws the object at the wrong size, but it still goes behind the right things, and correcting the horizon or the field of view needs nothing recomputed.

The rows stage (`prep/rows/depth_models.py`) writes `depth/rows.png` (16 bits, high byte red, low byte green: row × 16 + 1, pixel centres at row + 0.5; 0 = beyond the found ground, sky or far backdrop, never in front) and `depth/rows.json` (`recipe`, `scale`, `rows_ok`, `reason`, `leftover_rows` per model, `ground_share`). It does not depend on the camera, so a saved set-up or a camera height does not make it again. About 2 s with both models' outputs cached; Depth Anything V2 Large adds about 20 s (3 GB) on a background whose cache lacks it. How it is made (`ground_rows`, `rows_from_models` in `prep/rows/depth_models.py`), for DepthPro and Depth Anything V2 Large separately:

1. A straight line `row = a x + b` through the model's values `x` in the lower 40 % of the picture, away from depth edges, refitted three times without pixels far off it.
2. Ground: pixels where the line's row climbs at least 0.35 times as fast as the pixel's own row (a standing thing does not climb), and only those connected to the bottom tenth of the picture (on the garden a far wall and foliage also recede smoothly; without this rule they bent the curve and the fit was off by 7 rows).
3. Per image row with at least 20 ground pixels, the median `x` against the row; an isotonic (never decreasing) curve through them; ground pixels more than 3 times the median leftover off it dropped; refitted. Nearer than the nearest ground row the line's slope continues; at or beyond the farthest ground row's value: beyond.
4. The mean of the two models' rows (one model's alone where the other finds no ground there). `rows_ok` is false when a model's median leftover on its ground is above 6 rows or the ground covers less than 10 % of the picture; the page then falls back to the metric test.

The page's band (`web/main.js`): 3 rows, or 1 % of the distance to the horizon row, whichever is larger (one row near the horizon is many metres), tuned with the former `prep/score_depth.py --table rows` on simulated passes over the five test scenes: summed difference in visibility flips to the truth 5 (0.5 % gave 4, 2 % gave 7, 3 % gave 13; the wider of the two best was kept, since real-video depth is softer), mean visible-share error 0.007. The horizon there is the set-up's; it only widens the band.

**Ordering** (the former `prep/score_depth.py --table rows`; the share of occluder pixels on the correct side of an object placed every 0.25 m from 3 m to 15 m, as in the table above). The ground-row test needs the true camera only to put the test object's foot on its row; it has no camera input otherwise, so a wrong camera cannot change it. The metric test with a wrong camera (focal length × 1.8, as the meadow estimate was, and the horizon 15 rows lower or higher): once with the depth made with that camera and the page using it too (the object on the same screen row), once with the depth made with it and the camera then corrected on the page, which leaves the depth stale:

| scene             | leftover rows on the ground, median: DepthPro, Depth Anything V2 Large | ground % of the picture | ground row | metric, true camera | metric, f × 1.8, horizon +15 rows | the same, then corrected on the page | metric, f × 1.8, horizon −15 rows | the same, then corrected on the page |
| ----------------- | ---------------------------------------------------------------------- | ----------------------- | ---------- | ------------------- | --------------------------------- | ------------------------------------ | --------------------------------- | ------------------------------------ |
| bench-box         | 0.6, 0.83                                                              | 51.9                    | 99.1       | 99.2                | 99.2                              | 61.9                                 | 99.2                              | 68.2                                 |
| low-wide          | 2.0, 0.58                                                              | 41.4                    | 94.5       | 93.4                | 93.5                              | 44.5                                 | 93.3                              | 64.9                                 |
| park-v1           | 0.6, 0.67                                                              | 54.7                    | 95.9       | 95.4                | 95.4                              | 50.2                                 | 95.4                              | 56.4                                 |
| pole-bush         | 2.6, 0.75                                                              | 58.3                    | 94.0       | 93.8                | 93.8                              | 47.0                                 | 93.0                              | 54.4                                 |
| two-trunks        | 0.89, 0.96                                                             | 60.8                    | 88.5       | 88.1                | 88.1                              | 52.5                                 | 88.0                              | 56.7                                 |
| **average**       |                                                                        |                         | **94.4**   | **94.0**            | **94.0**                          | **51.2**                             | **93.8**                          | **60.1**                             |
| garden (no truth) | 3.0, 0.9                                                               | 18.0                    |            |                     |                                   |                                      |                                   |                                      |

On the prepared backgrounds: `eval-park-bg` 0.5 and 0.65 rows, 54.3 % ground; `eval-meadow-bg` 1.33 and 0.47 rows, 45.1 %; `p017-garden` 3.0 and 0.9 rows, 18.0 %; all usable.

The metric test barely moves while the page keeps the camera the depth was made with, because both depths come from the same rows; it collapses to 51 to 60 % once the set-up is corrected and the depth is not made again. The ground-row test is at least as good as the metric test with the true camera in four of five scenes, and has nothing to make again.

**What it cannot handle:** ground that is not flat or not visible; things that do not touch the ground inside the picture (a branch from above gets the depth model's guess); things whose ground in front is hidden; moving things; a moving camera. Depth from one picture also makes sparse leaves one solid shape: on the garden the fox disappears behind the young tree also where lawn shows between its leaves.

## Shadow from the scene (plan 025)

The shadow stage (`prep/shadow/scene.py`) estimates the object's first shadow from the shadows already in the clean plate: which way they point and how dark they are. The camera it was made with is stored as `"shadow_recipe"` with `RECIPE` = `{"method": "shadow", "version": 1}`; `prep/run.py` makes it again when a saved set-up's `f` and `theta_deg` or a camera height change, since the direction depends on the camera. It reads `plate.png`, `depth/rows.png`, the camera and `prep/metric_depth.py`'s metric depth of the plate (the cached models: about a minute, most of it the search), and writes into `shadow.json`, which `prep/assemble.py` copies into `clip.json`:

| Key                           | What                                                                                                                 |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `"sun"`                       | unit vector from the ground towards the sun, or `null` when no direction was found (the page then keeps its default) |
| `"sun_source"`                | `"estimated"` or `"default"`; with `"default"`, `"sun_reason"` says why                                              |
| `"sun_confidence"`            | `"high"` (both cues agree within 20°), `"medium"` (no second cue), `"low"` (they disagree; the march is used)        |
| `"sun_estimates"`             | both cues with their numbers, the share of dark ground, which was chosen and why                                     |
| `"shadow"`, `"shadow_source"` | shadowed ÷ lit per colour channel (sRGB values, like `tools/shadow_ratio.py`), `"estimated"` or `"default"` (0.65)   |
| `"shadow_warnings"`           | a darkness outside 0.2 to 0.95 (not used) or darker in blue than in red (unusual under a sky)                        |

`depth/shadow_mask.png` keeps the dark regions found. The page takes the darkness from `clip.json` when `web/clips/<bg>.json` has none (`web/README.md`); a saved set-up always wins.

How (`prep/shadow/scene.py`):

1. **Dark ground.** Ground = pixels whose ground row is their own row (within 3 rows). In log colour per channel, smoothed over 7 px, the lit ground's colour per row is a quadratic through each 8-row band's 70th percentile. Dark = at least 0.15 (about 14 %) darker in every channel, the channels darkened alike (spread under 0.6), cleaned into filled regions of at least 0.05 % of the picture. This also catches grass tufts, dark plants and soil.
2. **Direction by trying suns.** Every 5° of compass and 5° of height from 15° to 75°, then every degree within 5° of the best: from every 6th (then 3rd) ground pixel, a march towards the sun through the depth picture, as the page's background shadows do (`web/main.js`, `litFrom`: 48 steps over 10 m; in shadow where a step lands behind the pictured surface by 3 % plus up to 0.45 m). Only things that stand on the found ground (a ground row), nearer than 30 m and at least 0.1 % of the picture cast. Score: precision × √recall of the predicted shadow against the dark ground. Dark ground no sun can explain (tufts, soil, shadows of things outside the picture) lowers every candidate alike instead of deciding the winner; intersection over union, the plan's first choice, put the sun in front of the camera on two scenes, because long shadows towards the camera then cover the dark tufts in the foreground. Clear when the best is at least 2 times the median score and at least 0.15.
3. **Second cue.** For the standing thing with the largest dark region touching its lowest rows, the ground direction from its base to that region's far end gives the compass (the sun is opposite); length against the thing's height gives the height.
4. **Darkness.** Per dark region that the found sun explains (at least 20 % of it predicted), the 25th percentile in a 4 px band inside its edge over the same outside, both 4 px off the edge, which the smoothing blurs; the median over regions, weighted by band size. The same percentile on both sides cancels the grass texture, and under leaves it takes the full shadow between the sunflecks, as an object's solid shadow is. Without a direction, every dark region counts (the plan: still write the darkness if any was found).
5. **Nothing found** (no dark ground, or no clear best): `"sun": null`, `"sun_source": "default"` with the reason; the overlay says "shadow direction: not visible in this scene, set it with ; and '".

`prep/test_shadow.py` (prints ok) checks on synthetic pictures that a darker patch of the lawn's tone is found and a patch of another colour is not, its darkness, and that a box's shadow cast by the march leads the search back to its sun.

The estimate is made once on the plate, the clip's typical light; `light.json` keeps fading the shadow over time; the direction stays the same over the clip.

**Results with the true camera** (the former `prep/score_shadow.py`, removed in plan 047): the five `park-sunturn-v1` stills (the park with the sun turned 0 to 60°) and the five depth-test scenes, each read as a plain picture (picture, ground rows and metric depth from the models' cached outputs in `data/prepared/p021-depth-test/`, true camera). The sun-turn stills reuse the park-v1 still's model outputs: same scene and camera (still 0 is that still, pixel for pixel). All five depth-test scenes have the same sun, and the depth-test park still is the first sun-turn still, so the table has nine rows.

| still            | true compass / height | march: compass / height (score, peak) | its error        | base cue: compass / height | its error     | chosen, confidence      | darkness r g b    |
| ---------------- | --------------------- | ------------------------------------- | ---------------- | -------------------------- | ------------- | ----------------------- | ----------------- |
| park-sunturn 0°  | 144.8 / 33.6          | 132 / 35 (0.27, 9.5)                  | 12.8 / +1.4      | 150 / 21                   | 4.7 / −12.4   | march, high             | 0.667 0.667 0.770 |
| park-sunturn 15° | 159.8 / 33.6          | 147 / 37 (0.29, 9.8)                  | 12.8 / +3.4      | 156 / 20                   | 3.8 / −13.3   | march, high             | 0.705 0.717 0.803 |
| park-sunturn 30° | 174.8 / 33.6          | 158 / 43 (0.26, 6.9)                  | 16.8 / +9.4      | 172 / 21                   | 3.0 / −12.8   | march, high             | 0.731 0.750 0.820 |
| park-sunturn 45° | 189.8 / 33.6          | 195 / 38 (0.30, 5.4)                  | 5.2 / +4.4       | 197 / 21                   | 7.1 / −12.7   | march, high             | 0.709 0.713 0.803 |
| park-sunturn 60° | 204.8 / 33.6          | 219 / 37 (0.31, 5.7)                  | 14.2 / +3.4      | 210 / 20                   | 4.7 / −13.2   | march, high             | 0.696 0.691 0.774 |
| two-trunks       | 144.8 / 33.6          | 136 / 32 (0.25, 25.3)                 | 8.8 / −1.6       | 142 / 18                   | 2.8 / −15.4   | march, high             | 0.645 0.652 0.767 |
| bench-box        | 144.8 / 33.6          | 137 / 35 (0.37, 4.0)                  | 7.8 / +1.4       | 150 / 21                   | 5.2 / −12.3   | march, high             | 0.529 0.548 0.644 |
| pole-bush        | 144.8 / 33.6          | 132 / 42 (0.24, 31.1)                 | 12.8 / +8.4      | 295 / 10                   | 149.9 / −23.3 | march, low (163° apart) | 0.791 0.805 0.882 |
| low-wide         | 144.8 / 33.6          | **70 / 12** (0.45, 13.0)              | **74.8 / −21.6** | 128 / 9                    | 16.6 / −24.9  | march, low (58° apart)  | 0.617 0.604 0.571 |

The march is within 15° of compass on 7 of the 9 (16.8° on one) and within 10° of height on 8. On low-wide it is wrong: the row of dark low plants across the lawn reads as shadow, and a low sun from the right lets the bench's shadow fall into it; the base cue disagrees, so the confidence says low. The base cue is within 8° of compass wherever its region is a real shadow, but its height is always 12 to 25° too low (the tree's crown leaves the picture, so the measured height is short) and on pole-bush it took a tuft region. The darkness of the park's shadows comes out lighter than the fox's measured shadow (0.585 0.595 0.686): +0.08, +0.07, +0.08 on the park still; bench-box, whose shadows are solid, comes within 0.06.

**The whole path from a plain video** (the estimated camera):

| background       | direction                                                                          | darkness                                                                    | true                                      |
| ---------------- | ---------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | ----------------------------------------- |
| `eval-park-bg`   | 125.0 / 33.0, low (the base cue, 150.5°, is 26° away): 19.8° / −0.6° off           | 0.654 0.663 0.763 (within 0.08 of the truth in each channel)                | 144.8 / 33.6; 0.585 0.595 0.686           |
| `eval-meadow-bg` | not found ("no clear direction (best match 0.00, 0.00 times the median)"): default | 0.569 0.597 0.582 from the dark gaps between grass tufts, not from a shadow | none in view; the fox's 0.444 0.519 0.600 |
| `p017-garden`    | 36.0 / 40.0 (sun in front, from the right), low: the base cue says 141°            | 0.831 0.860 0.792                                                           | no truth                                  |

On the garden a third of the lawn is darker than the rest (soft light, uneven grass): the direction is not to be trusted and the pale darkness is the only sure part; the object's shadow there points towards the camera and is barely visible.

**What it cannot handle:** a scene with no standing thing (nothing to cast, so a dark patch cannot be explained: not found); shadows from things outside the picture (a crown above the frame, a building behind the camera) are dark ground no candidate explains; overcast light gives no cast shadow, so not found, or worse, soft darker patches that look like shadow (the garden); dark ground that is not shadow (soil, low plants, low-wide's row of plants) can win when a candidate's shadows land on it; one sun outdoors is assumed (no lamps, no second light). Every threshold (0.15 darker, 0.6 tone spread, 0.45 m thickness, 30 m, 0.1 % things, 2 × the median, 0.15) was set on our own renders, which share one grass, one sky and one sun height.

## G-buffer for relighting the background

The gbuffer stage (`prep/gbuffer/from_depth.py`; params `depth_method` `agree` or `fit`, `exact`) writes into `<out>/gbuffer/` what the page needs to relight the background when the light keys turn the light (`web/README.md`, The background follows the light). It also takes a rendered clip as its `plate` and `camera` input. About 20 s on the CPU with DepthPro already cached (a prepared background), about 13 min otherwise, such as on a rendered clip (`fit`: 20 s):

```bash
prep/.venv/bin/python prep/stage.py gbuffer from_depth --in plate=data/clips/park-v1 --in camera=data/clips/park-v1 --out data/clips/park-v1
prep/.venv/bin/python prep/stage.py gbuffer from_depth --in plate=data/clips/park-v1 --in camera=data/clips/park-v1 --out data/clips/park-v1 --params '{"exact": true}'
```

| File                                  | What                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| ------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `depth.png`                           | zc per pixel in the depth PNG format (`tools/make_depth_png.py`): `prep/metric_depth.py`'s estimate (`depth_method`, default `agree`) on `plate.png` (or a rendered clip's `background/0000.png`); ground pixels set to the flat ground's depth; sky and far pixels infinitely far, so they cast no shadow                                                                                                                                                       |
| `normal.png`                          | world normals as n × 0.5 + 0.5 (X right, Y up, Z forward) from the depth's slope after a 5 px median, each slope taken from the neighbour on the side of the smaller step so it never reaches across a depth edge; ground exactly (0, 1, 0). Alpha 0: no surface to light (sky, beyond 12 m); otherwise 1 + 254 × the picture's brightness over the lit ground's at that row (75th percentile, 9 px median), so the page can tell a real shadow from a false one |
| `gbuffer.json`                        | per kind (`estimated`, `exact`) the depth scale and file names                                                                                                                                                                                                                                                                                                                                                                                                   |
| `depth_exact.png`, `normal_exact.png` | with `"exact": true`: the same from a rendered clip's `depth/0000.exr`, for comparison (`?gbuffer=exact`)                                                                                                                                                                                                                                                                                                                                                        |

- **What is estimated:** the depth and the normals, from the colour picture alone (plus the estimated camera). Nothing else: no albedo (the page relights by ratios).
- **Ground:** below the horizon, and zc within 5 % of the flat ground's, or 1/zc rising up the picture at least 0.35 times as fast as the flat ground's. The second rule is needed because Depth Anything squeezes far ground nearer (on park-v1 its median error is 0.8 % in the lowest rows, 11 % in the middle, 60 % near the horizon) but it still recedes, and a standing thing does not. Against the exact depth's ground on park-v1 (5 % rule), the slope rule alone finds 94.5 % of it.
- **Far:** beyond 12 m there is nothing to relight: park-v1's backdrop comes out at about 13 m from the estimate, the tree at 7 to 9 m.
- **How good the normals are:** on park-v1, over the 30,468 pixels that both the estimated and the exact G-buffer call neither ground nor sky (the tree and the bench), the estimated normals are 50.8° from the exact ones on average (median 47.2°). A larger median (9, 15, 25 px) changed that by at most 2.3°. Shapes are blobby: the bench is one rounded slab. That was the old depth (`--method fit`). With the default depth, the former `prep/score_depth.py`'s normal measure (on occluder pixels, against the normals `gbuffer.py` makes from the exact depth) falls from 49.6° to 29.4° on park-v1 and from 54.0° to 36.5° on average over the five test scenes; the relight score of plan 018 then beats doing nothing on the whole picture at every still (`web/README.md`, The background follows the light).

The G-buffer is made with the camera of the moment (`clip.json`, with `f` and `theta_deg` from a saved set-up in `web/clips/<name>.json`), stored as `"camera"` in `gbuffer.json` with the depth's `"recipe"`. `prep/run.py` makes it again whenever its key changes (a saved set-up, a camera height, another depth method); a set-up changed on the page but not saved does not reach it, so save (P, `tools/save_setup.py`) and rerun `prep/run.py` after correcting the camera.

`prep/test_gbuffer.py` checks that a tilted plane seen by a known camera gives its own normal (within 0.5°), and that flat ground gives exactly (0, 1, 0) and sky no normal.

## On the page

To try a prepared background on the page, add `{"name": "<name>", "path": "data/prepared/<name>", "kind": "background"}` to `web/clips.local.json` (or `web/clips.json` to commit it) and open `/web/?bg=<name>` (`prep/run.py` lists its runs for you). The H overlay says where the shadow comes from: "shadow: estimated from the scene's shadows" with the confidence, or, with `"sun": null`, the default direction and "not visible in this scene". Its `light.json` is used without any address switch; the H overlay says "light: estimated from the video" with the current gain, and `?light=off` ignores the file.

# From two video files to the demo

One command takes a background video (fixed camera, flat ground) and an object video (the object in its own scene, fixed camera) and prints the address of the page with the object standing in the background, moved with W, A, S, D. Set-up as above; put the two videos into `data/inputs/` (and the object's height into `data/inputs/<object>.json`, for example `{"object_height": 1.75}`); from the repository root:

```bash
prep/.venv/bin/python prep/run.py --config depthpro-dav2 --background mybg --object myobj
prep/.venv/bin/python prep/run.py --list          # the configs, the videos and the runs that exist
python3 -m http.server 8000 --bind 127.0.0.1      # then open the printed address in Chrome
```

It runs the config's stages one after another, each as its own process (`prep/stage.py`): plate, camera, light, rows (`depth/rows.png`, so the object goes behind things, see Ground rows for occlusion), shadow (the direction and darkness from the scene's own shadows, see Shadow from the scene), gbuffer (so the light keys relight the background too), depth, matte (`birefnet`) and normals (`model`, so the light keys shade the object by direction; the printed address carries `&normals=model`). A stage whose key is in the store is skipped, so a second call runs nothing and takes seconds; `--force <stage>` runs that stage and every stage that reads it again. It builds the runs `data/runs/<config>/<background>/` and `.../<object>/`, lists them as `<config>.<background>` and `<config>.<object>`, and prints each stage's time and peak memory. Without `--object` only the background stages run. The page shows object frame i on background frame i, so an object video that is not square at the tile size, longer than 300 frames or at another frame rate than the background is first converted to the background's frame rate, padded to a square with black, scaled to 512 × 512 (384 × 384 for a loop over 150 frames, so the sheet stays near 160 MB on the graphics chip) and cut to its first 300 frames (a temporary file, removed after the matte stage). It prints the expected cut-out time first (BiRefNet with the edge-colour step, about 17 s per frame on the development laptop's CPU: 2574 s for 150 frames, plan 020). It reads nothing but the two videos and their settings files.

What to correct by hand on the page (keys in `web/README.md`, Set-up of a pair), press H first:

1. `[` `]`: the red line onto the horizon (where the flat ground would meet the sky).
2. `-` `=`: the object's size next to something of known size.
3. `,` `.`: the field of view, until walking with W and S covers the right distance.
4. `;` `'` and `9` `0`: the shadow's direction and length like the shadows in the video, if the estimate is off or was not found (H says which); `7` `8` its darkness.
5. P, copy, `.venv/bin/python tools/save_setup.py <config>.<background>`, paste, Ctrl+D (it also writes the set-up into `data/inputs/<background>.json`); then run the same `prep/run.py` command again: the shadow, the G-buffer and the depth follow the corrected camera, in every config.

Hiding behind things uses the ground rows, which need no camera, so it is on from the start, whatever the confidence, and stays right after the set-up is corrected. Only when the rows are not usable (`rows_ok` false in `depth/rows.json`: ground not flat or not found) does the page fall back to the metric depth (the depth stage); with a badly estimated camera that can make the object vanish behind the ground: add `&occlusion=0` to the address, correct the set-up, save it and run `prep/run.py` again. Only old prepared folders made before plan 036 can still say `"occlusion": "off"` (an uncertain camera) and start with the metric test off; add `&occlusion=1` there.

# prep: an object from a plain video

The matte stage (`prep/matte/`, method `birefnet`) takes nothing but an object video (the object in its own scene, fixed camera, no mask) and cuts the object out for the live page into its out folder. It never reads a truth file. The video is taken as one loop.

| File                                                         | What                                                                                                                                                                                                                                                                                                                                             |
| ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `object/0000.png` …                                          | the cut-out per frame: colour with the old backdrop colour removed at the edge, soft alpha; straight alpha like a rendered clip's `object/`                                                                                                                                                                                                      |
| `object_sheet.png`                                           | the same frames packed by `tools/make_sheet.py` (premultiplied colour, exact alpha, 8 columns)                                                                                                                                                                                                                                                   |
| `matte.json` (copied into `clip.json` by `prep/assemble.py`) | `loop`, `object_height` (1.0 m and `"height_source": "default"` unless the `height` param is given: a video does not show real size), `tile.foot` (middle of the lowest mask row, median over the frames, so it cannot wobble), `tile.px_per_m` (median mask height in px / `object_height`), `object_sheet`, `"sun": null`, and the method used |

## Run

Set-up as above (`prep/requirements.txt` has everything). From the repository root:

```bash
prep/.venv/bin/python prep/stage.py matte birefnet --in video=data/clips/meadow-v1/object_backdrop.mp4 --out data/prepared/meadow-v1-obj
prep/.venv/bin/python prep/assemble.py data/prepared/meadow-v1-obj      # its clip.json
prep/.venv/bin/python prep/test_object.py               # prints ok
```

Method `birefnet`; param `height` (m). Model runs use at most 6 CPU threads (`THREADS` in `prep/models.py`). BiRefNet's weights (0.9 GB) download into `data/weights/hf/` on the first run. BiRefNet takes about 17 s per frame with the edge-colour step (plan 020: 2574 s for 150 frames, 513 s for 30, nothing else running; 14 GB peak memory).

## The methods

| method     | How                                                                                                  | Time on the development laptop's CPU (a Blender render running beside it)                                     |
| ---------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `birefnet` | BiRefNet (general weights, ONNX export `onnx-community/BiRefNet-ONNX`, MIT) per frame at 1024 × 1024 | about 17 s per frame (plan 020, nothing else running; plan 011 measured 18 min for 30 frames beside a render) |

Then `pymatting`'s `estimate_foreground_ml` removes the old backdrop colour from the edge pixels.

## Scores and the choice (history: plan 011)

The `sam2` method, the time filter and the option to keep the video's edge colours lost this comparison and were removed in plan 020, the `key` method (alpha from the colour distance to a fitted plain backdrop, 10 s) and the cut-out scorer in plan 047; the rows stay as the record of why. `sam2` was SAM 2.1 large (`facebook/sam2.1-hiera-large`, Apache 2.0) tracking the object from a box around the key's mask in frame 0; the time filter made each edge-band pixel the median of itself and its two neighbours in time.

Measured with the former `prep/score_object.py` against the exact object of our two rendered clips (30 frames each). alpha: mean |alpha error| (0-255) over the tile; a.edge: the same in the edge band (true alpha strictly between 0 and 255, widened by 3 px); flick: mean change of the alpha error between neighbouring frames (lower is steadier); colour, c.edge: error of the premultiplied colour (0-255); foot: px from the true `tile.foot`; shadow: share of the true shadow area kept.

| clip      | method                 | alpha | a.edge    | flick     | colour | c.edge    | foot | shadow |
| --------- | ---------------------- | ----- | --------- | --------- | ------ | --------- | ---- | ------ |
| meadow-v1 | key                    | 1.13  | 43.97     | 0.712     | 0.61   | 18.74     | 25.3 | 0.0%   |
| meadow-v1 | **birefnet**           | 0.22  | **12.07** | **0.216** | 0.40   | **10.90** | 26.0 | 0.1%   |
| meadow-v1 | birefnet + time filter | 0.26  | 14.05     | 0.248     | 0.41   | 11.37     | 26.0 | 0.1%   |
| meadow-v1 | sam2 + time filter     | 0.25  | 13.74     | 0.299     | 0.49   | 15.71     | 27.5 | 0.0%   |
| park-v1   | key                    | 1.25  | 67.38     | 0.439     | 0.42   | 19.23     | 16.6 | 0.0%   |
| park-v1   | **birefnet**           | 0.19  | **13.39** | 0.167     | 0.26   | **9.90**  | 18.0 | 0.4%   |
| park-v1   | birefnet + time filter | 0.20  | 13.75     | 0.156     | 0.26   | 9.94      | 17.7 | 0.2%   |
| park-v1   | sam2 + time filter     | 0.28  | 20.13     | 0.276     | 0.35   | 16.03     | 18.7 | 0.0%   |

**Default: `birefnet` without the time filter.** It has the lowest edge error on both clips and the lowest flicker on meadow; on park the time filter lowers flicker a little (0.156 against 0.167) but raises the edge error, and on meadow it makes both worse, because the legs move fast and the median lags behind them. SAM 2.1 alone tracks the whole object, but its edge is a mask's, coarser than BiRefNet's. The planned video method was SAM 2.1 followed by MatAnyone 2 for the soft edge, on the cluster GPU. MatAnyone 2 is installable only from GitHub source (not on PyPI), which is not allowed on the development laptop, so it was not tried; without it nothing needs a GPU, so SAM 2.1 ran on the CPU. These numbers say nothing about MatAnyone 2. The key is fast and drops the shadow, but it also drops the grey parts of the fox (legs, chest, tail tip), which look like shadow in colour.

The foot is 18 to 26 px from the rendered clip's `tile.foot` for every method: that point is the projection of the object's ground position (between the feet), while the mask's lowest row is the front foot nearer the camera. Removing the old backdrop colour (`estimate_foreground_ml`) lowers the edge colour error of BiRefNet from 14.56 to 11.37 (meadow) and from 12.35 to 9.94 (park); for the key, whose alpha is the larger problem, from 19.0 to 18.8.

Memory: the BiRefNet ONNX run peaks at about 14 GB; run one at a time on a shared machine.

## On the page

List a prepared object as `{"name": "<name>", "path": "data/prepared/<name>", "kind": "object"}` in `web/clips.local.json` (`prep/run.py` does this for its runs), then `?obj=<name>&bg=lawn-v1`. Before plan 013 the page could not list prepared objects; the table below was measured from a mirror folder that linked `data/clips/<name>-obj` to the prepared one.

Measured with `tools/measure.py` against each clip's `reference/` (the extra flicker with a measure it had until plan 047; 150 frames; prepared with `--height 0.6`, the true size):

| clip      | object              | error, object box | extra flicker, mean |
| --------- | ------------------- | ----------------- | ------------------- |
| meadow-v1 | exact (rendered)    | 7.65              | 0.224               |
| meadow-v1 | prepared (birefnet) | 9.04              | −1.486              |
| park-v1   | exact (rendered)    | 4.67              | −0.050              |
| park-v1   | prepared (birefnet) | 5.88              | −0.562              |

On meadow the prepared object is drawn about 10% smaller than the rendered one (181.7 px/m against 162.8): its pixels per metre come from the mask's height, the rendered clip's from the 3D model. On park the two scales agree (152.5 against 152.3), so there the higher box error comes mostly from the foot point, 18 px from the true one (see above), which shifts the whole object. Why the prepared object's extra flicker is lower than the exact one's on both clips is not explained; a smaller or shifted object inside the fixed box is a guess.

# prep: the object's normals for relighting

The normals stage (`prep/normals/`, methods `inflate` and `model`; param `smooth`, default true) reads only `<matte>/object/` (the object's colour pictures with alpha, a rendered clip's or one cut out by the matte stage) and writes `<out>/object_normal_<method>_sheet.png`, laid out like `object_sheet.png`, normals as `n × 0.5 + 0.5` in world coordinates. The page uses it with `?normals=<method>` (`web/README.md`, The user's light). For an object prepared by the matte stage everything it reads (colour, the alpha BiRefNet cut, no tilt) comes from the plain video; for a rendered clip the alpha and the tilt (`camera.theta_deg`) are the engine's. When the folder also has the engine's `object_normal/` (our rendered clips), it prints the mean angle to it; that is never used for the output.

```bash
prep/.venv/bin/python prep/stage.py normals inflate --in matte=data/clips/lawn-sunmove-v1 --out data/clips/lawn-sunmove-v1  # a few seconds
prep/.venv/bin/python prep/stage.py normals model --in matte=data/clips/lawn-sunmove-v1 --out data/clips/lawn-sunmove-v1    # about 1.5 min for 30 frames
prep/.venv/bin/python prep/test_normals.py                                                                                   # prints ok
```

| method    | How                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| --------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `inflate` | the mask blown up like a balloon: height = a sphere's profile over the distance to the mask's edge (radius = the largest distance), smoothed, normals from its slope. No model.                                                                                                                                                                                                                                                                            |
| `model`   | Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf` in `transformers`, plain weights, Apache 2.0, about 100 MB) on each picture over mid-grey gives relative inverse depth; its unknown scale is set so its spread inside the mask equals the inflated surface's; normals from its slope; then each pixel more than 3 px inside the mask becomes the mean of its frame and the two neighbours (the loop wraps). `--no-smooth` skips that. |

The card faces the camera, so normals are turned by the camera's tilt from `clip.json` (`camera.theta_deg`; a prepared object has none and is taken as level).

On `lawn-sunmove-v1` (mean angle to the engine's normals inside the mask; flicker = mean angle between neighbouring frames, inside the mask's interior; the engine's own normals change 1.30° per frame because the robot walks):

| normals                     | mean angle | flicker |
| --------------------------- | ---------- | ------- |
| flat card facing the camera | 41.10°     |         |
| `inflate`                   | 23.42°     |         |
| `model`, no time mean       | 29.58°     | 1.09°   |
| `model`                     | 29.57°     | 0.73°   |

Tried and not kept: the metric Depth Anything V2 (Outdoor Base, the one the camera stage uses) with its depth in metres, 67° (its depth inside the cut-out spans about 1 m, far too steep; 38.7° at best with a hand-picked scale); a dedicated normal model (the ones known to work, such as StableNormal or Marigold, need GitHub code or a diffusion run per frame, minutes on the CPU).
