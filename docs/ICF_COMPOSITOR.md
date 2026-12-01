# Remote compositor on ICF

The **ICF compositor** config in the platform Stage sends controls and receives complete RGB frames. Choose it from the Stage's **Config** menu or open `/app/#stage/icf` to connect automatically. Use `/app/#stage/icf/<preset>` to choose a scene when connecting. The old `/web/compositor/` address brings you to the same Stage. A separate worker runs the source compositor inside a single-node Slurm job and owns the foreground, background, camera calibration, model checkpoints, and rendering. Prepare a new source release when a head changes. The Stage can use the same protocol across releases.

```text
Chrome <-> platform on laptop loopback <-> existing SSH master to ICF
                                              |
                              CPU step in the compositor's Slurm job
                                              |
                              compositor worker on compute-node loopback
```

The web service and the ICF job have independent lifetimes. Each relay connection launches a small `srun --overlap` CPU step inside the allocation. The step dials the worker on loopback and forwards bytes over SSH. Base64 lines keep Slurm's standard I/O from holding a partial WebSocket packet until the step exits. The operator opens the SSH master to the login host. The relay accepts the local platform origin, and the worker token stays in private files on ICF and on the laptop. The Stage sends only scene and actor IDs, held keys, and image-relative placement clicks tied to a displayed frame. The worker uses that frame's recorded pose when a track is present.

## Local check

Use the platform tools environment from the root README. Run the focused tests with `npm run check:compositor`. You can also exercise the real player and transports without a model or a Slurm job.

```bash
worker_info=$(mktemp -d)
printf 'Worker info directory: %s\n' "$worker_info"
.venv/bin/python live/compositor_worker.py --fake --info-dir "$worker_info"
```

In a second terminal, set `worker_info` to the directory printed above. Read the port from its `info.json` and give the attach command the token file.

```bash
.venv/bin/python tools/compositor_session.py attach --port PORT --token-file "$worker_info/token"
.venv/bin/python tools/serve.py --port 8000
```

Open `http://127.0.0.1:8000/app/#stage/icf`. Hold WASD or use the Stage's movement buttons, click the preview to place the object, and try both **Scene** and **Foreground actor**. Choosing a prepared config, leaving Stage, or selecting **Disconnect** ends the browser connection and releases held keys. Use `tools/compositor_session.py detach` and stop the fake worker when finished.

With Chrome and `npm ci`, run `node tools/check_compositor.mjs --presets test,test-moving` against that attached worker. It checks independent scene and actor selection, switches between prepared and ICF configs, and checks movement, placement, scene links, and connection cleanup. For the ICF example configuration use `--presets fixed,tracked`.

## Package the worker

The bundled presets use the joint 720p compositor with the fresh 192×2 camera head. The first V-JEPA pass estimates camera calibration, occlusion context and joint sun/HDR on the clean background. After foreground placement and visibility, DINOv3-B reads the rough composite and predicts depth, normals and materials. The renderer uses these estimates for fast ground shadows, foreground relighting and the final RGB blend. The worker archive includes CARLA streets and woodland, a Blender park and studio, a filmed autumn path, and five actors with matched mattes. Bootstrap provisions the frozen encoders and Python environment. [Demo assets and provenance](../icf_demo/README.md)

Use Chrome and Python with `venv` on the laptop, an ICF SSH account with access to a Slurm GPU allocation, and shared storage visible from the login and compute nodes. The worker setup targets Linux x86-64. Use Python 3.12 with `venv`, Git, `curl`, `sha256sum`, `flock`, `ffmpeg`, and `ffprobe` on the login host. Use a compute-node NVIDIA driver compatible with the CUDA 12.8 PyTorch wheels and make `ffmpeg` and `ffprobe` available to the job. Run the bootstrap on a host with internet access. The compute job uses the staged files and runs offline.

From a Linux platform checkout on the laptop, build the submission files. The packaging script verifies the bundled asset hashes. Run `npm ci` as well if you plan to run the Chrome smoke test.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r tools/requirements.txt
ARTIFACTS="$PWD/data/out/icf-demo"
bash tools/package_icf_worker.sh "$ARTIFACTS"
```

Set `ICF_SSH_HOST` to your configured login alias. These commands use `cluster-eb`, the relay's default. Once the SSH master is open, copy the archive and Slurm template to a private release directory.

```bash
ICF_SSH_HOST=cluster-eb
ICF_CONTROL_PATH="$HOME/.ssh/cm-icf-%r@%h"
ssh -fN -o ControlMaster=yes -o ControlPath="$ICF_CONTROL_PATH" -o ControlPersist=8h "$ICF_SSH_HOST"
ssh -o ControlPath="$ICF_CONTROL_PATH" "$ICF_SSH_HOST" 'umask 077
mkdir -p "$HOME/vc/releases/compositor-demo"'
scp -o ControlPath="$ICF_CONTROL_PATH" "$ARTIFACTS/compositor-worker.tar.gz" "$ARTIFACTS/compositor.sbatch" \
  "$ICF_SSH_HOST:vc/releases/compositor-demo/"
```

## Bootstrap on ICF

On the ICF login host, unpack the release and run its bootstrap. It installs the pinned worker dependencies and PyTorch 2.10.0 with CUDA 12.8 wheels, provisions the pinned V-JEPA and DINOv3-B snapshots, and checks the runtime imports. [Bootstrap versions and encoder hashes](../live/compositor_bootstrap.sh)

```bash
RELEASE="$HOME/vc/releases/compositor-demo"
WORKER="$RELEASE/compositor-worker"
umask 077
tar -xzf "$RELEASE/compositor-worker.tar.gz" -C "$RELEASE"
bash "$WORKER/live/compositor_bootstrap.sh" "$WORKER"
```

The bootstrap writes the environment to `$WORKER/python`. Use `--python /absolute/path/to/python3.12` to select a Python installation. Set `VC_COMPOSITOR_PIP_CACHE_DIR` to reuse a package cache. The V-JEPA checkpoint is 1.66 GB. Set `VC_COMPOSITOR_ENCODER_CHECKPOINT` to reuse it from shared storage. For DINOv3-B, set `VC_COMPOSITOR_DINO_MODEL_DIR` to a snapshot directory containing `config.json` and `model.safetensors`. Bootstrap verifies both files against revision `5931719e67bbdb9737e363e781fb0c67687896bc`. With the override unset, bootstrap downloads the pinned files using an authenticated Hugging Face session with access to Meta's model. Keep the release directory available for the lifetime of the job. [DINOv3-B model card](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)

## Run the worker and web service separately

From that ICF login shell, submit the template with the four paths shown below. Use `slurm_options` for flags specific to your allocation, such as `--account`, `--partition`, `--qos`, or `--gres=gpu:<type>:1`. By default it requests one GPU with a 30-minute Slurm time limit. The renderer also has a 30-minute deadline. To extend the session, set a larger Slurm `--time` and export `VC_COMPOSITOR_LIMIT_SECONDS` before submitting.

```bash
slurm_options=()
JOB_ID=$(sbatch --parsable "${slurm_options[@]}" --output="$RELEASE/compositor-%j.log" \
  "$RELEASE/compositor.sbatch" "$WORKER" "$WORKER/source" \
  "$WORKER/presets.json" "$WORKER/python/bin/python")
printf 'Job %s\nWorker %s\n' "$JOB_ID" "$WORKER"
```

On the laptop, serve the platform from the checkout. You can start it while Slurm queues the worker.

```bash
.venv/bin/python tools/serve.py --port 8000
```

In a separate laptop terminal, replace `JOB_ID` and the worker path with the values printed by the submission step. Use the same SSH alias and control socket as for the copy. If the relay reports that the endpoint is still starting, check `squeue -j JOB_ID` or the worker log, then retry when the worker is listening.

```bash
.venv/bin/python tools/icf_compositor.py JOB_ID --worker-root /absolute/icf/path/to/compositor-worker
```

The relay defaults to `cluster-eb` and `~/.ssh/cm-icf-%r@%h`. If you chose different values, pass `--ssh-host "$ICF_SSH_HOST" --control-path "$ICF_CONTROL_PATH"`.

Open `http://127.0.0.1:8000/app/#stage/icf` in Chrome. The Stage follows the current prerecorded scene, which starts on the worker before Chrome connects. Choose a background from **Scene** and select the walker, traffic bin, sedan, sphere, or striped box from **Foreground actor**. Hold WASD or the on-screen buttons to move the actor, and click the picture to place it. Use the **Foreground size** buttons or the `−` and `+` keys to resize the actor in place. A link such as `/app/#stage/icf/tracked` selects a scene when connecting. Choose **Connect** to reconnect after disconnecting. The default `#stage` page also offers **Connect** when a prepared catalogue is unavailable.

For the browser smoke test, disconnect any browser using the worker, then run `node tools/check_compositor.mjs --presets fixed,tracked --relit` from the laptop checkout. It checks relit frames with shadows, both actor selections, movement, placement, foreground resizing, and switching in and out of ICF.

Ctrl+C in the relay terminal detaches the worker. Ctrl+C in the web terminal stops the site. The worker can keep rendering after either action or when you close the browser. Use `scancel JOB_ID` from your ICF shell to stop that worker before its Slurm time limit.

## Use a different renderer

The same Slurm template accepts your own renderer checkout, preset file and absolute Python executable or wrapper as its last three arguments. Your renderer release provides its matching model weights and dependencies. [Custom model and media staging](../tools/stage_icf_compositor.sh)

Define foreground media in the top-level `actors` array. Give each actor an `id`, `label` and `object`, with `alpha` for a mask video or `object_key` for an RGB chroma key. Give each scene an `actor` ID for its default foreground. Relative media paths resolve from the preset file. Existing preset files with foreground media inside each scene use that scene's default actor. A recorded moving-camera scene takes an `opencv_c2w` track with one set of `K` and `c2w` matrices per frame.

The bundled presets select `"pipeline": "joint"` for the fresh camera, calibrated occlusion, joint lighting and DINOv3-B decoder. The untracked fixed and presenter-camera presets hold the first camera estimate for placement. The tracked preset projects a stored foreground world anchor using the supplied recorded pose and intrinsics for each frame. External presets default to `"pipeline": "shared"`, where the `heads` list selects camera, occlusion or other supported outputs and `relight` enables the shared relighting path. Release-specific options include `cast_shadow`, `shadow_mode`, `start`, `size`, `speed`, `rescale`, and `fov`.

## Use the presenter camera

Open Stage at its loopback address, including when it is forwarded to another computer. Choose **Presenter camera** from **Scene**, then allow the browser to use that computer’s webcam. If you open a presenter camera link, click **Start live input** to begin. Stage sends video without audio through the active compositor connection. Choosing another scene, leaving Stage, or disconnecting stops browser capture. The live webcam preset uses fixed-camera placement. The recorded moving scene demonstrates world anchoring under camera motion.

To test browser capture with a simulated webcam, run `node tools/check_compositor_camera.mjs --port 8000` with a worker attached and its controller slot free.

For a separate camera or video sender, open `http://127.0.0.1:8000/app/?camera=external#stage/icf/camera` and click **Start live input**. The batch script creates a job-private Unix socket for the input. This camera command uses a second CPU forwarding step in the same job.

```bash
ffmpeg -nostdin -v warning -f v4l2 -framerate 30 -video_size 1280x720 -i /dev/video0 \
  -an -c:v libx264 -preset ultrafast -tune zerolatency -g 15 -pix_fmt yuv420p \
  -muxdelay 0 -f mpegts - \
  | .venv/bin/python tools/icf_compositor.py JOB_ID --worker-root /absolute/icf/path/to/compositor-worker --camera
```

On a system without V4L2, replace the capture arguments with that system's camera input. To test the external input with the bundled street clip, use `-re -stream_loop -1 -i icf_demo/media/bg_unseen_town02.mp4` in place of the V4L2 input arguments. Keep the rest of the pipeline. Capture ends when this pipeline is stopped or when the compositor leaves the preset.

## Protocol and diagnostics

The relay carries version 1 WebSocket messages. `ready` advertises scenes and their defaults. A worker with a separate actor list also advertises `actors`, per-scene `default_actor` and the `active_actor` when one is running. `open` takes a `preset` ID and an optional `actor` ID. `hello` echoes the scene and, for workers with an actor list, the effective actor. `keys` carries a full held-key snapshot, and `click` carries normalized `x`, `y`, and the displayed `frame` ID. Workers advertising `actor_resize: true` accept `resize` with a `step` of `1` or `-1` and an input `seq`. Each step changes the actor's size by a factor of 1.05, within limits relative to the starting size. Each outbound binary message is a JSON header, a newline, and one 720p JPEG. The header supplies the presentation frame, source index, and available capture/render/send times. `relit` and `shadowed` report whether the frame contains foreground relighting and a ground shadow. `input_seq` records the latest input accepted by the renderer when it queued this image. Its value alone does not prove a visible effect. Each client and worker keep only the newest pending frame; held keys expire when they stop arriving.

For a scene advertising `browser_camera: true`, the browser opts in with a positive `camera_id` on `open`. The worker echoes it in `camera_ready` after opening the receiver. The browser sends ordered VP8 WebM chunks of at most 64 KiB over the same authenticated connection. `camera_error` identifies the affected input by `camera_id`.

Use `tools/compositor_session.py status` for a local attachment check and the job's Slurm log for renderer startup errors. If the job cannot create its private camera directory in the compute node's `/tmp`, it logs the error and exits before starting the worker. The ICF route requires access to create an overlapping step in your own allocation. Keep the platform listener on loopback and the release, session folder, and credentials private.
