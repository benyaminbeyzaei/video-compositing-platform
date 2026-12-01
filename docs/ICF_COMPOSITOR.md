# Remote compositor on ICF

The **ICF compositor** config in the platform Stage sends controls and receives complete RGB frames. Choose it from the Stage's **Config** menu or open `/app/#stage/icf` to connect automatically. Use `/app/#stage/icf/<preset>` to choose a scene when connecting. The old `/web/compositor/` address brings you to the same Stage. A separate worker runs the source compositor inside a single-node Slurm job and owns the foreground, background, camera calibration, model checkpoints, and rendering. Prepare a new source release when a head changes. The Stage can use the same protocol across releases.

```text
Chrome <-> platform on laptop loopback <-> existing SSH master to ICF
                                              |
                              CPU step in the compositor's Slurm job
                                              |
                              compositor worker on compute-node loopback
```

The web service and the ICF job have independent lifetimes. Each relay connection launches a small `srun --overlap` CPU step inside the allocation. The step dials the worker on loopback and forwards bytes over SSH. Base64 lines keep Slurm's standard I/O from holding a partial WebSocket packet until the step exits. The operator opens the SSH master to the login host. The relay accepts the local platform origin, and the worker token stays in private files on ICF and on the laptop. The Stage sends scene and actor IDs, movement and resize controls, and placement clicks tied to a displayed frame. The worker uses that frame's recorded pose when a track is present. The presenter-camera scene also uploads video after the operator starts live input.

## Checkout and local setup

- **Local computer.** Use Linux or macOS with Bash, Git, Git LFS, `tar`, `sha256sum` or `shasum`, an OpenSSH client, Python 3.11 or later with `venv`, and Chrome. To run the browser smoke tests, install Node.js and npm. The camera smoke test also uses local FFmpeg.
- **ICF login host.** Use an ICF SSH login and a Slurm account that permits GPU jobs and overlapping `srun` steps in your allocation. Bootstrap uses Linux x86-64, Python 3.12 with `venv`, Git, `curl`, `sha256sum`, `flock`, `ffmpeg`, `ffprobe`, and internet access to provision the Python packages and public V-JEPA files.
- **ICF compute node.** Use a GPU and NVIDIA driver compatible with CUDA 12.8 PyTorch wheels. The node needs the chosen Python 3.12 installation, `python3` for the forwarding step, FFmpeg, FFprobe, and access to the staged release on shared storage. The worker runs from that release offline.

Clone the standalone demo branch, then hydrate the LFS snapshot and install the local platform tools.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch --branch compositor-demo-media \
  git@github.com:benyaminbeyzaei/video-compositing-platform.git
cd video-compositing-platform
git lfs install --local
git lfs pull
python3 -m venv .venv
.venv/bin/python -m pip install -r tools/compositor-web-requirements.txt
```

## Local check

Install the test dependencies and run the focused suite from the checkout. You can also exercise the player and transport with a synthetic worker.

```bash
.venv/bin/python -m pip install -r tools/requirements.txt
npm ci
npm run check:compositor
```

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

Open `http://127.0.0.1:8000/app/#stage/icf`. Hold WASD or use the Stage's movement buttons, click the preview to place the object, and try both **Scene** and **Foreground actor**. Choosing a prepared config, leaving Stage, or selecting **Disconnect** ends the browser connection and releases held keys. Use `.venv/bin/python tools/compositor_session.py detach` and stop the fake worker when finished.

With Chrome and `npm ci`, run `node tools/check_compositor.mjs --presets test,test-moving` against that attached worker. It checks independent scene and actor selection, switches between prepared and ICF configs, and checks movement, placement, scene links, and connection cleanup. For the ICF example configuration use `--presets fixed,tracked`.

## Package the worker

The bundled presets use the joint 720p compositor with the fresh 192×2 camera head. The first V-JEPA pass estimates camera calibration, occlusion context and joint sun/HDR on the clean background. After foreground placement and visibility, DINOv3-B reads the rough composite and predicts depth, normals and materials. The renderer uses these estimates for fast ground shadows, foreground relighting and the final RGB blend. The worker archive includes the pinned DINOv3-B snapshot, CARLA streets and woodland, a Blender park and studio, a filmed autumn path, and eight actors with matched mattes. [Demo assets and provenance](../icf_demo/README.md)

Build the submission archive and Slurm template from the local checkout. The packager checks the bundled assets against their SHA-256 manifest. Run `git lfs pull` again if the packager reports a missing or unhydrated `icf_demo/encoders/dinov3-vitb16/model.safetensors` file.

```bash
ARTIFACTS="$PWD/data/out/icf-demo"
bash tools/package_icf_worker.sh "$ARTIFACTS"
(
  cd "$ARTIFACTS"
  if command -v sha256sum >/dev/null; then
    sha256sum compositor-worker.tar.gz compositor.sbatch
  else
    shasum -a 256 compositor-worker.tar.gz compositor.sbatch
  fi
) > "$ARTIFACTS/SHA256SUMS"
```

Set `ICF_SSH_HOST` to the alias in your own SSH configuration for the ICF login host. Open the master from your terminal, completing the site's interactive authentication. The remaining commands reuse that connection. Each upload uses a fresh private release directory.

```bash
ICF_SSH_HOST=your-icf-login-alias
ICF_CONTROL_PATH="$HOME/.ssh/cm-icf-%r@%h"
ssh -fN -o ControlMaster=yes -o ControlPath="$ICF_CONTROL_PATH" -o ControlPersist=8h "$ICF_SSH_HOST"
ICF_OPTIONS=(-o BatchMode=yes -o ControlMaster=no -o ControlPath="$ICF_CONTROL_PATH" -o ProxyCommand=false)
ICF_RELEASE=$(ssh "${ICF_OPTIONS[@]}" "$ICF_SSH_HOST" 'umask 077
mkdir -p "$HOME/vc/releases"
mktemp -d "$HOME/vc/releases/compositor-demo-media.XXXXXXXX"')
scp "${ICF_OPTIONS[@]}" "$ARTIFACTS/compositor-worker.tar.gz" "$ARTIFACTS/compositor.sbatch" "$ARTIFACTS/SHA256SUMS" \
  "$ICF_SSH_HOST:$ICF_RELEASE/"
printf 'ICF release: %s\n' "$ICF_RELEASE"
ssh "${ICF_OPTIONS[@]}" "$ICF_SSH_HOST"
```

## Bootstrap on ICF

In the ICF login shell, set `RELEASE` to the printed `ICF release` path. Verify the transferred files and run the packaged bootstrap. It installs the pinned worker dependencies and PyTorch 2.10.0 with CUDA 12.8 wheels, fetches the public V-JEPA snapshot, and verifies the DINOv3-B files from the archive. [Bootstrap versions and encoder hashes](../live/compositor_bootstrap.sh)

```bash
RELEASE=/absolute/path/printed/as/ICF_RELEASE
WORKER="$RELEASE/compositor-worker"
umask 077
(cd "$RELEASE" && sha256sum -c SHA256SUMS)
tar -xzf "$RELEASE/compositor-worker.tar.gz" -C "$RELEASE"
bash "$WORKER/live/compositor_bootstrap.sh" "$WORKER"
"$WORKER/python/bin/python" "$WORKER/live/compositor_worker.py" \
  --source-root "$WORKER/source" --presets "$WORKER/presets.json" --check
```

The bootstrap writes the environment to `$WORKER/python`. Use `--python /absolute/path/to/python3.12` to select a Python installation. Set `VC_COMPOSITOR_PIP_CACHE_DIR` to reuse a package cache or `VC_COMPOSITOR_ENCODER_CHECKPOINT` to reuse the verified 1.66 GB V-JEPA checkpoint from shared storage. The bundled DINOv3-B snapshot uses revision `5931719e67bbdb9737e363e781fb0c67687896bc` and is verified locally during bootstrap. Keep this release available for the lifetime of the job. [Bundled DINOv3-B snapshot and license](../icf_demo/encoders/dinov3-vitb16/) · [Model card](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m)

## Run the worker and web service separately

From that ICF login shell, submit the template with the four paths shown below. Use `slurm_options` for flags specific to your allocation, such as `--account`, `--partition`, `--qos`, or `--gres=gpu:<type>:1`. By default it requests one GPU with a 30-minute Slurm time limit. The renderer also has a 30-minute deadline. To extend the session, set a larger Slurm `--time` and export `VC_COMPOSITOR_LIMIT_SECONDS` before submitting.

```bash
slurm_options=()
# Example for an ICF Research allocation with a PRO6000 GPU. Supply your account and QoS.
# slurm_options=(--account=YOUR_ACCOUNT --partition=ICF-Research --qos=YOUR_QOS
#   --gres=gpu:nvidia_rtx_pro_6000_blackwell_server_edition:1)
JOB_ID=$(sbatch --parsable "${slurm_options[@]}" --output="$RELEASE/compositor-%j.log" \
  "$RELEASE/compositor.sbatch" "$WORKER" "$WORKER/source" \
  "$WORKER/presets.json" "$WORKER/python/bin/python")
JOB_ID=${JOB_ID%%;*}
printf 'Job %s\nWorker %s\n' "$JOB_ID" "$WORKER"
```

On the laptop, serve the platform from the checkout. You can start it while Slurm queues the worker.

```bash
.venv/bin/python tools/serve.py --port 8000
```

Back in the laptop shell that copied the release, set `JOB_ID` to the number printed by the submission step. Restore `ICF_RELEASE`, `ICF_SSH_HOST`, and `ICF_CONTROL_PATH` from the copy step if using a new terminal. If the relay reports that the endpoint is still starting, check `squeue -j JOB_ID` or the worker log, then retry when the worker is listening.

```bash
JOB_ID=1234567
WORKER="$ICF_RELEASE/compositor-worker"
.venv/bin/python tools/icf_compositor.py "$JOB_ID" --worker-root "$WORKER" \
  --ssh-host "$ICF_SSH_HOST" --control-path "$ICF_CONTROL_PATH"
```

Open `http://127.0.0.1:8000/app/#stage/icf` in Chrome. The Stage follows the current prerecorded scene, which starts on the worker before Chrome connects. Choose a background from **Scene** and a cutout from **Foreground actor**. The filmed options include a cardboard box, a red ball, and a person. Hold WASD or the on-screen buttons to move the actor, and click the picture to place it. Use the **Foreground size** buttons or the `−` and `+` keys to resize the actor in place. A link such as `/app/#stage/icf/tracked` selects a scene when connecting. Choose **Connect** to reconnect after disconnecting. The default `#stage` page also offers **Connect** when a prepared catalogue is unavailable.

For the browser smoke test, disconnect any browser using the worker, then run `node tools/check_compositor.mjs --presets fixed,tracked --relit` from the laptop checkout. It checks relit frames with shadows, both actor selections, movement, placement, foreground resizing, and switching in and out of ICF.

Ctrl+C in the relay terminal detaches the worker. Ctrl+C in the web terminal stops the site. The worker can keep rendering after either action or when you close the browser. Use `scancel JOB_ID` from your ICF shell to stop that worker before its Slurm time limit.

## Read Stage timing

Beside the display FPS, Stage shows the delay from input at the worker to drawing the frame on the browser canvas. The breakdown shows input decode time, the wait before rendering, rendering, JPEG encoding and worker output queue time, estimated transit through the relay, and the browser's wait, decode, and draw time. Stage estimates the clock offset with repeated round-trip pings to the worker, so the transit and total are approximate. Presenter camera capture and upload happen before the worker's input timestamp. For recorded clips, the input timer starts when the decoded frame arrives.

Throughput shows worker frames rendered, frames received, frames drawn, and incoming video payload in Mb/s. Rates use roughly one second of activity. The browser and worker can skip pending frames to keep playback current, so the rendered, received, and drawn rates can differ. Stage shows the timing fields available from the connected worker.

## Use a different renderer

The same Slurm template accepts your own renderer checkout, preset file and absolute Python executable or wrapper as its last three arguments. Your renderer release provides its matching model weights and dependencies. [Source project's staging example](../tools/stage_icf_compositor.sh)

Define foreground media in the top-level `actors` array. Give each actor an `id`, `label` and `object`, with `alpha` for a mask video or `object_key` for an RGB chroma key. Give each scene an `actor` ID for its default foreground. Relative media paths resolve from the preset file. Existing preset files with foreground media inside each scene use that scene's default actor. A recorded moving-camera scene takes an `opencv_c2w` track with one set of `K` and `c2w` matrices per frame.

The bundled presets select `"pipeline": "joint"` for the fresh camera, calibrated occlusion, joint lighting and DINOv3-B decoder. The untracked fixed and presenter-camera presets hold the first camera estimate for placement. The tracked preset projects a stored foreground world anchor using the supplied recorded pose and intrinsics for each frame. External presets default to `"pipeline": "shared"`, where the `heads` list selects camera, occlusion or other supported outputs and `relight` enables the shared relighting path. Release-specific options include `cast_shadow`, `shadow_mode`, `start`, `size`, `speed`, `rescale`, and `fov`.

## Use the presenter camera

Open Stage at its loopback address. If forwarding it to another computer, use the same loopback port at both ends. Choose **Presenter camera** from **Scene**, then allow the browser to use that computer’s webcam. If you open a presenter camera link, click **Start live input** to begin. Stage sends video without audio through the active compositor connection. Choosing another scene, leaving Stage, or disconnecting stops browser capture. The live webcam preset uses fixed-camera placement. The recorded moving scene demonstrates world anchoring under camera motion.

To test browser capture with a simulated webcam, run `node tools/check_compositor_camera.mjs --port 8000` with a worker attached and its controller slot free.

For a separate camera or video sender, open `http://127.0.0.1:8000/app/?camera=external#stage/icf/camera` and click **Start live input**. The batch script creates a job-private Unix socket for the input. This camera command uses a second CPU forwarding step in the same job.

```bash
ffmpeg -nostdin -v warning -f v4l2 -framerate 30 -video_size 1280x720 -i /dev/video0 \
  -an -c:v libx264 -preset ultrafast -tune zerolatency -g 15 -pix_fmt yuv420p \
  -muxdelay 0 -f mpegts - \
  | .venv/bin/python tools/icf_compositor.py "$JOB_ID" --worker-root "$WORKER" \
      --ssh-host "$ICF_SSH_HOST" --control-path "$ICF_CONTROL_PATH" --camera
```

On a system without V4L2, replace the capture arguments with that system's camera input. To test the external input with the bundled street clip, use `-re -stream_loop -1 -i icf_demo/media/bg_unseen_town02.mp4` in place of the V4L2 input arguments. Keep the rest of the pipeline. Capture ends when this pipeline is stopped or when the compositor leaves the preset.

## Protocol and diagnostics

The relay carries version 1 WebSocket messages. `ready` advertises scenes and their defaults. A worker with a separate actor list also advertises `actors`, per-scene `default_actor` and the `active_actor` when one is running. `open` takes a `preset` ID and an optional `actor` ID. `hello` echoes the scene and, for workers with an actor list, the effective actor. `keys` carries a full held-key snapshot, and `click` carries normalized `x`, `y`, and the displayed `frame` ID. Workers advertising `actor_resize: true` accept `resize` with a `step` of `1` or `-1` and an input `seq`. Each step changes the actor's size by a factor of 1.05, within limits relative to the starting size. Each outbound binary message is a JSON header, a newline, and one 720p JPEG. The header supplies the presentation frame, source index, and available capture/render/send times. `relit` and `shadowed` report whether the frame contains foreground relighting and a ground shadow. `input_seq` records the latest input accepted by the renderer when it queued this image. Its value alone does not prove a visible effect. Each client and worker keep only the newest pending frame; held keys expire when they stop arriving.

For a scene advertising `browser_camera: true`, the browser opts in with a positive `camera_id` on `open`. The worker echoes it in `camera_ready` after opening the receiver. The browser sends ordered VP8 WebM chunks of at most 64 KiB over the same authenticated connection. `camera_error` identifies the affected input by `camera_id`.

Use `.venv/bin/python tools/compositor_session.py status` for a local attachment check and the job's Slurm log for renderer startup errors. If the job cannot create its private camera directory in the compute node's `/tmp`, it logs the error and exits before starting the worker. Keep the platform listener on loopback and the release, session folder, and credentials private.
