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

From the platform checkout, build the two submission files from the committed worker revision. `compositor-worker.tar.gz` contains the worker, renderer adapter, forwarding script, optional container wrapper, dependency list and example presets. `compositor.sbatch` is the separate Slurm template. The worker takes the renderer source, weights, Python environment and configured presets from paths on ICF. The web service and relay run from the local platform checkout.

```bash
ARTIFACTS=/absolute/local/output
mkdir -p "$ARTIFACTS"
git archive --format=tar.gz --prefix=compositor-worker/ -o "$ARTIFACTS/compositor-worker.tar.gz" HEAD \
  live/compositor_worker.py live/compositor_runtime.py live/compositor_forward.py \
  live/compositor_apptainer.sh live/compositor-icf-requirements.txt live/compositor-presets.example.json
git show HEAD:live/compositor.sbatch > "$ARTIFACTS/compositor.sbatch"
```

Copy these files to a private release directory on ICF, then extract the archive there.

```bash
RELEASE="$HOME/vc/launch/compositor-demo"
tar -xzf "$RELEASE/compositor-worker.tar.gz" -C "$RELEASE"
```

## Supply the renderer and media

Use a prepared renderer source on ICF with the shared-head runtime and the checkpoints it expects. The first source release was snapshotted on branch `compositor-icf-demo-source` at `fa60523f0b0b2158a4e768a8fc2543c766f22206`. Its `compositor/`, `collect/` and `diffuse/` directories can be archived for the renderer. Refer to the staging script for the tested checkpoint paths, SHA-256 digests and media tools. [Renderer staging script](../tools/stage_icf_compositor.sh)

The template accepts an absolute Python executable or wrapper with the renderer's dependencies. The example below uses the packaged wrapper with the team image at `~/vc/assets/joint_lora/pytorch-2.10.0-cu128.sif`, which provides Python 3.12, PyTorch, NumPy and Pillow. To set up those optional container inputs, build the additional Linux x86_64 wheel directory on a machine with package access, then copy it to `$RELEASE/wheels` on ICF. The package lists the versions in `live/compositor-icf-requirements.txt`.

```bash
python3 -m pip download --only-binary=:all: --platform manylinux2014_x86_64 \
  --python-version 3.12 --dest wheels aiohttp==3.11.10
python3 -m pip download --no-deps --only-binary=:all: --platform manylinux2014_x86_64 \
  --python-version 3.12 --dest wheels opencv-python-headless==4.11.0.86
```

Install the copied wheels into the release on ICF. `--no-deps` keeps NumPy from the container and installs the transitive `aiohttp` wheels already downloaded with it.

```bash
IMAGE="$HOME/vc/assets/joint_lora/pytorch-2.10.0-cu128.sif"
apptainer exec "$IMAGE" python -m pip install --no-index --no-deps \
  --target "$RELEASE/python" "$RELEASE/wheels/"*.whl
export VC_COMPOSITOR_IMAGE="$IMAGE"
```

Copy `compositor-worker/live/compositor-presets.example.json` to `$RELEASE/presets.json` and put the selected media in `$RELEASE/media/`. Relative paths resolve from the preset file. The fixed-camera scene uses `examples/bg_unseen_town02.mp4` from the source working copy. For the tracked scene, use the clean background from `data/camera_motion_20261123/pilot/scripted_v1/backgrounds/bg_scriptcam_s20261123_c500_rural_149_000/cam1/rgb.mkv` and `data/heads/shared/demos/compositor_world_placement_20261123/camera_track.json`. Point the scene to the original MKV or to a 600-frame 1280×720 encode of it. The track is an ordered `opencv_c2w` track of `K` and `c2w` for every source frame. The sample actors use `examples/fg_walker.mp4` with `examples/fg_walker_mask.mkv` and `examples/fg_bin.mp4` with `examples/fg_bin_mask.mkv`.

Define foreground media once in the top-level `actors` array. Each actor has `id`, `label` and `object`, with optional `alpha` for a mask video or `object_key` for an RGB chroma key. In `presets`, give each scene an `actor` ID for its default foreground. The **Foreground actor** menu uses the actor list, and an explicit actor choice persists when you switch scenes. Existing files with the foreground media embedded in each preset still work. Their **Foreground actor** menu shows that scene's default choice.

The browser chooses among these presets. By default the worker enables `camera` and `occlusion`. Other supported names are `geometry`, `segmentation`, `materials`, `hdr`, and `sun`. Stage their matching release checkpoints under the paths in the source `compositor/shared_heads.py` before adding them to a preset. `relight: true` runs the source relighting path and loads its required heads. `cast_shadow`, `shadow_mode`, `start`, `size`, `speed`, `rescale`, and `fov` can be set per preset. Keep model assets on ICF and use a new release directory for updated checkpoints.

## Run the worker and web service separately

From the ICF login shell, submit the separate template with four paths in this order: the extracted worker, renderer source, preset JSON and Python executable or wrapper. Set `slurm_options` to the flags for your allocation. The batch script requests one GPU and uses a 30-minute wall time by default. Slurm can supply the account, partition and QoS defaults. To choose them yourself, set the corresponding shell variables and add `--account="$ACCOUNT"`, `--partition="$PARTITION"` or `--qos="$QOS"`. Use `--gres="gpu:$GPU_TYPE:1"` for a specific GPU or `--gres=gpu:1` for a generic GPU request. Supply `--time="$WALLTIME"` to set the wall time.

The renderer's own deadline defaults to 1800 seconds. Set `VC_COMPOSITOR_LIMIT_SECONDS` when you need a different renderer deadline. Slurm still applies the job's wall time.

```bash
RELEASE="$HOME/vc/launch/compositor-demo"
WORKER="$RELEASE/compositor-worker"
SOURCE=/absolute/icf/renderer-source
slurm_options=()
# Example after setting the variables to values valid for your allocation:
# slurm_options=(--account="$ACCOUNT" --partition="$PARTITION" --gres="gpu:$GPU_TYPE:1" --time="$WALLTIME")
VC_COMPOSITOR_PYTHONPATH="$RELEASE/python" VC_COMPOSITOR_BIN="$SOURCE/data/media-tools/bin" \
  sbatch --parsable "${slurm_options[@]}" --output="$RELEASE/compositor-%j.log" \
  "$RELEASE/compositor.sbatch" "$WORKER" "$SOURCE" \
  "$RELEASE/presets.json" "$WORKER/live/compositor_apptainer.sh"
```

On the laptop, start the web service from the platform checkout. You can open the Stage while Slurm is queueing or starting the worker.

```bash
.venv/bin/python tools/serve.py --port 8000
```

In a separate laptop terminal, open the ICF SSH master if needed. Once the worker is listening, attach the relay using the numeric job ID returned by `sbatch` and the same absolute ICF worker directory used in the submission. Check `squeue -j JOB_ID` or the worker log if attachment reports that the job is still starting.

```bash
ssh -fN -o ControlMaster=yes -o ControlPath="$HOME/.ssh/cm-icf-%r@%h" -o ControlPersist=8h cluster-eb
.venv/bin/python tools/icf_compositor.py JOB_ID --worker-root /absolute/icf/path/to/compositor-worker
```

Open `http://127.0.0.1:8000/app/#stage/icf` to connect to the attached worker. A prerecorded default scene starts in the worker before the browser connects. Stage follows the active scene, or uses the scene named in an explicit link. Choosing the presenter camera from the scene menu or selecting **Start live input** on a camera link opens its live input. Use **Connect** to reconnect after a disconnect, or to open ICF from the default Stage when a prepared catalogue is unavailable.

Ctrl+C in the relay terminal detaches the worker. Ctrl+C in the web terminal stops the site. The worker can keep rendering after either action or when you close the browser. Use `scancel JOB_ID` from your ICF shell to stop that worker before its Slurm time limit.

## Send a presenter camera feed

Select **Presenter camera** in the Stage before starting the feed. The batch script creates a job-private Unix socket for the input. The camera command uses a second CPU forwarding step in the same job. The first run can use a generated image in place of the webcam to verify the route.

```bash
ffmpeg -nostdin -v warning -f v4l2 -framerate 30 -video_size 1280x720 -i /dev/video0 \
  -an -c:v libx264 -preset ultrafast -tune zerolatency -g 15 -pix_fmt yuv420p \
  -muxdelay 0 -f mpegts - \
  | .venv/bin/python tools/icf_compositor.py JOB_ID --worker-root /absolute/icf/path/to/compositor-worker --camera
```

On a system without V4L2, replace the capture arguments with that system's camera input. For a synthetic check use `-re -f lavfi -i testsrc2=size=1280x720:rate=30`. Pacing, codec and controls are otherwise the same. Capture ends when this pipeline is stopped or when the compositor leaves the preset. The live webcam preset uses fixed-camera placement. World anchoring under camera motion is demonstrated with the calibrated recording.

## Protocol and diagnostics

The relay carries version 1 WebSocket messages. `ready` advertises scenes and their defaults. A worker with a separate actor list also advertises `actors`, per-scene `default_actor` and the `active_actor` when one is running. `open` takes a `preset` ID and an optional `actor` ID. `hello` echoes the scene and, for workers with an actor list, the effective actor. `keys` carries a full held-key snapshot, and `click` carries normalized `x`, `y`, and the displayed `frame` ID. Each binary message is a JSON header, a newline, and one 720p JPEG. The header supplies the presentation frame, source index, and available capture/render/send times. `input_seq` records the latest input accepted by the renderer when it queued this image. Its value alone does not prove a visible effect. Each client and worker keep only the newest pending frame; held keys expire when they stop arriving.

Use `tools/compositor_session.py status` for a local attachment check and the job's Slurm log for renderer startup errors. The ICF route requires access to create an overlapping step in your own allocation. Keep the platform listener on loopback and the release, session folder, and credentials private.
