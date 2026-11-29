# Remote compositor on ICF

The **ICF compositor** source in the platform Stage sends controls and receives complete RGB frames. Open it at `/app/#stage/icf` or choose it from the Stage's **Source** picker. To select a scene when connecting, use `/app/#stage/icf/<preset>`. A separate worker runs the source compositor inside a single-node Slurm job. It owns the foreground, background, camera calibration, model checkpoints, and rendering. Prepare a new source release when a head changes. The Stage can use the same protocol across releases.

```text
Chrome <-> platform on laptop loopback <-> existing SSH master to ICF
                                              |
                              CPU step in the compositor's Slurm job
                                              |
                              compositor worker on compute-node loopback
```

The web service and the ICF job have independent lifetimes. Each relay connection launches a small `srun --overlap` CPU step inside the allocation. The step dials the worker on loopback and forwards bytes over SSH. Base64 lines keep Slurm's standard I/O from holding a partial WebSocket packet until the step exits. The operator opens the SSH master to the login host. The relay accepts the local platform origin, and the worker token stays in private files on ICF and on the laptop. The Stage sends only preset IDs, held keys, and image-relative placement clicks tied to a displayed frame. The worker uses that frame's recorded pose when a track is present.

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

Open `http://127.0.0.1:8000/app/#stage/icf` and choose **Connect**. Hold WASD or use the Stage's movement buttons, click the preview to place the object, and switch to the synthetic moving preset. Choosing another source, leaving the Stage, or selecting **Disconnect** ends the connection and releases held keys. Use `tools/compositor_session.py detach` and stop the fake worker when finished.

With Chrome and `npm ci`, run `node tools/check_compositor.mjs --presets test,test-moving` against that attached worker. It checks the Stage without a prepared catalogue, both movement inputs, frame-aligned placement, preset switching, and connection cleanup. For the ICF example configuration use `--presets fixed,tracked`.

## Prepare a private ICF release

The first source runtime was snapshotted on branch `compositor-icf-demo-source` at `fa60523f0b0b2158a4e768a8fc2543c766f22206`. Archive `compositor/`, `collect/`, and `diffuse/` from that commit into a fresh `source/` directory on ICF. Archive the platform commit's `live/` and `tools/stage_icf_compositor.sh` into `platform/`. Keep the release directory under a private directory in your ICF home. Both commits live in the shared local Git repository. Stage an updated `platform/` release when the worker scripts change.

The staging script verifies the team's existing camera, expanded occlusion and V-JEPA assets by SHA-256. It adds source-compatible asset paths and stages host FFmpeg and FFprobe for use inside the PyTorch container. Run it once against the fresh source release on the ICF login host.

```bash
RELEASE="$HOME/vc/launch/compositor-demo"
"$RELEASE/platform/tools/stage_icf_compositor.sh" "$RELEASE/source"
```

The team image at `~/vc/assets/joint_lora/pytorch-2.10.0-cu128.sif` provides Python 3.12, PyTorch, NumPy and Pillow. Build the additional Linux x86_64 wheel directory on a machine with package access, then copy it to `$RELEASE/wheels` on ICF.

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
export VC_COMPOSITOR_PYTHONPATH="$RELEASE/python"
export VC_COMPOSITOR_BIN="$RELEASE/source/data/media-tools/bin"
```

Copy `platform/live/compositor-presets.example.json` to `$RELEASE/presets.json` and put the selected media in `$RELEASE/media/`. Relative paths resolve from the preset file. The fixed-camera example uses `examples/bg_unseen_town02.mp4`, `examples/fg_walker.mp4`, and `examples/fg_walker_mask.mkv` from the source working copy. For the tracked preset, use the clean background from `data/camera_motion_20261123/pilot/scripted_v1/backgrounds/bg_scriptcam_s20261123_c500_rural_149_000/cam1/rgb.mkv` and `data/heads/shared/demos/compositor_world_placement_20261123/camera_track.json`. Point the preset to the original MKV or to a 600-frame 1280×720 encode of it. The track is an ordered `opencv_c2w` track of `K` and `c2w` for every source frame.

The browser chooses among these presets. By default the worker enables `camera` and `occlusion`. Other supported names are `geometry`, `segmentation`, `materials`, `hdr`, and `sun`. Stage their matching release checkpoints under the paths in the source `compositor/shared_heads.py` before adding them to a preset. `relight: true` runs the source relighting path and loads its required heads. `cast_shadow`, `shadow_mode`, `start`, `size`, `speed`, `rescale`, and `fov` can be set per preset. Keep model assets on ICF and use a new release directory for updated checkpoints.

## Launch the studio and ICF worker

With a private release prepared as above, open the ICF SSH master from the laptop if it is not already open. Start the studio and the compositor from the platform checkout. This submits one L40S job on the ICF free partition and prints the job ID. The local Stage page is available while the job queues, and the launcher attaches the relay as soon as the worker's private endpoint is ready. The site stays available if submission or attachment fails, or if the job ends.

```bash
ssh -fN -o ControlMaster=yes -o ControlPath="$HOME/.ssh/cm-icf-%r@%h" -o ControlPersist=8h cluster-eb
.venv/bin/python tools/compositor_demo.py --release /absolute/icf/release --port 8000 --minutes 30
```

Open `http://127.0.0.1:8000/app/#stage/icf` and choose **Connect** once the launcher reports that the relay is attached. A prerecorded default scene starts in the worker before a browser connects. Presenter camera input is selected separately.

To start the studio and attach a worker from an existing allocation, supply its numeric job ID and the absolute path to the platform release on ICF.

```bash
.venv/bin/python tools/compositor_demo.py --job JOB_ID --platform-root /absolute/icf/path/to/platform --port 8000
```

Ctrl+C stops the local web service and relay. The ICF job survives closing the browser or stopping the launcher and retains its Slurm time limit. To end it earlier, run `scancel JOB_ID` from the ICF login shell with the job ID printed by the launcher.

## Run the worker and web service separately

From an authenticated ICF shell, submit a short job using the environment above. The command below selects the free partition and one L40S. A different allocation can supply its own explicit Slurm flags.

```bash
sbatch --parsable --partition=ICF-Free --account=research --qos=research \
  --gres=gpu:nvidia_l40s:1 --time=00:15:00 --output="$RELEASE/compositor-%j.log" \
  "$RELEASE/platform/live/compositor.sbatch" "$RELEASE/platform" "$RELEASE/source" \
  "$RELEASE/presets.json" "$RELEASE/platform/live/compositor_apptainer.sh"
```

On the laptop, use the authenticated SSH master from the combined launch example. Run the relay on its own from the platform checkout, using the numeric job ID and the absolute platform release directory on ICF. If the job is queued or starting, check the Slurm log and retry when the worker is listening.

```bash
.venv/bin/python tools/icf_compositor.py JOB_ID --platform-root /absolute/icf/path/to/platform
```

Start the web service in another laptop terminal from the same checkout. Connect through the Stage's ICF compositor source. Ctrl+C in the relay terminal detaches the job. Ctrl+C in the web terminal stops the site. The Slurm job can keep running through either action.

```bash
.venv/bin/python tools/serve.py --port 8000
```

## Send a presenter camera feed

Select **Presenter camera** in the Stage before starting the feed. The launcher creates a job-private Unix socket for the input. The camera command uses a second CPU forwarding step in the same job. The first run can use a generated image in place of the webcam to verify the route.

```bash
ffmpeg -nostdin -v warning -f v4l2 -framerate 30 -video_size 1280x720 -i /dev/video0 \
  -an -c:v libx264 -preset ultrafast -tune zerolatency -g 15 -pix_fmt yuv420p \
  -muxdelay 0 -f mpegts - \
  | .venv/bin/python tools/icf_compositor.py JOB_ID --platform-root /absolute/icf/path/to/platform --camera
```

On a system without V4L2, replace the capture arguments with that system's camera input. For a synthetic check use `-re -f lavfi -i testsrc2=size=1280x720:rate=30`. Pacing, codec and controls are otherwise the same. Capture ends when this pipeline is stopped or when the compositor leaves the preset. The live webcam preset uses fixed-camera placement. World anchoring under camera motion is demonstrated with the calibrated recording.

## Protocol and diagnostics

The relay carries version 1 WebSocket messages. `ready` advertises presets, and `open` selects one. `keys` carries a full held-key snapshot, and `click` carries normalized `x`, `y`, and the displayed `frame` ID. Each binary message is a JSON header, a newline, and one 720p JPEG. The header supplies the presentation frame, source index, and available capture/render/send times. `input_seq` records the latest input accepted by the renderer when it queued this image. Its value alone does not prove a visible effect. Each client and worker keep only the newest pending frame; held keys expire when they stop arriving.

Use `tools/compositor_session.py status` for a local attachment check and the job's Slurm log for renderer startup errors. The ICF route requires access to create an overlapping step in your own allocation. Keep the platform listener on loopback and the release, session folder, and credentials private.
