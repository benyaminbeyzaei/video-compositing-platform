# gen: a generative finishing pass (an offline experiment)

NVIDIA's DiffusionHarmonizer, a one-step diffusion model, runs over frames the page has already composited and returns
frames in which the object's shadow, colour and light should fit the scene better. The result is judged by eye on
`app/generative.html` and is not ranked in the comparison table. Not a stage of `prep/` and not a config: it works on
finished frames. Plan 033.

## The model

Facts from the repository (`github.com/NVIDIA/harmonizer`, commit `826c199`, 2026-11-06), its model card
(`huggingface.co/nvidia/Harmonizer`) and the paper (DiffusionHarmonizer, CVPR 2026, arXiv 2602.24096), checked
2026-11-21.

- **Needs**: RGB frames only. No mask, depth, camera or scene reconstruction. Each frame is resized to 1024 × 576
  (the training size; the code also offers 960 × 544 and 1360 × 768) and scaled to -1..1.
- **Temporal input**: the frame plus its own four previous outputs (offsets -1, -2, -3, -4), stacked as five frames;
  the first four frames go in alone. A `--nontemporal` mode uses the frame alone.
- **Gives**: one RGB frame at the input size, resized back to the original. One denoising step at timestep 250, no
  text prompt (an empty condition).
- **Speed** (model card, one H100, 1024 × 576): 212 ms per frame temporal, 28 ms non-temporal.
- **GPU memory**: not stated. Bfloat16; the model is a 0.6B-parameter diffusion transformer plus the Wan 2.1 VAE.
  Supported GPUs named: Ampere, Hopper, Blackwell (the L40S is Ada; it ran, see Results).
- **Trained on** about a million synthetic-real pairs from driving scenes and simulation (relighting, re-inserted
  assets without shadows, simulated cast shadows, colour drift, reconstruction artifacts). Our scenes are outside it.

## Downloads, sizes and licences

| what | where | size | licence |
|---|---|---|---|
| code | `github.com/NVIDIA/harmonizer` | small | Apache-2.0 |
| `diffusion_harmonizer.pkl` (temporal, the paper's) | `nvidia/Harmonizer` | 5.04 GB | NVIDIA Open Model License |
| `harmonizer_nontemporal.pt` (not used) | `nvidia/Harmonizer` | 1.45 GB | NVIDIA Open Model License |
| base DiT `model.pt` | `nvidia/Cosmos-Predict2-0.6B-Text2Image` | 1.20 GB | NVIDIA Open Model License, **gated** |
| base tokenizer `tokenizer/tokenizer.pth` | same | 0.51 GB | same |
| image `nvcr.io/nvidia/pytorch:25.10-py3` + Cosmos dependencies | NGC, PyPI | about 10 GB as a SIF | NVIDIA Deep Learning Container licence; packages their own |

The repository's `download_checkpoints.sh` fetches all of both model repositories (about 10 GB); we fetch only the four
files the temporal inference loads (6.75 GB). The base model repository is gated with automatic approval: the
Hugging Face account must accept its licence once on its page, and the cluster needs that account's token
(`hf auth login` on the head node). The NVIDIA Open Model License allows research and commercial use and the use of
outputs, with attribution.

## From the Docker image to apptainer

The repository ships `Dockerfile.cosmos`; the cluster has `apptainer` (1.4.5), not Docker. `harmonizer.def` is the same
recipe as an apptainer definition: the base `nvcr.io/nvidia/pytorch:25.10-py3`, `cosmos-predict2.5`'s
`docker/nightly-requirements.txt` (at a fixed commit), `cosmos-predict2==1.0.9` without its dependencies, the
repository's `requirements.txt` and `torchmetrics[image]`, and the repository's two patches to `cosmos_predict2`.
It builds unprivileged (`--fakeroot`, a root-mapped namespace) on the head node in about 20 minutes:

```bash
R=../../../.ai/bin/cluster.sh                                  # the project's cluster helper (from a worktree)
$R run 'cd ~/vc/runs/p033-generative-finishing-pass && bash gen/setup_cluster.sh'   # after gen/job.sh send, once
```

`setup_cluster.sh` clones the repository at the fixed commit into `~/vc/envs/harmonizer/code`, builds
`~/vc/envs/harmonizer/harmonizer.sif` and downloads the weights where the code expects them. Nothing is installed on
this machine.

## Run

```bash
gen/job.sh send                         # copies gen/ and data/out/p033-inputs/ up and submits gen/harmonize.sbatch
gen/job.sh test                         # the small test's frames, as soon as they exist (data/out/p033-outputs/test/)
gen/job.sh fetch <job id>               # every output and the job's log into data/out/p033-outputs/
.venv/bin/python gen/sidebyside.py data/out/p033-inputs data/out/p033-outputs   # the videos for app/generative.html
```

The inputs are recorded with the page's capture tool (`data/out/p033-inputs/<case>/<variant>/`, 150 frames of
1280 × 720 each, with the clip's `track.json`):

```bash
for c in park-v1 meadow-v1 lawn-cloud-v1; do
  node tools/capture.mjs p033-inputs/$c/plain --query "obj=$c&bg=$c&shadow=0&mask=hard&occlusion=0&light=off" --port 8000
  node tools/capture.mjs p033-inputs/$c/ours --query "obj=$c&bg=$c" --port 8000
  cp data/clips/$c/track.json data/out/p033-inputs/$c/
done
```

`harmonize.py` runs every input folder twice: on the **full frame**, and on a **crop**: a square three object heights
wide around the object's foot (from the track), mostly below the head so the shadow is inside, given to the model at
576 × 576 and pasted back with a linear soft edge over its outer eighth. The job first runs five frames of one input in
both modes and checks them (right size, not black, not constant, mean difference to the input at most 40 of 255); if
that fails the job ends, otherwise it goes straight on. Timing per run (seconds per frame without model loading and
file reading or writing, the first frame left out as warm-up; peak GPU memory from torch) goes to `timing.json`.

The job runs on the cluster through the helper named in `runtimes.local.json` (`prep/README.md`, Runtimes). For a dry
run without a cluster, point it at the fake helper and use the identity stand-in:

```bash
echo '{"cluster": {"helper": "tools/test_cluster_helper.sh"}}' > runtimes.local.json
FAKE_CLUSTER=/tmp/fake-cluster MODEL=identity PY=$PWD/.venv/bin/python gen/job.sh send
FAKE_CLUSTER=/tmp/fake-cluster gen/job.sh fetch 1        # outputs equal the inputs exactly
```

Tests (no model, no GPU): `.venv/bin/python -m pytest gen -q`.

## Results

See plan 033's result. Filled in after the cluster run.
