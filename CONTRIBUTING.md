# Contributing

How the project fits together, which part to change for what, and the rules that keep everyone's work comparable. Set-up is in [`README.md`](README.md).

## The picture

```
 data/inputs/<video>.mp4          configs/<name>.json: per stage a method, its params, a runtime
          │                                   │
          ▼                                   ▼
 prep/run.py ──► per stage: prep/<stage>/<method>.py ──► data/store/<stage>/<key>/   (reused when the key is the same)
          │
          ▼
 data/runs/<config>/<video>/  (links into the store + clip.json) ──► web/ (the page) ◄── app/ (the website)
          │
          ▼
 tools/evaluate.py --config <name> on bench/v1.json ──► results/<name>.v1.json ──► --compare, docs/results.md
```

- A **stage** is one step of the preparation (plate, camera, light, movers, rows, shadow, gbuffer, depth for the background; matte, normals for the object). Its output is fixed by its **contract** in [`docs/CONTRACTS.md`](docs/CONTRACTS.md).
- A **method** is one way of doing a stage: one file `prep/<stage>/<method>.py`.
- A **config** names a method for every stage; `configs/default.json` is today's choice, any other config lists only what differs.
- The **store** keeps every stage output under a key of everything that made it, so configs share what they agree on and a change reruns only what depends on it. A **run** is the folder the page reads.
- A **result** is one config scored on the frozen benchmark; two results compare line by line ([`docs/EVALUATION.md`](docs/EVALUATION.md)).
- A **live** config cuts the object out in the browser on every frame, with a method in `web/live/`.

## Areas

Each area can be improved alone: keep its contract, then show its score did not get worse.

| area | folder | what must hold | score that judges it | command for the score |
|---|---|---|---|---|
| camera | `prep/camera/` | contract `camera` | `camera.*` | `tools/evaluate.py --config <name>` |
| light over time | `prep/light/` | contract `light` | `light.*` | the same |
| hiding behind things | `prep/rows/`, `prep/depth/` | contracts `rows`, `depth` | `rows.order_pct`, `depth.*`, `end_to_end.occlusion_*` | the same |
| moving things hiding the object | `prep/movers/`, the movers test in `web/main.js` | contract `movers` | `end_to_end.movers_right_pct` (bench v3) | `tools/evaluate.py --config <name> --bench v3` |
| shadow | `prep/shadow/` | contract `shadow` | `shadow.*` | the same |
| clean plate | `prep/plate/` | contract `plate` | every video score, indirectly | the same |
| prepared cut-out | `prep/matte/` | contract `matte` | `cutout.*`, `cost.object_seconds_per_frame` | the same |
| object normals | `prep/normals/` | contract `normals` | not in bench v1; object box error with the light turned | `web/README.md`, The user's light |
| background relighting | `prep/gbuffer/` | contract `gbuffer` | not in bench v1 | `tools/score_relight.py` (`docs/results.md`, Background relighting) |
| live cut-out | `web/live/` | the module interface in `web/README.md`, Live object | `cutout.alpha`, `cutout.alpha_edge`, `cost.page_frame_ms_p95` | `tools/evaluate.py --config <live config>`; `node tools/check_live.mjs` |
| the page | `web/main.js` | `clip.json` (`docs/CONTRACTS.md`, Assembled for the page) | `end_to_end.*`, `cost.page_frame_ms_p95` | `tools/evaluate.py`; `node tools/check_page.mjs` |
| runner, store, runtimes | `prep/run.py`, `prep/cluster.py` | the config format (`prep/README.md`, Configs and the store) | | `prep/test_run.py`, `prep/test_cluster.py` |
| the website | `app/` | the catalogue from `tools/build_catalog.py` | | `node tools/check_app.mjs` |
| test clips | `render/` | the files in `render/README.md` | | Blender, `render/README.md` |

`tools/evaluate.py` needs a page server (`python3 -m http.server 8000 --bind 127.0.0.1`) and `--port`; it prepares missing runs itself. What each score means: [`docs/EVALUATION.md`](docs/EVALUATION.md), The scores.

## Walk-throughs

Each was tried on 2026-11-21 with a toy addition; the times are with everything else already in the store and the captures already made.

**Add a method to a stage** (2 min). A file `prep/<stage>/<method>.py` with `VERSION = 1`, `PARAMS` (the params a config may set, with defaults) and `run(inputs, out, params)`, where `inputs` maps names to folder paths and `out` is a folder path (strings), writing exactly the files of the stage's contract. Run it alone; `stage.py` checks the contract after it:

```python
# prep/light/steady.py: a toy that says the light never changes.
import json

VERSION = 1
PARAMS = {}


def run(inputs, out, params):
    open(f"{out}/light.json", "w").write(json.dumps({"source": "estimated", "constant": True, "frames": []}))
```

```bash
prep/.venv/bin/python prep/stage.py light steady --in plate=data/runs/default/park-v1 --in camera=data/runs/default/park-v1 --out /tmp/light-steady
```

**Add a config and compare it with the default** (1 min here; a config with a new method also prepares and captures again, up to about 40 min). Copy `configs/depth-fit.json` to `configs/<name>.json`, change `title`, `description` and `stages`, then:

```bash
prep/.venv/bin/python prep/run.py --config <name> --background park-v1 --object park-v1-obj   # optional: one pair to look at
.venv/bin/python tools/evaluate.py --config <name> --port 8000       # results/<name>.v1.json
.venv/bin/python tools/evaluate.py --compare default <name>          # paste this table into the pull request
.venv/bin/python tools/build_catalog.py                              # the website shows the new config
```

**Add a live cut-out method** (1 min). A module `web/live/<name>.js` with the interface in `web/README.md`, Live object (`DEFAULTS`, `create(gl, video, settings)` returning `frame`, `set`, `destroy`). A toy:

```js
// web/live/soft.js: the chroma key with a softer edge.
import * as chroma from './chroma.js';
export const DEFAULTS = { ...chroma.DEFAULTS, t2: 0.25 };
export const create = chroma.create;
```

```bash
node tools/check_live.mjs --port 8000 --query "method=soft" --skip-bench    # alpha error against the known alpha
```

To score it, a live config: `configs/live-chroma.json` with `"live": {"method": "soft", "params": {}}`, then `tools/evaluate.py --config` and `--compare live-chroma <name>` as above.

**Add a benchmark case** (1 min for a case whose truth exists). A merged bench never changes, so a new case is a new version: copy `bench/v1.json` to `bench/v2.json`, set `"name": "v2"`, add the case (the truth files each score needs: `docs/EVALUATION.md`, Adding a case), then score every config you compare on it:

```bash
.venv/bin/python tools/evaluate.py --config default --bench v2 --port 8000    # results/default.v2.json
```

## Rules

- **Changing the default config** (`configs/default.json`): it may not make any benchmark score worse without saying why. Put the `tools/evaluate.py --compare` table of the old and the new default into the pull request, and the new result file and `docs/results.md` (`tools/evaluate.py --table`) into the commit.
- **Changing a contract**: raise it with the team first, because every method of that stage, `prep/assemble.py`, the page, the website and the scorers depend on it. Change `docs/CONTRACTS.md`, the stage's `check` in `prep/<stage>/__init__.py` and every reader in the same pull request.
- **Raise a method's `VERSION`** whenever its output changes for the same inputs; the store key includes it, so the old outputs are not reused.
- **Before pushing**, run the fast check (about 30 s, no data and no models needed):

  ```bash
  npm run check      # tools/ tests and every prep/test_*.py except test_cluster.py, which needs data/
  ```

  A change to the page or the website also runs the browser checks with the server and `data/` (`README.md`). Run `tools/build_catalog.py` once in your own checkout first: it writes the git-ignored `web/clips.local.json`, without which the page cannot open the runs and `check_app.mjs` fails.

## Sharing data

`data/` is not in git (about 60 GB here, mostly captures). Make it a folder or a link to one at the repository root.

| what | how you get it |
|---|---|
| `data/clips/` (1.8 GB: the rendered clips with exact truth) | copy from a team member, or render with Blender (`render/README.md`, hours per clip) |
| `data/inputs/`, `data/prepared/` (1 GB: the input videos and older prepared folders the stills scores read) | copy from a team member |
| `data/assets/` (the downloaded files the Blender scripts read) | only to render: `render/ASSETS.md` |
| `data/weights/` (model weights, several GB) | downloaded on the first run of a stage that needs them |
| `data/store/`, `data/runs/` | rebuilt by `prep/run.py` (and `tools/evaluate.py`) |
| `data/catalog/`, `web/clips.local.json` | rebuilt by `tools/build_catalog.py` |
| `data/out/` (captures, demo videos) | rebuilt by the tools that write them |
| `data/live-test/` | rebuilt by `tools/make_green.py` (`web/README.md`, Live object) |

GPU work: a stage with `"runtime": "cluster"` needs `runtimes.local.json` (copy `runtimes.example.json`) and a helper script for your cluster with four commands (`prep/README.md`, Runtimes). Every prepared config runs its model stages on `cluster` (plan 036); without a cluster, add `--runtime local` to `prep/run.py` to run every stage on your machine (`prep/README.md`, Configs and the store).
