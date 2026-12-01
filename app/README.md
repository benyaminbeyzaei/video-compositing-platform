# app: the studio client

A page for exploring the project rather than testing it. Three views, each with its own address, and a story page:

- **Library** (`#library`): every background and object once, with moving previews and, step by step, how it was made (the original video next to what the steps make, then every step as a tile in a grid with its measured values and "How it works" behind a disclosure, the time of every stage of that video's run: seconds, seconds per frame, device, where it ran and the total, and what can go wrong), as processed by the config chosen at the top.
- **Configs** (`#configs`, `#configs/<name>` opens one): a card for the live ICF compositor and a short card per prepared config in `configs/`. A prepared card has three columns: the methods (`depthpro-dav2`, the config the others build on, lists all of them, every other config only what differs from it), the camera and hiding scores with their difference to `depthpro-dav2` (▲ better, ▼ worse, same), and a fact row for real time and cost (the verdict in a few words, preparation time, longest step, where it ran). The scores shown are only `camera.horizon_px`, `camera.tilt_deg`, `camera.f_pct`, `camera.walk_px`, `rows.order_pct` and `end_to_end.occlusion_share_error` (`SHOWN` in `app/configs.js`): scoring whole configs was given up (`docs/EVALUATION.md`, top), so configs are compared by eye on the Stage. Under the disclosure "The verdict in full …": the real-time verdict in plain words (each prepared clip is processed once before playing), then what preparing the cost case (`cost_case` in `app/catalog.config.json`, named by its Library titles) took, its longest step and which stages ran on the cluster and which on the laptop. Every number names the machine it was measured on. A config with no run or no result says so and shows the command that makes it. The same disclosure holds every method, with the changed ones marked, and the per-stage table. The Library's config menu lists the prepared configs that process its clips.
- **Stage** (`#stage/<background>/<object>/<config>`): pick a config, a background and an object, and walk the object around. Changing the config keeps the background and the object's place, so two configs can be flipped on the same spot: this is how configs are compared. The controls sit beside the picture, grouped by what they act on: moving the object (four keys in the W / A S D layout, each showing only its letter, with its action as the accessible name; they work by click, touch and the real keys, and look pressed while held either way); the light (turning it, and the switches for the shadow, the light from the video and the background following your light); what is drawn (hiding behind things, the plain composite, the reference); the set-up. The chosen config's verdict sits below the picture: its bold head and the one number that decides it. Right above the picture, one line names what is on screen, each clip with the config that made it ("made by …", or "rendered"): "Loading …" until a switch lands, "On screen: …" once it has, and "Could not show …" with what stays on screen when it fails, the page's reason below the picture. The pickers keep what was chosen; a failed switch is never shown as if it had landed.
- **Story** (`article.html`, a separate static page linked from the navigation): how the project was built, told with the park pair: each stage's output, the platform, the evaluation in pictures (and why scoring whole configs was given up), the harder clips and the live GPU mode. Its pictures are in `app/article/`, made by `tools/build_article.py`.

The Stage's **Config** menu lists prepared configs and **ICF compositor**. A prepared config embeds `web/index.html?embed=1`. Choosing ICF or opening `#stage/icf` connects to the attached worker and displays its frames. The Library offers **Open ICF compositor** when the prepared catalogue is missing. Pick a **Scene** and a **Foreground actor**, then use the movement controls or click the picture to place the actor. Use **Foreground size** or the `−` and `+` keys to make the actor smaller or larger. An explicitly chosen actor carries over when you switch scenes. Choose **Presenter camera** and allow the browser to use your webcam. A direct link to a live scene offers **Start live input** before requesting access. Returning to a prepared config restores the selected background and object and releases held keys on ICF. Leaving the Stage or choosing **Disconnect** closes the browser connection. On the default `#stage` without a prepared catalogue, choose **Connect** to open ICF. [Prepared page controls](../web/README.md) · [ICF setup](../docs/ICF_COMPOSITOR.md)

## Design

A calm tool for five researchers, not a product page: no hero, slogans, decoration or entrance animations. Everything below lives at the top of `app/app.css`; component rules take every colour, type size and spacing from these tokens; only layout widths (a column, a reading width in `ch` or `rem`) are written in place.

- **Colour:** `--bg`, `--surface`, `--text`, `--muted`, `--line`, `--accent` (links, the current view, what is chosen, "better"), `--accent-soft`, `--warn` and `--warn-soft` (errors and failed switches), `--media` (behind a picture), `--video`, `--scrim`, `--on-scrim`. Each has a light and a dark value; `prefers-contrast: more` makes muted text and lines full contrast, `prefers-reduced-transparency` makes the label over a picture solid. Meaning is never carried by colour alone: every state also has words (▲ better, "Could not show …", "Selected"). The article's `light.svg` (written by `tools/build_article.py`) repeats `--muted`, `--line` and `--accent` in both themes, because a picture cannot read the page's variables: change them together.
- **Type:** the system font. `--size-small` 13 px (labels, controls, captions, tables), `--size-body` 15 px, `--size-read` 17 px (the article's running text and a view's first sentence), `--size-h3` 17 px, `--size-h2` 22 px, `--size-h1` 32 px (26 px on a phone); weights 700, 650, 600. Headings are tighter in tracking and leading, small text a little looser. Sizes are in `rem`, so the browser's text size scales the page.
- **Space:** `--space-1` to `--space-8` = 4, 8, 12, 16, 24, 32, 48, 64 px. Page width `--page` (1280 px), reading width `--measure` (about 70 characters). `--radius` 8 px, `--radius-small` 4 px, `--rule` the one hairline.
- **Motion:** only press feedback (a button shrinks to 97 % for `--press`, 100 ms); nothing moves by itself. `prefers-reduced-motion` turns that off too, and previews then never play on hover.

Which component for what (build it with the helper named, from `app.js` or `configs.js`):

| Need | Use |
|---|---|
| A view's top: title, one sentence, extras | `intro(title, text, more)` → `.intro` |
| Section that starts with a rule | `.section` |
| Any table | `table(caption, headCells, tbodyHtml, cls)` → `.table-wrap` + `table` |
| Label and value pairs | `facts(rows)` → `.facts` |
| A boxed group (a config, the contents) | `.card-box` |
| Original next to its result | `.pair.even` with two `figure`s |
| Steps of a process | `.steps` grid of `step(title, media, text, factRows)` tiles |
| A number in a table | `td.num` (right-aligned, tabular figures) |
| A picture card in a grid | `.grid` of `.card` with a `.media` box |
| Picture or video with caption | `figure` + `figcaption` |
| A text over a picture (missing file, notice) | `.overlay` |
| Button, link that acts as one | `button` / `.button`, `.primary` once per view, `aria-pressed` for toggles, `.versions` for a segmented choice |
| Label above a select | `.field` |
| Type, "untested", "changed", "Selected" | `.badge` (`.badge.quiet` for the lesser) |
| An error or a failed action | `.alert`; a verdict line is `.verdict` |
| A command to run | `commandBox(cmd)` → `.command` with a Copy button |

## Build the catalogue and serve

From the repository root (set-up as in the top-level `README.md`):

```bash
.venv/bin/python tools/build_catalog.py           # writes data/catalog/ (about a minute the first time, then seconds)
.venv/bin/python tools/serve.py --port 8000       # or python3 -m http.server 8000 --bind 127.0.0.1, without the GPU session
```

Open `http://127.0.0.1:8000/app/` in Chrome. Any port works; every address in the client is relative.

For the ICF demo, build the worker archive and Slurm template with `tools/package_icf_worker.sh`, then bootstrap the extracted worker on ICF. The package includes the trained heads for placement, occlusion, and relighting, seven recorded scenes, and eight actors. Start the website with `tools/serve.py` and the worker separately with `sbatch`. Use `tools/icf_compositor.py` to attach the running job, then choose **ICF compositor** in the Stage's **Config** menu. Use **Connect** if you opened that config before attaching the worker. [ICF build and launch instructions](../docs/ICF_COMPOSITOR.md#package-the-worker) · [Bundled media](../icf_demo/README.md)

**The GPU session in the client** (`app/live.js`, plan 042): every view's header, and the article's, shows "GPU connected: <GPU>, <minutes> min left", "GPU session waiting in the queue", "GPU session starting…", "No GPU session" or "Live back end not running" (served by a plain file server), from `/api/live/status`, asked every 10 seconds. The Stage's object list ends with an **Online (GPU)** group, one entry per method in `live/methods/`, enabled only while a session is connected; with no session the Stage shows the start command under the picture. With a GPU source, a line under the position gives the pictures per second received, the GPU node's time per picture, the round trip, the delay from a key to the first picture made after it and the bytes per picture (`web/live/remote.js`). Sessions are started and stopped only by command (`live/README.md`), never from the page.

`build_catalog.py` reads `app/catalog.config.json`, `configs/`, the runs in `data/runs/<config>/<video>/` (`prep/README.md`, Configs and the store), the result files `results/<config>.<bench>.json` and the score table of `docs/EVALUATION.md`, and each item's folder in `data/clips/`, `data/prepared/` or `data/runs/`, and writes `data/catalog/catalog.json` with the facts (frames, camera, confidence, warnings, light per frame) plus small media: per item a 3-second 480 × 270 preview, a poster, the whole clip at 960 px, and the process pictures (clean plate, horizon line, depth as grey, surface directions, the packed video; for objects the cut-out, mask, edge close-up, foot point). It changes nothing in `data/clips/`, `data/prepared/` or `data/runs/`, and skips media newer than their inputs, so rerun it after a clip changes, and after a new run or result file: a config's runs and scores appear only then. It also lists every run for the live page in this checkout's git-ignored `web/clips.local.json` and `web/clips/<config>.<video>.json`, as `prep/run.py` does, so runs made from another checkout open on the Stage.

A background prepared from a plain video that the shadow stage (`prep/shadow/scene.py`) has run on has a **Light direction** step (plan 025): the plate with the dark ground it found outlined, an arrow on the ground where the object's shadow will point (for our own renders the true direction dashed beside it), the sun's compass and height, the confidence and the shadow's darkness, with the truth where a render exists. On the Stage the "Estimated in this pair" line then says "the shadow, from the scene's own shadows (… confidence)", or "the sun's direction: not visible in this scene, a default until you turn the light".

A background prepared from a plain video has a **Ground rows** step (plan 024): each pixel as the picture row at which the ground is as far away, which is how the object is hidden behind things without a camera (`prep/README.md`, Ground rows for occlusion). On the Stage, "Hide behind things" is then on and enabled whatever the camera's confidence, with the line "From the estimated depth, compared by ground row." Its limits are listed under the background's limits: ground that is not flat or not visible, things that do not touch the ground in the picture, things whose ground in front is hidden, anything that moves or a moving camera, and sparse leaves that come out as one solid shape.

## Add an item or a config

1. Add it to `app/catalog.config.json`, under `backgrounds` or `objects`: an `id`, a `title` in plain words, a one-line `description`, `video` (the input video's name in `data/inputs/` or `data/prepared/inputs/`; each config's run of it becomes the item's "From video" version) and `versions`, page names of other versions: the render of the same scene first, older prepared folders only for items without a `video`. Optional: `tags` (for example `["handheld"]`), `reference_object` (the object whose reference render matches this background), `camera_copied` (versions whose camera was copied from the render).
2. A version that is not a run must be listed in `web/clips.json` or the git-ignored `web/clips.local.json`; the script warns otherwise.
3. A new config needs nothing here: add `configs/<name>.json`, run it (`prep/run.py`) and score it (`tools/evaluate.py`). The key `cost_case` of `app/catalog.config.json` says which run pair the cost block reports; the scores shown are each config's `results/<config>.v3.json`.
4. Run `tools/build_catalog.py` again and reload the page.

## Check

```bash
node tools/check_app.mjs --port 8000                          # the header's GPU status on every view, the Online sources (with a session: streamed object and frame method), the header without selection text or copy button, keyboard, Configs (only camera and hiding scores), the old #compare address, the Stage's W A S D keys and controls, config switching (each switch lands on the picked clips, runs from the chosen config's folder), a failed switch, no console errors
node tools/check_app.mjs --port 8000 --shots data/out/app-shots   # screenshots of every view, both widths and themes
node tools/check_compositor.mjs --port 8000 --presets test,test-moving   # native ICF Stage with an attached fake worker
```
