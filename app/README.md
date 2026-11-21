# app: the studio client

A page for exploring the project rather than testing it: browse the backgrounds and objects with moving previews, read step by step how each was made (the original video next to every processed picture, and what can go wrong), then pick a pair and walk the object around on the Stage with labelled controls.

The Stage does not draw anything itself: it embeds the live page `web/index.html?embed=1` in a frame and sends it the page's own keys (`web/README.md`). Plain HTML, CSS and JavaScript modules; no build step, no requests beyond the same server, so it works offline and through an SSH port forward.

## Build the catalogue and serve

From the repository root (set-up as in the top-level `README.md`):

```bash
.venv/bin/python tools/build_catalog.py           # writes data/catalog/ (about a minute the first time, then seconds)
python3 -m http.server 8000 --bind 127.0.0.1
```

Open `http://127.0.0.1:8000/app/` in Chrome. Any port works; every address in the client is relative.

`build_catalog.py` reads `app/catalog.config.json` and each item's folder in `data/clips/` or `data/prepared/`, and writes `data/catalog/catalog.json` with the facts (frames, camera, confidence, warnings, light per frame) plus small media: per item a 3-second 480 × 270 preview, a poster, the whole clip at 960 px, and the process pictures (clean plate, horizon line, depth as grey, surface directions, the packed video; for objects the cut-out, mask, edge close-up, foot point). It changes nothing in `data/clips/` or `data/prepared/`, and skips media newer than their inputs, so rerun it after a clip changes.

A background prepared from a plain video that `prep/shadow.py` has run on has a **Light direction** step (plan 025): the plate with the dark ground it found outlined, an arrow on the ground where the object's shadow will point (for our own renders the true direction dashed beside it), the sun's compass and height, the confidence and the shadow's darkness, with the truth where a render exists. On the Stage the "Estimated in this pair" line then says "the shadow, from the scene's own shadows (… confidence)", or "the sun's direction: not visible in this scene, a default until you turn the light".

A background prepared from a plain video has a **Ground rows** step (plan 024): each pixel as the picture row at which the ground is as far away, which is how the object is hidden behind things without a camera (`prep/README.md`, Ground rows for occlusion). On the Stage, "Hide behind things" is then on and enabled whatever the camera's confidence, with the line "From the estimated depth, compared by ground row." Its limits are listed under the background's limits: ground that is not flat or not visible, things that do not touch the ground in the picture, things whose ground in front is hidden, anything that moves or a moving camera, and sparse leaves that come out as one solid shape.

## Add an item

1. Make sure the page can open it: it must be listed in `web/clips.json` or the git-ignored `web/clips.local.json` (`prep/run.py` lists its runs there, but `build_catalog.py` reads items only from `data/clips/` and `data/prepared/` so far). The script warns otherwise.
2. Add it to `app/catalog.config.json`, under `backgrounds` or `objects`: an `id`, a `title` in plain words, a one-line `description`, and `versions`, the page names. Two versions of one scene (a render and the same scene prepared from its video) go in one entry, the render first. Optional: `tags` (for example `["handheld"]`), `reference_object` (the object whose reference render matches this background), `camera_copied` (versions whose camera was copied from the render).
3. Run `tools/build_catalog.py` again and reload the page.

## Check

```bash
node tools/check_app.mjs --port 8000                          # keyboard, Stage controls and switches, no console errors
node tools/check_app.mjs --port 8000 --shots data/out/app-shots   # screenshots of every view, both widths and themes
```
