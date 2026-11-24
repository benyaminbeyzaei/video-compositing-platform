## What and why

<!-- Two or three sentences. -->

## Checklist

- [ ] `npm run check` passes
- [ ] Browser checks run if the page or the website changed (`node tools/check_page.mjs`, `node tools/check_app.mjs`)
- [ ] Compared by eye on the Stage with `depthpro-dav2`; the camera and hiding rows of `tools/evaluate.py --compare depthpro-dav2 <config>` are below, or this change touches no stage
- [ ] No camera or hiding score got worse without a reason given below (required for a change to `configs/depthpro-dav2.json`)
- [ ] A method whose output changed has a higher `VERSION`; a contract change was agreed first (`CONTRIBUTING.md`, Rules)
- [ ] Docs touched: <!-- the README, docs/CONTRACTS.md, docs/EVALUATION.md, ... or "none" -->

## Comparison

```
<!-- paste the --compare table here -->
```
