## What and why

<!-- Two or three sentences. -->

## Checklist

- [ ] `npm run check` passes
- [ ] Browser checks run if the page or the website changed (`node tools/check_page.mjs`, `node tools/check_app.mjs`)
- [ ] Scores: the `tools/evaluate.py --compare default <config>` table is below, or this change touches no score
- [ ] No score got worse without a reason given below (required for a change to `configs/default.json`)
- [ ] A method whose output changed has a higher `VERSION`; a contract change was agreed first (`CONTRIBUTING.md`, Rules)
- [ ] Docs touched: <!-- the README, docs/CONTRACTS.md, docs/EVALUATION.md, ... or "none" -->

## Comparison

```
<!-- paste the --compare table here -->
```
