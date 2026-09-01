<!-- Title format: "<area>: <what changed>"  e.g.  "eval: add per-class AP table" -->

## What & why

<!-- One or two sentences. What does this PR do and why is it needed? -->

## Jira

<!-- Link the ticket, e.g. TU1002-42 -->

## Type

- [ ] Data / preprocessing
- [ ] Model / baseline
- [ ] Fusion / reliability gate
- [ ] Evaluation / metrics
- [ ] Corruptions
- [ ] Docs / admin deliverable
- [ ] Infra / tooling

## Checklist

- [ ] Branched from latest `main`, no direct commits to `main`
- [ ] No dataset files, checkpoints, or `experiments/` outputs committed
- [ ] Notebook outputs stripped (`nbstripout` installed)
- [ ] `pytest -q` passes locally
- [ ] New experiment code has a config in `configs/` and a fixed seed
- [ ] Told the team in Slack which files I touched (one-editor-at-a-time rule)

## Notes for the reviewer

<!-- Anything to look at closely, known gaps, follow-ups. -->
