# Contributing & Collaboration Guide

How we work together on this repo. Read this once before your first push — it
saves everyone from merge conflicts and lost work.

---

## Golden rules

1. **One person edits a file at a time.** We do not have real-time sync. Before
   you start on a file, say so in Slack (`#group-internal`). Keep changes small
   and merge them quickly so the file frees up again.
2. **The dataset lives locally, never in git.** DSEC is ~450 GB. It is
   `.gitignore`d (`dsec/`, `data/`, `datasets/`, `*.h5`). See
   [docs/dataset.md](docs/dataset.md) for the expected folder layout.
3. **Strip notebook outputs before committing.** Notebooks with outputs are huge
   and cause unresolvable merge conflicts. Run `nbstripout --install` once (see
   below) and it happens automatically.
4. **`main` is the source of truth.** Never commit straight to `main`. Work on a
   branch, open a Pull Request, get one review, then merge.
5. **Prefer `.py` modules over notebooks** for anything reusable (models, eval,
   corruptions, training). Notebooks are for exploration and visualisation only.

---

## One-time setup

```bash
# 1. Clone (use SSH or a GitHub token — HTTPS password auth is disabled)
git clone git@github.sydney.edu.au:hmis0374/SOFT3888_T10_02.git
cd SOFT3888_T10_02

# 2. Environment
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Make notebook diffs sane (strips outputs on commit, repo-local)
nbstripout --install --attributes .gitattributes

# 4. Put the dataset where the code expects it — see docs/dataset.md
```

If `git clone` over HTTPS fails, set up an SSH key or a personal access token on
github.sydney.edu.au (Settings → Developer settings). Ask in Slack if stuck.

---

## Daily workflow

```bash
git checkout main
git pull                              # always start from latest main
git checkout -b <your-branch>         # see naming below

# ... do work, commit in small logical chunks ...
git add <specific files>              # avoid `git add .` — you may catch data
git commit -m "eval: add per-class AP table"

git push -u origin <your-branch>
# then open a Pull Request on github.sydney.edu.au
```

### Branch naming

```
<area>/<unikey>-<short-description>

models/vpha0440-rgb-baseline
eval/kken6429-map-metric
data/wcol3821-corruption-gamma
docs/hjeo4100-week5-minutes
```

`area` is one of: `data`, `models`, `fusion`, `eval`, `train`, `corruptions`,
`docs`, `infra`.

### Commit messages

`<area>: <what changed>` — present tense, one line, e.g.
`fusion: add deterministic scalar gate`. Add a body if the *why* isn't obvious.

### Pull Requests

- Fill in the PR template (it appears automatically).
- Link the Jira ticket in the description.
- Keep PRs under ~400 lines where possible. Small PRs get reviewed fast.
- **One approving review** before merge. Anyone on the team can review.
- Squash-merge unless the history matters.
- Delete the branch after merge.

---

## Who works where

| Directory            | What goes here                                              |
|----------------------|------------------------------------------------------------|
| `src/dataset.py`     | DSEC loader (causal event window, polarity tensor)          |
| `src/corruptions/`   | Controlled RGB/event degradations (gamma, over-exposure, dropout, noise) |
| `src/models/`        | RGB-only, event-only, fixed-fusion baselines + the reliability gate |
| `src/eval/`          | Metrics (mAP, per-class AP), evaluation harness, Δ_robust   |
| `src/train.py`       | Training loop (shared); grows into `src/training/` if needed |
| `src/utils/`         | Shared helpers (seeding, logging, viz)                      |
| `configs/`           | YAML experiment configs (one per baseline / experiment)     |
| `tests/`             | Loader smoke test, overfit tests, unit checks               |
| `scripts/`           | Thin CLI entry points (`train.py`, `evaluate.py`, ...)      |
| `notebooks/`         | Exploratory + visualisation notebooks (outputs stripped)    |
| `experiments/`       | Run outputs, result tables — **git-ignored**                |
| `docs/`              | `setup.md`, `dataset.md`, design notes                      |
| `meeting-minutes/`, `scope-statement/`, `group-contract/`, `xp-summary/` | Unit admin deliverables |

---

## Tests

```bash
pytest -q                 # all tests
pytest tests/test_loader_smoke.py    # just the loader smoke test
```

Tests that need data skip cleanly when there's no local dataset, so everyone can
still run `pytest`. Every model condition (RGB-only, event-only, fixed-fusion,
scalar-fusion) must pass an **overfit test** on a tiny subset before a full
training run — a failure means a bug in the model, loss, or data path, not a
hyperparameter issue.

---

## Training runs

We do **not** train locally — our machines can't handle it. All training and
evaluation runs on a **rented cloud GPU** (~$0.13–$0.44/hr, split across the
team). Full workflow in [docs/setup.md](docs/setup.md). Short version:

- Coordinate in Slack before a long run; don't double-book a GPU.
- Run from a committed `configs/*.yaml` with a fixed seed; note the commit hash.
- Push back `metrics.json` / tables, **not** checkpoints. Record instance type,
  hours, and cost in `experiments/<name>/README.md` or the PR.
- Stop the instance when you're done.

---

## Reproducibility (project requirement)

- Every experiment has a YAML config in `configs/` and a fixed random seed.
- Save the config + checkpoint + metrics for every reported result.
- Dataset splits are **sequence-level** and frozen — never split by frame.
- Record commands and outcomes in the PR or in `experiments/<name>/README.md`.
