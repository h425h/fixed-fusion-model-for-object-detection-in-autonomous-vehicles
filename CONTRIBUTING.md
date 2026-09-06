# Contributing & Collaboration Guide

How we work together on this repo. Read this once before your first push — it
saves everyone from merge conflicts and lost work.

---

## Golden rules

1. **One person edits a file at a time.** We do not have real-time sync. Before
   you start on a file, say so in Slack (`#group-internal`). Keep changes small
   and merge them quickly so the file frees up again.
2. **The dataset lives locally, never in git.** DSEC is hundreds of GB. It is
   `.gitignore`d (`dsec/`, `data/`, `datasets/`, `*.h5`). See
   [docs/dataset.md](docs/dataset.md) for the expected folder layout.
3. **`main` is the source of truth.** Never commit straight to `main`. Work on a
   branch, open a Pull Request, get one review, then merge.
4. **Keep the repo lean.** Reusable code as `.py` modules in `src/`; notebooks
   are for exploration only, commit them with outputs stripped. No datasets,
   weights, run outputs, or personal tool config (`CLAUDE.md`, `.cursorrules`,
   editor settings) in the repo.

---

## One-time setup

```bash
# Clone (use SSH or a GitHub token — HTTPS password auth is disabled)
git clone git@github.sydney.edu.au:hmis0374/SOFT3888_T10_02.git
cd SOFT3888_T10_02

python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

If `git clone` over HTTPS fails, set up an SSH key or a personal access token on
github.sydney.edu.au (Settings → Developer settings). Ask in Slack if stuck.

The dataset is not needed for most work — see [docs/dataset.md](docs/dataset.md).
Training runs on a rented GPU, not locally — see [docs/setup.md](docs/setup.md).

---

## Daily workflow

```bash
git checkout main
git pull                              # always start from latest main
git checkout -b <your-branch>

# ... work, commit in small logical chunks ...
git add <specific files>              # avoid `git add .` — you may catch data
git commit -m "eval: add per-class AP table"

git push -u origin <your-branch>
# then open a Pull Request on github.sydney.edu.au
```

**Branch naming:** `<area>/<unikey>-<short-description>`, e.g.
`models/vpha0440-rgb-baseline`, `docs/hjeo4100-week5-minutes`.

**Commit messages:** `<area>: <what changed>`, present tense, one line. Add a
body if the *why* isn't obvious.

**Pull Requests:**
- Link the Jira ticket in the description.
- Keep PRs small (~400 lines) — they get reviewed faster.
- **One approving review** before merge. Anyone on the team can review.
- Delete the branch after merge.

---

## Tests

```bash
pytest -q
```

`tests/` skip cleanly when there's no local dataset, so everyone can run
`pytest`. Every model condition (RGB-only, event-only, fixed-fusion,
scalar-fusion) should pass an **overfit test** on a tiny subset before a full
training run — a failure there means a bug in the model, loss, or data path,
not a hyperparameter issue.

---

## Reproducibility (project requirement)

- Dataset splits are **sequence-level** and frozen — never split by frame.
- For every reported result, record the command, the commit hash, and the
  config in the PR. Save the metrics table; don't commit checkpoints.
- Note GPU instance type, hours, and cost in the PR.
