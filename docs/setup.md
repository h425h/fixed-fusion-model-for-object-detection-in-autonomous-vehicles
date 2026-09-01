# Environment setup

**All training happens on a rented cloud GPU.** Our own machines can't handle the
dataset or training in reasonable time, so local installs are for development
only — writing code, the loader smoke test, visualisations, and tiny
CPU sanity checks. Anything that actually trains a model runs on a rented GPU.

---

## Local (development only)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
nbstripout --install --attributes .gitattributes
pytest -q                            # loader tests skip if no dataset present
```

Python 3.10 or 3.11. The `torch` wheel installed here will be CPU-only on most
laptops — that's fine for this purpose. Do **not** try to run a full training
job locally.

---

## Rented cloud GPU (all training + evaluation)

Providers from the proposal: Vast.ai, GPUHub, etc. — roughly $0.13–$0.44/hr for
an RTX 4090-class card. Split ~9 ways this is cents per person per hour.

1. **Start an instance** with a recent PyTorch + CUDA image, RTX 4090 or better.
2. **Clone the repo** (SSH key or personal access token — HTTPS password auth is
   off on github.sydney.edu.au).
3. **Install:**
   ```bash
   # CUDA build of torch first, then everything else
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
   pip install -r requirements.txt
   ```
4. **Sync only the sequences you need** into `dsec/` (see
   [dataset.md](dataset.md)) — never the full ~450 GB.
5. **Run from a config:** `python -m scripts.train --config configs/<name>.yaml`.
6. **Push back the summary, not the weights.** Commit `metrics.json` / result
   tables; share checkpoints out-of-band (they're git-ignored). Record instance
   type, hours, and cost in `experiments/<name>/README.md` (or the PR).
7. **Stop the instance** when done — billing is per hour.

### Shared-instance etiquette

- Coordinate in Slack before starting a long run so two people don't train on
  the same GPU at once.
- Keep runs reproducible: fixed seed, committed config, note the commit hash.

---

## Detector family

Undecided as of week 4 (YOLO11 vs YOLOX). Once confirmed, uncomment the relevant
line in `requirements.txt` and record the decision in a meeting minute.
