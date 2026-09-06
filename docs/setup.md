# Environment setup

**All training and evaluation runs on a rented cloud GPU.** Local machines can't
handle the dataset or training in reasonable time, so a local install is for
development only — writing code, `pytest`, and visualisations.

---

## Local (development only)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                            # loader tests skip if no dataset present
```

Python 3.10 or 3.11. `torch` will be CPU-only here — fine for dev, not for
training.

---

## Rented cloud GPU (all training + evaluation)

**Instance:** GPUHub, RTX 4090 (24 GB VRAM), provision slider set to **8 vCPU**
(not the 4-core default), **~500 GB** volume storage. Hourly on-demand billing —
**stop the instance when no job is running**.

**Framework:** PyTorch + CUDA (comes on the image) + `ultralytics` (YOLO11).
Confirm CUDA works before training (`python -c "import torch; print(torch.cuda.is_available())"`).

### Getting the dataset onto the instance

The dataset lives in the team Google Drive. Pull it with **rclone** — do not
download to a laptop and re-upload.

1. Configure an rclone remote for the team Google Drive (`dsec:`).
2. Copy the training archives into GPUHub **File Storage** (`/root/autodl-fs`,
   persistent across instances, ~200 GB limit) — keep them zipped.
3. At train time, copy what you need from File Storage onto the instance's fast
   local disk (`/root/autodl-tmp`) and extract there.
4. The `test` split (~27 GB) can just be re-pulled from Drive when needed.

Storage cost is ~$0.002/GB/day beyond the first 20 GB free.

### Running

```bash
git clone git@github.sydney.edu.au:hmis0374/SOFT3888_T10_02.git
cd SOFT3888_T10_02 && git checkout <branch>
pip install -r requirements.txt
python -m src.train ...              # see the branch's train.py for current args
```

- Coordinate in Slack before a long run — don't double-book the GPU.
- Reproducibility: fixed seed, note the commit hash, save the metrics table
  (not the checkpoint) and the command in the PR.
- Record instance hours and cost in the PR.
