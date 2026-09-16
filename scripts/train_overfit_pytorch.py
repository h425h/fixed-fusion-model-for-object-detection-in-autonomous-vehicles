"""
Overfit sanity check - hand-rolled PyTorch training loop variant.

Sub-100 lines, hand-rolled. Throw one batch at it and watch the loss
crater.

- as simple as it gets
- no YOLO.train(...) from ultralytics, so no COCO-format conversion
- barebones on purpose, no fancy features
- see train_overfit_ultralytics.py for the equivalent check built on
  ultralytics' own YOLO.train() API instead of a manual loop

Usage:
    DATASET_DIR=/path/to/dsec python3 train_overfit_pytorch.py
"""

import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm, trange
from ultralytics import YOLO
from ultralytics.utils import DEFAULT_CFG

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset import DSECDetection, collate_fn

dataset_dir = os.environ.get("DATASET_DIR", "/mnt/data/new-dsec")  # change this
batch_size = 16
num_steps = 300
lr = 0.0005
log_every = 20
seed = 3888

# reproducibility
torch.manual_seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = "cuda" if torch.cuda.is_available() else "cpu"

train_dataset = DSECDetection(data_dir=dataset_dir, split="train")
train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn
)
sample = next(iter(train_loader))  # one fixed batch to overfit

targets = sample["target"].to(device)
batch = {
    "img": sample["rgb"].to(device),
    "batch_idx": targets[:, 0],
    "cls": targets[:, 1:2],
    "bboxes": targets[:, 2:6],
}

model = YOLO("yolo11s.pt").model.to(device)
model.args = DEFAULT_CFG
model.requires_grad_(True)  # checkpoint loads with grads disabled by default
model.train()
optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

loss_history = []

start = time.time()
pbar = trange(1, num_steps + 1)
for step in pbar:
    loss, loss_items = model(batch)
    loss = loss.sum()

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())
    pbar.set_postfix(loss=f"{loss.item():.4f}")
    if step % log_every == 0:
        parts = " ".join(f"{k}={v.item():.4f}" for k, v in loss_items.items())
        tqdm.write(f"step {step:4d} | loss {loss.item():.4f} | {parts}")

print(f"done in {time.time() - start:.1f}s")

os.makedirs("out", exist_ok=True)
