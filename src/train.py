"""
VERY VERY VERY BASIC TRAINING SCRIPT.
"""
import os
import time
import torch
from contextlib import nullcontext
from tqdm import tqdm

save_dir = "out"
eval_interval = 100
batch_size = 16
num_epochs = 10
learning_rate = None
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = "bfloat16" if device == "cuda" and torch.cuda.is_bf16_supported() else "float16"
ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
ctx = nullcontext() if device == "cpu" else torch.amp.autocast(device_type=device, dtype=ptdtype)

os.makedirs(save_dir, exist_ok=True)
model = None
scaler = torch.amp.GradScaler(device=device, enabled=(dtype == 'float16'))
optimizer = None
# optinal: add learning rate scheduler (with warmup)

train_loader = None # pin memory

model = model.to(device)
model.train()
train_time_start = time.time()
for epoch in range(1, num_epochs+1):
    running_loss = 0.0
    accumulated_steps = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}", unit="batch")
    for step, (inputs, labels) in enumerate(pbar, start=1):
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with ctx:
            logits, loss = model(inputs, labels)

        scaler.scale(loss).backward()
        # optional: add gradient clipping
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)    

        loss_val = loss.item()
        running_loss += loss_val
        accumulated_steps += 1
        pbar.set_postfix({"loss": f"{loss_val:.4f}"})
        if step % eval_interval == 0:
            avg_step_loss = running_loss / accumulated_steps
            tqdm.write(f"[Epoch {epoch} | Step {step}] Avg Loss: {avg_step_loss:.4f}")
            running_loss = 0.0
            accumulated_steps = 0

training_time = time.time() - train_time_start
print(f"Training time: {training_time}")