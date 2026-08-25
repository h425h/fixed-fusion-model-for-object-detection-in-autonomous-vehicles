"""
VERY VERY VERY BASIC TRAINING LOOP. IT IS NOWHERE NEAR DONE.
"""

import torch
from tqdm import tqdm

batch_size = 16
num_epochs = 10
max_iters = None
eval_interval = 1000
learning_rate = None
device = "cuda" if torch.cuda.is_available() else "cpu"
model = None 
optimizer = None
trainloader = None

model.train()
for epoch in range(1, num_epochs+1):
    print(f"Epoch {epoch}: ")
    train_loss = 0.0
    pbar = tqdm(trainloader, leave=True)
    for iter, (inputs, labels) in enumerate(pbar):
        inputs = inputs.to(device)
        labels = labels.to(device)

        logits, loss = model(inputs, labels)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        if iter % eval_interval == 0:
            print(f"step {iter}: train loss {train_loss:.4f}")
            train_loss = 0.0
