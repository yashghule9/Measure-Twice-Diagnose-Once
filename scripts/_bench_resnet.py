import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn

from src.neural.resnet1d import ResNet1d

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")

model = ResNet1d(n_labels=5).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
loss_fn = nn.BCEWithLogitsLoss()

batch_size = 64
x = torch.randn(batch_size, 12, 5000, device=device)
y = torch.randint(0, 2, (batch_size, 5), device=device).float()

# warmup
for _ in range(3):
    opt.zero_grad()
    out = model(x)
    loss = loss_fn(out, y)
    loss.backward()
    opt.step()
torch.cuda.synchronize() if device == "cuda" else None

n_steps = 20
t0 = time.time()
for _ in range(n_steps):
    opt.zero_grad()
    out = model(x)
    loss = loss_fn(out, y)
    loss.backward()
    opt.step()
torch.cuda.synchronize() if device == "cuda" else None
elapsed = time.time() - t0
sec_per_step = elapsed / n_steps
print(f"batch_size={batch_size}  sec/step={sec_per_step:.4f}")

if device == "cuda":
    print(f"peak_mem_MB={torch.cuda.max_memory_allocated()/1e6:.1f}")

n_train_folds18 = 13063  # approx, 6/8 of folds-1-8 for a CV split
n_train_final = 17418    # full folds 1-8
steps_per_epoch_cv = n_train_folds18 // batch_size
steps_per_epoch_final = n_train_final // batch_size
print(f"steps/epoch (6-fold CV train set, ~{n_train_folds18} records): {steps_per_epoch_cv}")
print(f"steps/epoch (final, {n_train_final} records): {steps_per_epoch_final}")
print(f"estimated sec/epoch (CV): {steps_per_epoch_cv*sec_per_step:.1f}")
print(f"estimated sec/epoch (final): {steps_per_epoch_final*sec_per_step:.1f}")
