"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64
INFER_BATCH = 256
NUM_WORKERS = 8
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    """Raw uint8 32x32 images; resize + normalize happen on the GPU (see ParcelNet)."""
    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        self.x = torch.from_numpy(d[f"x_{split}"])            # (N, 32, 32, 3) uint8
        self.y = torch.from_numpy(d[f"y_{split}"]).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):                               # idx: a list of indices (one batch)
        return self.x[idx], self.y[idx]


class ParcelNet(torchvision.models.ResNet):
    """ResNet-18 that accepts raw uint8 NHWC batches and preprocesses them on-device.
    Same parameter names as torchvision resnet18, so checkpoints stay interchangeable."""
    def __init__(self, num_classes=10):
        super().__init__(torchvision.models.resnet.BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1) * 255, persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1) * 255, persistent=False)

    def forward(self, x):
        if x.dtype == torch.uint8:
            with torch.autocast(device_type=x.device.type, enabled=False):   # preprocess stays fp32
                x = x.permute(0, 3, 1, 2).float()
                x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
                x = x.round_().clamp_(0, 255)                  # PIL returns uint8 after resize
                x = (x - self.mean) / self.std
        x = x.contiguous(memory_format=torch.channels_last)
        return super().forward(x)


def build_model() -> torch.nn.Module:
    return ParcelNet(num_classes=10).to(memory_format=torch.channels_last)   # NHWC weights for fp16 cuDNN


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def _batched_loader(ds, batch_size, shuffle):
    base = torch.utils.data.RandomSampler(ds) if shuffle else torch.utils.data.SequentialSampler(ds)
    sampler = torch.utils.data.BatchSampler(base, batch_size, drop_last=False)
    # batch_size=None: each sampler item is a whole batch of indices, sliced in one go
    return torch.utils.data.DataLoader(ds, sampler=sampler, batch_size=None, num_workers=NUM_WORKERS)


def train_loader():
    return _batched_loader(ParcelImages("train"), BATCH_SIZE, shuffle=True)


def infer_loader():
    return _batched_loader(ParcelImages("test"), INFER_BATCH, shuffle=False)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    losses = []
    use_amp = device.type == "cuda"                          # fp16 tensor cores on T4
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(x), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.item())
        if step % 100 == 0:
            print(f"  step {step:4d}  loss {np.mean(losses[-100:]):.3f}")
    return losses


def prepare_for_inference(model, device):
    return model.to(device).eval()


@torch.no_grad()
def infer_step(model, x):
    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
        return model(x)
