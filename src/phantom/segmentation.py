"""Shared U-Net (ResNet-34) helpers for Experiments E1 and E2."""

from __future__ import annotations

import numpy as np
import segmentation_models_pytorch as smp
import torch
from torch import nn


def make_unet(pretrained: bool, device: str) -> nn.Module:
    weights = "imagenet" if pretrained else None
    return smp.Unet("resnet34", encoder_weights=weights, in_channels=1, classes=1).to(device)


@torch.no_grad()
def eval_dice(model: nn.Module, x_data: np.ndarray, y_data: np.ndarray, device: str = "cpu", bs: int = 32) -> float:
    model.eval()
    inter = total = 0.0
    for k in range(0, len(x_data), bs):
        xb = torch.from_numpy(x_data[k : k + bs, None]).to(device)
        pred = (torch.sigmoid(model(xb))[:, 0] > 0.5).cpu().numpy().astype(np.uint8)
        gt = y_data[k : k + bs]
        inter += float((pred & gt).sum())
        total += float(pred.sum() + gt.sum())
    return float(2.0 * inter / max(total, 1.0))
