"""Predictions for a loader of photographs, and the metric they are scored with."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from src.config import autocast, device
from src.loss import to_prediction


@torch.no_grad()
def predict(model: nn.Module, loader, amp: bool = True, tta: bool = False) -> np.ndarray:
    """Usability in [0, 1] for every photograph of the loader, in order.

    With `tta` (test-time augmentation), each photograph is also predicted
    mirrored left-right, as training showed it half the time, and the two
    predictions are averaged. Each photograph is still predicted from itself
    alone. Measured out of fold on the step 1 + step 3 ensemble: 0.1263 -> 0.1251.
    """
    dev = device()
    model.to(dev).eval()
    out = []
    for x, _ in loader:
        x = x.to(dev, non_blocking=True)
        with autocast(dev, amp):
            p = to_prediction(model(x))
            if tta:
                p = (p + to_prediction(model(torch.flip(x, dims=[-1])))) / 2   # width: last dim, tiled or not
        out.append(p.cpu())
    return torch.cat(out).numpy()


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))
