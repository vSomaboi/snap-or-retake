"""The optimiser's parameter groups and the learning-rate schedule (lab 4)."""
from __future__ import annotations

import math

import torch


def lr_at(step: int, total: int, warmup: float) -> float:
    """Linear warm-up, then a cosine down to zero; a factor on the base learning rate.

    `step` counts optimiser steps (batches), not epochs. The first `warmup`
    fraction of them ramps the factor from almost 0 to 1, so that the first,
    still random updates cannot throw the network far off; the rest follows
    half a cosine from 1 to 0, so that the last epoch makes only small changes
    and the final weights are a settled point rather than a random one.
    """
    w = max(1, int(total * warmup))
    if step < w:
        return (step + 1) / w
    return 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


# The pretrained parts: TimmNet's `backbone`, PretrainedCNN's `trunk` and `tail` (lab 6).
# Everything else (the head, TimmNet's stage_norms) is new and learns at lr.
BACKBONE_PREFIXES = ("backbone.", "trunk.", "tail.")


def param_groups(model: torch.nn.Module, weight_decay: float, lr: float,
                 backbone_lr_mult: float = 1.0) -> list[dict]:
    """Weight decay on the weights only (lab 4), and a smaller learning rate for a pretrained backbone.

    Tensors with more than one dimension are convolution kernels and linear
    weight matrices; the one-dimensional ones are biases and the BatchNorm
    scales and shifts. Pulling those towards zero would only fight the
    normalisation, so they get no decay.

    Parameters under BACKBONE_PREFIXES (the pretrained part) learn at
    lr * backbone_lr_mult: large early steps would wreck what ImageNet taught
    them, while the new head has to move fast. Each group carries its own
    `lr`; LambdaLR scales every group's starting lr by the same factor, so the
    ratio holds for the whole schedule. SmallCNN has no backbone, so the
    reference gets the two groups it always had, at `lr`. Frozen parameters
    (requires_grad off) are left out.
    """
    groups = []
    for is_backbone, mult in ((True, backbone_lr_mult), (False, 1.0)):
        ps = [p for n, p in model.named_parameters()
              if n.startswith(BACKBONE_PREFIXES) == is_backbone and p.requires_grad]
        groups += [{"params": [p for p in ps if p.ndim > 1], "weight_decay": weight_decay, "lr": lr * mult},
                   {"params": [p for p in ps if p.ndim <= 1], "weight_decay": 0.0, "lr": lr * mult}]
    return [g for g in groups if g["params"]]
