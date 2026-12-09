"""The optimiser's parameter groups and the learning-rate schedule (lab 4)."""
from __future__ import annotations

import math
import re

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


def stage_depth(name: str) -> int:
    """How many stages below the top of a timm ConvNeXt backbone a parameter sits: 0 at the top, 5 for the stem.

    backbone.stem.* -> 5, backbone.stages.0.* -> 4, ..., backbone.stages.3.* -> 1,
    anything else in the backbone (its final norm) -> 0.
    """
    if name.startswith("backbone.stem."):
        return 5
    m = re.match(r"backbone\.stages\.(\d+)\.", name)
    return 4 - int(m.group(1)) if m else 0


def param_groups(model: torch.nn.Module, weight_decay: float, lr: float,
                 backbone_lr_mult: float = 1.0, layer_decay: float = 1.0) -> list[dict]:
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

    `layer_decay` below 1 (layer-wise learning-rate decay, as in ConvNeXt's
    and BEiT's fine-tuning recipes) lowers the backbone's lr further, stage by
    stage downwards: lr * backbone_lr_mult * layer_decay ** stage_depth,
    so with 0.75 the last stage learns at 0.75x, the first at 0.32x, the stem
    at 0.24x. The early stages hold the general edge and texture detectors
    ImageNet taught best and the task needs least changed; the late ones are
    the most ImageNet-specific. Only for a timm ConvNeXt backbone (named stages).
    """
    if layer_decay != 1.0 and not any(n.startswith("backbone.stages.") for n, _ in model.named_parameters()):
        raise ValueError("layer_decay needs a backbone with timm ConvNeXt's stem / stages")
    groups: dict[tuple[float, bool], list] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        mult = 1.0
        if n.startswith(BACKBONE_PREFIXES):
            mult = backbone_lr_mult
            if layer_decay != 1.0:
                mult *= layer_decay ** stage_depth(n)
        groups.setdefault((mult, p.ndim > 1), []).append(p)
    return [{"params": ps, "weight_decay": weight_decay if decayed else 0.0, "lr": lr * mult}
            for (mult, decayed), ps in groups.items()]
