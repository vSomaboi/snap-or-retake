"""The config, and what every run sets up first: the seed, the device, the mixed precision."""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path = ROOT / "configs" / "reference.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cuDNN otherwise may pick a non-deterministic backward for some layers
    # (MobileNetV4's depthwise convolutions): two runs from one seed then
    # differ, and no comparison of two runs means anything. Not slower on the
    # GTX 1650 this was measured on.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(dev: torch.device, enabled: bool = True) -> torch.dtype | None:
    """The mixed-precision type for this device, or None for full precision.

    bfloat16 on a GPU that has it natively (Ampere and later): the range of
    float32, so nothing else is needed. float16 on an older GPU (a GTX 1650 is
    Turing): torch.cuda.is_bf16_supported() says True there too, but only
    because it counts emulation, which measured slower than float32. On the CPU,
    full precision.
    """
    if not enabled or dev.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def autocast(dev: torch.device, enabled: bool = True):
    """The forward pass in amp_dtype, or in full precision when that is None."""
    dt = amp_dtype(dev, enabled)
    return torch.autocast(dev.type, dtype=dt or torch.bfloat16, enabled=dt is not None)


def grad_scaler(dev: torch.device, enabled: bool = True) -> torch.amp.GradScaler:
    """Loss scaling, switched on for float16 only.

    float16 has a 5-bit exponent: small gradients round to zero and those
    weights stop learning. The scaler multiplies the loss before backward and
    divides the gradients back before the step, and skips a step whose
    gradients overflowed. With bfloat16 or full precision it does nothing.
    """
    return torch.amp.GradScaler("cuda", enabled=amp_dtype(dev, enabled) is torch.float16)
