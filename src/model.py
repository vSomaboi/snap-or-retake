"""The network: lab 4's SmallCNN, how the config builds it, and how a checkpoint gives it back.

The network returns a logit. Turning that into a usability prediction is the
job of src/loss.py, so that the loss and the prediction can never disagree.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn
import timm
from torchvision import models

# lab 6: the statistics the ImageNet networks were trained with, per RGB channel
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def conv_block(c_in: int, c_out: int, stride: int = 1, kernel: int = 3) -> nn.Sequential:
    """Convolution, BatchNorm, ReLU. No bias in the convolution: the norm would subtract it again."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel, stride=stride, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
    )


def init_head(head: nn.Linear, prior: float) -> None:
    """Tiny weights and the bias at logit(prior): the untrained network predicts the training mean.

    With the sigmoid of src/loss.py, sigmoid(logit(prior)) = prior, whatever the
    features are, so step 0 makes the error of the constant prediction instead
    of a random one. For a pretrained backbone this also keeps the first,
    large gradients of a random head from wrecking its weights. The clip keeps
    the logarithm finite for a mean of 0 or 1.
    """
    p = min(max(float(prior), 1e-3), 1 - 1e-3)
    nn.init.normal_(head.weight, std=1e-3)
    nn.init.constant_(head.bias, math.log(p / (1 - p)))


class SmallCNN(nn.Module):
    """Lab 4's network: a strided stem, conv-pool blocks, average and maximum pooling, one logit.

    The 7 x 7 stride-4 stem reads every pixel of the 768 px page and hands a
    192 px map to the blocks; that is what made 768 px affordable in lab 4.
    The pooling concatenates the mean over all positions ("how sharp is the
    page overall") with the maximum ("how strong is the strongest response
    anywhere"). The forward pass returns a logit; src/loss.py turns it into a
    prediction.

    The network standardises its own input with the mean and standard
    deviation of the training pixels, stored in the checkpoint, so that
    prediction cannot forget to do it.
    """

    # train.py and sanity.py measure in_mean / in_std on the training pixels
    # only for networks that set this; a pretrained one keeps the statistics
    # its weights were trained with.
    measure_input_stats = True

    def __init__(self, widths=(8, 16, 32, 64), stem_stride: int = 4, stem_kernel: int = 7,
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        layers = [conv_block(1, widths[0], stride=stem_stride, kernel=stem_kernel)]
        for c_in, c_out in zip(widths[:-1], widths[1:], strict=True):
            layers += [conv_block(c_in, c_out), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * widths[-1], 1)
        self.register_buffer("in_mean", torch.tensor(0.5))
        self.register_buffer("in_std", torch.tensor(0.25))

        # He initialisation for the ReLU stack (lecture 4); the head starts
        # with tiny weights and its bias at logit(prior), so that step 0
        # predicts the training mean instead of 0.5.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        init_head(self.head, prior)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.features((x - self.in_mean) / self.in_std)
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


class TimmNet(nn.Module):
    measure_input_stats = False          # ImageNet statistics, fixed: see SmallCNN

    def __init__(self, name, pretrained=True, dropout=0.0, drop_path=0.0, prior=0.5,
                 freeze_backbone=False, multi_stage=False):
        super().__init__()
        # multi_stage: the head sees every stage of the backbone, not only the
        # last. ImageNet's last stage is built to ignore blur and noise; the
        # early stages see edges, strokes and grain, which is what the label
        # is about. The quality-assessment networks fuse stages for this
        # reason (HyperIQA, StairIQA, DocIQ, whose ablation found it the
        # largest single gain), and a linear probe on the frozen
        # MobileNetV4-Conv-Small here gave 0.163 with all stages against
        # 0.177 with the last one.
        self.multi_stage = multi_stage
        if multi_stage:
            self.backbone = timm.create_model(name, pretrained=pretrained, in_chans=1,
                                              features_only=True, drop_path_rate=drop_path)
            widths = self.backbone.feature_info.channels()
            # The stages differ in scale and in width (32 ... 960 channels): each
            # pooled stage is normalised on its own before they are joined.
            self.stage_norms = nn.ModuleList(nn.LayerNorm(2 * c) for c in widths)
        else:
            self.backbone = timm.create_model(name, pretrained=pretrained, in_chans=1,
                                              num_classes=0, global_pool="", drop_path_rate=drop_path)
            widths = [self.backbone.num_features]
        # Frozen: the backbone is a fixed feature extractor. No gradients, no
        # backward pass, and BatchNorm keeps the ImageNet running statistics
        # (see train()); only the head learns.
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.backbone.requires_grad_(False)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * sum(widths), 1)           # avg + max pooling, as SmallCNN
        # ImageNet statistics, collapsed to grey: the pretrained weights expect them
        self.register_buffer("in_mean", torch.tensor(0.449))
        self.register_buffer("in_std", torch.tensor(0.226))
        # The backbone keeps its pretrained weights; only the new head is
        # initialised, the same way as SmallCNN's.
        init_head(self.head, prior)

    def train(self, mode: bool = True):
        """As nn.Module.train, but a frozen backbone stays in eval mode.

        In train mode BatchNorm would normalise with the batch's statistics and
        overwrite its running ones, even with requires_grad off: the backbone
        would not be frozen.
        """
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def stages(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The backbone's feature maps the head sees: every stage, or only the last."""
        if self.multi_stage:
            return self.backbone(x)
        return [self.backbone.forward_features(x)]

    def forward(self, x):
        # A tiled photograph comes as (batch, tiles, 1, H, W): every tile goes
        # through the backbone on its own, and the pooling below runs over the
        # tiles as well as the positions, as if over one feature map of the
        # whole photograph. The head sees one vector per photograph either way.
        tiled = x.ndim == 5
        if tiled:
            b, n = x.shape[:2]
            x = x.flatten(0, 1)
        x = (x - self.in_mean) / self.in_std
        if self.freeze_backbone:
            with torch.no_grad():                # no activations kept for a backward pass
                fs = self.stages(x)
        else:
            fs = self.stages(x)
        if tiled:
            fs = [f.unflatten(0, (b, n)) for f in fs]
            pooled = [torch.cat([f.mean((1, 3, 4)), f.amax((1, 3, 4))], dim=1) for f in fs]
        else:
            pooled = [torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1) for f in fs]
        if self.multi_stage:
            pooled = [norm(p) for norm, p in zip(self.stage_norms, pooled, strict=True)]
        f = torch.cat(pooled, dim=1)
        return self.head(self.drop(f)).squeeze(1)


def split_backbone(arch: str, pretrained: bool) -> tuple[nn.Module, nn.Module, int]:
    """A torchvision ImageNet network cut in two: the trunk, the last stage, and that stage's width."""
    net = getattr(models, arch)(weights="DEFAULT" if pretrained else None)   # None: random weights
    if arch.startswith("resnet"):
        trunk = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool,
                              net.layer1, net.layer2, net.layer3)
        return trunk, net.layer4, net.fc.in_features
    raise ValueError(f"unknown backbone {arch!r}")


class PretrainedCNN(nn.Module):
    """Lab 6: a torchvision ImageNet network with its classifier replaced by lab 4's head: one logit.

    The body is cut into a trunk (input block + layer1-3) and a tail (layer4)
    so that `freeze` can keep either or both at their ImageNet weights.
    """

    measure_input_stats = False          # ImageNet statistics, fixed buffers: see SmallCNN

    def __init__(self, arch: str = "resnet18", pretrained: bool = True, freeze: str = "none",
                 dropout: float = 0.0, prior: float = 0.5):
        super().__init__()
        self.trunk, self.tail, width = split_backbone(arch, pretrained)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * width, 1)                  # avg + max pooling, as SmallCNN
        self.register_buffer("rgb_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        init_head(self.head, prior)

        # the parts that do not learn; a typo in the config raises KeyError
        self.frozen = {"none": [], "trunk": [self.trunk],
                       "backbone": [self.trunk, self.tail]}[freeze]
        for part in self.frozen:
            part.requires_grad_(False)

    def train(self, mode: bool = True) -> "PretrainedCNN":
        """As nn.Module.train, but frozen parts stay in eval mode: BatchNorm keeps ImageNet's statistics."""
        super().train(mode)
        for part in self.frozen:
            part.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 1, H, W) grey photographs in [0, 1], as Photos returns them
        x = (x.expand(-1, 3, -1, -1) - self.rgb_mean) / self.rgb_std
        f = self.tail(self.trunk(x))
        f = torch.cat([f.mean((2, 3)), f.amax((2, 3))], dim=1)
        return self.head(self.drop(f)).squeeze(1)


def build_model(cfg: dict, prior: float = 0.5, pretrained: bool = True) -> nn.Module:
    """The network the config names. `pretrained=False` only skips the ImageNet download
    (load_checkpoint overwrites every weight anyway).

    model.arch: timm -> TimmNet; otherwise model.name: smallcnn (or absent, the
    reference) -> SmallCNN, any other name -> a torchvision PretrainedCNN (lab 6).
    """
    m = cfg["model"]
    arch = m.get("arch", "smallcnn")
    name = m.get("name", "smallcnn")
    if arch == "smallcnn" and name == "smallcnn":
        return SmallCNN(m["widths"], m["stem_stride"], m["stem_kernel"], m["dropout"], prior)
    if arch in ("smallcnn", "torchvision"):
        return PretrainedCNN(name, pretrained=pretrained and m.get("pretrained", True),
                             freeze=m.get("freeze", "none"), dropout=m.get("dropout", 0.0), prior=prior)
    if arch == "timm":
        return TimmNet(m["name"], pretrained=pretrained and m.get("pretrained", True),
                        dropout=m.get("dropout", 0.0), drop_path=m.get("drop_path", 0.0), prior=prior,
                        freeze_backbone=m.get("freeze_backbone", False),
                        multi_stage=m.get("multi_stage", False))
    raise ValueError(f"unknown model architecture {arch!r} in config")


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ck["state_dict"])
    return model, cfg
