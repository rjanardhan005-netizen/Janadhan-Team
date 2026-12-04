"""Exact 8 paper Table-06 baseline vision architectures with offline ImageNet pretrained weight loading."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import nn
from torchvision import models as tvm


@dataclass(frozen=True)
class BaselineSpec:
    key: str
    paper_name: str
    paper_params_m: float
    weight_filename: str
    builder: Callable[[int, Path | None, bool], nn.Module]


def _load_offline_backbone(model: nn.Module, weight_file: str, pretrained_dir: Path | None, pretrained: bool) -> None:
    if not pretrained:
        return
    candidates = []
    if pretrained_dir is not None:
        candidates.append(pretrained_dir / weight_file)
    candidates.extend([
        Path("pretrained") / weight_file,
        Path("data/pretrained") / weight_file,
    ])
    for p in candidates:
        if p.exists():
            sd = torch.load(p, map_location="cpu", weights_only=True)
            if "densenet" in weight_file:
                pattern = re.compile(
                    r"^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$"
                )
                sd = {pattern.sub(r"\1\2", k): v for k, v in sd.items()}
            model.load_state_dict(sd, strict=True)
            return
    raise FileNotFoundError(
        f"Offline ImageNet weights missing: {weight_file}. Checked: {[str(c) for c in candidates]}"
    )


def _build_alexnet(num_classes: int, pretrained_dir: Path | None, pretrained: bool) -> nn.Module:
    m = tvm.alexnet(weights=None)
    _load_offline_backbone(m, "alexnet-owt-7be5be79.pth", pretrained_dir, pretrained)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    return m


def _build_vgg16(num_classes: int, pretrained_dir: Path | None, pretrained: bool) -> nn.Module:
    m = tvm.vgg16(weights=None)
    _load_offline_backbone(m, "vgg16-397923af.pth", pretrained_dir, pretrained)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    return m


def _build_resnet50(num_classes: int, pretrained_dir: Path | None, pretrained: bool) -> nn.Module:
    m = tvm.resnet50(weights=None)
    _load_offline_backbone(m, "resnet50-0676ba61.pth", pretrained_dir, pretrained)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def _build_densenet121(num_classes: int, pretrained_dir: Path | None, pretrained: bool) -> nn.Module:
    m = tvm.densenet121(weights=None)
    _load_offline_backbone(m, "densenet121-a639ec97.pth", pretrained_dir, pretrained)
    m.classifier = nn.Linear(m.classifier.in_features, num_classes)
    return m


def _build_efficientnet_b3(num_classes: int, pretrained_dir: Path | None, pretrained: bool) -> nn.Module:
    m = tvm.efficientnet_b3(weights=None)
    _load_offline_backbone(m, "efficientnet_b3_rwightman-b3899882.pth", pretrained_dir, pretrained)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    return m


def _build_efficientnet_b0(num_classes: int, pretrained_dir: Path | None, pretrained: bool) -> nn.Module:
    m = tvm.efficientnet_b0(weights=None)
    _load_offline_backbone(m, "efficientnet_b0_rwightman-7f5810bc.pth", pretrained_dir, pretrained)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    return m


def _build_mobilenetv3(num_classes: int, pretrained_dir: Path | None, pretrained: bool) -> nn.Module:
    m = tvm.mobilenet_v3_large(weights=None)
    _load_offline_backbone(m, "mobilenet_v3_large-8738ca79.pth", pretrained_dir, pretrained)
    m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
    return m


def _build_vit_b_16(num_classes: int, pretrained_dir: Path | None, pretrained: bool) -> nn.Module:
    m = tvm.vit_b_16(weights=None)
    _load_offline_backbone(m, "vit_b_16-c867db91.pth", pretrained_dir, pretrained)
    m.heads.head = nn.Linear(m.heads.head.in_features, num_classes)
    return m


def _build_swin_tiny(num_classes: int, pretrained_dir: Path | None, pretrained: bool) -> nn.Module:
    m = tvm.swin_t(weights=None)
    _load_offline_backbone(m, "swin_t-704ceda3.pth", pretrained_dir, pretrained)
    m.head = nn.Linear(m.head.in_features, num_classes)
    return m


# Exact 8 Table-06 baseline variants from Plant_Disease_Paper.docx
PAPER_BASELINES_8: tuple[BaselineSpec, ...] = (
    BaselineSpec("alexnet", "AlexNet", 61.0, "alexnet-owt-7be5be79.pth", _build_alexnet),
    BaselineSpec("vgg16", "VGG16", 138.4, "vgg16-397923af.pth", _build_vgg16),
    BaselineSpec("resnet_50", "ResNet-50", 25.6, "resnet50-0676ba61.pth", _build_resnet50),
    BaselineSpec("densenet_121", "DenseNet-121", 8.0, "densenet121-a639ec97.pth", _build_densenet121),
    BaselineSpec("efficientnet_b3", "EfficientNet-B3", 12.2, "efficientnet_b3_rwightman-b3899882.pth", _build_efficientnet_b3),
    BaselineSpec("mobilenetv3", "MobileNetV3", 5.5, "mobilenet_v3_large-8738ca79.pth", _build_mobilenetv3),
    BaselineSpec("vit_b_16", "ViT-B/16", 86.6, "vit_b_16-c867db91.pth", _build_vit_b_16),
    BaselineSpec("swin_tiny", "Swin-Tiny", 28.3, "swin_t-704ceda3.pth", _build_swin_tiny),
)

ALL_BASELINE_SPECS: dict[str, BaselineSpec] = {
    **{s.key: s for s in PAPER_BASELINES_8},
    "efficientnet_b0": BaselineSpec(
        "efficientnet_b0", "EfficientNet-B0", 5.3, "efficientnet_b0_rwightman-7f5810bc.pth", _build_efficientnet_b0
    ),
}


def build_baseline_model(
    key: str,
    num_classes: int,
    pretrained_dir: Path | None = None,
    pretrained: bool = True,
) -> tuple[BaselineSpec, nn.Module]:
    if key not in ALL_BASELINE_SPECS:
        raise ValueError(f"Unknown baseline '{key}'. Valid: {list(ALL_BASELINE_SPECS)}")
    spec = ALL_BASELINE_SPECS[key]
    return spec, spec.builder(num_classes, pretrained_dir, pretrained)
