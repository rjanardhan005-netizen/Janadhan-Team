"""Complete Hybrid Depthwise-Separable CNN + Transformer Encoder CVDDM (5 severity stages)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import (
    EfficientNet_B0_Weights,
    EfficientNet_B3_Weights,
    efficientnet_b0,
    efficientnet_b3,
)

from .losses import CoralOrdinalLoss


class TransformerEncoderBlock(nn.Module):
    """Pre-Norm Multi-Head Self-Attention + 4x FFN block for 2D visual spatial tokens."""

    def __init__(self, width: int, heads: int, ffn_mult: int = 4, dropout: float = 0.30) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(embed_dim=width, num_heads=heads, dropout=dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, width * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * ffn_mult, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(attn_out)
        return x + self.ffn(self.norm2(x))


class PaperCVDDM(nn.Module):
    """Hybrid Depthwise-Separable CNN + Transformer Encoder with joint disease and 5-stage ordinal severity heads."""

    def __init__(
        self,
        num_classes: int,
        backbone: str = "efficientnet_b3",
        pretrained: bool = True,
        pretrained_weights_path: str | Path | None = None,
        trans_dim: int = 512,
        trans_layers: int = 6,
        trans_heads: int = 8,
        ffn_mult: int = 4,
        dropout: float = 0.30,
        spatial_tokens: int = 49,
        severity_stages: int = 5,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.backbone_name = backbone
        self.severity_stages = int(severity_stages)

        if backbone == "efficientnet_b3":
            cnn = efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT if (pretrained and not pretrained_weights_path) else None)
            cnn_channels = 1536
        elif backbone == "efficientnet_b0":
            cnn = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if (pretrained and not pretrained_weights_path) else None)
            cnn_channels = 1280
        else:
            raise ValueError(f"Unsupported depthwise-separable CNN backbone: {backbone}")

        if pretrained_weights_path:
            state = torch.load(pretrained_weights_path, map_location="cpu", weights_only=True)
            cnn.load_state_dict(state, strict=False)

        self.cnn_features = cnn.features
        self.cnn_channels = cnn_channels
        self.trans_dim = int(trans_dim)

        # Patch projection from spatial CNN feature maps (B, C, 7, 7) -> (B, 49, trans_dim)
        self.patch_proj = nn.Sequential(
            nn.Conv2d(cnn_channels, trans_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(trans_dim),
            nn.SiLU(),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, trans_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, spatial_tokens + 1, trans_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.transformer = nn.ModuleList([
            TransformerEncoderBlock(trans_dim, trans_heads, ffn_mult=ffn_mult, dropout=dropout)
            for _ in range(trans_layers)
        ])
        self.trans_norm = nn.LayerNorm(trans_dim)

        # Fuse global average CNN features + Transformer CLS + Transformer mean spatial tokens
        fused_in = cnn_channels + 2 * trans_dim
        self.fusion_proj = nn.Sequential(
            nn.Linear(fused_in, trans_dim),
            nn.LayerNorm(trans_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.disease_head = nn.Linear(trans_dim, num_classes)
        self.severity_head = nn.Linear(trans_dim, severity_stages - 1)  # 4 cumulative ordinal logits

    def extract_features(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (latent_visual_embedding [B, trans_dim], disease_logits [B, K])."""
        fmap = self.cnn_features(images)  # (B, C, H, W)
        cnn_gap = F.adaptive_avg_pool2d(fmap, 1).flatten(1)
        if fmap.shape[-2:] != (7, 7):
            fmap = F.adaptive_avg_pool2d(fmap, (7, 7))
        tokens = self.patch_proj(fmap).flatten(2).transpose(1, 2)  # (B, 49, D)
        cls = self.cls_token.expand(tokens.size(0), -1, -1)
        x = torch.cat([cls, tokens], dim=1) + self.pos_embed[:, : tokens.size(1) + 1]
        for blk in self.transformer:
            x = blk(x)
        x = self.trans_norm(x)
        cls_out = x[:, 0]
        mean_out = x[:, 1:].mean(dim=1)
        latent = self.fusion_proj(torch.cat([cnn_gap, cls_out, mean_out], dim=-1))
        return latent, self.disease_head(latent)

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        latent, disease_logits = self.extract_features(images)
        raw_sev_logits = self.severity_head(latent)
        severity_probs = CoralOrdinalLoss.cumulative_to_stage_probs(raw_sev_logits)
        return {
            "latent": latent,
            "disease_logits": disease_logits,
            "severity_cum_logits": raw_sev_logits,
            "severity_probs": severity_probs,
        }


def build_cvddm(num_classes: int, cfg: dict[str, Any]) -> PaperCVDDM:
    """Construct PaperCVDDM from config dictionary."""
    return PaperCVDDM(
        num_classes=num_classes,
        backbone=cfg.get("cvddm_backbone", "efficientnet_b3"),
        pretrained=bool(cfg.get("cvddm_pretrained", True)),
        pretrained_weights_path=cfg.get("cvddm_weights_path"),
        trans_dim=int(cfg.get("cvddm_trans_dim", 512)),
        trans_layers=int(cfg.get("cvddm_trans_layers", 6)),
        trans_heads=int(cfg.get("cvddm_trans_heads", 8)),
        ffn_mult=int(cfg.get("cvddm_ffn_mult", 4)),
        dropout=float(cfg.get("dropout", 0.30)),
        severity_stages=int(cfg.get("severity_stages", 5)),
    )
