"""Focal loss, 5-stage cumulative ordinal regression loss, QWK, and OSL metrics."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

FIVE_STAGES = ("healthy", "mild", "moderate", "severe", "critical")


class FocalLoss(nn.Module):
    """Multi-class Focal Loss: -alpha_y * (1 - p_y)^gamma * log(p_y)."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.label_smoothing = float(label_smoothing)
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none", label_smoothing=self.label_smoothing)
        log_pt = F.log_softmax(logits, dim=-1).gather(1, targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp().clamp(0.0, 1.0)
        weight = (1.0 - pt).pow(self.gamma)
        if self.alpha is not None:
            weight = weight * self.alpha.to(logits.device)[targets]
        loss = weight * ce
        if self.reduction == "sum":
            return loss.sum()
        if self.reduction == "none":
            return loss
        return loss.mean()


class CoralOrdinalLoss(nn.Module):
    """Ordinal cumulative-link regression loss over 5 stages (0=Healthy .. 4=Critical).

    Consumes 4 cumulative threshold logits representing P(stage >= k) for k in {1, 2, 3, 4}
    via strictly monotone survival head logits.
    """

    def __init__(self, num_stages: int = 5, mae_weight: float = 0.25) -> None:
        super().__init__()
        self.num_stages = int(num_stages)
        self.mae_weight = float(mae_weight)

    @staticmethod
    def monotone_thresholds(raw_logits: torch.Tensor) -> torch.Tensor:
        """Convert (B, K-1) unconstrained outputs to decreasing cumulative logits l_1 >= l_2 >= ... >= l_{K-1}."""
        # raw[:, 0] is top threshold logit; positive deltas ensure decreasing survival probability
        top = raw_logits[:, :1]
        if raw_logits.size(1) == 1:
            return top
        deltas = F.softplus(raw_logits[:, 1:]) + 1e-4
        rest = top - torch.cumsum(deltas, dim=1)
        return torch.cat([top, rest], dim=1)

    @classmethod
    def cumulative_to_stage_probs(cls, raw_logits: torch.Tensor) -> torch.Tensor:
        """Recover valid 5-stage probabilities summing to 1.0."""
        cum_logits = cls.monotone_thresholds(raw_logits)
        q = torch.sigmoid(cum_logits)  # q_k = P(stage >= k), k=1..4, non-increasing
        p0 = 1.0 - q[:, :1]
        mid = q[:, :-1] - q[:, 1:]
        plast = q[:, -1:]
        probs = torch.cat([p0, mid, plast], dim=1).clamp_min(0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    def forward(self, raw_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Targets in {0, 1, 2, 3, 4}; caller filters valid targets."""
        cum_logits = self.monotone_thresholds(raw_logits)
        thresholds = torch.arange(1, self.num_stages, device=targets.device).unsqueeze(0)
        binary_targets = (targets.unsqueeze(1) >= thresholds).float()
        bce = F.binary_cross_entropy_with_logits(cum_logits, binary_targets, reduction="mean")
        probs = self.cumulative_to_stage_probs(raw_logits)
        stages = torch.arange(self.num_stages, device=targets.device, dtype=probs.dtype).unsqueeze(0)
        expected_stage = (probs * stages).sum(dim=1)
        mae = F.smooth_l1_loss(expected_stage, targets.float(), beta=0.5)
        return bce + self.mae_weight * mae


def compute_classification_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_subset: list[int] | None = None,
) -> dict[str, Any]:
    """Compute Accuracy, Macro Precision, Macro Recall, Macro F1, and optional 39-class Track-1 slice."""
    preds = logits.argmax(dim=-1)
    if class_subset is not None:
        subset_set = torch.tensor(sorted(set(class_subset)), device=targets.device)
        keep = torch.isin(targets, subset_set)
        if not keep.any():
            return {"count": 0, "accuracy": None, "macro_precision": None, "macro_recall": None, "macro_f1": None}
        preds = preds[keep]
        targets = targets[keep]
        # Remap to contiguous subset indices for Track-1 macro metrics
        remap = {c: i for i, c in enumerate(subset_set.tolist())}
        preds_remap = torch.tensor([remap.get(int(p), -1) for p in preds.tolist()], device=targets.device)
        t_remap = torch.tensor([remap[int(t)] for t in targets.tolist()], device=targets.device)
        k = len(subset_set)
        tp = torch.zeros(k, dtype=torch.float64)
        fp = torch.zeros(k, dtype=torch.float64)
        fn = torch.zeros(k, dtype=torch.float64)
        for i in range(k):
            tp[i] = float(((preds_remap == i) & (t_remap == i)).sum())
            fp[i] = float(((preds_remap == i) & (t_remap != i)).sum())
            fn[i] = float(((preds_remap != i) & (t_remap == i)).sum())
        acc = float((preds == targets).float().mean())
    else:
        k = logits.size(-1)
        mat = torch.bincount(targets * k + preds, minlength=k * k).reshape(k, k).double()
        tp = mat.diag()
        fp = mat.sum(0) - tp
        fn = mat.sum(1) - tp
        acc = float(tp.sum() / max(1, targets.numel()))

    support = tp + fn
    active = support > 0
    prec = tp / (tp + fp).clamp_min(1.0)
    rec = tp / support.clamp_min(1.0)
    f1 = 2 * prec * rec / (prec + rec).clamp_min(1e-12)
    return {
        "count": int(targets.numel()),
        "accuracy": acc,
        "macro_precision": float(prec[active].mean()) if active.any() else 0.0,
        "macro_recall": float(rec[active].mean()) if active.any() else 0.0,
        "macro_f1": float(f1[active].mean()) if active.any() else 0.0,
    }


def compute_ordinal_metrics(stage_probs: torch.Tensor, targets: torch.Tensor, num_stages: int = 5) -> dict[str, Any]:
    """Compute MAE, OSL accuracy, and Quadratic Weighted Kappa (QWK) on 5 ordinal severity stages."""
    if targets.numel() == 0:
        return {"count": 0, "mae": None, "osl_exact": None, "osl_within_1": None, "qwk": None}
    stages = torch.arange(num_stages, device=stage_probs.device, dtype=stage_probs.dtype)
    expected = (stage_probs * stages.unsqueeze(0)).sum(dim=1)
    pred_stage = stage_probs.argmax(dim=-1)
    mae = float((expected - targets.float()).abs().mean())
    osl_exact = float((pred_stage == targets).float().mean())
    osl_within_1 = float(((pred_stage - targets).abs() <= 1).float().mean())

    # Quadratic Weighted Kappa (QWK)
    o = torch.zeros((num_stages, num_stages), dtype=torch.float64)
    for t_val, p_val in zip(targets.tolist(), pred_stage.tolist()):
        o[int(t_val), int(p_val)] += 1.0
    n = o.sum()
    hist_t = o.sum(dim=1)
    hist_p = o.sum(dim=0)
    e = torch.outer(hist_t, hist_p) / n.clamp_min(1.0)
    idx = torch.arange(num_stages, dtype=torch.float64)
    w = ((idx.unsqueeze(1) - idx.unsqueeze(0)) ** 2) / ((num_stages - 1) ** 2)
    denom = float((w * e).sum())
    qwk = 1.0 - float((w * o).sum()) / denom if denom > 1e-12 else (1.0 if math.isclose(float((w * o).sum()), 0.0) else 0.0)
    return {
        "count": int(targets.numel()),
        "mae": mae,
        "osl_exact": osl_exact,
        "osl_within_1": osl_within_1,
        "qwk": float(qwk),
    }
