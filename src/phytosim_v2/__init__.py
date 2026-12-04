"""PhytoSim AI v2 — Paper-Aligned & Exceeding Architectures (Separate from v1 active runs)."""

from .cvddm import PaperCVDDM, build_cvddm
from .losses import CoralOrdinalLoss, FocalLoss, compute_classification_metrics, compute_ordinal_metrics
from .augmentations import build_eval_transform, build_train_transform

__all__ = [
    "PaperCVDDM",
    "build_cvddm",
    "FocalLoss",
    "CoralOrdinalLoss",
    "compute_classification_metrics",
    "compute_ordinal_metrics",
    "build_train_transform",
    "build_eval_transform",
]
