"""Optional, validation-selected CORAL sidecar. Never modifies the base model."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import torch
from torch.nn.functional import linear

from phytosim_v2.losses import CoralOrdinalLoss

BASE_SHA = "08f88cc1219959bf2465fc4d41e8e420b46dd0ee3c74423bf32d02db6dbc3ea4"
HEAD_SHA = "da5559a3bcf7c41594ea954b6c9cda1121a3232a19ce32d17ac12d6c7ffde565"
MAP_SHA = "2063f1f500633d041a4227dccf348bb373f195dcd59a5ad4d88f4169e4dff798"


class SeveritySidecar:
    """Return five stage probabilities only for confident in-scope predictions."""

    def __init__(self, checkpoint_path: str | Path, classes) -> None:
        base = Path(checkpoint_path)
        encoded = json.dumps(classes, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != MAP_SHA:
            raise ValueError("Incompatible disease class order")
        with base.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != BASE_SHA:
                raise ValueError("Incompatible CVDDM checkpoint")
        data = base.with_name("severity_experimental.pt").read_bytes()
        if hashlib.sha256(data).hexdigest() != HEAD_SHA:
            raise ValueError("Unverified experimental severity head")
        packet = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        self.scope = tuple(packet["scope_indices"])
        self.confidence = packet["confidence"]
        if packet["checkpoint"] != BASE_SHA or [tuple(classes[i]) for i in self.scope] != packet["scope"]:
            raise ValueError("Experimental severity scope mismatch")
        self.weight = packet["state_dict"]["weight"]
        self.bias = packet["state_dict"]["bias"]

    @torch.inference_mode()
    def predict(self, latent: torch.Tensor, disease_logits: torch.Tensor) -> torch.Tensor | None:
        if latent.shape != (1, 512) or disease_logits.shape != (1, 108):
            raise ValueError("Expected one CVDDM latent and one disease logit vector")
        if not (torch.isfinite(latent).all() and torch.isfinite(disease_logits).all()):
            return None
        score, index = disease_logits.float().softmax(1).max(1)
        if int(index) not in self.scope or float(score) < self.confidence:
            return None
        # Keep the head in FP32 even when the parent model uses mixed precision.
        with torch.autocast(latent.device.type, enabled=False):
            raw = linear(latent.float(), self.weight.to(latent.device), self.bias.to(latent.device))
            probs = CoralOrdinalLoss.cumulative_to_stage_probs(raw)
        return probs if torch.isfinite(probs).all() else None
