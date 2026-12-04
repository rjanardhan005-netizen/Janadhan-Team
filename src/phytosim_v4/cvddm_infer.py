"""Verified local inference wrapper for trained PaperCVDDM (108-class + 5-stage CORAL severity) checkpoints."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from phytosim_v2.augmentations import build_eval_transform  # noqa: E402
from phytosim_v2.cvddm import build_cvddm  # noqa: E402
from phytosim_v2.dpsm import SEVERITY_STATES  # noqa: E402


class PaperCVDDMPredictor:
    """Loads a strictly verified, trained PaperCVDDM checkpoint (never random weights)."""

    def __init__(self, checkpoint_path: str | Path, device: str | None = None) -> None:
        ckpt_p = Path(checkpoint_path)
        if not ckpt_p.exists():
            raise FileNotFoundError(f"CVDDM checkpoint not found: {ckpt_p}")
        state = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or "model" not in state or "classes" not in state or "config" not in state:
            raise ValueError(f"Checkpoint {ckpt_p} is not a valid PaperCVDDM trained checkpoint.")
        if bool(state.get("synthetic_test", False)):
            raise ValueError(f"Refusing synthetic_test checkpoint: {ckpt_p}")

        self.checkpoint_path = ckpt_p
        self.classes: list[tuple[str, str]] = [tuple(c) for c in state["classes"]]
        self.crops: list[str] = sorted({c[0] for c in self.classes})
        self.cfg: dict[str, Any] = dict(state["config"])
        self.epoch = int(state.get("epoch", -1))
        self.best_loss = state.get("best_loss")
        self.stage = f"paper_cvddm (ep {self.epoch + 1})"
        self.synthetic_test = False

        # Ensure pretrained weights download is never triggered during local inference
        inf_cfg = dict(self.cfg)
        inf_cfg["cvddm_pretrained"] = False
        inf_cfg.pop("cvddm_weights_path", None)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = build_cvddm(len(self.classes), inf_cfg)
        self.model.load_state_dict(state["model"], strict=True)
        self.model.to(self.device).eval()
        self.sidecar = None
        self.severity_source = "original"
        if os.getenv("PHYTOSIM_SEVERITY_HEAD", "experimental") == "experimental":
            from phytosim_v4.severity_sidecar import SeveritySidecar
            try:
                self.sidecar = SeveritySidecar(ckpt_p, self.classes)
            except (ValueError, OSError):
                self.severity_source = "original_fallback"
        self.transform = build_eval_transform(int(inf_cfg.get("vision_size", 224)))

    @torch.inference_mode()
    def diagnose(self, pil_image: Image.Image, env: dict[str, float] | None = None) -> dict[str, Any]:
        if not isinstance(pil_image, Image.Image):
            raise TypeError(f"Expected PIL.Image.Image, got {type(pil_image).__name__}")
        width, height = pil_image.size
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions: {width}x{height}")
        try:
            pil_image.load()
            rgb_image = pil_image.convert("RGB")
        except Exception as exc:
            raise ValueError(f"Corrupt or unsupported image (mode={pil_image.mode}, size={pil_image.size}): {exc}") from exc

        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)
        out = self.model(tensor)
        probs = torch.softmax(out["disease_logits"], dim=-1)[0]
        top_probs, top_idxs = torch.topk(probs, k=min(3, len(self.classes)))
        best_i = int(top_idxs[0])
        crop, disease = self.classes[best_i]
        conf = float(top_probs[0])
        second = float(top_probs[1]) if len(top_probs) > 1 else 0.0
        margin = round(conf - second, 4)

        candidate = self.sidecar.predict(out["latent"], out["disease_logits"]) if self.sidecar else None
        source = "experimental_coral" if candidate is not None else self.severity_source
        distribution = out["severity_probs"] if candidate is None else candidate
        sev_probs = distribution[0].detach().cpu().tolist()
        sev_stage = int(torch.argmax(distribution[0]))
        sev_label = SEVERITY_STATES[sev_stage] if sev_stage < len(SEVERITY_STATES) else str(sev_stage)
        sev_fraction = round(sum(i * p for i, p in enumerate(sev_probs)) / 4.0, 4)
        abstained = bool(conf < 0.45 or margin < 0.08)
        # Graded disease data are source-specific. No automatic conversion to lesion area.
        severity_reliable = not abstained and disease == "healthy" and sev_stage == 0
        severity_note = None if severity_reliable else (
            "Severity withheld. The image classification is uncertain or the raw ordinal "
            "grade is unverified for this specimen. Obtain a separate field assessment."
        )

        return {
            "crop": crop,
            "disease": disease,
            "confidence": round(conf, 4),
            "top2_margin": margin,
            "abstained": abstained,
            "uncertainty_reason": "Low top-1 confidence or small top-2 probability margin; request clearer leaf photo" if abstained else None,
            "top3": [
                {"crop": self.classes[int(i)][0], "disease": self.classes[int(i)][1], "probability": round(float(p), 4)}
                for p, i in zip(top_probs, top_idxs)
            ],
            "severity_source": source,
            "severity_level": sev_stage,
            "severity_stage": f"{sev_stage}/4 ({sev_label})",
            "severity_grade": sev_label,
            "severity_fraction": sev_fraction,
            "severity_stage_probs": [round(float(p), 4) for p in sev_probs],
            "severity_reliable": severity_reliable,
            "severity_note": severity_note,
            "latent": out["latent"].detach().cpu(),
            "disease_logits": out["disease_logits"].detach().cpu(),
            "used_environment": False,
            "checkpoint": str(self.checkpoint_path),
            "note": "Visual CVDDM screening estimate (not a confirmed laboratory diagnosis).",
        }
