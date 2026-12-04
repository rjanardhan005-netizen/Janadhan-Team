"""Versioned inference boundary for self-contained PhytoSim-AI.

Keeps AKM/LLM strictly disabled (`available=False`, `status="unavailable"`).
When `torch` is absent (CPU-only env), all ML adapters remain `Disabled()`.
When `torch` is available, enables non-LLM PaperCVDDM (single lazy singleton),
BayesianMCCE, and ContextMarkovDPSM adapters using local `src/` and `models/`.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Literal, Protocol

from PIL import Image
from pydantic import BaseModel, Field

Component = Literal["CVDDM", "MCCE", "AKM", "DPSM"]
Provider = Literal[
    "disabled",
    "local-python",
    "onnx",
    "pytorch",
    "gguf",
    "http",
    "lm-studio",
    "ollama",
    "openai-compatible",
]


class Config(BaseModel):
    component: Component
    provider: Provider = "disabled"
    model_id: str = Field("", max_length=180)
    version: str = Field("", max_length=64)
    input_format: Literal["json"] = "json"
    output_format: Literal["json", "event-stream"] = "json"
    device: Literal["cpu", "cuda", "external"] = "cpu"
    path: str = Field("", max_length=500)
    endpoint: str = Field("", max_length=500)


class Request(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    component: Component
    inputs: dict


class Result(BaseModel):
    schema_version: Literal["1.0"] = "1.0"
    component: Component
    model_id: str | None = None
    model_version: str | None = None
    available: bool = False
    status: Literal["unavailable", "failed", "complete"] = "unavailable"
    duration_ms: float = 0
    outputs: dict | None = None
    confidence: float | None = Field(None, ge=0, le=1)
    error_code: str | None = "ADAPTER_NOT_INSTALLED"
    provenance: str = "No inference executed"


class Adapter(Protocol):
    def infer(self, request: Request) -> Result: ...


class Disabled:
    def infer(self, request: Request) -> Result:
        return Result(component=request.component)


contracts = {
    "CVDDM": (["image_id"], ["disease", "severity"]),
    "MCCE": (["image_id", "measurements", "observed_mask"], ["hypotheses"]),
    "AKM": (["messages"], ["text", "citations"]),
    "DPSM": (["initial_state", "events", "duration"], ["trajectory", "intervals"]),
}

TORCH_AVAILABLE: bool = importlib.util.find_spec("torch") is not None

APP_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = APP_ROOT / "src"
DEFAULT_CVDDM_CHECKPOINT = APP_ROOT / "models" / "cvddm" / "best.pt"
DEFAULT_RESEARCH_DIR = Path(os.getenv("PHYTOSIM_RESEARCH_DIR", str(APP_ROOT / "research")))
DEFAULT_SAMPLES_DIR = Path(os.getenv("PHYTOSIM_SAMPLES_DIR", str(DEFAULT_RESEARCH_DIR / "samples")))

_cvddm_lock = threading.Lock()
_cvddm_predictor: Any = None


def get_checkpoint_path() -> Path:
    return Path(os.getenv("PHYTOSIM_CVDDM_CHECKPOINT", str(DEFAULT_CVDDM_CHECKPOINT)))


def _ensure_src_on_path() -> None:
    src_str = str(SRC_ROOT)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


def get_cvddm_predictor() -> Any:
    """Return the single lazy-loaded PaperCVDDMPredictor instance."""
    global _cvddm_predictor
    if _cvddm_predictor is not None:
        return _cvddm_predictor
    with _cvddm_lock:
        if _cvddm_predictor is None:
            if not TORCH_AVAILABLE:
                raise RuntimeError("PyTorch is not available in this environment")
            ckpt = get_checkpoint_path()
            if not ckpt.exists():
                raise FileNotFoundError(f"CVDDM checkpoint not found at {ckpt}")
            _ensure_src_on_path()
            from phytosim_v4.cvddm_infer import PaperCVDDMPredictor

            _cvddm_predictor = PaperCVDDMPredictor(checkpoint_path=ckpt)
        return _cvddm_predictor


def run_cvddm_image(pil_image: Image.Image) -> dict[str, Any]:
    """Run PaperCVDDMPredictor on a PIL image using the lazy singleton."""
    predictor = get_cvddm_predictor()
    return predictor.diagnose(pil_image)


def run_mcce_analysis(
    crop: str,
    disease: str,
    disease_logits: Any = None,
    visual_latent: Any = None,
    env_values: dict[str, Any] | None = None,
    region: str = "unknown",
    season: str = "unknown",
    classes: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Run non-LLM Bayesian MCCE cause analysis."""
    _ensure_src_on_path()
    from phytosim_v2.mcce import explain_causes

    return explain_causes(
        crop=crop,
        disease=disease,
        disease_logits=disease_logits,
        visual_latent=visual_latent,
        env=env_values,
        region=region,
        season=season,
        classes=classes,
    )


def run_dpsm_simulation(
    initial_stage_probs: list[float] | tuple[float, ...],
    days: int = 14,
    env_values: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run non-LLM ContextMarkovDPSM disease progression projection."""
    _ensure_src_on_path()
    from phytosim_v2.dpsm import run_dpsm_projection

    return run_dpsm_projection(
        initial_stage_probs=initial_stage_probs,
        days=days,
        env=env_values,
    )


def _severity_to_stage_probs(severity: float) -> list[float]:
    """Convert a scalar [0, 1] severity fraction into a valid 5-stage probability vector."""
    s = max(0.0, min(1.0, float(severity)))
    weights = [0.0, 0.25, 0.5, 0.75, 1.0]
    raw = [max(1e-4, 1.0 - abs(s - w) * 3.0) for w in weights]
    total = sum(raw)
    return [x / total for x in raw]


class PaperCVDDMAdapter:
    def infer(self, request: Request) -> Result:
        t0 = time.perf_counter()
        image_path = request.inputs.get("_image_path") or request.inputs.get("image_path")
        if not image_path or not Path(image_path).exists():
            return Result(
                component="CVDDM",
                model_id="PaperCVDDM",
                model_version="1.0",
                available=True,
                status="failed",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error_code="IMAGE_NOT_FOUND",
                provenance="Scan image file not found on disk",
            )
        try:
            with Image.open(image_path) as im:
                out = run_cvddm_image(im)
        except Exception as exc:
            return Result(
                component="CVDDM",
                model_id="PaperCVDDM",
                model_version="1.0",
                available=True,
                status="failed",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error_code="INFERENCE_ERROR",
                provenance=str(exc)[:300],
            )
        return Result(
            component="CVDDM",
            model_id="PaperCVDDM",
            model_version="1.0",
            available=True,
            status="complete",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            confidence=float(out["confidence"]),
            error_code=None,
            provenance="PaperCVDDMPredictor (non-LLM vision + CORAL 5-stage severity)",
            outputs={
                "disease": out["disease"],
                "severity": float(out["severity_fraction"]) if out.get("severity_reliable") else None,
                "severity_reliable": bool(out.get("severity_reliable")),
                "severity_note": out.get("severity_note"),
                "severity_source": out.get("severity_source"),
                "crop": out["crop"],
                "confidence": float(out["confidence"]),
                "top2_margin": float(out["top2_margin"]),
                "abstained": bool(out["abstained"]),
                "uncertainty_reason": out.get("uncertainty_reason"),
                "severity_stage": out["severity_stage"],
                "severity_grade": str(out["severity_grade"]),
                "severity_stage_probs": [float(x) for x in out["severity_stage_probs"]],
                "top3": out["top3"],
            },
        )


class MCCEAdapter:
    def infer(self, request: Request) -> Result:
        t0 = time.perf_counter()
        measurements = request.inputs.get("measurements") or {}
        observed_mask = request.inputs.get("observed_mask") or {}
        env_values = {
            k: v
            for k, v in measurements.items()
            if observed_mask.get(k) and v is not None
        }
        crop = request.inputs.get("crop") or "unknown"
        disease = request.inputs.get("disease") or "unknown"
        region = request.inputs.get("region") or "unknown"
        season = request.inputs.get("season") or "unknown"
        try:
            out = run_mcce_analysis(
                crop=crop,
                disease=disease,
                env_values=env_values,
                region=region,
                season=season,
            )
        except Exception as exc:
            return Result(
                component="MCCE",
                model_id="BayesianMCCE",
                model_version="2.0",
                available=True,
                status="failed",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error_code="MCCE_ERROR",
                provenance=str(exc)[:300],
            )
        return Result(
            component="MCCE",
            model_id="BayesianMCCE",
            model_version="2.0",
            available=True,
            status="complete",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error_code=None,
            provenance="BayesianMCCE (non-LLM probable cause analysis)",
            outputs={
                "hypotheses": [f["cause"] for f in out["top_factors"]],
                "causal_posteriors": out["causal_posteriors"],
                "top_factors": out["top_factors"],
                "contributing_factors": out["contributing_factors"],
                "missing_features": out["missing_features"],
                "uncertainty_entropy": out["uncertainty_entropy"],
                "environmental_risk": out["environmental_risk"],
                "explanation": out["explanation"],
                "disclaimer": out["disclaimer"],
            },
        )


class DPSMAdapter:
    def infer(self, request: Request) -> Result:
        t0 = time.perf_counter()
        days = int(request.inputs.get("duration", 14))
        probs = request.inputs.get("initial_stage_probs")
        if not probs:
            init_state = request.inputs.get("initial_state") or {}
            probs = _severity_to_stage_probs(float(init_state["severity"]))
        env = request.inputs.get("env")
        clean_env = (
            {k: float(v) for k, v in env.items() if v is not None}
            if isinstance(env, dict)
            else None
        )
        try:
            out = run_dpsm_simulation(
                initial_stage_probs=probs,
                days=days,
                env_values=clean_env or None,
            )
            untreated = out["scenarios"]["no_intervention"]
            traj = [float(x) for x in untreated["expected_severity_fraction"]]
            bands = untreated["uncertainty_bands"]
            intervals = [
                (float(lo), float(hi))
                for lo, hi in zip(bands["lower_95"], bands["upper_95"])
            ]
        except Exception as exc:
            return Result(
                component="DPSM",
                model_id="ContextMarkovDPSM",
                model_version="2.0",
                available=True,
                status="failed",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error_code="DPSM_ERROR",
                provenance=str(exc)[:300],
            )
        return Result(
            component="DPSM",
            model_id="ContextMarkovDPSM",
            model_version="2.0",
            available=True,
            status="complete",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error_code=None,
            provenance="ContextMarkovDPSM (non-LLM Markov progression)",
            outputs={
                "trajectory": traj,
                "intervals": intervals,
                "scenarios": out["scenarios"],
                "scenario_comparisons": out["scenario_comparisons"],
                "persistence_baseline": out["persistence_baseline"],
                "limitations_disclaimer": out["limitations_disclaimer"],
            },
        )


class AKMAdapter:
    def infer(self, request: Request) -> Result:
        t0 = time.perf_counter()
        from backend.akm_engine import generate_answer, is_llm_enabled

        if not is_llm_enabled():
            return Result(component="AKM")
        msgs = request.inputs.get("messages") or []
        query = ""
        history: list[dict[str, str]] = []
        for m in msgs:
            if isinstance(m, dict) and m.get("role") in ("user", "assistant"):
                history.append({"role": m["role"], "content": str(m.get("content", ""))})
                if m["role"] == "user":
                    query = str(m.get("content", ""))
        if not query:
            query = str(request.inputs.get("query") or "")
        diag_ctx = request.inputs.get("diagnosis_context")
        res = generate_answer(query, diagnosis_context=diag_ctx, history=history[:-1])
        return Result(
            component="AKM",
            model_id=res.get("model"),
            model_version="1.0",
            available=True,
            status="complete",
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            error_code=None,
            provenance=res.get("mode") or "Hybrid KG + Local SLM",
            outputs={
                "text": res["answer"],
                "citations": [
                    f"[{c['id']}] {c['title']} ({c['url']})" if c.get("url") else f"[{c['id']}] {c['title']}"
                    for c in res["citations"]
                ],
            },
        )


if TORCH_AVAILABLE:
    registry: dict[str, Adapter] = {
        "CVDDM": PaperCVDDMAdapter(),
        "MCCE": MCCEAdapter(),
        "AKM": AKMAdapter(),
        "DPSM": DPSMAdapter(),
    }
else:
    registry = {k: Disabled() for k in ("CVDDM", "MCCE", "AKM", "DPSM")}


def engine_status() -> dict[str, Any]:
    """Return real runtime availability of each pipeline module."""
    ckpt = get_checkpoint_path()
    ckpt_exists = ckpt.exists()
    mcce_exists = (SRC_ROOT / "phytosim_v2" / "mcce.py").exists()
    dpsm_exists = (SRC_ROOT / "phytosim_v2" / "dpsm.py").exists()
    cvddm_ok = TORCH_AVAILABLE and ckpt_exists and (SRC_ROOT / "phytosim_v4" / "cvddm_infer.py").exists()
    mcce_ok = TORCH_AVAILABLE and mcce_exists
    dpsm_ok = TORCH_AVAILABLE and dpsm_exists

    if not TORCH_AVAILABLE:
        cv_reason = "PyTorch runtime not installed (CPU-only mode)"
        mc_reason = "PyTorch runtime not installed (CPU-only mode)"
        dp_reason = "PyTorch runtime not installed (CPU-only mode)"
    else:
        cv_reason = "Ready" if cvddm_ok else f"Checkpoint missing: {ckpt.name}"
        mc_reason = "Ready" if mcce_ok else "MCCE module missing in src/"
        dp_reason = "Ready" if dpsm_ok else "DPSM module missing in src/"

    from backend.akm_engine import get_akm_status
    akm_st = get_akm_status()
    return {
        "cvddm": {
            "available": cvddm_ok,
            "status": "ready" if cvddm_ok else "unavailable",
            "model": "PaperCVDDM" if cvddm_ok else None,
            "checkpoint_present": ckpt_exists,
            "trained_classes": 108,
            "reason": cv_reason,
        },
        "mcce": {
            "available": mcce_ok,
            "status": "ready" if mcce_ok else "unavailable",
            "model": "BayesianMCCE" if mcce_ok else None,
            "reason": mc_reason,
        },
        "dpsm": {
            "available": dpsm_ok,
            "status": "ready" if dpsm_ok else "unavailable",
            "model": "ContextMarkovDPSM" if dpsm_ok else None,
            "reason": dp_reason,
        },
        "treatment": {
            "available": True,
            "status": "ready",
            "model": "DeterministicCatalogRetrieval",
            "catalog_pairs": 114,
            "reason": "Ready",
        },
        "env": {
            "available": True,
            "status": "ready",
            "model": "ValidatedEnvVector",
            "reason": "Ready",
        },
        "akm": akm_st,
    }
