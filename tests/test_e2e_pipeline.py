"""Independent E2E pipeline tests for self-contained PhytoSim-AI.

Covers:
- /api/health per-module status & strict non-LLM / AKM-disabled guarantees
- /api/catalog 108 vision vs 114 catalog coverage reconciliation
- /api/gateway/* endpoints (CVDDM, MCCE, DPSM, AKM-disabled)
- /api/pipeline/diagnose across all 13 crops (healthy + diseased) using self-contained research/samples/
- /api/history persistence & report export
- Missing, partial, full, and invalid environmental inputs
- Corrupt / non-image / empty / missing-scan_id error handling
"""
from __future__ import annotations

import importlib.util
import json
import os
import tempfile
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
APP_ROOT = Path(__file__).resolve().parents[1]
SAMPLES_DIR = APP_ROOT / "research" / "samples"
CHECKPOINT_PATH = APP_ROOT / "models" / "cvddm" / "best.pt"

EXPECTED_13_CROPS = [
    "apple",
    "chilli",
    "corn",
    "cotton",
    "grape",
    "groundnut",
    "orange",
    "peach",
    "potato",
    "rice",
    "soybean",
    "strawberry",
    "tomato",
]


def _load_self_contained_samples() -> dict[str, dict[str, Path]]:
    """Load healthy and diseased image paths per crop from research/samples/."""
    out: dict[str, dict[str, Path]] = {}
    for crop in EXPECTED_13_CROPS:
        crop_dir = SAMPLES_DIR / crop
        if not crop_dir.is_dir():
            continue
        healthy = sorted(crop_dir.glob("healthy_*.jpg"))
        diseased = sorted(crop_dir.glob("diseased_*.jpg"))
        entry: dict[str, Path] = {}
        if healthy:
            entry["healthy"] = healthy[0]
        if diseased:
            entry["diseased"] = diseased[0]
        if entry:
            out[crop] = entry
    return out


@pytest.fixture(scope="module")
def authed_client():
    """Spin up an isolated TestClient with its own temporary SQLite DB."""
    tmp = tempfile.TemporaryDirectory(prefix="phytosim_qa_")
    os.environ["PHYTO_DATA"] = tmp.name
    from backend.main import app

    with TestClient(app) as client:
        reg = client.post(
            "/api/auth/register",
            json={
                "name": "QA Auditor",
                "email": f"qa-auditor-{uuid.uuid4().hex[:8]}@example.org",
                "password": "Valid-QA-Password-123",
            },
        )
        assert reg.status_code == 200
        assert "phyto" in client.cookies
        yield client
    tmp.cleanup()


def test_health_catalog_and_non_llm_status(authed_client: TestClient):
    res = authed_client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["service"] == "phytosim-fieldwork"
    assert body["status"] == "ready"
    from backend.akm_engine import is_llm_enabled
    llm_on = is_llm_enabled()
    assert body["llm"] == ("enabled" if llm_on else "disabled")
    assert body["akm_available"] is llm_on

    modules = body.get("modules") or body.get("engines") or {}
    assert "akm" in modules
    assert modules["akm"]["available"] is llm_on

    if TORCH_AVAILABLE and CHECKPOINT_PATH.is_file():
        assert body["inference"] == "enabled"
        assert modules["cvddm"]["available"] is True
    else:
        assert body["inference"] == "disabled"

    cat_res = authed_client.get("/api/catalog")
    assert cat_res.status_code == 200
    cat = cat_res.json()
    assert len(cat["crops"]) == 13
    assert "coverage" in cat


def test_gateway_akm_mode_and_disable_switch(authed_client: TestClient, monkeypatch):
    from backend.akm_engine import is_llm_enabled
    llm_on = is_llm_enabled()
    r_akm = authed_client.post(
        "/api/gateway",
        json={"component": "AKM", "inputs": {"messages": [{"role": "user", "content": "How to manage apple scab?"}]}},
    )
    assert r_akm.status_code == 200
    akm_body = r_akm.json()
    assert akm_body["available"] is llm_on
    assert akm_body["status"] == ("complete" if llm_on else "unavailable")

    monkeypatch.setenv("PHYTOSIM_DISABLE_LLM", "1")
    r_off = authed_client.post(
        "/api/gateway",
        json={"component": "AKM", "inputs": {"messages": [{"role": "user", "content": "Prescribe fungicide"}]}},
    )
    assert r_off.status_code == 200
    assert r_off.json()["available"] is False
    assert r_off.json()["status"] == "unavailable"


@pytest.mark.skipif(
    not (TORCH_AVAILABLE and CHECKPOINT_PATH.is_file()),
    reason="Requires PyTorch runtime and models/cvddm/best.pt",
)
def test_gateway_mcce_and_dpsm(authed_client: TestClient):
    samples = _load_self_contained_samples()
    apple_path = samples["apple"]["diseased"]
    with apple_path.open("rb") as f:
        r_pipe = authed_client.post(
            "/api/pipeline/diagnose",
            files={"file": (apple_path.name, f, "image/jpeg")},
        )
    assert r_pipe.status_code == 200
    scan_id = r_pipe.json()["scan_id"]

    r_mcce = authed_client.post(
        "/api/gateway",
        json={
            "component": "MCCE",
            "inputs": {
                "image_id": scan_id,
                "measurements": {"temperature_c": 22.0, "humidity_pct": 85.0, "pH": None},
                "observed_mask": {"temperature_c": True, "humidity_pct": True, "pH": False},
                "crop": "apple",
                "disease": "apple_scab",
            },
        },
    )
    assert r_mcce.status_code == 200
    mcce_body = r_mcce.json()
    assert mcce_body["available"] is True
    assert mcce_body["status"] == "complete"

    r_dpsm = authed_client.post(
        "/api/gateway",
        json={
            "component": "DPSM",
            "inputs": {
                "initial_state": {"severity": 0.25},
                "events": [],
                "duration": 14,
            },
        },
    )
    assert r_dpsm.status_code == 200
    dpsm_body = r_dpsm.json()
    assert dpsm_body["available"] is True
    assert dpsm_body["status"] == "complete"


@pytest.mark.skipif(
    not (TORCH_AVAILABLE and CHECKPOINT_PATH.is_file()),
    reason="Requires PyTorch runtime and models/cvddm/best.pt",
)
def test_all_13_crops_self_contained_samples(authed_client: TestClient):
    samples = _load_self_contained_samples()
    assert set(samples.keys()) == set(EXPECTED_13_CROPS)

    for crop in EXPECTED_13_CROPS:
        diseased_path = samples[crop]["diseased"]
        with diseased_path.open("rb") as img_f:
            res = authed_client.post(
                "/api/pipeline/diagnose",
                files={"file": (diseased_path.name, img_f, "image/jpeg")},
                data={"days": "14"},
            )
        assert res.status_code == 200, f"Crop {crop} failed: {res.text}"
        data = res.json()

        assert data["llm_used"] is False
        assert data["akm"]["available"] is False
        assert data["akm"]["status"] == "unavailable"

        v = data["vision"]
        assert v["crop"] == crop, f"Expected {crop}, got {v['crop']} for {diseased_path.name}"
        assert 0.0 <= v["confidence"] <= 1.0
        assert 0 <= v["severity_level"] <= 4
        assert v["severity_stage"].startswith(f"{v['severity_level']}/4")
        assert "severity_reliable" in v and "severity_note" in v
        if v["disease"] != "healthy" and v["severity_level"] == 0:
            assert v["severity_reliable"] is False
            assert v["severity_note"]
        assert 0.0 <= v["severity_fraction"] <= 1.0
        assert len(v["severity_stage_probs"]) == 5
        assert abs(sum(v["severity_stage_probs"]) - 1.0) < 5e-4

        assert data["environment"]["provenance"]["fabricated"] is False
        assert len(data["environment"]["missing_fields"]) == 8

        dp = data["treatment"]["dosage_policy"]
        assert dp["dosages_generated"] is False
        assert dp["efficacy_fabricated"] is False
        assert dp["llm_used"] is False

        dpsm = data["dpsm"]
        assert data["mcce"]["severity_used"] is False
        assert data["image"]["severity_reliable"] == v["severity_reliable"]
        if not v["severity_reliable"]:
            assert dpsm["status"] == "withheld" and not dpsm["scenarios"]
            assert dpsm["initial_expected_severity"] is None
            assert data["image"]["severity"] == "Unverified"
            continue
        assert len(dpsm["scenarios"]) == 5
        for sc in dpsm["scenarios"].values():
            assert all(0.0 <= val <= 1.0 for val in sc["expected_severity_fraction"])
        assert "persistence_baseline" in dpsm
        assert dpsm["recommended_mode"] == "persistence_fallback"
        assert dpsm["fallback_used"] is True
        assert "persistence_fallback" in dpsm
        assert dpsm["limitations_disclaimer"]


@pytest.mark.skipif(
    not (TORCH_AVAILABLE and CHECKPOINT_PATH.is_file()),
    reason="Requires PyTorch runtime and models/cvddm/best.pt",
)
def test_healthy_vs_diseased_citations_and_history_export(authed_client: TestClient):
    samples = _load_self_contained_samples()
    healthy_path = samples["apple"]["healthy"]
    diseased_path = samples["tomato"]["diseased"]

    with healthy_path.open("rb") as f:
        r_h = authed_client.post(
            "/api/pipeline/diagnose",
            files={"file": (healthy_path.name, f, "image/jpeg")},
        )
    assert r_h.status_code == 200
    dh = r_h.json()
    assert dh["vision"]["disease"] == "healthy"
    assert dh["treatment"]["is_healthy"] is True
    assert dh["treatment"]["management"]["treatment_options"] == []

    with diseased_path.open("rb") as f:
        r_d = authed_client.post(
            "/api/pipeline/diagnose",
            files={"file": (diseased_path.name, f, "image/jpeg")},
            data={
                "env": json.dumps(
                    {
                        "temperature_c": 24.5,
                        "humidity_pct": 88.0,
                        "rainfall_mm_24h": 12.0,
                        "region": "temperate",
                        "season": "monsoon",
                    }
                )
            },
        )
    assert r_d.status_code == 200
    dd = r_d.json()
    assert dd["vision"]["disease"] != "healthy"
    assert dd["treatment"]["is_healthy"] is False
    assert len(dd["treatment"]["citations"]) >= 1
    assert dd["environment"]["observed_mask"]["temperature_c"] is True
    assert dd["environment"]["observed_mask"]["ph"] is False
    assert "ph" in dd["environment"]["missing_fields"]
    assert "ph" in dd["mcce"]["missing_features"]
    assert len(dd["mcce"]["causal_posteriors"]) == 7
    assert abs(sum(dd["mcce"]["causal_posteriors"].values()) - 1.0) < 1e-4

    assert dd["dpsm"]["status"] == "withheld"
    assert dd["treatment"]["severity_stage"] is None
    for url, key in [("/api/history","items"),("/api/export/risk_assessments/json","records")]:
        response = authed_client.get(url)
        assert response.status_code == 200
        payload = next(r["payload"] for r in response.json()[key] if r["id"] == dd["diagnosis_record_id"])
        assert payload["vision"]["severity_reliable"] is False
        assert payload["mcce"]["severity_used"] is False
        assert payload["dpsm"]["status"] == "withheld"
        assert payload["dpsm"]["initial_expected_severity"] is None

    # History persistence check
    r_hist = authed_client.get("/api/history")
    assert r_hist.status_code == 200
    hist = r_hist.json()
    assert len(hist.get("items", hist if isinstance(hist, list) else [])) >= 1


@pytest.mark.skipif(
    not (TORCH_AVAILABLE and CHECKPOINT_PATH.is_file()),
    reason="Requires PyTorch runtime and models/cvddm/best.pt",
)
def test_invalid_inputs_and_scan_id_reuse(authed_client: TestClient):
    r_bad = authed_client.post(
        "/api/pipeline/diagnose",
        files={"file": ("corrupt.jpg", b"not-an-image-bytes", "image/jpeg")},
    )
    assert r_bad.status_code in (400, 415, 422)

    r_empty = authed_client.post(
        "/api/pipeline/diagnose",
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert r_empty.status_code in (400, 422)

    samples = _load_self_contained_samples()
    tomato_path = samples["tomato"]["diseased"]
    with tomato_path.open("rb") as f:
        r_env = authed_client.post(
            "/api/pipeline/diagnose",
            files={"file": (tomato_path.name, f, "image/jpeg")},
            data={"env": json.dumps({"humidity_pct": 150.0})},
        )
    assert r_env.status_code == 422

    r_missing = authed_client.post(
        "/api/pipeline/diagnose",
        json={"scan_id": "nonexistent-scan-id-999"},
    )
    assert r_missing.status_code == 404

    with tomato_path.open("rb") as f:
        r_ok = authed_client.post(
            "/api/pipeline/diagnose",
            files={"file": (tomato_path.name, f, "image/jpeg")},
        )
    assert r_ok.status_code == 200
    scan_id = r_ok.json()["scan_id"]
    r_reuse = authed_client.post(
        "/api/pipeline/diagnose",
        json={"scan_id": scan_id, "days": 7},
    )
    assert r_reuse.status_code == 200
    assert r_reuse.json()["dpsm"]["days"] == 7
