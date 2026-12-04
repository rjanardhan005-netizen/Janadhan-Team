"""Tests for the non-LLM verified treatment & prevention engine."""

from __future__ import annotations

import json
import re
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.db import crops, diseases, docs, meta
from backend.treatment import recommend_management

REFERENCES_PATH = Path(__file__).resolve().parents[1] / "resources" / "references.json"
DOSAGE_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg/l|g/l|ml/l|kg/ha|g/ha|l/ha|lb/acre|oz/gal|ppm|%?\s*w/v)\b",
    re.IGNORECASE,
)


def _load_refs() -> list[dict]:
    return json.loads(REFERENCES_PATH.read_text(encoding="utf-8"))


def test_diseased_crop_retrieves_verified_citations_and_urls():
    refs = _load_refs()
    expected_urls = {
        r["url"] for r in refs if r["crop"] == "rice" and r["disease"] == "bacterial_blight"
    }
    assert expected_urls

    result = recommend_management("rice", "bacterial_blight", severity_stage=2)

    assert result["status"] == "verified"
    assert result["is_healthy"] is False
    assert result["severity_stage"] == 2
    assert result["severity_label"] == "moderate"
    assert result["verification"]["verified_exact_match"] is True
    assert result["verification"]["exact_record_count"] >= 1
    assert {c["url"] for c in result["citations"]} == expected_urls
    assert result["dosage_policy"]["dosages_generated"] is False
    assert result["dosage_policy"]["llm_used"] is False


def test_disease_normalization_handles_class_prefix_and_spaces():
    res = recommend_management("Tomato", "tomato___Late Blight", severity_stage="stage_3")
    assert res["crop"] == "tomato"
    assert res["disease"] == "late_blight"
    assert res["severity_stage"] == 3
    assert res["severity_label"] == "severe"
    assert res["status"] == "verified"
    assert res["verification"]["verified_exact_match"] is True


def test_healthy_plant_recommends_no_curative_treatment():
    res = recommend_management("tomato", "healthy", severity_stage=0)

    assert res["is_healthy"] is True
    assert res["status"] == "healthy"
    assert res["management"]["treatment_options"] == []
    assert "no curative treatment" in res["management"]["summary"].lower()
    assert res["verification"]["verified_exact_match"] is True
    assert len(res["citations"]) >= 1
    assert all(c["disease"] == "healthy" and c["url"] for c in res["citations"])


def test_unsupported_crop_and_unsupported_disease_explicitly_reported():
    unsupported_crop = recommend_management("banana", "panama_disease")
    assert unsupported_crop["status"] == "unavailable"
    assert unsupported_crop["verification"]["supported_crop"] is False
    assert unsupported_crop["verification"]["verified_exact_match"] is False
    assert unsupported_crop["citations"] == []
    assert any("banana" in msg.lower() for msg in unsupported_crop["verification"]["missing_information"])

    unsupported_disease = recommend_management("tomato", "made_up_blight")
    assert unsupported_disease["status"] == "partial_crop_only"
    assert unsupported_disease["verification"]["supported_crop"] is True
    assert unsupported_disease["verification"]["verified_exact_match"] is False
    assert unsupported_disease["management"]["treatment_options"] == []
    assert len(unsupported_disease["management"]["crop_general_references"]) >= 1
    assert any("made_up_blight" in msg for msg in unsupported_disease["verification"]["missing_information"])

    missing_input = recommend_management("", None)
    assert missing_input["status"] == "unavailable"
    assert missing_input["citations"] == []


def test_environmental_cultural_notes_and_no_fabricated_missing_env():
    res = recommend_management(
        "rice",
        "leaf_blast",
        env={
            "temperature_C": 27.0,
            "humidity_pct": 89.0,
            "rain_mm": 18.0,
            "pH": 5.1,
        },
    )
    categories = {n["category"] for n in res["management"]["cultural_and_environmental_notes"]}
    assert "moisture_and_canopy_management" in categories
    assert "soil_ph_verification" in categories

    env_ctx = res["environment_context"]
    assert set(env_ctx["observed_fields"]) == {
        "temperature_c",
        "humidity_pct",
        "rainfall_mm_24h",
        "ph",
    }
    assert "soil_moisture_vwc_pct" in env_ctx["missing_fields"]
    assert "n_mg_kg" in env_ctx["missing_fields"]

    # Also accepts build_env_vector-shaped dict with observed_mask
    masked_res = recommend_management(
        "tomato",
        "healthy",
        env={
            "values": {"humidity_pct": 55.0, "soil_moisture_vwc_pct": 99.0},
            "observed_mask": {"humidity_pct": True, "soil_moisture_vwc_pct": False},
        },
    )
    assert masked_res["environment_context"]["observed_fields"] == ["humidity_pct"]
    assert "soil_moisture_vwc_pct" in masked_res["environment_context"]["missing_fields"]


def test_zero_dosage_fabrication_across_all_114_catalog_pairs():
    refs = _load_refs()
    pairs = sorted({(r["crop"], r["disease"]) for r in refs})
    assert len(pairs) == 114

    for crop, disease in pairs:
        out = recommend_management(crop, disease, severity_stage=2)
        assert out["dosage_policy"]["dosages_generated"] is False
        assert out["dosage_policy"]["efficacy_fabricated"] is False
        assert out["dosage_policy"]["llm_used"] is False
        serialized = json.dumps(out, ensure_ascii=False)
        assert not DOSAGE_PATTERN.search(serialized), f"Unexpected dosage pattern for {(crop, disease)}"


def test_db_session_retrieval_matches_catalog():
    refs = _load_refs()
    engine = create_engine("sqlite:///:memory:")
    meta.create_all(engine)

    with Session(engine) as db:
        db.execute(crops.insert(), [{"name": c} for c in sorted({r["crop"] for r in refs})])
        db.execute(
            diseases.insert(),
            [{"crop": c, "name": d} for c, d in sorted({(r["crop"], r["disease"]) for r in refs})],
        )
        db.execute(docs.insert(), refs)
        db.commit()

        out = recommend_management("apple", "apple_scab", severity_stage=1, db=db)
        assert out["verification"]["data_source"] == "db:knowledge_documents"
        assert out["status"] == "verified"
        assert out["verification"]["verified_exact_match"] is True
        assert len(out["citations"]) >= 1
