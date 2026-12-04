"""Tests for Hybrid Agricultural Knowledge Graph (`ag_kg.py`) and Adaptive AKM Engine (`akm_engine.py`)."""
from __future__ import annotations

from backend.ag_kg import build_evidence_packet, build_knowledge_graph, extract_entities, normalize_crop, query_kg
from backend.akm_engine import MEMORY_PROFILES, detect_memory_profile, generate_answer, is_llm_enabled


def test_kg_entity_normalization_and_retrieval():
    stats = build_knowledge_graph(force=False)
    assert stats["docs"] >= 6000
    assert normalize_crop("paddy") == "rice"
    assert normalize_crop("maize") == "corn"
    assert normalize_crop("mirchi") == "chilli"

    ent = extract_entities("How to manage late blight in potato during high humidity?")
    assert "potato" in ent["crops"]
    assert "late_blight" in ent["diseases"]
    assert ent["intent"] == "treatment_prevention"

    res = query_kg("How to manage late blight in potato?", limit=5)
    assert res["identified_crop"] == "potato"
    assert res["identified_disease"] == "late_blight"
    assert len(res["documents"]) > 0
    assert len(res["triples"]) > 0

    pkt = build_evidence_packet("What NPK and soil pH does rice need in Kharif?")
    assert pkt["identified_crop"] == "rice"
    assert len(pkt["citations"]) > 0
    assert len(pkt["uncertainty_and_limitations"]) >= 2


def test_adaptive_memory_profiles_and_non_llm_fallback(monkeypatch):
    for pid in ("4gb", "6gb", "8_12gb", "16gb_plus"):
        prof = detect_memory_profile(pid)
        assert prof["profile_id"] == pid
        assert prof["n_ctx"] == MEMORY_PROFILES[pid]["n_ctx"]

    monkeypatch.setenv("PHYTOSIM_DISABLE_LLM", "1")
    assert is_llm_enabled() is False
    out = generate_answer("What causes apple scab and how is it prevented?")
    assert out["llm_used"] is False
    assert out["model"] == "Deterministic-KG-Fallback"
    assert len(out["citations"]) > 0
    assert "apple" in out["answer"].lower()
