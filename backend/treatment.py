"""Deterministic, non-LLM verified treatment & prevention recommendation engine.

Retrieves verified crop+disease records from the PhytoSim knowledge catalog
(SQLAlchemy `knowledge_documents` when seeded, or `resources/references.json`),
adds deterministic cultural/environmental prevention guidance when supported by
observed environmental measurements, preserves exact source citations and URLs,
and never fabricates pesticide dosages or treatment efficacy.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.db import docs

REFERENCES_PATH = Path(__file__).resolve().parents[1] / "resources" / "references.json"

TREATMENT_TOPICS = frozenset(
    {
        "integrated_pest_management",
        "biological_treatment",
        "chemical_treatment",
        "treatment_safety_restrictions",
    }
)
PREVENTION_CULTURAL_TOPICS = frozenset(
    {
        "prevention",
        "soil_weather_requirements",
        "nutrient_deficiency",
        "growth_stages",
    }
)
DIAGNOSIS_MONITORING_TOPICS = frozenset(
    {
        "overview",
        "symptoms",
        "differential_diagnosis",
        "pathogen_lifecycle",
        "disease_progression",
        "severity_assessment",
    }
)

SEVERITY_LABELS = {
    0: "healthy",
    1: "mild",
    2: "moderate",
    3: "severe",
    4: "critical",
}

STANDARD_ENV_KEYS = (
    "temperature_c",
    "humidity_pct",
    "rainfall_mm_24h",
    "soil_moisture_vwc_pct",
    "ph",
    "n_mg_kg",
    "p_mg_kg",
    "k_mg_kg",
)

ENV_KEY_ALIASES: dict[str, tuple[str, ...]] = {
    "temperature_c": ("temperature_c", "temperature_C"),
    "humidity_pct": ("humidity_pct",),
    "rainfall_mm_24h": ("rainfall_mm_24h", "rain_mm"),
    "soil_moisture_vwc_pct": ("soil_moisture_vwc_pct", "moisture_pct"),
    "ph": ("ph", "pH"),
    "n_mg_kg": ("n_mg_kg", "N_mg_kg"),
    "p_mg_kg": ("p_mg_kg", "P_mg_kg"),
    "k_mg_kg": ("k_mg_kg", "K_mg_kg"),
}

DOSAGE_POLICY = {
    "dosages_generated": False,
    "efficacy_fabricated": False,
    "llm_used": False,
    "note": (
        "No pesticide dosages, application rates, or unverified treatment efficacy percentages are "
        "generated. Consult the cited official extension and research sources along with registered "
        "product labels and a local agronomist before applying any chemical or biological intervention."
    ),
}


def _normalize_token(value: str | None) -> str:
    if not value or not isinstance(value, str):
        return ""
    cleaned = re.sub(r"[\s\-]+", "_", value.strip().lower())
    return re.sub(r"_+", "_", cleaned).strip("_")


def _normalize_disease(crop: str, disease: str | None) -> str:
    if not disease or not isinstance(disease, str):
        return ""
    raw = disease.strip().lower()
    if crop and "___" in raw:
        prefix, _, rest = raw.partition("___")
        if _normalize_token(prefix) == crop:
            raw = rest
    return _normalize_token(raw)


def _parse_severity_stage(severity_stage: int | str | None) -> tuple[int | None, str]:
    if severity_stage is None or isinstance(severity_stage, bool):
        return None, "unspecified"
    if isinstance(severity_stage, (int, float)):
        if not math.isfinite(float(severity_stage)):
            return None, "unspecified"
        stage = int(round(float(severity_stage)))
        if 0 <= stage <= 4:
            return stage, SEVERITY_LABELS[stage]
        return None, "unspecified"
    if isinstance(severity_stage, str):
        token = _normalize_token(severity_stage)
        for idx, label in SEVERITY_LABELS.items():
            if token in {str(idx), f"stage_{idx}", label}:
                return idx, label
        m = re.search(r"([0-4])", token)
        if m:
            idx = int(m.group(1))
            return idx, SEVERITY_LABELS[idx]
    return None, "unspecified"


@lru_cache(maxsize=1)
def _load_references_index() -> tuple[dict[str, Any], ...]:
    raw = json.loads(REFERENCES_PATH.read_text(encoding="utf-8"))
    return tuple(raw)


def _supported_crops_from_index() -> set[str]:
    return {row["crop"] for row in _load_references_index() if row.get("crop")}


def _record_to_citation(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row.get("id"),
        "crop": row.get("crop"),
        "disease": row.get("disease"),
        "title": row.get("title"),
        "topic": row.get("topic"),
        "source": row.get("source"),
        "url": row.get("url"),
        "publication": row.get("publication"),
        "license": row.get("license"),
        "body": row.get("body"),
    }


def _fetch_crop_records(crop: str, db: Session | None) -> tuple[list[dict[str, Any]], str]:
    if db is not None:
        stmt = (
            select(
                docs.c.id,
                docs.c.crop,
                docs.c.disease,
                docs.c.title,
                docs.c.topic,
                docs.c.source,
                docs.c.url,
                docs.c.publication,
                docs.c.license,
                docs.c.body,
            )
            .where(docs.c.owner.is_(None), docs.c.crop == crop)
            .order_by(docs.c.disease, docs.c.topic, docs.c.id)
        )
        rows = [dict(r) for r in db.execute(stmt).mappings().all()]
        if rows:
            return rows, "db:knowledge_documents"

    rows = [
        _record_to_citation(r)
        for r in _load_references_index()
        if r.get("crop") == crop
    ]
    rows.sort(key=lambda r: (r.get("disease") or "", r.get("topic") or "", r.get("id") or ""))
    return rows, "file:resources/references.json"


def _extract_env_context(env: dict[str, Any] | None) -> dict[str, Any]:
    if not env or not isinstance(env, dict):
        return {
            "observed_fields": [],
            "missing_fields": list(STANDARD_ENV_KEYS),
            "observed_values": {},
        }

    source_values = env.get("values") if isinstance(env.get("values"), dict) else env
    observed_mask = env.get("observed_mask") if isinstance(env.get("observed_mask"), dict) else None

    observed_values: dict[str, float] = {}
    for canonical_key in STANDARD_ENV_KEYS:
        aliases = ENV_KEY_ALIASES[canonical_key]
        for alias in aliases:
            if alias not in source_values:
                continue
            if observed_mask is not None and alias in observed_mask and not observed_mask[alias]:
                continue
            val = source_values[alias]
            if val is None or isinstance(val, bool):
                continue
            try:
                num = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(num):
                observed_values[canonical_key] = num
                break

    observed_fields = [k for k in STANDARD_ENV_KEYS if k in observed_values]
    missing_fields = [k for k in STANDARD_ENV_KEYS if k not in observed_values]
    return {
        "observed_fields": observed_fields,
        "missing_fields": missing_fields,
        "observed_values": observed_values,
    }


def _build_env_cultural_notes(
    env_ctx: dict[str, Any],
    is_healthy: bool,
) -> list[dict[str, Any]]:
    vals = env_ctx["observed_values"]
    notes: list[dict[str, Any]] = []

    humidity = vals.get("humidity_pct")
    rain = vals.get("rainfall_mm_24h")
    if (humidity is not None and humidity >= 80.0) or (rain is not None and rain >= 10.0):
        triggers = []
        if humidity is not None and humidity >= 80.0:
            triggers.append(f"humidity_pct={humidity:.1f}%")
        if rain is not None and rain >= 10.0:
            triggers.append(f"rainfall_mm_24h={rain:.1f}mm")
        notes.append(
            {
                "category": "moisture_and_canopy_management",
                "trigger": ", ".join(triggers),
                "guidance": (
                    "Observed high foliar moisture conditions favor fungal and bacterial splash dispersal. "
                    "Avoid overhead irrigation, improve canopy airflow/spacing where feasible, and increase "
                    "scouting frequency for new lesions."
                ),
            }
        )

    soil_moisture = vals.get("soil_moisture_vwc_pct")
    if soil_moisture is not None and soil_moisture >= 45.0:
        notes.append(
            {
                "category": "root_zone_drainage",
                "trigger": f"soil_moisture_vwc_pct={soil_moisture:.1f}%",
                "guidance": (
                    "Observed high soil moisture increases root-rot and wilt risk. Check field drainage "
                    "and pause supplemental irrigation until topsoil drains adequately."
                ),
            }
        )

    ph = vals.get("ph")
    if ph is not None and (ph < 5.5 or ph > 7.8):
        notes.append(
            {
                "category": "soil_ph_verification",
                "trigger": f"ph={ph:.2f}",
                "guidance": (
                    "Observed soil pH is outside the typical neutral range (5.5-7.8) and may contribute to "
                    "abiotic stress or nutrient lockup. Verify crop-specific pH targets with a certified "
                    "soil laboratory before applying soil amendments."
                ),
            }
        )

    temp = vals.get("temperature_c")
    if temp is not None and (temp <= 5.0 or temp >= 35.0):
        notes.append(
            {
                "category": "thermal_stress_monitoring",
                "trigger": f"temperature_c={temp:.1f}C",
                "guidance": (
                    "Observed temperature extreme may stress host foliage or alter pathogen/vector activity. "
                    "Monitor plants for abiotic scorch or cold injury before attributing symptoms solely to "
                    "infectious disease."
                ),
            }
        )

    if is_healthy and not notes and env_ctx["observed_fields"]:
        notes.append(
            {
                "category": "routine_preventive_monitoring",
                "trigger": f"observed={','.join(env_ctx['observed_fields'])}",
                "guidance": (
                    "Observed environmental measurements do not trigger high-moisture or extreme-pH cultural "
                    "alerts. Continue routine field sanitation and periodic scouting."
                ),
            }
        )

    return notes


def _severity_guidance(stage: int | None, is_healthy: bool) -> str | None:
    if is_healthy:
        if stage is not None and stage > 0:
            return (
                "Plant is classified as healthy, though a non-zero severity stage was supplied; "
                "re-inspect foliage before taking any intervention."
            )
        return "Healthy status: no curative treatment indicated; maintain preventive scouting and sanitation."
    if stage is None:
        return None
    if stage == 0:
        return "Severity stage 0: no visible lesion area reported; verify diagnosis and monitor before intervening."
    if stage == 1:
        return "Severity stage 1 (mild): prioritize sanitation, pruning of isolated affected tissue if appropriate, and close monitoring."
    if stage == 2:
        return "Severity stage 2 (moderate): implement integrated pest management and consult the cited extension guidelines for crop-appropriate options."
    if stage == 3:
        return "Severity stage 3 (severe): isolate heavily affected areas where practical and consult a local agronomist using the cited extension references."
    return "Severity stage 4 (critical): widespread infection; prioritize containment, sanitation, and local extension consultation to protect neighboring plantings."


def _dedupe_citations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str | None, str | None]] = set()
    unique: list[dict[str, Any]] = []
    for r in rows:
        key = (r.get("id"), r.get("url"))
        if key not in seen:
            seen.add(key)
            unique.append(_record_to_citation(r))
    return unique


def recommend_management(
    crop: str | None,
    disease: str | None,
    severity_stage: int | str | None = None,
    env: dict[str, Any] | None = None,
    db: Session | None = None,
) -> dict[str, Any]:
    """Deterministically retrieve verified treatment, prevention, and cultural guidance.

    Args:
        crop: Crop name (e.g. ``"tomato"``, ``"rice"``).
        disease: Disease or condition name (e.g. ``"late_blight"``, ``"healthy"``).
        severity_stage: Optional severity stage ``0..4`` or label.
        env: Optional raw environmental dict or ``build_env_vector`` output dict.
        db: Optional SQLAlchemy session containing seeded ``knowledge_documents``.

    Returns:
        JSON-serializable dict with verified records, exact citations/URLs,
        explicit verification/missing-data status, cultural/environmental notes,
        and strict zero-dosage-fabrication guarantees.
    """
    norm_crop = _normalize_token(crop)
    norm_disease = _normalize_disease(norm_crop, disease)
    parsed_stage, severity_label = _parse_severity_stage(severity_stage)
    env_ctx = _extract_env_context(env)

    if not norm_crop or not norm_disease:
        missing = []
        if not norm_crop:
            missing.append("crop identifier is required")
        if not norm_disease:
            missing.append("disease/condition identifier is required")
        return {
            "crop": norm_crop or None,
            "disease": norm_disease or None,
            "severity_stage": parsed_stage,
            "severity_label": severity_label,
            "is_healthy": False,
            "status": "unavailable",
            "verification": {
                "verified_exact_match": False,
                "exact_record_count": 0,
                "crop_general_record_count": 0,
                "supported_crop": False,
                "available_topics": [],
                "missing_information": missing,
                "data_source": "none",
            },
            "management": {
                "summary": "Verified management recommendations are unavailable because crop or disease is missing.",
                "treatment_options": [],
                "prevention_and_cultural": [],
                "diagnosis_and_monitoring": [],
                "crop_general_references": [],
                "cultural_and_environmental_notes": _build_env_cultural_notes(env_ctx, is_healthy=False),
                "severity_guidance": None,
            },
            "citations": [],
            "environment_context": env_ctx,
            "dosage_policy": dict(DOSAGE_POLICY),
        }

    crop_rows, data_source = _fetch_crop_records(norm_crop, db)
    supported_crop = bool(crop_rows) or (norm_crop in _supported_crops_from_index())

    exact_rows = [r for r in crop_rows if r.get("disease") == norm_disease]
    general_rows = [r for r in crop_rows if r.get("disease") == "general"]
    is_healthy = norm_disease == "healthy"

    treatment_options: list[dict[str, Any]] = []
    prevention_and_cultural: list[dict[str, Any]] = []
    diagnosis_and_monitoring: list[dict[str, Any]] = []

    for r in exact_rows:
        topic = r.get("topic") or ""
        citation = _record_to_citation(r)
        if topic in TREATMENT_TOPICS:
            if not is_healthy:
                treatment_options.append(citation)
        elif topic in PREVENTION_CULTURAL_TOPICS:
            prevention_and_cultural.append(citation)
        else:
            diagnosis_and_monitoring.append(citation)

    missing_info: list[str] = []
    if not supported_crop:
        status = "unavailable"
        missing_info.append(f"Crop '{norm_crop}' is not present in the verified 13-crop reference catalog.")
        summary = f"No verified records found for unsupported crop '{norm_crop}' and condition '{norm_disease}'."
    elif is_healthy:
        status = "healthy"
        if not exact_rows:
            missing_info.append(f"No crop-specific healthy reference record indexed for '{norm_crop}'.")
        summary = (
            f"{norm_crop.replace('_', ' ').title()} is healthy. No curative treatment or pesticide "
            "application is recommended; follow preventive scouting and cultural hygiene."
        )
    elif exact_rows:
        status = "verified"
        if not treatment_options:
            missing_info.append(
                f"No treatment-topic index records for ({norm_crop}, {norm_disease}); "
                "consult prevention/diagnosis citations or crop-general references."
            )
        missing_info.append(
            "Specific chemical dosages, spray volumes, and pre-harvest intervals are not stored in the "
            "catalog index and must be verified directly from the cited extension URLs and product labels."
        )
        summary = (
            f"Retrieved {len(exact_rows)} verified catalog reference(s) for "
            f"{norm_crop.replace('_', ' ').title()} / {norm_disease.replace('_', ' ').title()}."
        )
    else:
        status = "partial_crop_only" if general_rows else "unavailable"
        missing_info.append(
            f"No verified catalog record found for disease '{norm_disease}' on crop '{norm_crop}'."
        )
        if general_rows:
            summary = (
                f"Disease '{norm_disease}' is not indexed for '{norm_crop}'; returning "
                f"{len(general_rows)} verified crop-general reference(s) only."
            )
        else:
            summary = f"No verified catalog records found for '{norm_crop}' / '{norm_disease}'."

    if env_ctx["missing_fields"]:
        missing_info.append(
            "Unobserved environmental fields (not fabricated): " + ", ".join(env_ctx["missing_fields"])
        )

    # For healthy plants, include healthy citations (and never curative treatment options).
    # For partial_crop_only, include general_rows in citations so URLs are preserved.
    citation_pool = list(exact_rows)
    if not exact_rows and general_rows:
        citation_pool.extend(general_rows)
    citations = _dedupe_citations(citation_pool)

    available_topics = sorted({r.get("topic") for r in exact_rows if r.get("topic")})
    crop_general_refs = [_record_to_citation(r) for r in general_rows] if not exact_rows else []

    return {
        "crop": norm_crop,
        "disease": norm_disease,
        "severity_stage": parsed_stage,
        "severity_label": severity_label,
        "is_healthy": is_healthy,
        "status": status,
        "verification": {
            "verified_exact_match": bool(exact_rows),
            "exact_record_count": len(exact_rows),
            "crop_general_record_count": len(general_rows),
            "supported_crop": supported_crop,
            "available_topics": available_topics,
            "missing_information": missing_info,
            "data_source": data_source,
        },
        "management": {
            "summary": summary,
            "treatment_options": treatment_options,
            "prevention_and_cultural": prevention_and_cultural,
            "diagnosis_and_monitoring": diagnosis_and_monitoring,
            "crop_general_references": crop_general_refs,
            "cultural_and_environmental_notes": _build_env_cultural_notes(env_ctx, is_healthy=is_healthy),
            "severity_guidance": _severity_guidance(parsed_stage, is_healthy=is_healthy),
        },
        "citations": citations,
        "environment_context": env_ctx,
        "dosage_policy": dict(DOSAGE_POLICY),
    }
