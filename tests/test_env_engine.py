import math
import os
import tempfile
from unittest.mock import patch

import httpx
import pytest
from fastapi import HTTPException

_sandbox = tempfile.TemporaryDirectory()
os.environ.setdefault("PHYTO_DATA_DIR", _sandbox.name)

from backend.contracts import MultimodalInput
from backend.services import build_env_vector

CANONICAL_FIELDS = [
    "temperature_c",
    "humidity_pct",
    "rainfall_mm_24h",
    "soil_moisture_vwc_pct",
    "ph",
    "n_mg_kg",
    "p_mg_kg",
    "k_mg_kg",
]


def test_none_and_empty_env_do_not_fabricate():
    for payload in (None, {}):
        res = build_env_vector(payload)
        assert list(res["values"].keys()) == CANONICAL_FIELDS
        assert all(res["values"][k] is None for k in CANONICAL_FIELDS)
        assert all(res["observed_mask"][k] is False for k in CANONICAL_FIELDS)
        assert res["missing_fields"] == CANONICAL_FIELDS
        assert res["provenance"]["fabricated"] is False
        assert res["provenance"]["origin"] == "None provided"
        assert res["provenance"]["weather_status"] == "not_requested"
        assert res["region"] == "unknown"
        assert res["season"] == "unknown"


def test_canonical_and_alias_fields_exact_values():
    canonical = {
        "temperature_c": 24.5,
        "humidity_pct": 78.0,
        "rainfall_mm_24h": 12.4,
        "soil_moisture_vwc_pct": 33.2,
        "ph": 6.4,
        "n_mg_kg": 45.0,
        "p_mg_kg": 18.5,
        "k_mg_kg": 120.0,
        "region": "South Asia",
        "season": "Kharif",
    }
    res_c = build_env_vector(canonical)
    assert res_c["missing_fields"] == []
    assert all(res_c["observed_mask"][k] is True for k in CANONICAL_FIELDS)
    for k in CANONICAL_FIELDS:
        assert res_c["values"][k] == canonical[k]
        assert res_c["provenance"]["field_sources"][k] == "manual"
    assert res_c["provenance"]["origin"] == "Manual entry"
    assert res_c["region"] == "South Asia"
    assert res_c["season"] == "Kharif"

    aliased = {
        "temperature_C": 24.5,
        "humidity_pct": 78.0,
        "rain_mm": 12.4,
        "moisture_pct": 33.2,
        "pH": 6.4,
        "N_mg_kg": 45.0,
        "P_mg_kg": 18.5,
        "K_mg_kg": 120.0,
    }
    res_a = build_env_vector(aliased)
    assert res_a["values"] == res_c["values"]
    assert res_a["observed_mask"] == res_c["observed_mask"]
    assert res_a["missing_fields"] == []


def test_partial_env_and_contract_compatibility():
    res = build_env_vector({"temperature_C": "27.5", "pH": 6.2, "humidity_pct": None})
    assert res["values"]["temperature_c"] == 27.5
    assert res["values"]["ph"] == 6.2
    assert res["values"]["humidity_pct"] is None
    assert res["observed_mask"]["temperature_c"] is True
    assert res["observed_mask"]["ph"] is True
    assert res["observed_mask"]["humidity_pct"] is False
    assert "humidity_pct" in res["missing_fields"]
    assert len(res["missing_fields"]) == 6
    assert res["provenance"]["fabricated"] is False

    wire = MultimodalInput(
        image_id="scan-001",
        measurements=res["values"],
        observed_mask=res["observed_mask"],
    )
    assert wire.observed_mask == res["observed_mask"]


@pytest.mark.parametrize(
    "bad_env",
    [
        {"temperature_c": -101},
        {"temperature_C": 81},
        {"humidity_pct": -0.1},
        {"humidity_pct": 100.1},
        {"rainfall_mm_24h": -1},
        {"rain_mm": 5001},
        {"soil_moisture_vwc_pct": -5},
        {"moisture_pct": 105},
        {"ph": -0.1},
        {"pH": 14.1},
        {"n_mg_kg": -1},
        {"P_mg_kg": -0.01},
        {"K_mg_kg": 1e10},
        {"temperature_c": True},
        {"ph": "not-a-number"},
        {"humidity_pct": math.nan},
        {"humidity_pct": math.inf},
        {"temperature_c": 22.0, "temperature_C": 25.0},
    ],
)
def test_invalid_ranges_types_and_conflicts_rejected(bad_env):
    with pytest.raises(HTTPException) as exc:
        build_env_vector(bad_env)
    assert exc.value.status_code == 422


def test_non_mapping_rejected():
    with pytest.raises(HTTPException) as exc:
        build_env_vector(["invalid"])
    assert exc.value.status_code == 422


def test_weather_unavailable_does_not_fabricate():
    with patch("backend.services.httpx.get", side_effect=httpx.ConnectError("offline")):
        res = build_env_vector(
            {"latitude": 12.97, "longitude": 77.59, "pH": 6.5},
            fetch_weather=True,
        )
    assert res["values"]["ph"] == 6.5
    assert res["values"]["temperature_c"] is None
    assert res["values"]["humidity_pct"] is None
    assert res["values"]["rainfall_mm_24h"] is None
    assert res["observed_mask"]["ph"] is True
    assert res["observed_mask"]["temperature_c"] is False
    assert res["provenance"]["weather_status"] == "unavailable"
    assert res["provenance"]["weather_message"] == "Enter field observations manually."
    assert res["provenance"]["fabricated"] is False


def test_weather_live_enriches_missing_only_and_preserves_manual():
    payload = {
        "hourly": {
            "time": ["2026-01-01T00:00", "2026-01-01T01:00"],
            "temperature_2m": [28.0, 29.0],
            "relative_humidity_2m": [82.0, 80.0],
            "precipitation": [1.5, 2.5],
        },
        "hourly_units": {"temperature_2m": "°C"},
    }
    response = httpx.Response(
        200,
        json=payload,
        request=httpx.Request("GET", "https://api.open-meteo.com/v1/forecast"),
    )
    with patch("backend.services.httpx.get", return_value=response):
        res = build_env_vector(
            {"latitude": 13.0, "longitude": 77.6, "temperature_c": 26.0, "pH": 6.8},
            fetch_weather=True,
        )
    assert res["values"]["temperature_c"] == 26.0
    assert res["provenance"]["field_sources"]["temperature_c"] == "manual"
    assert res["values"]["humidity_pct"] == 82.0
    assert res["provenance"]["field_sources"]["humidity_pct"] == "weather_api"
    assert res["values"]["rainfall_mm_24h"] == 4.0
    assert res["provenance"]["field_sources"]["rainfall_mm_24h"] == "weather_api"
    assert res["values"]["ph"] == 6.8
    assert res["values"]["soil_moisture_vwc_pct"] is None
    assert res["provenance"]["origin"] == "Mixed"
    assert res["provenance"]["weather_status"] == "live"
    assert res["provenance"]["fabricated"] is False


def test_fetch_weather_requires_coordinates():
    with pytest.raises(HTTPException) as exc:
        build_env_vector({"pH": 6.5}, fetch_weather=True)
    assert exc.value.status_code == 422
