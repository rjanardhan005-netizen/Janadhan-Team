"""Five-State Context-Dependent Discrete-Time Markov Disease Progression Simulator (DPSM)."""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

SEVERITY_STATES = ("healthy", "mild", "moderate", "severe", "critical")
SEVERITY_WEIGHTS: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.00)
INTERVENTION_SCENARIOS = (
    "no_intervention",
    "fungicide_application",
    "nutrient_supplementation",
    "irrigation_optimization",
    "integrated_disease_management",
)

# Held-out Corteva potato late-blight site-season benchmark (runs/study-evaluation/dpsm_v2_held_site_season.json)
HELD_OUT_BENCHMARK_REFERENCE: dict[str, Any] = {
    "dataset": "corteva-potato-late-blight.txt",
    "arms": {
        "no_intervention": {
            "held_out_site_seasons": 15,
            "transitions": 11582,
            "persistence_next_visit_rmse": 0.0459,
            "markov_prior_next_visit_rmse": 0.0591,
            "markov_fitted_cv_next_visit_rmse": 0.0623,
            "markov_fitted_cv_exact_stage_acc": 0.9723,
            "markov_fitted_within_1_stage_acc": 0.9951,
        },
        "fungicide_application": {
            "held_out_site_seasons": 18,
            "transitions": 114850,
            "persistence_next_visit_rmse": 0.0200,
            "markov_prior_next_visit_rmse": 0.0541,
            "markov_fitted_cv_next_visit_rmse": 0.0535,
            "markov_fitted_cv_exact_stage_acc": 0.9921,
            "markov_fitted_within_1_stage_acc": 0.9993,
        },
    },
    "caveat": (
        "On held-out Corteva late-blight site-seasons, the persistence baseline achieved lower next-visit RMSE "
        "(0.0459 untreated / 0.0200 fungicide) than the Markov model (0.0623 untreated / 0.0535 fungicide)."
    ),
}

DPSM_LIMITATIONS_DISCLAIMER = (
    "Experimental non-LLM Markov disease progression projection only. "
    "Scenario comparisons reflect heuristic transition-rate multipliers rather than scientifically validated "
    "treatment efficacy or field-calibrated agronomic prescriptions. On held-out Corteva potato late-blight "
    "site-season evaluations, a simple persistence baseline outperformed Markov next-visit RMSE "
    "(0.0459 vs 0.0623 for no_intervention; 0.0200 vs 0.0535 for fungicide_application). "
    "Nutrient supplementation, irrigation optimization, and integrated disease management multipliers are "
    "uncalibrated priors."
)

# Physically grounded base daily transition coefficients per intervention policy
# progression_mult reduces hazard of stepping up (+1 stage); recovery_boost increases stepping down (-1 stage)
SCENARIO_DEFAULTS: dict[str, dict[str, float]] = {
    "no_intervention": {"base_prog": 0.095, "base_rec": 0.005, "prog_mult": 1.00, "rec_mult": 1.00},
    "fungicide_application": {"base_prog": 0.095, "base_rec": 0.035, "prog_mult": 0.35, "rec_mult": 2.80},
    "nutrient_supplementation": {"base_prog": 0.095, "base_rec": 0.025, "prog_mult": 0.72, "rec_mult": 1.90},
    "irrigation_optimization": {"base_prog": 0.095, "base_rec": 0.028, "prog_mult": 0.65, "rec_mult": 2.10},
    "integrated_disease_management": {"base_prog": 0.095, "base_rec": 0.055, "prog_mult": 0.22, "rec_mult": 3.80},
}


class ContextMarkovDPSM:
    """Discrete-time Markov simulator over 5 severity states with strict adjacent-only transitions:
    P[i, j] = 0 whenever |i - j| > 1, dynamically modulated by environment & intervention scenario.
    """

    def __init__(self, scenario_params: dict[str, dict[str, float]] | None = None) -> None:
        self.scenario_params = dict(SCENARIO_DEFAULTS)
        if scenario_params:
            for k, v in scenario_params.items():
                self.scenario_params[k] = dict(v)

    @staticmethod
    def _validate_numeric_field(
        env: Mapping[str, Any],
        key: str,
        default: float,
        min_val: float,
        max_val: float,
    ) -> float:
        if key not in env or env[key] is None:
            return default
        raw = env[key]
        if isinstance(raw, bool):
            raise ValueError(f"Environmental field '{key}' must be numeric, got bool")
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Environmental field '{key}' must be numeric, got {raw!r}") from exc
        if not math.isfinite(val):
            raise ValueError(f"Environmental field '{key}' must be finite, got {val!r}")
        if not (min_val <= val <= max_val):
            raise ValueError(f"Environmental field '{key}'={val} out of valid range [{min_val}, {max_val}]")
        return val

    @classmethod
    def _validate_env(cls, env: Mapping[str, Any] | None) -> dict[str, float] | None:
        if env is None:
            return None
        if not isinstance(env, Mapping):
            raise TypeError(f"env must be a mapping or None, got {type(env).__name__}")
        return {
            "temperature_c": cls._validate_numeric_field(env, "temperature_c", 24.0, -60.0, 70.0),
            "humidity_pct": cls._validate_numeric_field(env, "humidity_pct", 72.0, 0.0, 100.0),
            "rainfall_mm_24h": cls._validate_numeric_field(env, "rainfall_mm_24h", 3.0, 0.0, 2000.0),
            "soil_moisture_vwc_pct": cls._validate_numeric_field(env, "soil_moisture_vwc_pct", 34.0, 0.0, 100.0),
            "n_mg_kg": cls._validate_numeric_field(env, "n_mg_kg", 80.0, 0.0, 10000.0),
        }

    @staticmethod
    def validate_initial_probs(initial_probs: Sequence[float] | torch.Tensor) -> torch.Tensor:
        """Validate and normalize a 5-state probability simplex vector."""
        if initial_probs is None or isinstance(initial_probs, (str, bytes)):
            raise ValueError("initial_probs must be a 5-element non-negative sequence or tensor")
        try:
            p = torch.as_tensor(initial_probs, dtype=torch.float64).flatten()
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError("initial_probs must be convertible to a 5-element float64 vector") from exc
        if p.numel() != 5:
            raise ValueError(f"initial_probs must have exactly 5 elements, got {p.numel()}")
        if not bool(torch.isfinite(p).all()):
            raise ValueError("initial_probs must contain only finite values")
        if bool((p < 0).any()):
            raise ValueError("initial_probs must be non-negative")
        total = float(p.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("initial_probs must have a positive sum")
        p = torch.clamp(p / total, min=0.0, max=1.0)
        p = p / p.sum()
        return p

    @staticmethod
    def _validate_simplex_state(p: torch.Tensor) -> torch.Tensor:
        if not bool(torch.isfinite(p).all()):
            raise RuntimeError("Non-finite probability encountered in DPSM state vector")
        p = torch.clamp(p, min=0.0)
        total = float(p.sum())
        if not math.isfinite(total) or total <= 0.0:
            raise RuntimeError("Degenerate probability vector encountered in DPSM simulation")
        return p / total

    @classmethod
    def environmental_hazard_multiplier(cls, env: dict[str, float] | None = None) -> tuple[float, float]:
        """Compute (progression_env_factor, recovery_env_factor) from weather & soil observations."""
        if env is None or len(env) == 0:
            return 1.0, 1.0
        validated = cls._validate_env(env)
        assert validated is not None
        temp = validated["temperature_c"]
        rh = validated["humidity_pct"]
        rain = validated["rainfall_mm_24h"]
        moist = validated["soil_moisture_vwc_pct"]
        n = validated["n_mg_kg"]

        # Warm temperature (15-28 C), high RH (>75%), and rainfall amplify fungal/bacterial progression
        thermal_suitability = math.exp(-0.5 * ((temp - 22.5) / 7.5) ** 2)
        humidity_drive = max(0.25, min(2.2, 0.5 + max(0.0, rh - 55.0) / 28.0))
        rain_drive = 1.0 + min(0.8, rain / 25.0)
        prog_env = max(0.2, min(2.8, (0.4 + 0.9 * thermal_suitability) * humidity_drive * rain_drive))

        # Balanced moisture & adequate nitrogen help plant recovery/compensation
        water_ok = 1.0 if 22.0 <= moist <= 55.0 else 0.70
        nutr_ok = min(1.25, max(0.65, n / 75.0))
        rec_env = max(0.4, min(1.5, water_ok * nutr_ok / max(0.8, rain_drive * 0.9)))
        return prog_env, rec_env

    @staticmethod
    def _empirical_rmse_floor(scenario: str) -> float:
        arms = HELD_OUT_BENCHMARK_REFERENCE["arms"]
        if scenario in arms:
            return float(arms[scenario]["markov_fitted_cv_next_visit_rmse"])
        return float(arms["no_intervention"]["markov_fitted_cv_next_visit_rmse"])

    @staticmethod
    def _calibration_status(scenario: str) -> str:
        if scenario in HELD_OUT_BENCHMARK_REFERENCE["arms"]:
            return "benchmarked_corteva_late_blight"
        return "heuristic_uncalibrated_prior"

    def build_transition_matrix(
        self,
        scenario: str = "no_intervention",
        env: dict[str, float] | None = None,
        base_prog_override: float | None = None,
        base_rec_override: float | None = None,
    ) -> torch.Tensor:
        """Construct stochastic 5x5 tridiagonal transition matrix P where P[i, j] = 0 for |i - j| > 1."""
        if scenario not in self.scenario_params:
            raise ValueError(f"Unknown scenario '{scenario}'. Valid: {list(self.scenario_params)}")
        for name, override in (("base_prog_override", base_prog_override), ("base_rec_override", base_rec_override)):
            if override is not None:
                if isinstance(override, bool) or not isinstance(override, (int, float)):
                    raise ValueError(f"{name} must be a non-negative finite number")
                val = float(override)
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(f"{name} must be a non-negative finite number, got {override!r}")

        sp = self.scenario_params[scenario]
        prog_env, rec_env = self.environmental_hazard_multiplier(env)
        p_up_base = (base_prog_override if base_prog_override is not None else sp["base_prog"]) * sp["prog_mult"] * prog_env
        p_down_base = (base_rec_override if base_rec_override is not None else sp["base_rec"]) * sp["rec_mult"] * rec_env

        # Stage-dependent hazard weighting (Stage 0 rarely jumps without inoculum; Stage 1-3 progress fastest)
        stage_up_scale = (0.35, 1.00, 1.15, 0.95, 0.00)
        stage_down_scale = (0.00, 1.10, 0.85, 0.55, 0.30)

        P = torch.zeros((5, 5), dtype=torch.float64)
        for i in range(5):
            up = min(0.48, max(0.0, p_up_base * stage_up_scale[i])) if i < 4 else 0.0
            down = min(0.45, max(0.0, p_down_base * stage_down_scale[i])) if i > 0 else 0.0
            if up + down > 0.92:
                scale = 0.92 / (up + down)
                up *= scale
                down *= scale
            stay = max(0.0, 1.0 - up - down)
            if i > 0:
                P[i, i - 1] = down
            P[i, i] = stay
            if i < 4:
                P[i, i + 1] = up
            row_sum = float(P[i].sum())
            if row_sum <= 0.0 or not math.isfinite(row_sum):
                raise RuntimeError(f"Invalid transition matrix row {i}")
            P[i] = P[i] / row_sum
        return P

    def simulate(
        self,
        initial_probs: list[float] | torch.Tensor,
        days: int = 28,
        scenario: str = "no_intervention",
        env_trajectory: dict[str, float] | list[dict[str, float]] | None = None,
    ) -> dict[str, Any]:
        """Propagate initial 5-stage probability distribution for `days` steps under `scenario`."""
        if isinstance(days, bool) or not isinstance(days, int) or days < 0:
            raise ValueError(f"days must be a non-negative integer, got {days!r}")
        if env_trajectory is not None and not isinstance(env_trajectory, (Mapping, Sequence)) or isinstance(
            env_trajectory, (str, bytes)
        ):
            raise TypeError("env_trajectory must be None, a mapping, or a sequence of mappings")

        p = self.validate_initial_probs(initial_probs)
        weights = torch.tensor(SEVERITY_WEIGHTS, dtype=torch.float64)
        rmse_floor = self._empirical_rmse_floor(scenario)

        traj_probs: list[list[float]] = []
        expected_severity: list[float] = []
        risk_critical_or_severe: list[float] = []
        state_std_list: list[float] = []
        lower_95: list[float] = []
        upper_95: list[float] = []

        def _record_step(vec: torch.Tensor) -> None:
            vec = self._validate_simplex_state(vec)
            mean_sev = min(1.0, max(0.0, float((vec * weights).sum())))
            var_sev = max(0.0, float((vec * (weights - mean_sev) ** 2).sum()))
            std_sev = math.sqrt(var_sev)
            half_width = 1.96 * math.sqrt(std_sev ** 2 + rmse_floor ** 2)
            traj_probs.append([float(x) for x in vec.tolist()])
            expected_severity.append(mean_sev)
            risk_critical_or_severe.append(min(1.0, max(0.0, float(vec[3] + vec[4]))))
            state_std_list.append(std_sev)
            lower_95.append(max(0.0, mean_sev - half_width))
            upper_95.append(min(1.0, mean_sev + half_width))

        _record_step(p)
        last_P = None

        for t in range(days):
            if isinstance(env_trajectory, Mapping):
                env_t = env_trajectory
            elif isinstance(env_trajectory, Sequence) and t < len(env_trajectory):
                env_t = env_trajectory[t]
            else:
                env_t = None
            P = self.build_transition_matrix(scenario=scenario, env=env_t)
            last_P = P
            p = self._validate_simplex_state(p @ P)
            _record_step(p)

        return {
            "scenario": scenario,
            "days": days,
            "time_steps": list(range(days + 1)),
            "state_names": list(SEVERITY_STATES),
            "state_distributions": traj_probs,
            "expected_severity_fraction": expected_severity,
            "uncertainty_bands": {
                "lower_95": lower_95,
                "upper_95": upper_95,
                "state_std": state_std_list,
                "empirical_rmse_floor": rmse_floor,
            },
            "severe_or_critical_risk": risk_critical_or_severe,
            "final_expected_severity": expected_severity[-1],
            "final_recovery_probability": min(1.0, max(0.0, traj_probs[-1][0] + traj_probs[-1][1])),
            "calibration_status": self._calibration_status(scenario),
            "last_transition_matrix": (
                last_P.tolist() if last_P is not None else self.build_transition_matrix(scenario).tolist()
            ),
        }

    def compare_all_scenarios(
        self,
        initial_probs: list[float] | torch.Tensor,
        days: int = 28,
        env_trajectory: dict[str, float] | list[dict[str, float]] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Evaluate all 5 published management scenarios side by side."""
        return {
            sc: self.simulate(initial_probs=initial_probs, days=days, scenario=sc, env_trajectory=env_trajectory)
            for sc in INTERVENTION_SCENARIOS
        }


def run_dpsm_projection(
    initial_stage_probs: Sequence[float] | torch.Tensor,
    days: int = 14,
    env: dict[str, float] | list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Run non-LLM Markov disease progression projection across all scenarios with uncertainty bands,
    persistence baseline reference, and explicit scientific limitations disclaimer.
    """
    dpsm = ContextMarkovDPSM()
    norm_initial = dpsm.validate_initial_probs(initial_stage_probs)
    norm_initial_list = [float(x) for x in norm_initial.tolist()]
    initial_sev = min(
        1.0,
        max(0.0, sum(p * w for p, w in zip(norm_initial_list, SEVERITY_WEIGHTS))),
    )

    scenarios_out = dpsm.compare_all_scenarios(
        initial_probs=norm_initial,
        days=days,
        env_trajectory=env,
    )
    untreated_final = scenarios_out["no_intervention"]["final_expected_severity"]

    scenario_comparisons: dict[str, Any] = {}
    for sc, res in scenarios_out.items():
        final_sev = res["final_expected_severity"]
        scenario_comparisons[sc] = {
            "final_expected_severity": round(final_sev, 6),
            "delta_vs_no_intervention": round(final_sev - untreated_final, 6),
            "delta_vs_persistence": round(final_sev - initial_sev, 6),
            "final_recovery_probability": round(res["final_recovery_probability"], 6),
            "calibration_status": res["calibration_status"],
            "caution_note": (
                "Benchmarked on Corteva potato late-blight trials where persistence had lower next-visit RMSE; "
                "not a site-calibrated prescription."
                if res["calibration_status"] == "benchmarked_corteva_late_blight"
                else "Heuristic uncalibrated scenario multiplier; not scientifically validated treatment efficacy."
            ),
        }

    persistence_baseline = {
        "description": "Constant-state persistence baseline (assumes severity remains at day-0 observation).",
        "time_steps": list(range(days + 1)),
        "state_distributions": [list(norm_initial_list) for _ in range(days + 1)],
        "expected_severity_fraction": [initial_sev for _ in range(days + 1)],
        "final_expected_severity": initial_sev,
        "held_out_benchmark": HELD_OUT_BENCHMARK_REFERENCE,
        "caveat": HELD_OUT_BENCHMARK_REFERENCE["caveat"],
    }

    pers_var = max(
        0.0,
        sum(p * (w - initial_sev) ** 2 for p, w in zip(norm_initial_list, SEVERITY_WEIGHTS)),
    )
    pers_state_std = math.sqrt(pers_var)
    pers_rmse_floor = float(HELD_OUT_BENCHMARK_REFERENCE["arms"]["no_intervention"]["persistence_next_visit_rmse"])
    pers_half_width = 1.96 * math.sqrt(pers_state_std ** 2 + pers_rmse_floor ** 2)
    pers_lower = max(0.0, initial_sev - pers_half_width)
    pers_upper = min(1.0, initial_sev + pers_half_width)
    pers_risk = min(1.0, max(0.0, norm_initial_list[3] + norm_initial_list[4]))
    pers_recovery = min(1.0, max(0.0, norm_initial_list[0] + norm_initial_list[1]))

    persistence_fallback = {
        "scenario": "persistence_fallback",
        "days": days,
        "time_steps": list(range(days + 1)),
        "state_names": list(SEVERITY_STATES),
        "state_distributions": [list(norm_initial_list) for _ in range(days + 1)],
        "expected_severity_fraction": [initial_sev for _ in range(days + 1)],
        "uncertainty_bands": {
            "lower_95": [pers_lower for _ in range(days + 1)],
            "upper_95": [pers_upper for _ in range(days + 1)],
            "state_std": [pers_state_std for _ in range(days + 1)],
            "empirical_rmse_floor": pers_rmse_floor,
        },
        "severe_or_critical_risk": [pers_risk for _ in range(days + 1)],
        "final_expected_severity": initial_sev,
        "final_recovery_probability": pers_recovery,
        "calibration_status": "persistence_baseline_corteva_lower_rmse",
        "rationale": (
            "Recommended default fallback because ContextMarkovDPSM is uncalibrated for this field and "
            "persistence achieved lower next-visit RMSE on held-out Corteva trials (0.0459/0.0200 vs 0.0623/0.0535)."
        ),
    }

    return {
        "model": "ContextMarkovDPSM",
        "recommended_mode": "persistence_fallback",
        "fallback_used": True,
        "days": days,
        "state_names": list(SEVERITY_STATES),
        "initial_stage_probs": norm_initial_list,
        "initial_expected_severity": initial_sev,
        "env_provided": env is not None,
        "scenarios": scenarios_out,
        "scenario_comparisons": scenario_comparisons,
        "persistence_baseline": persistence_baseline,
        "persistence_fallback": persistence_fallback,
        "limitations_disclaimer": DPSM_LIMITATIONS_DISCLAIMER,
    }


def evaluate_corteva_markov_transitions(
    records_tsv: str | Path | None = None,
) -> dict[str, Any]:
    """Empirically validate adjacent Markov next-stage transitions & RMSE on real Corteva late-blight trials."""
    from datetime import date
    import os

    if records_tsv is None:
        research_dir = Path(os.getenv("PHYTOSIM_RESEARCH_DIR", str(Path(__file__).resolve().parents[2] / "research")))
        path = research_dir / "datasets" / "corteva-potato-late-blight.txt"
    else:
        path = Path(records_tsv)
    if not path.exists():
        return {"status": "missing_records", "path": str(path)}

    def frac_to_stage(v: float) -> int:
        if v <= 0.02:
            return 0
        if v <= 0.25:
            return 1
        if v <= 0.50:
            return 2
        if v <= 0.75:
            return 3
        return 4

    stage_centers = torch.tensor([0.0, 0.125, 0.375, 0.625, 0.90], dtype=torch.float64)
    plots: dict[tuple[str, ...], list[tuple[int, float]]] = {}
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                val = float(r["Value"]) / 100.0
                if not 0.0 <= val <= 1.0:
                    continue
                d = date.fromisoformat(r["Date"]).toordinal()
                arm = "no_intervention" if r["Untreated"] == "1" else "fungicide_application"
                site_season = f"{r['Country']}|{r['Latitude']}|{r['Longitude']}|{r['Date'][:4]}"
                plots.setdefault((site_season, r["Trial"], r["Plot"], r["Treatment"], arm), []).append((d, val))
            except Exception:
                continue

    dpsm = ContextMarkovDPSM()
    out: dict[str, Any] = {}
    for arm in ("no_intervention", "fungicide_application"):
        P_daily = dpsm.build_transition_matrix(arm)
        sq_errs = []
        adj_correct = 0
        total_trans = 0
        for key, visits in plots.items():
            if key[-1] != arm:
                continue
            visits.sort()
            for (d0, v0), (d1, v1) in zip(visits[:-1], visits[1:]):
                dt = max(1, min(30, d1 - d0))
                s0, s1 = frac_to_stage(v0), frac_to_stage(v1)
                p0 = torch.zeros(5, dtype=torch.float64)
                p0[s0] = 1.0
                P_step = torch.matrix_power(P_daily, dt)
                p_pred = p0 @ P_step
                pred_frac = float((p_pred * stage_centers).sum())
                sq_errs.append((pred_frac - v1) ** 2)
                pred_stage = int(p_pred.argmax())
                if abs(pred_stage - s1) <= 1 and (pred_stage == s1 or abs(s1 - s0) <= 1):
                    adj_correct += int(pred_stage == s1)
                total_trans += 1
        rmse = math.sqrt(sum(sq_errs) / max(1, len(sq_errs)))
        out[arm] = {
            "transitions": total_trans,
            "next_visit_rmse": round(rmse, 4),
            "exact_stage_acc": round(adj_correct / max(1, total_trans), 4),
        }
    return out
