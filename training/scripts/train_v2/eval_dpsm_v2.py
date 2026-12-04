"""Held-out site-season validation of 5-State ContextMarkovDPSM vs Persistence & Empirical Baselines."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from phytosim_v2.dpsm import ContextMarkovDPSM, INTERVENTION_SCENARIOS

STAGE_CENTERS = torch.tensor([0.0, 0.125, 0.375, 0.625, 0.90], dtype=torch.float64)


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


def fit_transition_hazard_from_train(train_plots: list[list[tuple[int, float]]]) -> tuple[float, float]:
    """Estimate daily progression & recovery rate directly from observed plot transition counts."""
    up_cnt, down_cnt, total_days = 0.0, 0.0, 0.0
    for visits in train_plots:
        visits.sort()
        for (d0, v0), (d1, v1) in zip(visits[:-1], visits[1:]):
            dt = max(1, d1 - d0)
            s0, s1 = frac_to_stage(v0), frac_to_stage(v1)
            if s1 > s0:
                up_cnt += 1.0
            elif s1 < s0:
                down_cnt += 1.0
            total_days += float(dt)
    p_up = max(0.005, min(0.25, up_cnt / max(1.0, total_days)))
    p_down = max(0.001, min(0.15, down_cnt / max(1.0, total_days)))
    return p_up, p_down


def evaluate_held_site_seasons(
    records_tsv: Path = ROOT / "data/raw/dpsm/zenodo_6352735/corteva-potato-late-blight.txt",
    output_json: Path = ROOT / "runs/study-evaluation/dpsm_v2_held_site_season.json",
) -> dict[str, Any]:
    """Compare Persistence baseline, Leave-One-Site-Season Empirical Mean, and ContextMarkovDPSM."""
    arms_sites: dict[str, dict[str, list[list[tuple[int, float]]]]] = {
        "no_intervention": defaultdict(list),
        "fungicide_application": defaultdict(list),
    }
    plots: dict[tuple[str, ...], list[tuple[int, float]]] = defaultdict(list)
    with records_tsv.open(encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            try:
                v = float(r["Value"]) / 100.0
                if not 0.0 <= v <= 1.0:
                    continue
                day = date.fromisoformat(r["Date"]).toordinal()
                arm = "no_intervention" if r["Untreated"] == "1" else "fungicide_application"
                ss = f"{r['Country']}|{r['Latitude']}|{r['Longitude']}|{r['Date'][:4]}"
                plots[(arm, ss, r["Trial"], r["Plot"], r["Treatment"])].append((day, v))
            except Exception:
                continue

    for (arm, ss, *_), visits in plots.items():
        if len(visits) > 1:
            arms_sites[arm][ss].append(sorted(visits))

    dpsm = ContextMarkovDPSM()
    report: dict[str, Any] = {"dataset": str(records_tsv), "arms": {}, "all_5_scenarios_demo": {}}

    for arm in ("no_intervention", "fungicide_application"):
        sites = sorted(arms_sites[arm])
        persist_sq, markov_prior_sq, markov_fit_sq, emp_traj_sq = [], [], [], []
        exact_prior, exact_fit, adj_prior, adj_fit, total_trans = 0, 0, 0, 0, 0
        P_prior = dpsm.build_transition_matrix(arm)

        # Leave-one-site-season-out CV
        for held_ss in sites:
            train_plots = [p for ss in sites if ss != held_ss for p in arms_sites[arm][ss]]
            base_up, base_down = fit_transition_hazard_from_train(train_plots)
            # Invert scenario multipliers cleanly to get raw daily hazard fitted on training site-seasons
            P_fit = dpsm.build_transition_matrix(
                "no_intervention",
                base_prog_override=base_up,
                base_rec_override=base_down,
            )
            # Also compute mean endpoint/initial trajectory baseline from training plots
            train_mean_end = sum(v[-1][1] for p in train_plots for v in [p]) / max(1, len(train_plots))

            for visits in arms_sites[arm][held_ss]:
                # Compare final endpoint against empirical mean
                emp_traj_sq.append((train_mean_end - visits[-1][1]) ** 2)
                for (d0, v0), (d1, v1) in zip(visits[:-1], visits[1:]):
                    dt = max(1, min(30, d1 - d0))
                    s0, s1 = frac_to_stage(v0), frac_to_stage(v1)
                    p0 = torch.zeros(5, dtype=torch.float64)
                    p0[s0] = 1.0

                    persist_sq.append((v0 - v1) ** 2)

                    p_pr = p0 @ torch.matrix_power(P_prior, dt)
                    f_pr = float((p_pr * STAGE_CENTERS).sum())
                    markov_prior_sq.append((f_pr - v1) ** 2)
                    sp_pr = int(p_pr.argmax())
                    exact_prior += int(sp_pr == s1)
                    adj_prior += int(abs(sp_pr - s1) <= 1)

                    p_ft = p0 @ torch.matrix_power(P_fit, dt)
                    f_ft = float((p_ft * STAGE_CENTERS).sum())
                    markov_fit_sq.append((f_ft - v1) ** 2)
                    sp_ft = int(p_ft.argmax())
                    exact_fit += int(sp_ft == s1)
                    adj_fit += int(abs(sp_ft - s1) <= 1)
                    total_trans += 1

        report["arms"][arm] = {
            "held_out_site_seasons": len(sites),
            "transitions": total_trans,
            "persistence_next_visit_rmse": round(math.sqrt(sum(persist_sq) / max(1, len(persist_sq))), 4),
            "markov_prior_next_visit_rmse": round(math.sqrt(sum(markov_prior_sq) / max(1, len(markov_prior_sq))), 4),
            "markov_fitted_cv_next_visit_rmse": round(math.sqrt(sum(markov_fit_sq) / max(1, len(markov_fit_sq))), 4),
            "empirical_mean_endpoint_rmse": round(math.sqrt(sum(emp_traj_sq) / max(1, len(emp_traj_sq))), 4),
            "markov_prior_exact_stage_acc": round(exact_prior / max(1, total_trans), 4),
            "markov_fitted_cv_exact_stage_acc": round(exact_fit / max(1, total_trans), 4),
            "markov_fitted_within_1_stage_acc": round(adj_fit / max(1, total_trans), 4),
        }

    comp = dpsm.compare_all_scenarios([0.0, 1.0, 0.0, 0.0, 0.0], days=28, env_trajectory={"temperature_c": 22.0, "humidity_pct": 85.0, "rainfall_mm_24h": 12.0})
    report["all_5_scenarios_demo"] = {
        sc: {
            "final_expected_severity": round(res["final_expected_severity"], 4),
            "final_recovery_prob": round(res["final_recovery_probability"], 4),
        }
        for sc, res in comp.items()
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    evaluate_held_site_seasons()
