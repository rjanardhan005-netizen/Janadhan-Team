"""Seven-Category Bayesian Multi-Context Cause Engine (MCCE) with 10+ environmental features."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

CAUSAL_CATEGORIES = (
    "fungal_infection",
    "bacterial_disease",
    "viral_disease",
    "nutrient_deficiency",
    "water_stress",
    "environmental_stress",
    "mixed_cause",
)

ENV_FEATURES_10 = (
    "temperature_c",
    "humidity_pct",
    "rainfall_mm_24h",
    "soil_moisture_vwc_pct",
    "ph",
    "n_mg_kg",
    "p_mg_kg",
    "k_mg_kg",
    "region",
    "season",
)

REGIONS = ("tropical", "subtropical", "temperate", "semi_arid", "mediterranean", "unknown")
SEASONS = ("kharif_monsoon", "rabi_winter", "summer", "spring", "autumn", "unknown")

# Gaussian likelihood reference priors (mean, std) per causal category across 8 numeric ENV features
# Used as physically grounded Bayesian priors & analytical inference baseline before paired sensor fine-tuning.
CAUSE_ENV_PRIORS: dict[str, dict[str, tuple[float, float]]] = {
    "fungal_infection": {
        "temperature_c": (23.0, 5.5),
        "humidity_pct": (84.0, 10.0),
        "rainfall_mm_24h": (14.0, 14.0),
        "soil_moisture_vwc_pct": (42.0, 12.0),
        "ph": (6.3, 0.7),
        "n_mg_kg": (95.0, 35.0),
        "p_mg_kg": (42.0, 18.0),
        "k_mg_kg": (120.0, 45.0),
    },
    "bacterial_disease": {
        "temperature_c": (28.5, 5.0),
        "humidity_pct": (82.0, 11.0),
        "rainfall_mm_24h": (18.0, 16.0),
        "soil_moisture_vwc_pct": (46.0, 13.0),
        "ph": (6.4, 0.7),
        "n_mg_kg": (100.0, 38.0),
        "p_mg_kg": (40.0, 18.0),
        "k_mg_kg": (115.0, 45.0),
    },
    "viral_disease": {
        "temperature_c": (27.5, 5.5),
        "humidity_pct": (62.0, 14.0),
        "rainfall_mm_24h": (3.0, 6.0),
        "soil_moisture_vwc_pct": (30.0, 11.0),
        "ph": (6.6, 0.7),
        "n_mg_kg": (85.0, 35.0),
        "p_mg_kg": (42.0, 18.0),
        "k_mg_kg": (125.0, 45.0),
    },
    "nutrient_deficiency": {
        "temperature_c": (25.0, 6.5),
        "humidity_pct": (66.0, 15.0),
        "rainfall_mm_24h": (6.0, 10.0),
        "soil_moisture_vwc_pct": (32.0, 12.0),
        "ph": (5.2, 1.1),
        "n_mg_kg": (28.0, 18.0),
        "p_mg_kg": (14.0, 10.0),
        "k_mg_kg": (48.0, 28.0),
    },
    "water_stress": {
        "temperature_c": (33.0, 5.5),
        "humidity_pct": (38.0, 13.0),
        "rainfall_mm_24h": (0.5, 2.0),
        "soil_moisture_vwc_pct": (14.0, 7.0),
        "ph": (6.8, 0.8),
        "n_mg_kg": (75.0, 35.0),
        "p_mg_kg": (38.0, 18.0),
        "k_mg_kg": (110.0, 45.0),
    },
    "environmental_stress": {
        "temperature_c": (35.5, 6.5),
        "humidity_pct": (45.0, 18.0),
        "rainfall_mm_24h": (2.0, 12.0),
        "soil_moisture_vwc_pct": (24.0, 14.0),
        "ph": (7.4, 1.1),
        "n_mg_kg": (85.0, 40.0),
        "p_mg_kg": (40.0, 20.0),
        "k_mg_kg": (120.0, 50.0),
    },
    "mixed_cause": {
        "temperature_c": (27.0, 6.0),
        "humidity_pct": (74.0, 14.0),
        "rainfall_mm_24h": (9.0, 11.0),
        "soil_moisture_vwc_pct": (35.0, 13.0),
        "ph": (6.3, 0.9),
        "n_mg_kg": (65.0, 35.0),
        "p_mg_kg": (32.0, 18.0),
        "k_mg_kg": (95.0, 45.0),
    },
}

# Explicit etiology lookup keywords covering all 108 composite classes
def disease_to_causal_distribution(crop: str, disease: str) -> list[float]:
    """Map a (crop, disease) class deterministically onto P(C_k | d) across the 7 causal categories."""
    d = disease.lower()
    if d == "healthy":
        return [0.05, 0.03, 0.02, 0.15, 0.15, 0.50, 0.10]  # low baseline prior when healthy visual class
    if any(k in d for k in ("complex", "alternaria_and_mite", "sequelae", "huanglongbing")):
        return [0.25, 0.25, 0.10, 0.05, 0.03, 0.02, 0.30] if "huanglongbing" not in d else [0.05, 0.55, 0.05, 0.15, 0.02, 0.03, 0.15]
    if any(k in d for k in ("deficiency", "nutrient_excess", "blossom_end_rot")):
        # Blossom end rot is physiological Ca deficiency aggravated by water fluctuations
        return [0.02, 0.02, 0.01, 0.55, 0.20, 0.08, 0.12] if "blossom_end_rot" in d else [0.02, 0.02, 0.01, 0.80, 0.04, 0.06, 0.05]
    if any(k in d for k in ("drought",)):
        return [0.02, 0.01, 0.01, 0.05, 0.78, 0.08, 0.05]
    if any(k in d for k in ("abiotic", "sunburn", "herbicide", "leaf_reddening")):
        return [0.04, 0.02, 0.02, 0.10, 0.10, 0.62, 0.10]
    if any(k in d for k in ("virus", "tungro", "rosette", "stripe", "viral", "variegation")):
        return [0.02, 0.03, 0.84, 0.02, 0.02, 0.02, 0.05]
    if any(k in d for k in ("bacterial", "scald")):
        return [0.06, 0.82, 0.02, 0.02, 0.02, 0.02, 0.04]
    if any(k in d for k in ("mite", "aphid", "armyworm", "leafminer", "jassid", "leaffolder", "insect", "pest", "pod_borer", "nematode", "scale")):
        # Pest/biotic stress often interacts with secondary environmental/fungal stress -> mixed_cause + env/fungal
        return [0.18, 0.06, 0.12, 0.04, 0.05, 0.15, 0.40]
    if any(k in d for k in ("yellow_leaf", "spot", "scorch")):
        # Leaf spot/yellowing may reflect fungal or mixed stress depending on humidity/nutrients
        if d == "yellow_leaf":
            return [0.18, 0.08, 0.25, 0.24, 0.06, 0.06, 0.13]
        return [0.76, 0.08, 0.02, 0.03, 0.02, 0.02, 0.07]
    # Fungal / oomycete infections: blight, rust, scab, mildew, rot, wilt, esca, mold
    return [0.82, 0.05, 0.01, 0.02, 0.02, 0.02, 0.06]


class BayesianMCCE(nn.Module):
    """Bayesian Multi-Context Cause Engine fusing CVDDM disease probabilities & latent visual features
    with standardized 10-feature environmental/weather/soil/region/season measurements.
    """

    def __init__(self, classes: list[tuple[str, str]], visual_dim: int = 512) -> None:
        super().__init__()
        self.classes = list(classes)
        self.num_causes = len(CAUSAL_CATEGORIES)
        prior_mat = torch.tensor(
            [disease_to_causal_distribution(c, d) for c, d in self.classes],
            dtype=torch.float32,
        )
        prior_mat = prior_mat / prior_mat.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        self.register_buffer("class_to_cause", prior_mat)  # (K, 7)

        # Gaussian Naive-Bayes sensor likelihood parameters (7 causes x 8 continuous features)
        means = torch.tensor(
            [[CAUSE_ENV_PRIORS[c][k][0] for k in ENV_FEATURES_10[:8]] for c in CAUSAL_CATEGORIES],
            dtype=torch.float32,
        )
        stds = torch.tensor(
            [[CAUSE_ENV_PRIORS[c][k][1] for k in ENV_FEATURES_10[:8]] for c in CAUSAL_CATEGORIES],
            dtype=torch.float32,
        )
        self.env_means = nn.Parameter(means)
        self.env_log_stds = nn.Parameter(stds.log())

        # Region and season prior adjustments (6 regions x 7 causes, 6 seasons x 7 causes)
        region_logits = torch.zeros(len(REGIONS), self.num_causes)
        # Tropical / Subtropical favor bacterial/fungal; semi-arid favors water/environmental stress
        region_logits[0] = torch.tensor([0.35, 0.35, 0.15, 0.0, -0.2, -0.1, 0.1])
        region_logits[1] = torch.tensor([0.25, 0.20, 0.20, 0.0, 0.0, 0.05, 0.1])
        region_logits[2] = torch.tensor([0.30, 0.05, 0.05, 0.0, -0.1, 0.0, 0.05])
        region_logits[3] = torch.tensor([-0.2, -0.2, 0.15, 0.10, 0.55, 0.45, 0.15])
        region_logits[4] = torch.tensor([0.20, 0.05, 0.05, 0.0, 0.20, 0.15, 0.05])
        self.region_logits = nn.Parameter(region_logits)

        season_logits = torch.zeros(len(SEASONS), self.num_causes)
        season_logits[0] = torch.tensor([0.45, 0.40, 0.10, 0.05, -0.35, -0.15, 0.15])  # kharif_monsoon
        season_logits[1] = torch.tensor([0.20, -0.10, 0.05, 0.05, 0.0, 0.05, 0.0])     # rabi_winter
        season_logits[2] = torch.tensor([-0.25, -0.20, 0.15, 0.05, 0.55, 0.55, 0.10])  # summer
        self.season_logits = nn.Parameter(season_logits)

        # Learnable visual-likelihood correction head (residual Gaussian calibration when paired data exists)
        self.visual_cause_head = nn.Sequential(
            nn.Linear(visual_dim + 10, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, self.num_causes),
        )
        # Initialize residual visual correction tiny so exact Bayes priors dominate when unpaired
        nn.init.zeros_(self.visual_cause_head[-1].weight)
        nn.init.zeros_(self.visual_cause_head[-1].bias)
        self.env_weight = nn.Parameter(torch.tensor(0.35))

    @staticmethod
    def encode_region_season(region: str | None, season: str | None) -> tuple[int, int]:
        r = (region or "unknown").strip().lower().replace("-", "_").replace(" ", "_")
        s = (season or "unknown").strip().lower().replace("-", "_").replace(" ", "_")
        r_idx = REGIONS.index(r) if r in REGIONS else REGIONS.index("unknown")
        s_idx = SEASONS.index(s) if s in SEASONS else SEASONS.index("unknown")
        return r_idx, s_idx

    @staticmethod
    def impute_seasonal_environment(
        env_raw: torch.Tensor,
        observed_mask: torch.Tensor,
        crop_seasonal_means: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fill missing numeric ENV features with crop-specific seasonal means (paper spec) or neutral defaults."""
        defaults = torch.tensor([25.0, 70.0, 5.0, 32.0, 6.4, 80.0, 40.0, 115.0], device=env_raw.device, dtype=env_raw.dtype)
        fill = crop_seasonal_means if crop_seasonal_means is not None else defaults
        return torch.where(observed_mask, env_raw, fill)

    def forward(
        self,
        disease_logits: torch.Tensor,
        visual_latent: torch.Tensor,
        env_numeric: torch.Tensor,
        observed_mask: torch.Tensor,
        region_idx: torch.Tensor | None = None,
        season_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Compute exact Bayesian posterior P(C_k | V, E) across 7 causal categories."""
        safe_logits = torch.nan_to_num(disease_logits, nan=0.0, posinf=30.0, neginf=-30.0)
        safe_visual = torch.nan_to_num(visual_latent, nan=0.0, posinf=0.0, neginf=0.0)
        effective_mask = observed_mask.bool() & torch.isfinite(env_numeric)
        safe_env = torch.where(effective_mask, env_numeric, torch.zeros_like(env_numeric))

        disease_probs = F.softmax(safe_logits, dim=-1)  # (B, K)
        visual_cause_prior = (disease_probs @ self.class_to_cause).clamp_min(1e-8)  # (B, 7)
        log_prior = visual_cause_prior.log()

        # Gaussian Naive-Bayes log-likelihood over observed weather & soil features: sum_j log N(e_j; mu_{k,j}, sigma_{k,j}^2)
        stds = self.env_log_stds.exp().clamp_min(1e-3)  # (7, 8)
        diff = ((safe_env.unsqueeze(1) - self.env_means.unsqueeze(0)) / stds.unsqueeze(0)).clamp(-20.0, 20.0)  # (B, 7, 8)
        log_pdf = -0.5 * (diff ** 2 + 2.0 * self.env_log_stds.unsqueeze(0) + math.log(2.0 * math.pi))
        obs = effective_mask.unsqueeze(1).float()  # (B, 1, 8)
        env_log_lik = (log_pdf * obs).sum(dim=-1) / obs.sum(dim=-1).clamp_min(1.0)
        has_env = effective_mask.any(dim=-1, keepdim=True).float()
        env_log_lik = env_log_lik * has_env * self.env_weight.clamp(0.05, 2.0)

        if region_idx is not None:
            log_prior = log_prior + self.region_logits[region_idx]
        if season_idx is not None:
            log_prior = log_prior + self.season_logits[season_idx]

        # Normalized context vector zeroing unobserved env features (no fabricated values) + region/season scalars
        raw_norm_env = ((safe_env - self.env_means.mean(dim=0)) / self.env_means.std(dim=0).clamp_min(1.0)).clamp(-20.0, 20.0)
        norm_env = torch.where(effective_mask, raw_norm_env, torch.zeros_like(raw_norm_env))
        r_feat = (region_idx.float().unsqueeze(-1) / max(1, len(REGIONS) - 1)) if region_idx is not None else torch.ones_like(norm_env[:, :1])
        s_feat = (season_idx.float().unsqueeze(-1) / max(1, len(SEASONS) - 1)) if season_idx is not None else torch.ones_like(norm_env[:, :1])
        ctx_vec = torch.cat([norm_env, r_feat, s_feat], dim=-1)  # (B, 10)
        residual_lik = self.visual_cause_head(torch.cat([safe_visual, ctx_vec], dim=-1)) * has_env

        posterior_logits = log_prior + env_log_lik + residual_lik
        causal_posteriors = F.softmax(posterior_logits, dim=-1)
        entropy = -(causal_posteriors * causal_posteriors.clamp_min(1e-9).log()).sum(dim=-1)
        env_risk = self.compute_environmental_risk(safe_env, effective_mask)
        return {
            "causal_posteriors": causal_posteriors,
            "posterior_logits": posterior_logits,
            "entropy": entropy,
            "disease_confidence": disease_probs.max(dim=-1).values,
            "environmental_risk": env_risk,
            "context_embedding": torch.cat([safe_visual, causal_posteriors, ctx_vec], dim=-1),
        }

    @staticmethod
    def compute_environmental_risk(env: torch.Tensor, observed_mask: torch.Tensor) -> torch.Tensor:
        """Compute physical foliar/abiotic stress risk index in [0, 1] using only observed measurements."""
        effective_mask = observed_mask.bool() & torch.isfinite(env)
        safe_env = torch.where(effective_mask, env, torch.zeros_like(env))
        temp, rh, rain, moist, _ph, n, p, k = safe_env.unbind(dim=-1)
        obs_temp, obs_rh, obs_rain, obs_moist, _obs_ph, obs_n, obs_p, obs_k = effective_mask.unbind(dim=-1)

        rh_risk = ((rh - 65.0) / 30.0).clamp(0.0, 1.0)
        temp_risk = (1.0 - ((temp - 24.0).abs() / 16.0)).clamp(0.0, 1.0)
        both_temp_rh = obs_temp & obs_rh
        only_rh = obs_rh & (~obs_temp)
        only_temp = obs_temp & (~obs_rh)
        foliar_comp = torch.where(
            both_temp_rh,
            rh_risk * temp_risk,
            torch.where(only_rh, rh_risk, torch.where(only_temp, temp_risk, torch.zeros_like(temp))),
        )
        foliar_w = torch.where(obs_rh | obs_temp, torch.full_like(temp, 0.35), torch.zeros_like(temp))

        rain_risk = (rain / 25.0).clamp(0.0, 1.0)
        rain_w = torch.where(obs_rain, torch.full_like(rain, 0.25), torch.zeros_like(rain))

        drought_risk = ((20.0 - moist) / 15.0).clamp(0.0, 1.0)
        drought_w = torch.where(obs_moist, torch.full_like(moist, 0.20), torch.zeros_like(moist))

        n_def = torch.where(obs_n, (50.0 - n).clamp_min(0.0) / 50.0, torch.zeros_like(n))
        p_def = torch.where(obs_p, (25.0 - p).clamp_min(0.0) / 25.0, torch.zeros_like(p))
        k_def = torch.where(obs_k, (80.0 - k).clamp_min(0.0) / 80.0, torch.zeros_like(k))
        npk_count = obs_n.float() + obs_p.float() + obs_k.float()
        npk_deficit = (n_def + p_def + k_def) / npk_count.clamp_min(1.0)
        npk_w = torch.where(npk_count > 0, torch.full_like(n, 0.20), torch.zeros_like(n))

        total_w = foliar_w + rain_w + drought_w + npk_w
        weighted_sum = foliar_w * foliar_comp + rain_w * rain_risk + drought_w * drought_risk + npk_w * npk_deficit
        has_risk_obs = total_w > 0
        raw_risk = torch.where(has_risk_obs, (weighted_sum / total_w.clamp_min(1e-6)).clamp(0.0, 1.0), torch.full_like(temp, 0.5))
        return raw_risk


def _describe_observed_feature(feature: str, value: float, z_score: float, top_cause: str) -> str:
    """Return a concise physical note explaining how an observed feature relates to the probable cause."""
    if abs(z_score) <= 1.2:
        fit = f"aligns closely with {top_cause} priors (z={z_score:+.2f})"
    elif abs(z_score) <= 2.0:
        fit = f"is moderately consistent with {top_cause} priors (z={z_score:+.2f})"
    else:
        fit = f"diverges from typical {top_cause} priors (z={z_score:+.2f})"

    if feature == "humidity_pct" and value >= 80.0:
        return f"High relative humidity ({value:.1f}%) favors foliar moisture-dependent pathogens; {fit}."
    if feature == "humidity_pct" and value <= 45.0:
        return f"Low relative humidity ({value:.1f}%) indicates dry air / evaporative stress; {fit}."
    if feature == "rainfall_mm_24h" and value >= 10.0:
        return f"Recent 24h rainfall ({value:.1f} mm) supports splash dispersal and leaf wetness; {fit}."
    if feature == "soil_moisture_vwc_pct" and value <= 20.0:
        return f"Low soil moisture ({value:.1f}% VWC) indicates root-zone water deficit; {fit}."
    if feature == "temperature_c" and value >= 34.0:
        return f"Elevated temperature ({value:.1f} C) increases thermal/abiotic stress; {fit}."
    if feature == "ph" and (value <= 5.5 or value >= 7.8):
        return f"Soil pH ({value:.2f}) is outside the optimal 5.8-7.2 range, potentially limiting nutrient availability; {fit}."
    if feature in ("n_mg_kg", "p_mg_kg", "k_mg_kg"):
        thresholds = {"n_mg_kg": 50.0, "p_mg_kg": 25.0, "k_mg_kg": 80.0}
        if value < thresholds[feature]:
            return f"Low {feature} ({value:.1f} mg/kg) suggests potential macronutrient depletion; {fit}."
    return f"Observed {feature}={value:.2f} {fit}."


def explain_causes(
    crop: str,
    disease: str,
    disease_logits: torch.Tensor | list[float] | tuple[float, ...] | None = None,
    visual_latent: torch.Tensor | list[float] | tuple[float, ...] | None = None,
    env: dict[str, Any] | None = None,
    region: str = "unknown",
    season: str = "unknown",
    *,
    classes: list[tuple[str, str]] | None = None,
    model: BayesianMCCE | None = None,
) -> dict[str, Any]:
    """Run non-LLM Bayesian MCCE cause analysis and return a JSON-serializable explanation."""
    env_dict = dict(env) if isinstance(env, dict) else {}

    eff_region = region if (region and str(region).strip().lower() != "unknown") else str(env_dict.get("region") or "unknown")
    eff_season = season if (season and str(season).strip().lower() != "unknown") else str(env_dict.get("season") or "unknown")
    r_norm = (eff_region or "unknown").strip().lower().replace("-", "_").replace(" ", "_")
    s_norm = (eff_season or "unknown").strip().lower().replace("-", "_").replace(" ", "_")
    r_known = r_norm in REGIONS[:-1]
    s_known = s_norm in SEASONS[:-1]

    if visual_latent is None:
        vis_tensor = torch.zeros((1, 512), dtype=torch.float32)
    else:
        vis_tensor = torch.as_tensor(visual_latent, dtype=torch.float32)
        if vis_tensor.ndim == 1:
            vis_tensor = vis_tensor.unsqueeze(0)
        vis_tensor = torch.nan_to_num(vis_tensor, nan=0.0, posinf=0.0, neginf=0.0)
    visual_dim = int(vis_tensor.shape[-1])

    if disease_logits is None:
        logits_tensor = torch.zeros((1, 1), dtype=torch.float32)
    else:
        logits_tensor = torch.as_tensor(disease_logits, dtype=torch.float32)
        if logits_tensor.ndim == 1:
            logits_tensor = logits_tensor.unsqueeze(0)
        logits_tensor = torch.nan_to_num(logits_tensor, nan=0.0, posinf=30.0, neginf=-30.0)
    num_classes = int(logits_tensor.shape[-1])

    if model is not None:
        mcce = model
    else:
        if classes is not None and len(classes) == num_classes:
            cls_list = list(classes)
            mcce = BayesianMCCE(cls_list, visual_dim=visual_dim)
        elif num_classes == 1:
            mcce = BayesianMCCE([(crop, disease)], visual_dim=visual_dim)
        else:
            # Place target (crop, disease) at the predicted argmax index and use uniform priors elsewhere
            pred_idx = int(logits_tensor[0].argmax().item())
            cls_list = [("unknown", "unknown") for _ in range(num_classes)]
            cls_list[pred_idx] = (crop, disease)
            mcce = BayesianMCCE(cls_list, visual_dim=visual_dim)
            uniform_prior = torch.full((7,), 1.0 / 7.0, dtype=torch.float32)
            for idx in range(num_classes):
                if idx != pred_idx:
                    mcce.class_to_cause[idx] = uniform_prior

    mcce.eval()

    env_vals = [0.0] * 8
    obs_flags = [False] * 8
    missing_features: list[str] = []
    for j, feat in enumerate(ENV_FEATURES_10[:8]):
        raw_val = env_dict.get(feat)
        if raw_val is None or isinstance(raw_val, bool):
            missing_features.append(feat)
            continue
        try:
            fval = float(raw_val)
        except (TypeError, ValueError):
            missing_features.append(feat)
            continue
        if not math.isfinite(fval):
            missing_features.append(feat)
            continue
        env_vals[j] = fval
        obs_flags[j] = True

    if not r_known:
        missing_features.append("region")
    if not s_known:
        missing_features.append("season")

    env_tensor = torch.tensor([env_vals], dtype=torch.float32)
    mask_tensor = torch.tensor([obs_flags], dtype=torch.bool)
    r_idx_val, s_idx_val = mcce.encode_region_season(eff_region, eff_season)
    r_tensor = torch.tensor([r_idx_val], dtype=torch.long)
    s_tensor = torch.tensor([s_idx_val], dtype=torch.long)

    with torch.no_grad():
        out = mcce(logits_tensor, vis_tensor, env_tensor, mask_tensor, r_tensor, s_tensor)
        probs = out["causal_posteriors"][0].tolist()
        entropy = float(out["entropy"][0].item())
        env_risk = float(out["environmental_risk"][0].item())
        disease_conf = float(out["disease_confidence"][0].item())
        visual_prior = disease_to_causal_distribution(crop, disease)

    causal_posteriors = {cat: round(float(probs[i]), 6) for i, cat in enumerate(CAUSAL_CATEGORIES)}
    ranked_indices = sorted(range(len(CAUSAL_CATEGORIES)), key=lambda i: probs[i], reverse=True)
    top_idx = ranked_indices[0]
    top_cause = CAUSAL_CATEGORIES[top_idx]
    top_prob = float(probs[top_idx])

    observed_numeric_feats = [ENV_FEATURES_10[j] for j, flag in enumerate(obs_flags) if flag]
    evidence_sources = ["visual_disease_prior"]
    if observed_numeric_feats:
        evidence_sources.append("environmental_measurements")
    if r_known:
        evidence_sources.append("region_prior")
    if s_known:
        evidence_sources.append("season_prior")

    top_factors = [
        {
            "cause": CAUSAL_CATEGORIES[i],
            "probability": round(float(probs[i]), 6),
            "visual_prior": round(float(visual_prior[i]), 6),
            "status": "probable_hypothesis",
            "evidence_sources": list(evidence_sources),
        }
        for i in ranked_indices[:3]
    ]

    contributing_factors: list[dict[str, Any]] = []
    with torch.no_grad():
        means_top = mcce.env_means[top_idx].tolist()
        stds_top = mcce.env_log_stds[top_idx].exp().clamp_min(1e-3).tolist()
        reg_shift = float(mcce.region_logits[r_idx_val, top_idx].item())
        sea_shift = float(mcce.season_logits[s_idx_val, top_idx].item())

    for j, feat in enumerate(ENV_FEATURES_10[:8]):
        if not obs_flags[j]:
            continue
        val = env_vals[j]
        z = (val - means_top[j]) / stds_top[j]
        if abs(z) <= 1.2:
            alignment = "supports_probable_cause"
        elif abs(z) <= 2.0:
            alignment = "moderately_consistent"
        else:
            alignment = "diverges_from_probable_cause"
        contributing_factors.append(
            {
                "feature": feat,
                "value": val,
                "z_score_vs_top_cause": round(float(z), 4),
                "alignment": alignment,
                "relationship_status": "probable_contributing_factor",
                "note": _describe_observed_feature(feat, val, z, top_cause),
            }
        )

    if r_known:
        contributing_factors.append(
            {
                "feature": "region",
                "value": r_norm,
                "prior_log_shift": round(reg_shift, 4),
                "alignment": "supports_probable_cause" if reg_shift > 0 else ("neutral" if reg_shift == 0 else "reduces_prior_weight"),
                "relationship_status": "probable_contextual_modifier",
                "note": f"Region '{r_norm}' applies a log-prior shift of {reg_shift:+.2f} for {top_cause}.",
            }
        )
    if s_known:
        contributing_factors.append(
            {
                "feature": "season",
                "value": s_norm,
                "prior_log_shift": round(sea_shift, 4),
                "alignment": "supports_probable_cause" if sea_shift > 0 else ("neutral" if sea_shift == 0 else "reduces_prior_weight"),
                "relationship_status": "probable_contextual_modifier",
                "note": f"Season '{s_norm}' applies a log-prior shift of {sea_shift:+.2f} for {top_cause}.",
            }
        )

    obs_count = len(ENV_FEATURES_10) - len(missing_features)
    obs_summary = (
        f"Evaluated {obs_count}/{len(ENV_FEATURES_10)} environmental/context features"
        if obs_count > 0
        else "No environmental or region/season features were observed (0/10); posterior relies solely on the visual disease prior"
    )
    missing_summary = (
        f" Missing features ({len(missing_features)}): {', '.join(missing_features)} (masked out without fabricating values)."
        if missing_features
        else " All 10 environmental/context features were observed."
    )
    explanation = (
        f"For {crop} ({disease}, visual confidence={disease_conf:.2f}), the highest-ranked probable causal category is "
        f"'{top_cause}' (posterior={top_prob:.3f}, entropy={entropy:.3f}). "
        f"{obs_summary}.{missing_summary} "
        f"This is a probabilistic hypothesis rather than a confirmed causal diagnosis."
    )
    disclaimer = (
        "Non-confirmatory Bayesian inference: MCCE estimates probable causal categories and probable contributing "
        "environmental factors from visual predictions and observed sensor/context inputs. These outputs are NOT "
        "confirmed causal diagnoses; laboratory testing (e.g., microscopy, PCR/ELISA, or soil/tissue assay) and "
        "field inspection are required for confirmation."
    )

    return {
        "crop": crop,
        "disease": disease,
        "causal_posteriors": causal_posteriors,
        "top_factors": top_factors,
        "contributing_factors": contributing_factors,
        "missing_features": missing_features,
        "uncertainty_entropy": round(entropy, 6),
        "environmental_risk": round(env_risk, 6),
        "explanation": explanation,
        "disclaimer": disclaimer,
    }
