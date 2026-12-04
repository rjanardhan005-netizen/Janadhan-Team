"""End-to-end integration test: Leaf Image -> Trained PaperCVDDM -> Bayesian MCCE -> AKM V4 + RAG -> DPSM."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from phytosim_v2.dpsm import ContextMarkovDPSM, SEVERITY_STATES  # noqa: E402
from phytosim_v2.mcce import CAUSAL_CATEGORIES, BayesianMCCE  # noqa: E402
from phytosim_v4.controller import PhytoSimController  # noqa: E402
from phytosim_v4.cvddm_infer import PaperCVDDMPredictor  # noqa: E402
from phytosim_v4.rag_v4 import RagV4Retriever  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description="Verify complete E2E workflow across all PhytoSim modules")
    p.add_argument("--cvddm-ckpt", type=Path, default=ROOT / "runs/cvddm-v4/best.pt")
    p.add_argument("--akm-model", type=Path, default=ROOT / "runs/akm-v4/full_lora/merged_hf")
    p.add_argument("--output", type=Path, default=ROOT / "runs/akm-v4/eval/e2e_workflow_verification.json")
    args = p.parse_args()

    # 1. Strictly load TRAINED PaperCVDDM checkpoint (fails if missing/untrained)
    pred = PaperCVDDMPredictor(args.cvddm_ckpt)
    assert not pred.synthetic_test and pred.epoch >= 0, "CVDDM checkpoint must be a trained non-synthetic model!"

    # 2. Load real held-out test images across multiple crops
    test_csv = ROOT / "data/manifests/images_test.csv"
    with test_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    samples: list[dict[str, str]] = []
    seen_crops: set[str] = set()
    for r in rows:
        cr = r["crop"]
        if cr in ("tomato", "potato", "rice", "corn", "apple") and cr not in seen_crops and "healthy" not in r["disease"].lower():
            if (ROOT / r["image"]).exists():
                samples.append(r)
                seen_crops.add(cr)
        if len(samples) >= 5:
            break

    # 3. Load AKM V4 merged weights + Offline RAG v4 + BayesianMCCE + ContextMarkovDPSM
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(str(args.akm_model), local_files_only=True)
    akm_m = AutoModelForCausalLM.from_pretrained(str(args.akm_model), torch_dtype=dtype, local_files_only=True).to(device)
    akm_m.eval()

    @torch.inference_mode()
    def gen_fn(messages: list[dict[str, str]], max_new: int = 240) -> str:
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inp = tok(prompt, return_tensors="pt").to(device)
        out = akm_m.generate(**inp, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, inp["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    ret = RagV4Retriever()
    ctrl = PhytoSimController(ret, gen_fn)
    mcce = BayesianMCCE(pred.classes, visual_dim=512)
    dpsm = ContextMarkovDPSM()

    env_obs = {"temperature_c": 24.0, "humidity_pct": 88.0, "rainfall_mm_24h": 14.0, "soil_moisture_vwc_pct": 42.0, "ph": 6.2, "n_mg_kg": 110.0, "p_mg_kg": 45.0, "k_mg_kg": 130.0}
    env_t = torch.tensor([[env_obs["temperature_c"], env_obs["humidity_pct"], env_obs["rainfall_mm_24h"], env_obs["soil_moisture_vwc_pct"], env_obs["ph"], env_obs["n_mg_kg"], env_obs["p_mg_kg"], env_obs["k_mg_kg"]]], dtype=torch.float32)
    obs_t = torch.ones((1, 8), dtype=torch.bool)
    r_idx, s_idx = BayesianMCCE.encode_region_season("south_asia", "kharif")

    workflows: list[dict[str, Any]] = []
    try:
        for row in samples:
            img = Image.open(ROOT / row["image"]).convert("RGB")
            vis_out = pred.diagnose(img, env=env_obs)

            # MCCE posterior
            mc_out = mcce(
                vis_out["disease_logits"], vis_out["latent"], env_t, obs_t,
                torch.tensor([r_idx]), torch.tensor([s_idx]),
            )
            post = mc_out["causal_posteriors"][0].detach().tolist()
            top_c = int(max(range(len(post)), key=lambda i: post[i]))

            # AKM V4 explanation using CVDDM + MCCE context + RAG
            query = (
                f"CVDDM predicts {vis_out['crop']} {vis_out['disease']} with confidence {vis_out['confidence']} "
                f"and severity {vis_out['severity_stage']}. Explain the likely cause and preventive IPM management."
            )
            akm_res = ctrl.handle(
                query,
                crop=vis_out["crop"],
                tool_context={
                    "cvddm": {"crop": vis_out["crop"], "disease": vis_out["disease"], "confidence": vis_out["confidence"], "severity": vis_out["severity_stage"]},
                    "mcce": {"top_causal_factor": CAUSAL_CATEGORIES[top_c], "posterior": round(float(post[top_c]), 4), "environmental_risk": round(float(mc_out["environmental_risk"][0]), 3)},
                },
                max_new_tokens=220,
            )

            # DPSM 14-day progression simulation across scenarios
            p0 = vis_out["severity_stage_probs"]
            comp = dpsm.compare_all_scenarios(
                p0, days=14,
                env_trajectory={"temperature_c": env_obs["temperature_c"], "humidity_pct": env_obs["humidity_pct"], "rainfall_mm_24h": env_obs["rainfall_mm_24h"]},
            )
            workflows.append({
                "ground_truth": {"crop": row["crop"], "disease": row["disease"], "image": row["image"]},
                "cvddm_prediction": {
                    "crop": vis_out["crop"], "disease": vis_out["disease"],
                    "confidence": vis_out["confidence"], "severity_stage": vis_out["severity_stage"],
                    "top1_match": (vis_out["crop"] == row["crop"] and vis_out["disease"] == row["disease"]),
                },
                "mcce_top_cause": {"factor": CAUSAL_CATEGORIES[top_c], "posterior": round(float(post[top_c]), 4), "env_risk": round(float(mc_out["environmental_risk"][0]), 3)},
                "akm_v4": {"route": akm_res["route"], "component": akm_res["component"], "citations": len(akm_res.get("citations", [])), "answer": akm_res["answer"]},
                "dpsm_14d": {sc: round(res["final_expected_severity"], 4) for sc, res in comp.items()},
            })
    finally:
        ret.close()

    report = {
        "cvddm_checkpoint": str(args.cvddm_ckpt),
        "cvddm_epoch": pred.epoch + 1,
        "cvddm_best_val_loss": pred.best_loss,
        "akm_model": str(args.akm_model),
        "tested_samples": len(workflows),
        "cvddm_top1_matches": sum(int(w["cvddm_prediction"]["top1_match"]) for w in workflows),
        "workflows": workflows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"E2E_WORKFLOW_VERIFIED: {report['cvddm_top1_matches']}/{report['tested_samples']} vision matches | ckpt_ep={report['cvddm_epoch']}", flush=True)


if __name__ == "__main__":
    main()
