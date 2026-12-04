"""Verify existing CVDDM, MCCE, DPSM, and RAG coverage across all 13 PhytoSim crops and 108 composite classes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from phytosim_v2.cvddm import PaperCVDDM  # noqa: E402
from phytosim_v2.dpsm import ContextMarkovDPSM  # noqa: E402
from phytosim_v2.mcce import BayesianMCCE  # noqa: E402
from phytosim_v4.rag_v4 import RagV4Retriever  # noqa: E402


def main() -> None:
    cov = json.loads((ROOT / "data/rag/coverage.json").read_text(encoding="utf-8"))
    comp_classes = sorted(cov["composite_class_document_counts"].keys())
    pairs = [tuple(c.split("__", 1)) for c in comp_classes]
    crops = sorted({c for c, _ in pairs if c != "general"})

    # 1. Verify PaperCVDDM 108-class forward shapes + 5 severity stages
    cv = PaperCVDDM(num_classes=len(pairs), pretrained=False)
    x = torch.randn(2, 3, 224, 224)
    out = cv(x)
    assert out["disease_logits"].shape == (2, 108)
    assert out["severity_probs"].shape == (2, 5)

    # 2. Verify BayesianMCCE across all 108 classes
    mcce = BayesianMCCE(classes=pairs)
    env = torch.tensor([[26.0, 92.0, 12.0, 42.0, 6.2, 70.0, 35.0, 110.0]])
    obs_mask = torch.tensor([[True, True, True, True, True, True, True, True]])
    m_out = mcce(out["disease_logits"][:1], out["latent"][:1], env, obs_mask)
    assert m_out["causal_posteriors"].shape == (1, 7)

    # 3. Verify ContextMarkovDPSM 5-state progression
    dpsm = ContextMarkovDPSM()
    d_out = dpsm.compare_all_scenarios([0.0, 0.4, 0.4, 0.2, 0.0], days=14, env_trajectory={"temperature_c": 26.0, "humidity_pct": 92.0})
    assert len(d_out) == 5

    # 4. Verify RAG v4 crop coverage
    ret = RagV4Retriever()
    crop_hits = {}
    for c in crops:
        res = ret.retrieve(f"What diseases and management apply to {c}?", crop=c, final_k=3)
        crop_hits[c] = bool(res.get("supported"))
    ret.close()

    report = {
        "crops_13_verified": crops,
        "composite_classes_108": len(pairs),
        "cvddm_shape_ok": True,
        "mcce_shape_ok": True,
        "dpsm_scenarios_ok": len(d_out),
        "rag_v4_13_crops_supported": crop_hits,
    }
    print(json.dumps(report, indent=2), flush=True)
    assert all(crop_hits.values()), f"Missing crop coverage in RAG v4: {crop_hits}"


if __name__ == "__main__":
    main()
