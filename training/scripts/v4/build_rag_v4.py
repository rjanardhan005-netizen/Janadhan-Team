"""Build Offline Hybrid RAG v4 (SQLite + FAISS 384-dim + BM25 + 7 Collections, 300-400 tok chunks w/ 50-tok overlap)."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

import faiss
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/data"))
from bge_embedder import BgeSmallEmbedder  # noqa: E402

RAG_V4_DIR = ROOT / "data/rag_v4"
V4_SOURCES = ROOT / "data/v4_sources"
BGE_DIR = ROOT / "data/rag/models/bge-small-en-v1.5"

# Clean curated Indian & PhytoSim authoritative summaries covering Indian crops & modules
PHYTO_PROJECT_DOCS = [
    {
        "collection": "phytosim_project_knowledge",
        "crop": "general",
        "disease": "cvddm_spec",
        "pathogen": "",
        "source_name": "PhytoSim Architecture Spec (CVDDM)",
        "source_url": "local://src/phytosim_v2/cvddm.py",
        "region": "global",
        "text": (
            "CVDDM (Computer Vision Disease Detection Model) is a hybrid CNN-Transformer classifier over 13 crops and 108 composite crop-disease classes, "
            "with a 5-stage Coral ordinal severity head (Stage 0 Healthy, Stage 1 Mild, Stage 2 Moderate, Stage 3 Severe, Stage 4 Critical). "
            "Validated DINO test results (PhytoSim-PaperCVDDM-01): 94.52% accuracy across 108 classes, 97.35% exact severity stage accuracy (MAE 0.0353). "
            "CVDDM outputs probabilistic class confidences and discrete severity stages; low-margin predictions (e.g., 0.45 vs 0.43) require uncertainty handling and visual confirmation, never claiming a confirmed laboratory diagnosis."
        ),
    },
    {
        "collection": "phytosim_project_knowledge",
        "crop": "general",
        "disease": "mcce_dpsm_spec",
        "pathogen": "",
        "source_name": "PhytoSim Architecture Spec (MCCE & DPSM)",
        "source_url": "local://src/phytosim_v2/dpsm.py",
        "region": "global",
        "text": (
            "MCCE (Multimodal Contextual Cause Engine) computes Bayesian cause posteriors across 7 categories (fungal, bacterial, viral, nutrient_deficiency, water_stress, abiotic_environmental, mixed_cause) "
            "by combining CVDDM disease class distributions with 10 environmental/soil/regional features while explicitly tracking missing sensor inputs. "
            "DPSM (ContextMarkovDPSM) is a 5-state adjacent-transition Markov simulator over healthy, mild, moderate, severe, and critical states across 5 management scenarios. "
            "When environmental or field calibration parameters are missing or unvalidated for a specific crop-location pair, DPSM forecasts must be labeled experimental rather than exact field predictions."
        ),
    },
    {
        "collection": "indian_agricultural_recommendations",
        "crop": "sugarcane",
        "disease": "red_rot",
        "pathogen": "Colletotrichum falcatum",
        "source_name": "ICAR / TNAU Sugarcane Pathology Reference",
        "source_url": "https://agritech.tnau.ac.in/",
        "region": "India",
        "text": (
            "Sugarcane red rot is a destructive fungal disease caused by Colletotrichum falcatum (teleomorph Glomerella tucumanensis). "
            "Symptoms appear after monsoon onset: yellowing and drying of third or fourth crown leaves from margins, followed by reddish discoloration of split internal stalk pith interrupted by characteristic transverse white bands/patches and a sour alcoholic odor. "
            "Indian management (ICAR/TNAU): use healthy disease-free setts from resistant varieties, rogue infected clumps, maintain field drainage, practice crop rotation with rice or green manure, and avoid ratooning heavily infected fields. Exact registered fungicide formulations and labels must be verified locally."
        ),
    },
    {
        "collection": "indian_agricultural_recommendations",
        "crop": "groundnut",
        "disease": "tikka_leaf_spot",
        "pathogen": "Cercospora arachidicola / Nothopassalora personata",
        "source_name": "ICAR-DGR / TNAU Groundnut Extension Summary",
        "source_url": "https://agritech.tnau.ac.in/",
        "region": "India",
        "text": (
            "Groundnut (peanut) early and late leaf spots (Tikka disease) are caused by Cercospora arachidicola (circular brown lesions with yellow halo) and Nothopassalora personata (dark brown-black circular spots mainly on lower leaf surface without prominent halo). "
            "Groundnut rust is caused by Puccinia arachidis, forming orange-brown pustules on lower leaflets. "
            "Indian Kharif/Rabi management: remove volunteer groundnut plants and crop debris, practice cereal crop rotation, adopt recommended spacing for canopy airflow, grow tolerant cultivars, and consult State Agricultural University / KVK recommendations for labeled protectants."
        ),
    },
]


def chunk_words(text: str, min_words: int = 80, max_words: int = 340, overlap_words: int = 50) -> list[str]:
    words = text.split()
    if len(words) < 25:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]
    out = []
    step = max(60, max_words - overlap_words)
    for start in range(0, len(words), step):
        seg = words[start : start + max_words]
        if len(seg) < min_words and out:
            break
        out.append(" ".join(seg))
    return out


def format_plantexpert_card(card: dict[str, Any]) -> list[dict[str, Any]]:
    crop = str(card.get("crop", {}).get("common_name") or "general").lower().strip()
    if crop == "pepper":
        crop = "chilli"
    cond = str(card.get("condition", {}).get("common_name") or "general").lower().strip()
    pathogen = str(card.get("condition", {}).get("scientific_name") or "").strip()
    sym = card.get("symptoms") or {}
    sym_txt = " ".join(s for k in ("leaves", "stems", "fruit", "whole_plant", "signs_microscopic_or_visible") for s in (sym.get(k) or []))
    env = card.get("environmental_risk") or {}
    risk_txt = ", ".join(env.get("risk_factors") or [])
    mgmt = card.get("management") or {}
    cult = " ".join(mgmt.get("cultural") or [])
    bio = " ".join(mgmt.get("biological") or [])
    chem = " ".join(mgmt.get("chemical") or [])
    look = " ".join(
        f"Lookalike {l.get('condition_name')}: " + " ".join(l.get("key_differences") or [])
        for l in (card.get("lookalikes") or [])
    )

    docs = []
    p_text = (
        f"Crop: {crop}. Condition: {cond}. Scientific pathogen/cause: {pathogen or card.get('issue_type')}. "
        f"Transmission & dispersal: {', '.join((card.get('transmission') or {}).get('dispersal') or [])}. "
        f"Environmental risk factors: {risk_txt}. "
        f"Key symptoms: {sym_txt}"
    ).strip()
    docs.append({
        "collection": "plant_pathology", "crop": crop, "disease": cond, "pathogen": pathogen,
        "source_name": "PlantExpertVQA Disease KB (CC-BY-4.0)",
        "source_url": "https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA",
        "region": "global", "text": p_text,
    })
    if look or sym_txt:
        docs.append({
            "collection": "symptoms_and_differentiation", "crop": crop, "disease": cond, "pathogen": pathogen,
            "source_name": "PlantExpertVQA Differential KB (CC-BY-4.0)",
            "source_url": "https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA",
            "region": "global", "text": f"{crop.title()} {cond} ({pathogen}) symptoms: {sym_txt} {look}".strip(),
        })
    if cult or bio or chem:
        docs.append({
            "collection": "treatment_and_prevention", "crop": crop, "disease": cond, "pathogen": pathogen,
            "source_name": "PlantExpertVQA IPM Guide (CC-BY-4.0)",
            "source_url": "https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA",
            "region": "global", "text": f"Management for {crop} {cond} ({pathogen}): Cultural: {cult} Biological: {bio} Chemical active ingredients (follow label): {chem}".strip(),
        })
    return docs


def main() -> None:
    RAG_V4_DIR.mkdir(parents=True, exist_ok=True)
    raw_chunks: list[dict[str, Any]] = []
    seen_sig: set[str] = set()

    def add_doc(d: dict[str, Any]) -> None:
        txt = re.sub(r"\s+", " ", str(d["text"])).strip()
        for ch in chunk_words(txt, min_words=45, max_words=340, overlap_words=50):
            sig = ch[:140].lower()
            if sig in seen_sig:
                continue
            seen_sig.add(sig)
            raw_chunks.append({
                "collection": d["collection"],
                "crop": str(d.get("crop") or "general").lower(),
                "disease": str(d.get("disease") or "general").lower(),
                "pathogen": str(d.get("pathogen") or ""),
                "source_name": str(d.get("source_name") or "unknown"),
                "source_url": str(d.get("source_url") or ""),
                "region": str(d.get("region") or "global"),
                "text": ch,
            })

    # 1 & 2 & 3. PlantExpertVQA 203 expert disease cards (plant_pathology, symptoms_and_differentiation, treatment_and_prevention)
    cards_p = V4_SOURCES / "SyedNazmusSakib__PlantExpertVQA/disease_kb/all_cards.jsonl"
    if cards_p.exists():
        for ln in cards_p.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                for rec in format_plantexpert_card(json.loads(ln)):
                    add_doc(rec)

    # 4 & 5 & 7. Existing verified data/rag/documents.jsonl (covers all 13 crops + 108 classes)
    # Exclude raw pesticide dosage tables
    bad_rag_re = re.compile(r"MODE-OF-ACTION GROUP|fl oz/acre|COMMENTS:|FRAC\s+GROUP", re.I)
    old_rag = ROOT / "data/rag/documents.jsonl"
    if old_rag.exists():
        for ln in old_rag.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            txt = str(obj.get("evidence_text") or obj.get("text") or "").strip()
            if len(txt) < 60 or bad_rag_re.search(txt):
                continue
            src_org = str(obj.get("source_organization") or obj.get("source") or "Extension RAG")
            is_ind = any(k in src_org.lower() for k in ("irri", "india", "tnau", "icar", "fao"))
            col = "indian_agricultural_recommendations" if is_ind else "scientific_literature"
            add_doc({
                "collection": col,
                "crop": obj.get("crop", "general"),
                "disease": obj.get("disease", "general"),
                "pathogen": obj.get("pathogen", ""),
                "source_name": src_org,
                "source_url": obj.get("source_url") or "",
                "region": "India/Asia" if is_ind else "global",
                "text": txt,
            })

    # 5. Environmental & Soil Factors from AgXQA Train + AEC Train (filtered for clean agronomy paragraphs)
    agx_train = V4_SOURCES / "msu-ceco__agxqa_v1/agxqa-train-2024-06-11.jsonl"
    if agx_train.exists():
        for i, ln in enumerate(agx_train.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            obj = json.loads(ln)
            ctx = str(obj.get("context") or "").strip()
            if len(ctx) >= 120:
                add_doc({
                    "collection": "environmental_and_soil_factors",
                    "crop": "general",
                    "disease": str(obj.get("category") or "agronomy").lower(),
                    "pathogen": "",
                    "source_name": "AgXQA v1 Extension Context (MIT)",
                    "source_url": "https://huggingface.co/datasets/msu-ceco/agxqa_v1",
                    "region": "US/Extension",
                    "text": ctx,
                })

    # Add curated Indian & PhytoSim documents + any scraped TNAU text if present
    for d in PHYTO_PROJECT_DOCS:
        add_doc(d)
    ind_dir = V4_SOURCES / "indian_extension"
    if ind_dir.exists():
        for fp in sorted(ind_dir.glob("*.json")):
            obj = json.loads(fp.read_text(encoding="utf-8"))
            add_doc(obj)

    print(f"Total clean RAG v4 chunks: {len(raw_chunks)}", flush=True)

    # Embed with BGE-small-en-v1.5 (384-dim) and index into FAISS + SQLite
    emb = BgeSmallEmbedder(BGE_DIR)
    texts = [c["text"] for c in raw_chunks]
    vecs = emb.encode(texts, batch_size=32, is_query=False)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    faiss.write_index(index, str(RAG_V4_DIR / "faiss_384.index"))

    db_path = RAG_V4_DIR / "knowledge.sqlite"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """CREATE TABLE chunks (
            idx INTEGER PRIMARY KEY,
            chunk_id TEXT,
            collection TEXT,
            crop TEXT,
            disease TEXT,
            pathogen TEXT,
            source_name TEXT,
            source_url TEXT,
            region TEXT,
            text TEXT
        )"""
    )
    for i, c in enumerate(raw_chunks):
        cid = f"v4_{c['collection'][:6]}_{i:05d}"
        conn.execute(
            "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (i, cid, c["collection"], c["crop"], c["disease"], c["pathogen"], c["source_name"], c["source_url"], c["region"], c["text"]),
        )
    conn.commit()
    conn.close()

    from collections import Counter
    stats = {
        "total_chunks": len(raw_chunks),
        "embedding_dim": int(vecs.shape[1]),
        "collections": dict(Counter(c["collection"] for c in raw_chunks)),
        "crops_count": len({c["crop"] for c in raw_chunks if c["crop"] not in ("general", "multiple")}),
    }
    (RAG_V4_DIR / "rag_v4_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("RAG_V4_BUILT:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
