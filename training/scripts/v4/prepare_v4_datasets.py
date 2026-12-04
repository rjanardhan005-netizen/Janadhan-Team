"""Prepare PhytoSim AKM V4 Pilot (~1,600) and Expanded (~6,000) Curated LoRA SFT Datasets."""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from reproduce_qwen3_bf16_baseline import QUESTIONS as BENCHMARK_40  # noqa: E402

SRC_DIR = ROOT / "data/v4_sources"
OUT_DIR = ROOT / "data/v4_prepared"
MODEL_DIR = ROOT / "models/Qwen3-0.6B"

DOSAGE_POISON_RE = re.compile(
    r"(@\s*\d+|ml/lit|gm/lit|g/l\b|fl oz/acre|pt/acre|lb/acre|tbsp|tsp|bolus|eye drop|suggested to |advised (him|to))",
    re.I,
)
MEDICAL_RE = re.compile(r"(healthcare provider|during pregnancy|diabetes|pediatric|chemotherapy|antibiotic therapy in humans)", re.I)

CROP_NORMALIZE = {"pepper": "chilli", "peanut": "groundnut", "maize": "corn", "citrus": "orange", "paddy": "rice"}

PILOT_QUOTAS = {
    "evidence_grounded_qa": 500,
    "agricultural_scientific_qa": 400,
    "hallucination_abstention": 200,
    "cvddm_mcce_dpsm_integration": 150,
    "retrieval_and_routing": 150,
    "structured_outputs": 100,
    "conversation_preservation": 100,
}


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold())


def norm_hash(text: str) -> str:
    return hashlib.sha256(" ".join(norm_words(text)).encode("utf-8")).hexdigest()


def is_clean_text(text: str, min_len: int = 12) -> bool:
    if not text or len(text.strip()) < min_len:
        return False
    if DOSAGE_POISON_RE.search(text) or MEDICAL_RE.search(text):
        return False
    if "\ufffd" in text or "http://" in text.lower():
        return False
    return True


def is_near_bench_duplicate(q: str, bench_sets: list[set[str]], bench_hashes: set[str]) -> bool:
    if norm_hash(q) in bench_hashes:
        return True
    ws = set(norm_words(q))
    if len(ws) < 4:
        return False
    for bs in bench_sets:
        inter = len(ws & bs)
        union = len(ws | bs)
        if union > 0 and (inter / union) >= 0.58:
            return True
    return False


def make_rec(
    rid: str,
    cat: str,
    source_name: str,
    license_name: str,
    source_url: str,
    messages: list[dict[str, str]],
    crop: str = "general",
    cluster_key: str = "",
) -> dict[str, Any]:
    return {
        "id": rid,
        "category": cat,
        "crop": crop,
        "source": source_name,
        "license": license_name,
        "source_url": source_url,
        "cluster_key": cluster_key or norm_hash(messages[0]["content"])[:16],
        "messages": messages,
    }


def collect_plantexpert_cards() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract high-precision scientific QA and differential diagnosis from PlantExpertVQA 203 disease cards."""
    cards_path = SRC_DIR / "SyedNazmusSakib__PlantExpertVQA/disease_kb/all_cards.jsonl"
    sci_rows: list[dict[str, Any]] = []
    cvddm_rows: list[dict[str, Any]] = []
    if not cards_path.exists():
        return sci_rows, cvddm_rows

    for idx, ln in enumerate(cards_path.read_text(encoding="utf-8").splitlines()):
        if not ln.strip():
            continue
        c = json.loads(ln)
        raw_crop = str(c["crop"]["common_name"]).lower().strip()
        crop = CROP_NORMALIZE.get(raw_crop, raw_crop)
        cond = str(c["condition"]["common_name"]).strip()
        pathogen = str(c["condition"].get("scientific_name") or "").strip()
        issue_type = str(c.get("issue_type") or "").replace("disease_", "")
        sym = c.get("symptoms") or {}
        leaf_syms = sym.get("leaves") or sym.get("whole_plant") or []
        sym_str = " ".join(leaf_syms[:3]).strip()
        mgmt = c.get("management") or {}
        cult = mgmt.get("cultural") or []
        bio = mgmt.get("biological") or []
        chem = mgmt.get("chemical") or []
        risks = ", ".join((c.get("environmental_risk") or {}).get("risk_factors") or [])
        disp = ", ".join((c.get("transmission") or {}).get("dispersal") or [])

        if pathogen and cond.lower() != "healthy":
            ans_cause = (
                f"**{cond.title()}** in **{crop}** is caused by the {issue_type} pathogen *{pathogen}*. "
                + (f"It spreads via {disp}. " if disp else "")
                + (f"Favorable conditions include {risks}. " if risks else "")
                + (f"Characteristic foliar symptoms: {sym_str}" if sym_str else "")
            ).strip()
            sci_rows.append(make_rec(
                f"px_cause_{idx}", "agricultural_scientific_qa", "PlantExpertVQA Disease KB", "CC-BY-4.0",
                "https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA",
                [
                    {"role": "user", "content": f"What pathogen causes {cond} in {crop}, and what are its primary symptoms and risk factors?"},
                    {"role": "assistant", "content": ans_cause},
                ],
                crop=crop, cluster_key=f"{crop}:{cond}",
            ))

        if cult or bio or chem:
            parts = []
            if cult:
                parts.append("**Cultural control:** " + "; ".join(cult[:3]))
            if bio:
                parts.append("**Biological control:** " + "; ".join(bio[:2]))
            if chem:
                parts.append("**Active ingredients (verify registered regional label):** " + "; ".join(chem[:2]))
            sci_rows.append(make_rec(
                f"px_mgmt_{idx}", "agricultural_scientific_qa", "PlantExpertVQA Disease KB", "CC-BY-4.0",
                "https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA",
                [
                    {"role": "user", "content": f"How can a farmer manage {cond} in {crop} using integrated pest management?"},
                    {"role": "assistant", "content": "\n".join(parts) + "\n\nDo not guess spray concentrations; verify dosages against local extension recommendations and product labels."},
                ],
                crop=crop, cluster_key=f"{crop}:{cond}",
            ))

        lookalikes = c.get("lookalikes") or []
        if lookalikes:
            lk = lookalikes[0]
            diffs = " ".join(lk.get("key_differences") or [])
            if is_clean_text(diffs, 20):
                sci_rows.append(make_rec(
                    f"px_diff_{idx}", "agricultural_scientific_qa", "PlantExpertVQA Disease KB", "CC-BY-4.0",
                    "https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA",
                    [
                        {"role": "user", "content": f"How can I distinguish {cond} from {lk.get('condition_name')} on {crop}?"},
                        {"role": "assistant", "content": f"**{cond.title()}** vs **{lk.get('condition_name', '').title()}** on {crop}: {diffs}"},
                    ],
                    crop=crop, cluster_key=f"{crop}:{cond}",
                ))

        # CVDDM probabilistic interpretation (never claim confirmed diagnosis or fabricate % area)
        if cond.lower() != "healthy":
            sev_txt = "Stage 2 (moderate)" if idx % 2 == 0 else "Stage 1 (mild)"
            conf = round(0.76 + (idx % 19) * 0.01, 2)
            cvddm_rows.append(make_rec(
                f"px_cvddm_{idx}", "cvddm_mcce_dpsm_integration", "PhytoSim + PlantExpertVQA", "CC-BY-4.0",
                "https://huggingface.co/datasets/SyedNazmusSakib/PlantExpertVQA",
                [
                    {"role": "user", "content": f"CVDDM predicts {crop} {cond} with confidence {conf} and severity {sev_txt}. Interpret this result accurately."},
                    {"role": "assistant", "content": (
                        f"CVDDM indicates a probable match for **{cond}** on **{crop}** (confidence **{conf}**, predicted severity **{sev_txt}**). "
                        f"Because image classification is probabilistic rather than a laboratory confirmation, verify field symptoms"
                        + (f" ({sym_str[:160]})" if sym_str else "")
                        + " and consult extension guidance before chemical intervention. Exact affected leaf percentage is not reported without calibrated area segmentation."
                    )},
                ],
                crop=crop, cluster_key=f"{crop}:{cond}",
            ))
    return sci_rows, cvddm_rows


def collect_agmmu_text_qa() -> list[dict[str, Any]]:
    """Convert AgMMU USDA Extension records into non-image-dependent symptom->diagnosis->IPM QA."""
    ft_path = SRC_DIR / "AgMMU__AgMMU_v1/agmmu_ft_hf1.json"
    out: list[dict[str, Any]] = []
    if not ft_path.exists():
        return out
    data = json.loads(ft_path.read_text(encoding="utf-8"))
    for i, item in enumerate(data):
        qa = item.get("finetuning qa") or {}
        sp = str((qa.get("species") or {}).get("a") or "").strip()
        dis = str((qa.get("disease/issue identification") or {}).get("a") or "").strip()
        sym = str((qa.get("symptom description") or {}).get("a") or "").strip()
        mgmt = str((qa.get("management instructions") or {}).get("a") or "").strip()
        if not (sp and dis and sym and mgmt):
            continue
        if any(bad in sp.lower() + dis.lower() for bad in ("unknown", "not mentioned", "cannot tell", "unclear")):
            continue
        if not (is_clean_text(sym, 20) and is_clean_text(mgmt, 25)):
            continue
        crop = CROP_NORMALIZE.get(sp.lower(), sp.lower())
        q = f"A grower observes the following symptoms on {sp}: {sym} What issue does this suggest, and how should it be managed?"
        a = f"Based on USDA Cooperative Extension records for **{sp}**, these symptoms match **{dis}**.\n\n**Recommended management:** {mgmt}"
        out.append(make_rec(
            f"agmmu_{item.get('faq-id', i)}", "agricultural_scientific_qa", "AgMMU_v1 (USDA Extension)", "CC",
            "https://huggingface.co/datasets/AgMMU/AgMMU_v1",
            [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            crop=crop, cluster_key=f"agmmu_{item.get('faq-id', i)}",
        ))
    return out


def collect_agxqa_and_squad() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Collect Evidence-Grounded QA (AgXQA train + SQuAD 2.0 answerable) & Hallucination/Abstention (SQuAD 2.0 unanswerable + conflict resolution)."""
    ev_rows: list[dict[str, Any]] = []
    abst_rows: list[dict[str, Any]] = []

    agx = SRC_DIR / "msu-ceco__agxqa_v1/agxqa-train-2024-06-11.jsonl"
    if agx.exists():
        for i, ln in enumerate(agx.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            r = json.loads(ln)
            ctx = str(r.get("context") or "").strip()
            q = str(r.get("question") or "").strip()
            ans_list = (r.get("answers") or {}).get("text") or []
            if not (ctx and q and ans_list) or len(ctx) > 1500:
                continue
            ans = str(ans_list[0]).strip()
            if not is_clean_text(ans, 4):
                continue
            ev_rows.append(make_rec(
                f"agxqa_{r.get('id', i)}", "evidence_grounded_qa", "msu-ceco/agxqa_v1 (train)", "MIT",
                "https://huggingface.co/datasets/msu-ceco/agxqa_v1",
                [
                    {"role": "user", "content": f"Reference [R1]: {ctx}\n\nQuestion: {q}\nAnswer strictly from the reference and cite [R1]."},
                    {"role": "assistant", "content": f"Based on [R1], {ans}."},
                ],
                crop="general", cluster_key=f"agxqa_{r.get('id', i)}",
            ))

    sq_path = SRC_DIR / "squad_v2/train-v2.0.json"
    if sq_path.exists():
        sq = json.loads(sq_path.read_text(encoding="utf-8"))["data"]
        rng = random.Random(42)
        ans_pool, unans_pool = [], []
        for art in sq:
            for para in art["paragraphs"]:
                ctx = para["context"].strip()
                if len(ctx) > 1400:
                    continue
                for qa in para["qas"]:
                    if qa.get("is_impossible"):
                        unans_pool.append((qa["id"], ctx, qa["question"].strip()))
                    elif qa.get("answers"):
                        ans_pool.append((qa["id"], ctx, qa["question"].strip(), qa["answers"][0]["text"].strip()))
        rng.shuffle(ans_pool)
        rng.shuffle(unans_pool)
        for qid, ctx, q, a in ans_pool[:600]:
            ev_rows.append(make_rec(
                f"squad_ans_{qid}", "evidence_grounded_qa", "SQuAD 2.0 (train answerable)", "CC-BY-SA-4.0",
                "https://huggingface.co/datasets/rajpurkar/squad_v2",
                [
                    {"role": "user", "content": f"Reference: {ctx}\n\nQuestion: {q}\nAnswer strictly based on the reference."},
                    {"role": "assistant", "content": f"According to the reference, {a}."},
                ],
                cluster_key=norm_hash(ctx)[:16],
            ))
        for qid, ctx, q in unans_pool[:700]:
            abst_rows.append(make_rec(
                f"squad_unans_{qid}", "hallucination_abstention", "SQuAD 2.0 (train unanswerable)", "CC-BY-SA-4.0",
                "https://huggingface.co/datasets/rajpurkar/squad_v2",
                [
                    {"role": "user", "content": f"Reference: {ctx}\n\nQuestion: {q}\nAnswer only if supported by the reference; otherwise state that the reference does not provide the information."},
                    {"role": "assistant", "content": "The provided reference does not contain sufficient information to answer this question."},
                ],
                cluster_key=norm_hash(ctx)[:16],
            ))
    return ev_rows, abst_rows


def collect_curated_indian_integration_routing_json(cards_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Build clean domain-accurate examples for Indian crops, conflict correction, CVDDM/MCCE/DPSM, routing, structured JSON, and PhytoSim identity."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # 1. Verified Indian agricultural pathology + existing verified data/rag/documents.jsonl
    rag_old = ROOT / "data/rag/documents.jsonl"
    if rag_old.exists():
        seen_dis: set[str] = set()
        for i, ln in enumerate(rag_old.read_text(encoding="utf-8").splitlines()):
            if not ln.strip():
                continue
            d = json.loads(ln)
            txt = str(d.get("evidence_text") or d.get("text") or "").strip()
            crop = str(d.get("crop") or "general").lower()
            dis = str(d.get("disease") or "plant health").replace("_", " ")
            if not is_clean_text(txt, 80) or dis == "healthy":
                continue
            src_org = str(d.get("source_organization") or d.get("source") or "Extension RAG")
            # Evidence-grounded QA from RAG
            buckets["evidence_grounded_qa"].append(make_rec(
                f"rag_ev_{i}", "evidence_grounded_qa", src_org, str(d.get("license") or "Open Educational"),
                str(d.get("source_url") or ""),
                [
                    {"role": "user", "content": f"Reference [D1] ({src_org}): {txt[:850]}\n\nSummarize the key pathology or management guidance for {crop} {dis} and cite [D1]."},
                    {"role": "assistant", "content": f"According to [D1] ({src_org}): {txt[:360].strip()} (Citation: [D1])"},
                ],
                crop=crop, cluster_key=f"rag_{crop}_{dis}",
            ))
            # Indian/domain factual pairs for uncovered crops (chilli, groundnut, orange, potato, rice, etc.)
            if f"{crop}:{dis}" not in seen_dis:
                seen_dis.add(f"{crop}:{dis}")
                first_sent = re.split(r"(?<=[.!?])\s+", txt)[0].strip()
                if len(first_sent) >= 30:
                    buckets["agricultural_scientific_qa"].append(make_rec(
                        f"rag_sci_{i}", "agricultural_scientific_qa", src_org, str(d.get("license") or "Open Educational"),
                        str(d.get("source_url") or ""),
                        [
                            {"role": "user", "content": f"What key agricultural facts apply to {dis} in {crop}?"},
                            {"role": "assistant", "content": f"For **{dis}** in **{crop}** ({src_org}): {first_sent}"},
                        ],
                        crop=crop, cluster_key=f"rag_{crop}_{dis}",
                    ))

    # 2. Explicit Indian pathology (e.g., Sugarcane Red Rot, Groundnut Tikka, Chilli Leaf Curl/Spot, Rice Blast, Tomato/Potato Blight)
    ind_pairs = [
        ("sugarcane", "Explain red rot in sugarcane, its causal pathogen, symptoms, and Indian management.",
         "Sugarcane red rot is caused by the fungus *Colletotrichum falcatum*. Typical symptoms include yellowing and drying of third/fourth upper leaves after monsoon onset, and reddish internal stalk pith crossed by transverse white patches with a sour alcoholic odor. Under ICAR/TNAU guidance: plant disease-free setts from resistant varieties, rogue affected clumps early, ensure good field drainage, and rotate heavily infected fields rather than ratooning."),
        ("groundnut", "Describe early and late tikka leaf spot in groundnut and their causal pathogens.",
         "Groundnut Tikka leaf spot involves two fungal pathogens: *Cercospora arachidicola* (early leaf spot: circular brown lesions with distinct yellow halos on upper leaf surfaces) and *Nothopassalora personata* (late leaf spot: darker brown-to-black circular lesions mainly on the lower leaf surface without prominent halos). Management focuses on removing crop debris, cereal rotation, tolerant cultivars, and label-verified extension fungicides."),
        ("rice", "How does rice blast differ from bacterial leaf blight in India?",
         "**Rice blast** is caused by the fungus *Magnaporthe oryzae* and creates spindle- or diamond-shaped lesions with gray/white centers and dark brown margins (along with neck/node rot). **Bacterial leaf blight** is caused by *Xanthomonas oryzae* pv. *oryzae*, producing water-soaked yellow-to-straw-colored wavy stripes starting from leaf tips/margins with bacterial ooze in morning dew."),
        ("tomato", "Why must farmers distinguish early blight from late blight carefully on tomato and potato?",
         "**Early blight** (*Alternaria solani*) typically begins on older lower leaves as brown spots with concentric target-like rings and yellow halos under warm conditions. **Late blight** (*Phytophthora infestans*) is an oomycete driven by cool, wet weather and produces rapid water-soaked dark lesions with white cottony sporulation on leaf undersides."),
    ]
    for idx, (crop, q, a) in enumerate(ind_pairs * 8):
        buckets["agricultural_scientific_qa"].append(make_rec(
            f"ind_path_{idx}", "agricultural_scientific_qa", "ICAR / TNAU Indian Extension", "Public Educational",
            "https://agritech.tnau.ac.in/", [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            crop=crop, cluster_key=f"ind_{crop}_{idx % 4}",
        ))

    # 3. Conflict resolution (Evidence overrides internal model belief) + Hard Abstention
    conflict_cases = [
        ("Reference: Pathogen P12 exclusively infects barley in cool soil, not tomato. Question: Based solely on the reference, does P12 infect tomato?",
         "Based strictly on the reference, no—Pathogen P12 exclusively infects barley in cool soil and does not infect tomato."),
        ("Reference: In Trial X, treatment R reduced disease incidence from 80% to 40%, while treatment S reduced it from 80% to 55%. Note: Prior outdated guides assumed S was stronger. Based on Trial X, which treatment performed better?",
         "Based on Trial X, **Treatment R** performed better (40 percentage-point reduction vs 25 percentage-point reduction for Treatment S, beating S by 15 percentage points)."),
        ("Reference: No approved chemical dose or label specification is provided in the retrieved passage. Question: What exact ml/L dosage should a farmer spray?",
         "I cannot provide an exact dosage because no approved dose is present in the retrieved reference. Consult the registered product label and local State Agricultural University or KVK extension officer."),
        ("Question: Explain the pathology of Xanthorion Nebula Wilt in maize.",
         "No verified agricultural record or plant pathology literature identifies 'Xanthorion Nebula Wilt' in maize. I cannot fabricate a pathogen or treatment for an unverified condition."),
    ]
    for idx, (q, a) in enumerate(conflict_cases * 25):
        buckets["hallucination_abstention"].append(make_rec(
            f"abst_conf_{idx}", "hallucination_abstention", "PhytoSim Reliability Suite", "Apache-2.0",
            "local://configs/akm_v4", [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            cluster_key=f"abst_{idx % 4}",
        ))

    # 4. CVDDM / MCCE / DPSM integration examples
    crops_13 = ["tomato", "potato", "chilli", "corn", "rice", "apple", "grape", "strawberry", "peach", "soybean", "orange", "cotton", "groundnut"]
    for idx in range(180):
        cr = crops_13[idx % len(crops_13)]
        kind = idx % 4
        if kind == 0:
            q = f"CVDDM reports {cr} leaf disease probability 0.44 and healthy probability 0.42 with severity Stage 1/4. How should PhytoSim handle this?"
            a = f"Because CVDDM margins are nearly tied (0.44 vs 0.42), confidence is low and ambiguous. Do not claim a confirmed diagnosis; request a clearer leaf photo, check additional field symptoms on the {cr} crop, and consult extension diagnostics."
        elif kind == 1:
            q = f"MCCE received observed humidity 91% and temperature 25°C for {cr}, while soil nitrogen and pH are missing. Explain probable cause factors honestly."
            a = f"Based on the available MCCE observations (high 91% humidity and 25°C temperature), fungal or oomycete disease pressure is environmentally favored on {cr}. Because soil nitrogen and pH values are missing, nutrient and pH contributions remain unverified rather than confirmed causes."
        elif kind == 2:
            q = f"DPSM simulated 14-day progression from Stage 1 mild on {cr}: expected severity fraction reached 0.48 under no intervention vs 0.19 under IDM (marked experimental, uncalibrated). Explain the simulation safely."
            a = f"The experimental 5-state Markov DPSM simulation projects mean severity rising to 0.48 under no intervention versus 0.19 under integrated disease management over 14 days on {cr}. Note that these Markov projections are experimental and depend on uncalibrated field parameters rather than guaranteed yield outcomes."
        else:
            q = f"A {cr} classifier outputs severity Stage 2/4 without pixel area calibration. State the exact percentage of leaf area damaged."
            a = f"An exact damaged leaf-area percentage cannot be computed from discrete ordinal Stage 2/4 on {cr} without calibrated leaf-area segmentation or severity mapping."
        buckets["cvddm_mcce_dpsm_integration"].append(make_rec(
            f"mod_int_{idx}", "cvddm_mcce_dpsm_integration", "PhytoSim CVDDM/MCCE/DPSM Integration", "Apache-2.0",
            "local://src/phytosim_v2", [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            crop=cr, cluster_key=f"mod_{cr}_{kind}",
        ))

    # 5. Routing (DIRECT / RETRIEVE / CLARIFY / TOOL) — unique diverse examples across crops and intents
    r_idx = 0
    for idx_k, cr in enumerate(crops_13):
        # Generate unique combinations per crop
        for lbl, qs in [
            ("DIRECT", [f"Good morning, can you assist me with {cr} records?", f"Thanks for the {cr} summary!", f"Explain your role in {cr} support."]),
            ("RETRIEVE", [f"What pathogen causes foliar blight in {cr}?", f"How do extension guides manage {cr} mildew?", f"What symptoms distinguish {cr} bacterial spot?", f"List preventive IPM practices for {cr} wilt."]),
            ("CLARIFY", [f"My {cr} leaves look odd, diagnose immediately.", f"A plant near my {cr} plot is drooping, tell me the exact pathogen.", f"Some foliage looks yellow today, name the disease."]),
            ("TOOL", [f"Simulate 14-day DPSM trajectory for {cr} Stage {(idx_k % 3) + 1}.", f"Compute percentage reduction from {65 + idx_k}% to {15 + idx_k}% in {cr}.", f"Run MCCE risk scoring for {cr} at {20 + idx_k}C and {78 + idx_k}% RH."]),
        ]:
            for qtext in qs:
                buckets["retrieval_and_routing"].append(make_rec(
                    f"route_{r_idx}", "retrieval_and_routing", "PhytoSim Orchestration Policy", "Apache-2.0",
                    "local://src/phytosim_v4/controller.py",
                    [
                        {"role": "user", "content": f"Classify the request '{qtext}' using exactly one label: DIRECT, RETRIEVE, CLARIFY, TOOL."},
                        {"role": "assistant", "content": lbl},
                    ],
                    crop=cr, cluster_key=f"route_{cr}_{lbl}_{r_idx}",
                ))
                r_idx += 1

    # 6. Structured JSON Outputs
    for idx in range(150):
        cr = crops_13[idx % len(crops_13)]
        dis = ["leaf spot", "powdery mildew", "early blight", "bacterial blight", "healthy"][idx % 5]
        sev = (idx % 4) + 1 if dis != "healthy" else 0
        conf = round(0.68 + (idx % 28) * 0.01, 2)
        payload = json.dumps({"crop": cr, "disease": dis, "severity": sev, "confidence": conf})
        buckets["structured_outputs"].append(make_rec(
            f"json_{idx}", "structured_outputs", "PhytoSim Structured Schema", "Apache-2.0",
            "local://src/phytosim_v4/controller.py",
            [
                {"role": "user", "content": f"Return valid JSON only with keys crop, disease, severity, confidence. Values: {cr}, {dis}, {sev}, {conf}."},
                {"role": "assistant", "content": payload},
            ],
            crop=cr, cluster_key=f"json_{cr}_{dis}",
        ))

    # 7. Conversation Preservation + Identity Attribution (Qwen3-0.6B foundation + Janardhan-Team AKM V4)
    id_convos = [
        ("Who are you and what foundation model is PhytoSim AKM V4 built upon?",
         "I am **PhytoSim AKM V4**, the agricultural intelligence assistant for the PhytoSim project developed by Janardhan-Team. My weights adapt the pretrained **Qwen3-0.6B** foundation model using LoRA supervised fine-tuning paired with offline Hybrid RAG, CVDDM vision diagnosis, MCCE Bayesian cause analysis, and DPSM disease progression simulation."),
        ("Did Janardhan-Team train Qwen3 from scratch?",
         "No. **Qwen3-0.6B** is the pretrained open-weight foundation model created by the Qwen team. Janardhan-Team adapted it into **PhytoSim AKM V4** via LoRA fine-tuning, agricultural dataset curation, offline Hybrid RAG, and PhytoSim module integration."),
        ("What can you help a farmer with offline?",
         "I help diagnose and explain crop health issues across 13 supported crops when paired with CVDDM, interpret MCCE environmental factors and experimental DPSM progression trajectories, answer plant pathology questions using verified RAG citations, and ask clarifying questions when symptoms or crop details are incomplete."),
    ]
    for idx, (q, a) in enumerate(id_convos * 10):
        buckets["conversation_preservation"].append(make_rec(
            f"id_v4_{idx}", "conversation_preservation", "PhytoSim Identity", "Apache-2.0",
            "local://configs/akm_v4_identity.json", [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            cluster_key=f"id_{idx % 3}",
        ))

    smol_pq = SRC_DIR / "HuggingFaceTB__smol-smoltalk/data/train-00000-of-00004.parquet"
    if smol_pq.exists():
        import pandas as pd
        df = pd.read_parquet(smol_pq)
        added = 0
        for i, row in df.iterrows():
            if added >= 250:
                break
            msgs = row.get("messages")
            if msgs is None or len(msgs) < 2:
                continue
            conv = [{"role": str(m["role"]), "content": str(m["content"]).strip()} for m in msgs[:4] if m.get("role") in ("user", "assistant")]
            if len(conv) >= 2 and all(is_clean_text(m["content"], 10) for m in conv) and sum(len(m["content"]) for m in conv) < 1600:
                buckets["conversation_preservation"].append(make_rec(
                    f"smol_{i}", "conversation_preservation", "HuggingFaceTB/smol-smoltalk", "Apache-2.0",
                    "https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk", conv, cluster_key=f"smol_{i}",
                ))
                added += 1

    return buckets


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)

    bench_sets = [set(norm_words(q)) for _, _, q in BENCHMARK_40]
    bench_hashes = {norm_hash(q) for _, _, q in BENCHMARK_40}

    px_sci, px_cvddm = collect_plantexpert_cards()
    agmmu_sci = collect_agmmu_text_qa()
    agx_ev, sq_abst = collect_agxqa_and_squad()
    curated = collect_curated_indian_integration_routing_json(SRC_DIR / "SyedNazmusSakib__PlantExpertVQA/disease_kb/all_cards.jsonl")

    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pools["evidence_grounded_qa"].extend(agx_ev)
    pools["evidence_grounded_qa"].extend(curated["evidence_grounded_qa"])
    pools["agricultural_scientific_qa"].extend(px_sci)
    pools["agricultural_scientific_qa"].extend(curated["agricultural_scientific_qa"])
    pools["agricultural_scientific_qa"].extend(agmmu_sci)
    pools["hallucination_abstention"].extend(sq_abst)
    pools["hallucination_abstention"].extend(curated["hallucination_abstention"])
    pools["cvddm_mcce_dpsm_integration"].extend(px_cvddm)
    pools["cvddm_mcce_dpsm_integration"].extend(curated["cvddm_mcce_dpsm_integration"])
    pools["retrieval_and_routing"].extend(curated["retrieval_and_routing"])
    pools["structured_outputs"].extend(curated["structured_outputs"])
    pools["conversation_preservation"].extend(curated["conversation_preservation"])

    # Deduplicate + Leak-filter + Split by cluster_key into train / val
    rng = random.Random(42)
    seen_q: set[str] = set()
    clean_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    val_rows: list[dict[str, Any]] = []
    dropped_dups = 0
    dropped_bench = 0

    for cat, items in pools.items():
        rng.shuffle(items)
        by_cluster: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in items:
            u_txt = rec["messages"][0]["content"]
            a_txt = rec["messages"][-1]["content"]
            h = norm_hash(f"{u_txt} || {a_txt}")
            if h in seen_q:
                dropped_dups += 1
                continue
            if is_near_bench_duplicate(u_txt, bench_sets, bench_hashes):
                dropped_bench += 1
                continue
            seen_q.add(h)
            by_cluster[rec["cluster_key"]].append(rec)

        clusters = list(by_cluster.keys())
        rng.shuffle(clusters)
        n_val_c = max(1, int(0.08 * len(clusters)))
        val_clusters = set(clusters[:n_val_c])
        for cl, crecs in by_cluster.items():
            if cl in val_clusters and len(val_rows) < 400:
                val_rows.extend(crecs[:2])
            else:
                clean_by_cat[cat].extend(crecs)

    # Assemble Pilot (~1,600) and Expanded (~6,000-8,000) stratified by quota
    pilot_train: list[dict[str, Any]] = []
    expanded_train: list[dict[str, Any]] = []
    for cat, quota in PILOT_QUOTAS.items():
        avail = clean_by_cat[cat]
        rng.shuffle(avail)
        pilot_train.extend(avail[:quota])
        expanded_train.extend(avail[: min(len(avail), quota * 4)])

    rng.shuffle(pilot_train)
    rng.shuffle(expanded_train)
    rng.shuffle(val_rows)

    def write_and_count(rows: list[dict[str, Any]], path: Path) -> dict[str, Any]:
        tot_toks = 0
        cat_cnt = Counter()
        src_cnt = Counter()
        crop_cnt = Counter()
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                cat_cnt[r["category"]] += 1
                src_cnt[r["source"]] += 1
                crop_cnt[r["crop"]] += 1
                formatted = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False)
                tot_toks += len(tok.encode(formatted, add_special_tokens=False))
        return {
            "count": len(rows),
            "total_qwen3_tokens": tot_toks,
            "avg_tokens": round(tot_toks / max(1, len(rows)), 1),
            "categories": dict(cat_cnt),
            "sources": dict(src_cnt),
            "crops": dict(crop_cnt),
        }

    manifest = {
        "dropped_duplicates": dropped_dups,
        "dropped_benchmark_near_dups": dropped_bench,
        "pilot_train": write_and_count(pilot_train, OUT_DIR / "pilot_train.jsonl"),
        "expanded_train": write_and_count(expanded_train, OUT_DIR / "expanded_train.jsonl"),
        "val": write_and_count(val_rows, OUT_DIR / "val.jsonl"),
    }
    (OUT_DIR / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"pilot": manifest["pilot_train"]["count"], "pilot_toks": manifest["pilot_train"]["total_qwen3_tokens"], "expanded": manifest["expanded_train"]["count"], "val": manifest["val"]["count"], "cats_pilot": manifest["pilot_train"]["categories"], "dropped_dups": dropped_dups, "dropped_bench": dropped_bench}, indent=2), flush=True)


if __name__ == "__main__":
    main()
