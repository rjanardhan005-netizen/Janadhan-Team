"""Hybrid Neuro-Symbolic Agricultural Knowledge Graph & Evidence Packet Engine.

Disk-backed SQLite + FTS5 BM25 + Entity/Relation Graph + optional FAISS semantic fusion.
Works in both CPU-only `.venv` (BM25 + KG + rules) and `.venv_gpu` (adds FAISS/embeddings).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

APP_ROOT = Path(__file__).resolve().parent.parent
KNOWLEDGE_DIR = Path(os.environ.get("PHYTOSIM_KNOWLEDGE_DIR", str(APP_ROOT / "knowledge")))
KG_DB_PATH = Path(os.environ.get("PHYTOSIM_KG_DB", str(KNOWLEDGE_DIR / "ag_kg.sqlite")))
DOCS_JSONL = KNOWLEDGE_DIR / "rag" / "documents.jsonl"
RAG_V4_SQLITE = KNOWLEDGE_DIR / "rag_v4" / "knowledge.sqlite"
REFS_JSON = APP_ROOT / "resources" / "references.json"

CROP_SYNONYMS: dict[str, str] = {
    "paddy": "rice",
    "oryza sativa": "rice",
    "dhan": "rice",
    "maize": "corn",
    "zea mays": "corn",
    "makka": "corn",
    "pepper": "chilli",
    "bell pepper": "chilli",
    "chili": "chilli",
    "capsicum": "chilli",
    "mirchi": "chilli",
    "peanut": "groundnut",
    "arachis hypogaea": "groundnut",
    "moongphali": "groundnut",
    "citrus": "orange",
    "sweet orange": "orange",
    "santra": "orange",
    "malus domestica": "apple",
    "seb": "apple",
    "gossypium": "cotton",
    "kapas": "cotton",
    "vitis vinifera": "grape",
    "angoor": "grape",
    "prunus persica": "peach",
    "solanum tuberosum": "potato",
    "aloo": "potato",
    "glycine max": "soybean",
    "soya": "soybean",
    "fragaria": "strawberry",
    "solanum lycopersicum": "tomato",
    "tamatar": "tomato",
}

DISEASE_SYNONYMS: dict[str, str] = {
    "hlb": "huanglongbing",
    "citrus greening": "huanglongbing",
    "gls": "gray_leaf_spot",
    "nlb": "northern_leaf_blight",
    "scab": "apple_scab",
    "early blight": "early_blight",
    "late blight": "late_blight",
    "bacterial spot": "bacterial_spot",
    "bacterial blight": "bacterial_blight",
    "brown spot": "brown_spot",
    "black rot": "black_rot",
    "powdery mildew": "powdery_mildew",
    "downy mildew": "downy_mildew",
    "leaf scorch": "leaf_scorch",
    "alternaria": "alternaria_leaf_spot",
}

CURATED_CROP_AGRONOMY: list[dict[str, Any]] = [
    {"crop": "rice", "season": "Kharif (June–Nov); Rabi/Summer in South India", "soil_ph": "5.5–7.0", "npk": "100-120:50-60:40-50 kg/ha", "irrigation": "Shallow submergence 2–5 cm; alternate wetting and drying (AWD)", "source": "ICAR-IIRR / IRRI Rice Knowledge Bank", "url": "http://www.knowledgebank.irri.org/"},
    {"crop": "corn", "season": "Kharif (June–Sept) & Rabi (Oct–Feb)", "soil_ph": "5.8–7.0", "npk": "120-150:60:40 kg/ha", "irrigation": "Critical at knee-high, tasseling, silking, and grain filling", "source": "ICAR-IIMR Maize Production Guide", "url": "https://iimr.icar.gov.in/"},
    {"crop": "cotton", "season": "Kharif (April–June sowing)", "soil_ph": "6.0–8.0", "npk": "80-100:40-50:40-50 kg/ha", "irrigation": "Avoid waterlogging; critical at squaring, flowering, boll development", "source": "ICAR-CICR Cotton Portal", "url": "https://cicr.org.in/"},
    {"crop": "tomato", "season": "Year-round (Autumn-Winter & Spring-Summer)", "soil_ph": "6.0–7.0", "npk": "100-120:60-80:60-80 kg/ha", "irrigation": "Drip irrigation preferred; avoid overhead wetting to reduce foliar blight", "source": "TNAU Agritech / ICAR-IIHR", "url": "https://agritech.tnau.ac.in/horticulture/horti_vegetables_tomato.html"},
    {"crop": "potato", "season": "Rabi (Oct–Feb in Indo-Gangetic plains)", "soil_ph": "5.2–6.4", "npk": "150-180:80-100:100-120 kg/ha", "irrigation": "Light frequent irrigation; stop 10–15 days before haulm cutting", "source": "ICAR-CPRI Shimla", "url": "https://cpri.icar.gov.in/"},
    {"crop": "soybean", "season": "Kharif (June–Oct)", "soil_ph": "6.0–7.0", "npk": "20-30:60-80:40 kg/ha + Rhizobium", "irrigation": "Protective irrigation at pod initiation and seed filling", "source": "ICAR-IISR Indore", "url": "https://iisrindore.icar.gov.in/"},
    {"crop": "groundnut", "season": "Kharif (June–Oct) & Rabi/Summer", "soil_ph": "6.0–7.0", "npk": "20-25:40-50:30-40 kg/ha + Gypsum 400 kg/ha at pegging", "irrigation": "Critical at flowering, pegging, and pod development", "source": "ICAR-DGR Junagadh", "url": "https://dgr.icar.gov.in/"},
    {"crop": "chilli", "season": "Kharif & Rabi", "soil_ph": "6.0–7.0", "npk": "100-120:60:50 kg/ha", "irrigation": "Avoid stagnation; furrow or drip irrigation every 5–7 days", "source": "TNAU Agritech Chilli Portal", "url": "https://agritech.tnau.ac.in/horticulture/horti_vegetables_chilli.html"},
    {"crop": "apple", "season": "Temperate Perennial (Spring bloom, Summer–Autumn harvest)", "soil_ph": "5.5–6.5", "npk": "Balanced NPK + Boron & Calcium foliar support", "irrigation": "Drip irrigation during fruit set and cell expansion", "source": "UC IPM / ICAR-CITH", "url": "https://ipm.ucanr.edu/PMG/selectnewpest.apples.html"},
    {"crop": "grape", "season": "Perennial (Pruned Oct & April in tropical India)", "soil_ph": "6.5–7.5", "npk": "Stage-specific N-P-K + Mg, Zn, B fertigation", "irrigation": "Regulated drip; reduce humidity under canopy to limit downy/powdery mildew", "source": "ICAR-NRC Grapes Pune", "url": "https://nrcgrapes.icar.gov.in/"},
    {"crop": "orange", "season": "Perennial (Ambe, Mrig & Hasta bahar)", "soil_ph": "6.0–7.5", "npk": "600:200:300 g/tree/yr + Zn, Fe, Mn micronutrients", "irrigation": "Basin/drip; avoid trunk wetting to prevent Phytophthora", "source": "ICAR-CCRI Nagpur", "url": "https://ccri.icar.gov.in/"},
    {"crop": "peach", "season": "Temperate/Subtropical Perennial", "soil_ph": "6.0–6.8", "npk": "Split N in spring; K for fruit quality", "irrigation": "Critical during pit hardening and final swell", "source": "UC IPM Stone Fruit", "url": "https://ipm.ucanr.edu/"},
    {"crop": "strawberry", "season": "Rabi / Cool-season (Oct–March in plains; spring-summer in hills)", "soil_ph": "5.5–6.5", "npk": "80-100:50-60:80-100 kg/ha via fertigation", "irrigation": "Drip + plastic mulch to minimize leaf wetness and fruit rot", "source": "UC IPM Strawberry", "url": "https://ipm.ucanr.edu/"},
]

CURATED_NUTRIENT_DEFICIENCIES: list[tuple[str, str, str]] = [
    ("nitrogen", "Uniform yellowing (chlorosis) starting on older lower leaves; stunted growth", "Apply split urea/ammonium nitrate or organic compost; verify soil N"),
    ("phosphorus", "Purplish/reddish discoloration on older leaf margins; poor root vigor", "Apply DAP/SSP or rock phosphate with PSB biofertilizer based on soil test"),
    ("potassium", "Marginal scorching/browning on older leaves; weak stems and poor disease tolerance", "Apply MOP/SOP based on soil K status"),
    ("iron", "Interveinal chlorosis on young emerging leaves while veins stay green", "Foliar FeSO4 or chelated Fe-EDTA; check high soil pH (>7.5)"),
    ("zinc", "Little-leaf/rosetting and interveinal chlorosis on young leaves (khaira in rice, mottle leaf in citrus)", "Soil or foliar ZnSO4 application"),
    ("magnesium", "Interveinal chlorosis on older leaves with green V-shaped base", "Dolomitic limestone or magnesium sulfate foliar spray"),
]


def _norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", "_", (s or "").strip().lower()).strip("_")


def normalize_crop(text: str | None) -> str | None:
    if not text:
        return None
    low = text.strip().lower()
    if low in CROP_SYNONYMS:
        return CROP_SYNONYMS[low]
    n = _norm(low)
    for k, v in CROP_SYNONYMS.items():
        if k in low or _norm(k) == n:
            return v
    return n or None


def extract_entities(query: str) -> dict[str, Any]:
    q_low = (query or "").lower()
    crops_found: list[str] = []
    known_crops = ["apple", "chilli", "corn", "cotton", "grape", "groundnut", "orange", "peach", "potato", "rice", "soybean", "strawberry", "tomato"]
    for c in known_crops:
        if re.search(rf"\b{re.escape(c)}\b", q_low):
            crops_found.append(c)
    for syn, canon in CROP_SYNONYMS.items():
        if re.search(rf"\b{re.escape(syn)}\b", q_low) and canon not in crops_found:
            crops_found.append(canon)

    diseases_found: list[str] = []
    for syn, canon in DISEASE_SYNONYMS.items():
        if syn in q_low and canon not in diseases_found:
            diseases_found.append(canon)

    # Intent routing
    intent = "general_agriculture"
    if any(w in q_low for w in ["dosage", "dose", "ml per", "gram per", "how much chemical"]):
        intent = "dosage_safety_check"
    elif any(w in q_low for w in ["treat", "spray", "fungicide", "bactericide", "manage", "control", "prevent", "organic", "biocontrol"]):
        intent = "treatment_prevention"
    elif any(w in q_low for w in ["symptom", "spot", "lesion", "blight", "rust", "mildew", "rot", "wilt", "yellow"]):
        intent = "symptom_diagnosis"
    elif any(w in q_low for w in ["soil", "ph", "npk", "nitrogen", "phosphorus", "potassium", "deficien", "fertilizer", "micronutrient"]):
        intent = "soil_nutrient"
    elif any(w in q_low for w in ["weather", "humidity", "rain", "temperature", "cause", "why"]):
        intent = "environmental_cause"
    elif any(w in q_low for w in ["season", "kharif", "rabi", "irrigat", "sow", "harvest", "rotation", "cultivat"]):
        intent = "cultivation_agronomy"
    elif any(w in q_low for w in ["progress", "days", "forecast", "spread", "severity"]):
        intent = "progression_severity"

    return {"crops": crops_found, "diseases": diseases_found, "intent": intent}


def _upsert_entity(con: sqlite3.Connection, etype: str, name: str, meta: dict | None = None) -> int:
    canon = _norm(name) or name.lower().strip()
    row = con.execute("SELECT id FROM entities WHERE entity_type=? AND canonical_name=?", (etype, canon)).fetchone()
    if row:
        return int(row[0])
    cur = con.execute(
        "INSERT INTO entities(entity_type, name, canonical_name, synonyms_json, metadata_json) VALUES (?, ?, ?, ?, ?)",
        (etype, name.strip(), canon, "[]", json.dumps(meta or {})),
    )
    return int(cur.lastrowid)


def _upsert_rel(con: sqlite3.Connection, src_id: int, rel_type: str, dst_id: int, provenance: str, source_url: str = "", applicability: str = "global", weight: float = 1.0) -> None:
    con.execute(
        "INSERT OR IGNORE INTO relations(src_id, rel_type, dst_id, provenance, source_url, applicability, weight) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (src_id, rel_type, dst_id, provenance[:180], source_url[:300], applicability[:120], float(weight)),
    )


def build_knowledge_graph(force: bool = False) -> dict[str, Any]:
    """Build disk-backed SQLite Knowledge Graph + FTS5 index at `knowledge/ag_kg.sqlite`."""
    KG_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if KG_DB_PATH.exists() and not force:
        try:
            con = sqlite3.connect(KG_DB_PATH)
            cnt = con.execute("SELECT COUNT(*) FROM kg_docs").fetchone()[0]
            rel_cnt = con.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
            con.close()
            if cnt > 0 and rel_cnt > 0:
                return {"status": "existing", "db_path": str(KG_DB_PATH), "docs": cnt, "relations": rel_cnt}
        except Exception:
            pass

    if KG_DB_PATH.exists():
        KG_DB_PATH.unlink()

    con = sqlite3.connect(KG_DB_PATH)
    con.executescript(
        """
        PRAGMA journal_mode=WAL;
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_type TEXT NOT NULL,
            name TEXT NOT NULL,
            canonical_name TEXT NOT NULL,
            synonyms_json TEXT NOT NULL DEFAULT '[]',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            UNIQUE(entity_type, canonical_name)
        );
        CREATE INDEX idx_entities_type_canon ON entities(entity_type, canonical_name);

        CREATE TABLE relations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            src_id INTEGER NOT NULL,
            rel_type TEXT NOT NULL,
            dst_id INTEGER NOT NULL,
            provenance TEXT NOT NULL,
            source_url TEXT NOT NULL DEFAULT '',
            applicability TEXT NOT NULL DEFAULT 'global',
            weight REAL NOT NULL DEFAULT 1.0,
            UNIQUE(src_id, rel_type, dst_id, provenance)
        );
        CREATE INDEX idx_rel_src ON relations(src_id, rel_type);
        CREATE INDEX idx_rel_dst ON relations(dst_id, rel_type);

        CREATE TABLE kg_docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id TEXT UNIQUE NOT NULL,
            crop TEXT NOT NULL DEFAULT '',
            disease TEXT NOT NULL DEFAULT '',
            pathogen TEXT NOT NULL DEFAULT '',
            topic TEXT NOT NULL DEFAULT '',
            region TEXT NOT NULL DEFAULT 'global',
            source_name TEXT NOT NULL DEFAULT '',
            source_url TEXT NOT NULL DEFAULT '',
            license TEXT NOT NULL DEFAULT '',
            evidence_text TEXT NOT NULL DEFAULT '',
            source_tier TEXT NOT NULL DEFAULT 'primary'
        );
        CREATE INDEX idx_kg_docs_crop_dis ON kg_docs(crop, disease);

        CREATE VIRTUAL TABLE kg_docs_fts USING fts5(
            crop, disease, pathogen, topic, region, evidence_text,
            content='kg_docs', content_rowid='id'
        );
        """
    )

    doc_count = 0
    seen_ids: set[str] = set()

    def _add_doc_and_graph(doc_id: str, crop: str, disease: str, pathogen: str, topic: str, region: str, src_name: str, src_url: str, lic: str, text: str, tier: str) -> None:
        nonlocal doc_count
        if not text or doc_id in seen_ids:
            return
        seen_ids.add(doc_id)
        c_norm = _norm(crop)
        d_norm = _norm(disease)
        con.execute(
            "INSERT OR IGNORE INTO kg_docs(doc_id, crop, disease, pathogen, topic, region, source_name, source_url, license, evidence_text, source_tier) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (doc_id, c_norm, d_norm, pathogen or "", topic or "", region or "global", src_name or "", src_url or "", lic or "", text, tier),
        )
        doc_count += 1
        c_id = _upsert_entity(con, "crop", crop) if c_norm else None
        d_id = _upsert_entity(con, "disease", disease) if d_norm and d_norm != "healthy" else None
        s_id = _upsert_entity(con, "source", src_name or "PhytoSim KB", {"url": src_url, "license": lic})
        if c_id and d_id:
            _upsert_rel(con, c_id, "crop_has_disease", d_id, src_name, src_url, region)
        if d_id and pathogen and "healthy" not in pathogen.lower() and "none" not in pathogen.lower():
            p_id = _upsert_entity(con, "pathogen", pathogen)
            _upsert_rel(con, d_id, "disease_caused_by_pathogen", p_id, src_name, src_url, region)
        if d_id and s_id:
            _upsert_rel(con, d_id, "fact_supported_by_source", s_id, src_name, src_url, region)
        if d_id and topic in ("biological_treatment", "chemical_treatment", "integrated_pest_management", "treatment_and_prevention"):
            t_id = _upsert_entity(con, "treatment", f"{disease}_{topic}")
            _upsert_rel(con, t_id, "treatment_manages_disease", d_id, src_name, src_url, region)
        if d_id and topic == "prevention":
            pr_id = _upsert_entity(con, "prevention_method", f"{disease}_prevention")
            _upsert_rel(con, pr_id, "prevention_reduces_risk", d_id, src_name, src_url, region)
        if d_id and topic in ("symptoms", "symptoms_and_differentiation"):
            sy_id = _upsert_entity(con, "symptom", f"{disease}_symptoms")
            _upsert_rel(con, d_id, "disease_has_symptom", sy_id, src_name, src_url, region)
        if d_id and topic in ("soil_weather_requirements", "environmental_and_soil_factors"):
            ef_id = _upsert_entity(con, "environmental_factor", f"{disease}_env_risk")
            _upsert_rel(con, d_id, "disease_associated_with_environment", ef_id, src_name, src_url, region)

    # 1. Ingest documents.jsonl (2,925 docs)
    if DOCS_JSONL.is_file():
        with DOCS_JSONL.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                _add_doc_and_graph(
                    doc_id=row.get("doc_id", f"doc_{doc_count}"),
                    crop=row.get("crop", ""),
                    disease=row.get("disease", ""),
                    pathogen=row.get("pathogen", ""),
                    topic=row.get("topic", ""),
                    region=row.get("geographical_applicability", "global"),
                    src_name=row.get("source_organization", ""),
                    src_url=row.get("source_url", ""),
                    lic=row.get("license", ""),
                    text=row.get("evidence_text", ""),
                    tier="curated_rag",
                )

    # 2. Ingest rag_v4 knowledge.sqlite (3,481 chunks)
    if RAG_V4_SQLITE.is_file():
        rcon = sqlite3.connect(RAG_V4_SQLITE)
        for chunk_id, coll, crop, disease, pathogen, sname, surl, reg, text in rcon.execute(
            "SELECT chunk_id, collection, crop, disease, pathogen, source_name, source_url, region, text FROM chunks"
        ):
            _add_doc_and_graph(
                doc_id=f"v4_{chunk_id}",
                crop=crop or "",
                disease=disease or "",
                pathogen=pathogen or "",
                topic=coll or "",
                region=reg or "global",
                src_name=sname or "",
                src_url=surl or "",
                lic="See source registry",
                text=text or "",
                tier="rag_v4",
            )
        rcon.close()

    # 3. Ingest curated agronomy & nutrient deficiency KG triples
    for item in CURATED_CROP_AGRONOMY:
        c_id = _upsert_entity(con, "crop", item["crop"])
        se_id = _upsert_entity(con, "growth_stage", item["season"])
        nu_id = _upsert_entity(con, "nutrient", f"NPK {item['npk']}")
        so_id = _upsert_entity(con, "soil_type", f"pH {item['soil_ph']}")
        _upsert_rel(con, c_id, "crop_grows_in_season", se_id, item["source"], item["url"], "India / Global")
        _upsert_rel(con, c_id, "crop_requires_nutrient", nu_id, item["source"], item["url"], "India / Global")
        _upsert_rel(con, c_id, "disease_associated_with_environment", so_id, item["source"], item["url"], "Optimal soil")
        _add_doc_and_graph(
            doc_id=f"agronomy_{item['crop']}",
            crop=item["crop"],
            disease="healthy",
            pathogen="None",
            topic="cultivation_agronomy",
            region="India / Global",
            src_name=item["source"],
            src_url=item["url"],
            lic="Public Agricultural Extension",
            text=f"{item['crop'].title()} agronomy: Season: {item['season']}. Optimal soil pH: {item['soil_ph']}. Recommended NPK: {item['npk']}. Irrigation: {item['irrigation']}.",
            tier="curated_agronomy",
        )

    for nut, symp, rem in CURATED_NUTRIENT_DEFICIENCIES:
        n_id = _upsert_entity(con, "nutrient", nut)
        sy_id = _upsert_entity(con, "symptom", symp[:80])
        _upsert_rel(con, n_id, "deficiency_causes_symptom", sy_id, "ICAR / FAO Soil Fertility Guide", "https://www.fao.org/agrovoc/", "Global")
        _add_doc_and_graph(
            doc_id=f"nutrient_{nut}",
            crop="general",
            disease=f"{nut}_deficiency",
            pathogen="Abiotic nutrient deficiency",
            topic="nutrient_deficiency",
            region="Global",
            src_name="ICAR / FAO Plant Nutrition Guide",
            src_url="https://www.fao.org/agrovoc/",
            lic="Public Extension",
            text=f"{nut.title()} deficiency symptoms: {symp}. Management: {rem}",
            tier="curated_nutrient",
        )

    con.execute("INSERT INTO kg_docs_fts(kg_docs_fts) VALUES ('rebuild')")
    ent_cnt = con.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
    rel_cnt = con.execute("SELECT COUNT(*) FROM relations").fetchone()[0]
    con.commit()
    con.close()
    return {"status": "built", "db_path": str(KG_DB_PATH), "docs": doc_count, "entities": ent_cnt, "relations": rel_cnt}


def query_kg(
    query: str,
    *,
    crop: str | None = None,
    disease: str | None = None,
    limit: int = 6,
) -> dict[str, Any]:
    """Hybrid retrieval: entity extraction + KG triples + FTS5 BM25 + exact-match re-ranking."""
    if not KG_DB_PATH.is_file():
        build_knowledge_graph()

    extracted = extract_entities(query)
    target_crop = normalize_crop(crop) or (extracted["crops"][0] if extracted["crops"] else None)
    target_disease = _norm(disease) or (extracted["diseases"][0] if extracted["diseases"] else None)

    con = sqlite3.connect(KG_DB_PATH)
    con.row_factory = sqlite3.Row

    # 1. Graph triples for target_crop / target_disease
    triples: list[dict[str, str]] = []
    if target_crop or target_disease:
        for key_type, key_val in [("crop", target_crop), ("disease", target_disease)]:
            if not key_val:
                continue
            rows = con.execute(
                """
                SELECT e1.entity_type AS src_type, e1.name AS src_name, r.rel_type,
                       e2.entity_type AS dst_type, e2.name AS dst_name, r.provenance, r.source_url
                FROM relations r
                JOIN entities e1 ON e1.id = r.src_id
                JOIN entities e2 ON e2.id = r.dst_id
                WHERE (e1.entity_type = ? AND e1.canonical_name = ?)
                   OR (e2.entity_type = ? AND e2.canonical_name = ?)
                LIMIT 18
                """,
                (key_type, key_val, key_type, key_val),
            ).fetchall()
            for r in rows:
                t = {
                    "subject": r["src_name"],
                    "predicate": r["rel_type"],
                    "object": r["dst_name"],
                    "provenance": r["provenance"],
                    "url": r["source_url"],
                }
                if t not in triples:
                    triples.append(t)

    # 2. FTS5 BM25 retrieval + exact crop/disease boost
    terms = [t for t in re.findall(r"[A-Za-z0-9_]{2,}", query) if t.lower() not in {"what", "how", "why", "the", "and", "for", "with", "this", "that", "from", "are", "can"}]
    if target_crop:
        terms.append(target_crop)
    if target_disease:
        terms.append(target_disease.replace("_", " "))
    fts_expr = " OR ".join(dict.fromkeys(f'"{t}"' for t in terms[:10]))

    candidates: list[dict[str, Any]] = []
    if fts_expr:
        rows = con.execute(
            """
            SELECT d.doc_id, d.crop, d.disease, d.pathogen, d.topic, d.region,
                   d.source_name, d.source_url, d.license, d.evidence_text,
                   bm25(kg_docs_fts) AS bm25_score
            FROM kg_docs_fts
            JOIN kg_docs d ON d.id = kg_docs_fts.rowid
            WHERE kg_docs_fts MATCH ?
            ORDER BY bm25_score
            LIMIT 40
            """,
            (fts_expr,),
        ).fetchall()
        seen_text: set[str] = set()
        for r in rows:
            txt_sig = r["evidence_text"][:140].lower()
            if txt_sig in seen_text:
                continue
            seen_text.add(txt_sig)
            score = -float(r["bm25_score"])
            if target_crop and r["crop"] == target_crop:
                score += 12.0
            if target_disease and r["disease"] == target_disease:
                score += 18.0
            if r["topic"] == extracted["intent"]:
                score += 4.0
            candidates.append({
                "doc_id": r["doc_id"],
                "crop": r["crop"],
                "disease": r["disease"],
                "pathogen": r["pathogen"],
                "topic": r["topic"],
                "region": r["region"],
                "source_name": r["source_name"],
                "source_url": r["source_url"],
                "license": r["license"],
                "evidence_text": r["evidence_text"],
                "score": round(score, 4),
            })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    con.close()
    return {
        "intent": extracted["intent"],
        "identified_crop": target_crop,
        "identified_disease": target_disease,
        "triples": triples[:12],
        "documents": candidates[:limit],
    }


def build_evidence_packet(
    query: str,
    *,
    diagnosis_context: dict[str, Any] | None = None,
    limit: int = 5,
) -> dict[str, Any]:
    """Build a compact, structured evidence packet for small local SLMs (1.5B–2B)."""
    diag = diagnosis_context or {}
    vision = diag.get("vision") or {}
    mcce = diag.get("mcce") or {}
    treatment = diag.get("treatment") or {}
    dpsm = diag.get("dpsm") or {}
    env = diag.get("environment") or {}

    crop_hint = vision.get("crop")
    disease_hint = vision.get("disease")
    kg_res = query_kg(query, crop=crop_hint, disease=disease_hint, limit=limit)

    missing_info: list[str] = []
    if not kg_res["identified_crop"]:
        missing_info.append("Crop species not specified")
    if env.get("missing_fields"):
        missing_info.append(f"Missing environmental/soil fields: {', '.join(env['missing_fields'][:5])}")
    if vision and vision.get("severity_reliable") is False:
        missing_info.append(vision.get("severity_note") or "CORAL severity stage 0 unreliable on single-leaf diseased sample")

    limitations = [
        "MCCE factors are probable hypotheses, not confirmed laboratory causation.",
        "No synthetic pesticide dosages or unverified efficacy percentages are generated.",
    ]
    if dpsm:
        limitations.append("DPSM uses persistence_fallback by default because fitted Markov underperformed persistence on Corteva data.")

    citations = [
        {
            "id": d["doc_id"],
            "title": f"{d['crop'] or 'general'} — {d['disease'] or d['topic']} ({d['source_name']})",
            "source": d["source_name"],
            "url": d["source_url"],
            "body": d["evidence_text"][:320],
        }
        for d in kg_res["documents"]
    ]

    return {
        "user_intent": kg_res["intent"],
        "identified_crop": kg_res["identified_crop"],
        "identified_disease": kg_res["identified_disease"],
        "vision_summary": {
            "crop": vision.get("crop"),
            "disease": vision.get("disease"),
            "confidence": vision.get("confidence"),
            "severity_stage": vision.get("severity_stage"),
            "severity_reliable": vision.get("severity_reliable"),
        } if vision else None,
        "environmental_measurements": env.get("values") if env else None,
        "probable_contributing_factors": (mcce.get("top_factors") or [])[:3],
        "applicable_management": treatment.get("management") if treatment else None,
        "dpsm_projection_summary": {
            "recommended_mode": dpsm.get("recommended_mode"),
            "days": dpsm.get("days"),
            "final_persistence_severity": (dpsm.get("persistence_fallback") or {}).get("final_expected_severity"),
        } if dpsm else None,
        "structured_kg_facts": kg_res["triples"][:8],
        "relevant_excerpts": [
            f"[{c['id']}] ({c['source']}): {c['body']}" for c in citations
        ],
        "citations": citations,
        "missing_information": missing_info,
        "uncertainty_and_limitations": limitations,
    }
