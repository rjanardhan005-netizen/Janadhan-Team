"""Adaptive Local Agricultural Language Model (AKM) + Hybrid KG Engine.

Supports:
- Low-memory adaptive profiles: 4 GB, 6 GB, 8-12 GB, 16+ GB RAM.
- Embedded GGUF inference via `llama-cpp-python` (Qwen3.5-2B / Qwen3-1.7B / Qwen2.5-1.5B-Instruct).
- Graceful deterministic KG fallback when `PHYTOSIM_DISABLE_LLM=1`, `llama_cpp` is absent, or `.gguf` is missing.
- Streaming token generation and bounded multi-turn conversation memory.
"""
from __future__ import annotations

import importlib.util
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from backend.ag_kg import APP_ROOT, build_evidence_packet

AKM_MODELS_DIR = Path(os.environ.get("PHYTOSIM_AKM_DIR", str(APP_ROOT / "models" / "akm")))

MEMORY_PROFILES: dict[str, dict[str, Any]] = {
    "4gb": {
        "label": "4 GB RAM (Minimal / Sequential + Deterministic Fallback)",
        "n_ctx": 1024,
        "n_batch": 128,
        "n_gpu_layers": 0,
        "max_tokens": 256,
        "rag_limit": 3,
        "sequential_unload": True,
    },
    "6gb": {
        "label": "6 GB RAM (Compact Quantized 1.5B-2B)",
        "n_ctx": 1536,
        "n_batch": 256,
        "n_gpu_layers": 12,
        "max_tokens": 384,
        "rag_limit": 4,
        "sequential_unload": False,
    },
    "8_12gb": {
        "label": "8-12 GB RAM (Standard Quantized + Hybrid Retrieval)",
        "n_ctx": 2048,
        "n_batch": 256,
        "n_gpu_layers": 20,
        "max_tokens": 512,
        "rag_limit": 5,
        "sequential_unload": False,
    },
    "16gb_plus": {
        "label": "16+ GB RAM (Full GPU Offload + Expanded Context)",
        "n_ctx": 4096,
        "n_batch": 512,
        "n_gpu_layers": -1,
        "max_tokens": 640,
        "rag_limit": 6,
        "sequential_unload": False,
    },
}

_LLM_LOCK = threading.Lock()
_LLM_INSTANCE: Any = None
_LLM_PATH: str | None = None


def _ensure_cuda_dlls() -> None:
    """Ensure PyTorch CUDA DLL directory is registered before loading llama_cpp on Windows."""
    try:
        import torch  # noqa: F401
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.is_dir() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))
    except Exception:
        pass


def llama_cpp_available() -> bool:
    return importlib.util.find_spec("llama_cpp") is not None


def detect_memory_profile(override: str | None = None) -> dict[str, Any]:
    req = (override or os.environ.get("PHYTOSIM_MEMORY_PROFILE", "auto")).strip().lower()
    if req in MEMORY_PROFILES:
        prof = dict(MEMORY_PROFILES[req])
        prof["profile_id"] = req
        return prof

    ram_gb = 8.0
    try:
        import psutil
        ram_gb = psutil.virtual_memory().total / (1024**3)
    except Exception:
        pass

    if ram_gb < 5.0:
        pid = "4gb"
    elif ram_gb < 7.5:
        pid = "6gb"
    elif ram_gb < 14.0:
        pid = "8_12gb"
    else:
        pid = "16gb_plus"

    prof = dict(MEMORY_PROFILES[pid])
    prof["profile_id"] = pid
    prof["detected_ram_gb"] = round(ram_gb, 2)
    return prof


def find_akm_gguf() -> Path | None:
    env_path = os.environ.get("PHYTOSIM_AKM_MODEL", "").strip()
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
    if not AKM_MODELS_DIR.is_dir():
        return None
    ggufs = sorted(AKM_MODELS_DIR.glob("*.gguf"))
    if not ggufs:
        return None
    # Prefer Q4_K_M 1.5B-2B models over larger/older ones
    for pref in ("qwen3.5-2b", "qwen3-1.7b", "qwen2.5-1.5b"):
        for g in ggufs:
            if pref in g.name.lower() and "q4_k_m" in g.name.lower():
                return g
    for g in ggufs:
        if "q4_k_m" in g.name.lower():
            return g
    return ggufs[0]


def is_llm_enabled() -> bool:
    if os.environ.get("PHYTOSIM_DISABLE_LLM", "").strip().lower() in ("1", "true", "yes"):
        return False
    return llama_cpp_available() and (find_akm_gguf() is not None)


def get_akm_status() -> dict[str, Any]:
    gguf = find_akm_gguf()
    prof = detect_memory_profile()
    disabled_env = os.environ.get("PHYTOSIM_DISABLE_LLM", "").strip().lower() in ("1", "true", "yes")
    avail = (not disabled_env) and llama_cpp_available() and (gguf is not None)
    reason = "Ready" if avail else (
        "Disabled by PHYTOSIM_DISABLE_LLM" if disabled_env else
        "llama_cpp not installed" if not llama_cpp_available() else
        "No GGUF model found in models/akm/"
    )
    return {
        "available": avail,
        "status": "ready" if avail else "unavailable",
        "model": gguf.name if gguf else None,
        "model_path": str(gguf) if gguf else None,
        "profile": prof["profile_id"],
        "reason": reason,
    }


def _get_llm(profile: dict[str, Any]) -> Any:
    global _LLM_INSTANCE, _LLM_PATH
    gguf = find_akm_gguf()
    if gguf is None:
        return None
    with _LLM_LOCK:
        if _LLM_INSTANCE is not None and _LLM_PATH == str(gguf):
            return _LLM_INSTANCE
        _ensure_cuda_dlls()
        from llama_cpp import Llama

        n_gpu = int(profile["n_gpu_layers"])
        try:
            import torch
            if not torch.cuda.is_available():
                n_gpu = 0
        except Exception:
            n_gpu = 0

        _LLM_INSTANCE = Llama(
            model_path=str(gguf),
            n_ctx=int(profile["n_ctx"]),
            n_batch=int(profile["n_batch"]),
            n_gpu_layers=n_gpu,
            verbose=False,
        )
        _LLM_PATH = str(gguf)
        return _LLM_INSTANCE


def unload_llm() -> None:
    global _LLM_INSTANCE, _LLM_PATH
    with _LLM_LOCK:
        _LLM_INSTANCE = None
        _LLM_PATH = None


def _build_messages(query: str, packet: dict[str, Any], history: list[dict[str, str]] | None = None) -> list[dict[str, str]]:
    sys_prompt = (
        "You are PhytoSim AI Agricultural Assistant, an evidence-grounded plant pathology and agronomy helper. "
        "Answer ONLY using the provided Evidence Packet. "
        "Cite source IDs like [doc_id] when stating facts. "
        "NEVER invent pesticide dosages, unverified efficacy percentages, or confirmed causal claims. "
        "If the Evidence Packet lacks information to answer safely, state what is missing clearly. "
        "Keep answers concise, structured, and farmer-actionable."
    )
    ctx_lines = [
        f"Intent: {packet['user_intent']}",
        f"Crop: {packet['identified_crop'] or 'unspecified'} | Disease: {packet['identified_disease'] or 'unspecified'}",
    ]
    if packet.get("vision_summary"):
        vs = packet["vision_summary"]
        ctx_lines.append(f"CVDDM Vision: {vs.get('crop')} / {vs.get('disease')} (conf={vs.get('confidence')}, severity={vs.get('severity_stage')}, reliable={vs.get('severity_reliable')})")
    if packet.get("probable_contributing_factors"):
        factors = ", ".join(f"{f.get('cause')} ({f.get('probability')})" for f in packet["probable_contributing_factors"])
        ctx_lines.append(f"MCCE Probable Factors (not confirmed causation): {factors}")
    if packet.get("dpsm_projection_summary"):
        ds = packet["dpsm_projection_summary"]
        ctx_lines.append(f"DPSM: mode={ds.get('recommended_mode')}, {ds.get('days')}d, persistence_final_sev={ds.get('final_persistence_severity')}")
    if packet.get("structured_kg_facts"):
        triples_txt = "; ".join(f"{t['subject']} -[{t['predicate']}]-> {t['object']} ({t['provenance']})" for t in packet["structured_kg_facts"][:6])
        ctx_lines.append(f"Knowledge Graph Facts: {triples_txt}")
    if packet.get("relevant_excerpts"):
        ctx_lines.append("Evidence Excerpts:\n" + "\n".join(packet["relevant_excerpts"][:5]))
    if packet.get("missing_information"):
        ctx_lines.append("Missing Info: " + "; ".join(packet["missing_information"]))
    ctx_lines.append("Limitations: " + " ".join(packet["uncertainty_and_limitations"]))

    msgs: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    for h in (history or [])[-4:]:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            msgs.append({"role": h["role"], "content": str(h["content"])[:500]})
    msgs.append({"role": "user", "content": f"Evidence Packet:\n{chr(10).join(ctx_lines)}\n\nQuestion: {query}"})
    return msgs


def _deterministic_fallback_answer(query: str, packet: dict[str, Any]) -> str:
    parts: list[str] = []
    crop = packet.get("identified_crop") or "unspecified crop"
    dis = packet.get("identified_disease") or "general agronomy"
    parts.append(f"**Verified Agricultural Knowledge Summary ({crop} — {dis})**")
    if packet.get("vision_summary"):
        vs = packet["vision_summary"]
        parts.append(f"- **Vision Screening:** {vs.get('crop')} / {vs.get('disease')} (confidence {vs.get('confidence')}, severity `{vs.get('severity_stage')}`, reliable={vs.get('severity_reliable')}).")
    if packet.get("structured_kg_facts"):
        facts = "; ".join(f"{t['subject']} {t['predicate'].replace('_', ' ')} {t['object']}" for t in packet["structured_kg_facts"][:4])
        parts.append(f"- **Knowledge Graph:** {facts}.")
    if packet.get("citations"):
        parts.append("- **Retrieved Evidence:**")
        for c in packet["citations"][:3]:
            parts.append(f"  - [{c['id']}] {c['body']} *(Source: {c['source']})*")
    else:
        parts.append("- No matching records were found in the local verified agricultural corpus for this query.")
    if packet.get("missing_information"):
        parts.append(f"- **Missing Context:** {'; '.join(packet['missing_information'])}")
    parts.append(f"- **Safety & Limitations:** {' '.join(packet['uncertainty_and_limitations'])}")
    return "\n".join(parts)


def generate_answer(
    query: str,
    *,
    diagnosis_context: dict[str, Any] | None = None,
    history: list[dict[str, str]] | None = None,
    profile_override: str | None = None,
    use_llm: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    prof = detect_memory_profile(profile_override)
    packet = build_evidence_packet(query, diagnosis_context=diagnosis_context, limit=int(prof["rag_limit"]))

    llm_used = False
    model_name = None
    answer_text = ""

    if use_llm and is_llm_enabled():
        try:
            llm = _get_llm(prof)
            if llm is not None:
                msgs = _build_messages(query, packet, history=history)
                resp = llm.create_chat_completion(
                    messages=msgs,
                    max_tokens=int(prof["max_tokens"]),
                    temperature=0.2,
                    top_p=0.9,
                )
                raw_txt = (resp["choices"][0]["message"]["content"] or "").strip()
                # Strip any <think>...</think> block from Qwen3/3.5 thinking output if present
                if "</think>" in raw_txt:
                    raw_txt = raw_txt.split("</think>", 1)[-1].strip()
                if raw_txt:
                    answer_text = raw_txt
                    llm_used = True
                    model_name = Path(_LLM_PATH).name if _LLM_PATH else None
                if prof.get("sequential_unload"):
                    unload_llm()
        except Exception:
            llm_used = False

    if not answer_text:
        answer_text = _deterministic_fallback_answer(query, packet)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "answer": answer_text,
        "llm_used": llm_used,
        "model": model_name or "Deterministic-KG-Fallback",
        "profile": prof["profile_id"],
        "mode": f"Hybrid KG + {model_name}" if llm_used else "Hybrid KG (Non-LLM Fallback)",
        "latency_ms": latency_ms,
        "evidence_packet": packet,
        "citations": packet["citations"],
    }


def stream_answer(
    query: str,
    *,
    diagnosis_context: dict[str, Any] | None = None,
    history: list[dict[str, str]] | None = None,
    profile_override: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield incremental token chunks followed by a final metadata event."""
    prof = detect_memory_profile(profile_override)
    packet = build_evidence_packet(query, diagnosis_context=diagnosis_context, limit=int(prof["rag_limit"]))
    if is_llm_enabled():
        try:
            llm = _get_llm(prof)
            if llm is not None:
                msgs = _build_messages(query, packet, history=history)
                in_think = False
                full = []
                for chunk in llm.create_chat_completion(
                    messages=msgs,
                    max_tokens=int(prof["max_tokens"]),
                    temperature=0.2,
                    top_p=0.9,
                    stream=True,
                ):
                    delta = chunk["choices"][0].get("delta", {}).get("content") or ""
                    if not delta:
                        continue
                    if "<think>" in delta:
                        in_think = True
                        delta = delta.split("<think>", 1)[0]
                    if in_think:
                        if "</think>" in delta:
                            in_think = False
                            delta = delta.split("</think>", 1)[-1]
                        else:
                            continue
                    if delta:
                        full.append(delta)
                        yield {"type": "token", "text": delta}
                if prof.get("sequential_unload"):
                    unload_llm()
                yield {
                    "type": "done",
                    "answer": "".join(full).strip(),
                    "llm_used": True,
                    "model": Path(_LLM_PATH).name if _LLM_PATH else None,
                    "citations": packet["citations"],
                    "evidence_packet": packet,
                }
                return
        except Exception:
            pass

    fallback = _deterministic_fallback_answer(query, packet)
    yield {"type": "token", "text": fallback}
    yield {
        "type": "done",
        "answer": fallback,
        "llm_used": False,
        "model": "Deterministic-KG-Fallback",
        "citations": packet["citations"],
        "evidence_packet": packet,
    }
