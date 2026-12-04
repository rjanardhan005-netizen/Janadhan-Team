"""Shared ChatGPT-style conversation serialization & context-budget truncation for AKM v2 SFT and inference."""

from __future__ import annotations

from typing import Sequence
from tokenizers import Tokenizer

DEFAULT_SYSTEM_PROMPT = (
    "You are PhytoSim AKM, an evidence-grounded agricultural assistant. "
    "Respond clearly in Markdown matching the user's requested depth, cite retrieved [doc_id] evidence when provided, "
    "and acknowledge uncertainty or reject unsupported claims."
)


def serialize_conversation(
    turns: Sequence[dict[str, str]],
    tok: Tokenizer,
    bos_id: int,
    eos_id: int,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    evidence_blocks: Sequence[dict[str, str]] | None = None,
    max_src_tokens: int = 256,
) -> list[int]:
    """Serialize system + optional RAG evidence + multi-turn history + current user message within max_src_tokens.

    Guarantees the current (final) user turn and 'Assistant:' cue are NEVER dropped during history truncation.
    """
    if not turns or turns[-1]["role"] != "user":
        raise ValueError("Conversation must end with a user turn.")

    sys_ids = tok.encode(f"System: {system_prompt}\n").ids
    cur_user_ids = tok.encode(f"User: {turns[-1]['content'].strip()}\nAssistant:").ids

    ev_ids: list[int] = []
    if evidence_blocks:
        ev_str = "Evidence:\n" + "\n".join(
            f"[{b['doc_id']}] {b['evidence_text'].strip()}" for b in evidence_blocks if b.get("evidence_text")
        ) + "\n"
        ev_ids = tok.encode(ev_str).ids

    # Budget allocation: [BOS] + sys + evidence + recent_history + current_user + [EOS] <= max_src_tokens
    fixed_budget = 2 + len(cur_user_ids)
    if fixed_budget >= max_src_tokens:
        trimmed_user = cur_user_ids[-(max_src_tokens - 2):]
        return [bos_id, *trimmed_user, eos_id]

    rem = max_src_tokens - fixed_budget
    if len(sys_ids) > rem:
        sys_ids = sys_ids[: max(0, rem // 3)]
    rem -= len(sys_ids)

    if ev_ids:
        max_ev = min(len(ev_ids), max(48, rem // 2))
        ev_ids = ev_ids[:max_ev]
        rem -= len(ev_ids)

    # Fit as many recent history turns as fit inside remaining budget
    hist_chunks: list[list[int]] = []
    for t in reversed(turns[:-1]):
        role = "User" if t["role"] == "user" else "Assistant"
        t_ids = tok.encode(f"{role}: {t['content'].strip()}\n").ids
        if len(t_ids) <= rem:
            hist_chunks.append(t_ids)
            rem -= len(t_ids)
        else:
            break
    hist_chunks.reverse()
    hist_ids = [tok_id for ch in hist_chunks for tok_id in ch]
    return [bos_id, *sys_ids, *ev_ids, *hist_ids, *cur_user_ids, eos_id]
