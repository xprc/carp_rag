"""Retrieval fusion (RRF), 1-hop bridge entity extraction, and structured output parsing."""

import collections
import re
from typing import List

import numpy as np

from carp_rag.models.llm import strip_thinking

# Match Title-Case entity words or 2-5 char uppercase acronyms while avoiding
# long ALL-CAPS legal boilerplate headers (e.g. CONFIDENTIAL, AGREEMENT).
_ENT_WORD = r"(?:[A-Z][a-z][a-zA-Z0-9'-]*|[A-Z]{2,5})"
_ENT_SPAN_RE = re.compile(rf"\b{_ENT_WORD}(?:\s+{_ENT_WORD})*\b")
_ENT_STOP = {
    "the",
    "in",
    "on",
    "at",
    "by",
    "for",
    "and",
    "from",
    "after",
    "before",
    "his",
    "her",
    "its",
    "this",
    "that",
    "when",
    "while",
    "however",
    "although",
    "according",
    "based",
    "what",
    "which",
    "where",
    "who",
    "why",
    "how",
    "if",
    "section",
    "exhibit",
    "article",
    "passage",
    "an",
    "a",
    "as",
    "it",
    "there",
    "these",
    "those",
    "such",
    "some",
    "many",
    "most",
    "both",
    "one",
    "two",
    "first",
    "second",
}

_ANS_FIELD_RE = re.compile(r"(?:^|\n)\s*\**\s*answer\s*:\s*\**\s*(.+)", flags=re.IGNORECASE)


def rrf_merge(
    dense_rank: np.ndarray,
    sparse_rank: np.ndarray,
    k_rrf: int = 60,
    top_k: int = 6,
) -> List[int]:
    """Combine dense and sparse rank lists using Reciprocal Rank Fusion."""
    scores = collections.defaultdict(float)
    for rank, idx in enumerate(dense_rank[:50]):
        scores[int(idx)] += 1.0 / (k_rrf + rank + 1)
    for rank, idx in enumerate(sparse_rank[:50]):
        scores[int(idx)] += 1.0 / (k_rrf + rank + 1)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [idx for idx, _ in ranked[:top_k]]


def extract_bridge_entities(
    question: str, seed_passages: List[str], max_ents: int = 25
) -> str:
    """Extract unseen capitalized entity spans from seed passages for a 1-hop bridge query."""
    q_low = question.lower()
    seen = set()
    bridge_ents: List[str] = []
    for p_txt in seed_passages[:3]:
        for match in _ENT_SPAN_RE.findall(p_txt):
            m_low = match.lower()
            if (
                len(match) > 2
                and m_low not in _ENT_STOP
                and m_low not in q_low
                and m_low not in seen
            ):
                seen.add(m_low)
                bridge_ents.append(match)
                if len(bridge_ents) >= max_ents:
                    return f"{question} {' '.join(bridge_ents)}"
    return f"{question} {' '.join(bridge_ents)}" if bridge_ents else question


def extract_final_answer_field(text: str) -> str:
    """Extract the final `Answer:` field from structured two-line Bridge-Hybrid responses."""
    cleaned = strip_thinking(text)
    matches = _ANS_FIELD_RE.findall(cleaned)
    if matches:
        ans = matches[-1].strip().strip("*").strip()
        if ans:
            return ans
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if lines:
        last = lines[-1]
        if last.lower().startswith("hop:") and len(lines) == 1:
            return last
        return re.sub(r"^\**\s*answer\s*:\s*\**\s*", "", last, flags=re.IGNORECASE).strip()
    return cleaned


def format_rag_prompt(
    question: str, chunks: List[str], suffix: str = "Answer concisely:"
) -> str:
    """Format retrieved passages and the target question into a single user prompt."""
    ctx = "\n\n".join(f"[Passage {i + 1}]\n{c}" for i, c in enumerate(chunks))
    return f"Context:\n{ctx}\n\nQuestion: {question}\n{suffix}"
