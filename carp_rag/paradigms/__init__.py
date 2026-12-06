"""RAG retrieval heuristics (RRF, bridge-entity hop) and paradigm execution."""

from carp_rag.paradigms.executor import run_all_paradigms
from carp_rag.paradigms.retrieval import (
    extract_bridge_entities,
    extract_final_answer_field,
    format_rag_prompt,
    rrf_merge,
)

__all__ = [
    "extract_bridge_entities",
    "extract_final_answer_field",
    "format_rag_prompt",
    "rrf_merge",
    "run_all_paradigms",
]
