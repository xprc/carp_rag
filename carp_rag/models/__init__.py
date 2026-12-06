"""Model wrappers for dense retrieval embeddings and local/vLLM LLM inference."""

from carp_rag.models.embedder import DenseEmbedder
from carp_rag.models.llm import (
    LLMGenerator,
    apply_chat_template_non_thinking,
    strip_thinking,
)

__all__ = [
    "DenseEmbedder",
    "LLMGenerator",
    "apply_chat_template_non_thinking",
    "strip_thinking",
]
