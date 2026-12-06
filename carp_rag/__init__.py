"""CARP-RAG: Corpus-Aware Retrieval-Probing Adaptive Routing package."""

import os

# Work around httpx2/hf_transfer Xet decompression bugs on certain Linux hosts
# before any HuggingFace transformers/hub module is imported.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from carp_rag.config import ExperimentConfig
from carp_rag.pipeline import run_experiment

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ExperimentConfig",
    "run_experiment",
]
