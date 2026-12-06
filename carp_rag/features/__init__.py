"""Feature extraction modules: surface counts, sparse/dense probes, and inner-CV OOF priors."""

from carp_rag.features.dense_probe import (
    extract_dense_probe_for_domain,
    load_or_compute_dense_artifacts,
)
from carp_rag.features.meta_oof import compute_dense_oof_probs, compute_lexical_oof_probs
from carp_rag.features.sparse_probe import (
    build_corpus_probe_index,
    extract_sparse_probe_for_domain,
)
from carp_rag.features.surface import extract_basic_surface_counts

__all__ = [
    "build_corpus_probe_index",
    "compute_dense_oof_probs",
    "compute_lexical_oof_probs",
    "extract_basic_surface_counts",
    "extract_dense_probe_for_domain",
    "extract_sparse_probe_for_domain",
    "load_or_compute_dense_artifacts",
]
