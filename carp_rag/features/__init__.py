"""Pre-generation sparse probing, lexical OOF priors, surface counts, and optional dense alignment."""

from carp_rag.features.dense_probe import (
    extract_dense_probe_for_domain,
    load_or_compute_dense_artifacts,
)
from carp_rag.features.lexical_priors import (
    compute_dense_oof_probs,
    compute_lexical_oof_probs,
    fit_lexical_bundle,
    predict_lexical_bundle,
)
from carp_rag.features.sparse_probe import (
    build_corpus_probe_index,
    build_index_from_passages,
    compute_41_probe_row,
    extract_probe_at_k,
    precompute_top50_candidates,
    run_sparse_inverted_probe,
)
from carp_rag.features.surface import extract_surface_features

__all__ = [
    "build_corpus_probe_index",
    "build_index_from_passages",
    "compute_41_probe_row",
    "compute_dense_oof_probs",
    "compute_lexical_oof_probs",
    "extract_dense_probe_for_domain",
    "extract_probe_at_k",
    "extract_surface_features",
    "fit_lexical_bundle",
    "load_or_compute_dense_artifacts",
    "precompute_top50_candidates",
    "predict_lexical_bundle",
    "run_sparse_inverted_probe",
]
