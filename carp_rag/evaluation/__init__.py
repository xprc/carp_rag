"""Evaluation metrics, reporting tables, JSON outputs, and LaTeX export utilities."""

from carp_rag.evaluation.metrics import (
    beneficial_m3_metrics,
    clf_summary,
    compute_router_metrics,
    eval_e2e_policy,
    exact_match,
    mcnemar_exact_p,
    normalize_text,
    oracle_tie_breakdown,
    paired_bootstrap_ci_and_p,
    score_paradigm_generations,
    token_f1_and_recall,
    word_count,
)
from carp_rag.evaluation.reporting import (
    export_latex_table,
    print_e2e_and_pareto,
    print_paradigm_type_f1,
    print_router_table,
    save_raw_generations,
)

__all__ = [
    "beneficial_m3_metrics",
    "clf_summary",
    "compute_router_metrics",
    "eval_e2e_policy",
    "exact_match",
    "export_latex_table",
    "mcnemar_exact_p",
    "normalize_text",
    "oracle_tie_breakdown",
    "paired_bootstrap_ci_and_p",
    "print_e2e_and_pareto",
    "print_paradigm_type_f1",
    "print_router_table",
    "save_raw_generations",
    "score_paradigm_generations",
    "token_f1_and_recall",
    "word_count",
]
