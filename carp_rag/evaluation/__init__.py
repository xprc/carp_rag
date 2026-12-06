"""Evaluation metrics, reporting tables, JSON outputs, and LaTeX export utilities."""

from carp_rag.evaluation.metrics import (
    compute_router_metrics,
    eval_e2e_policy,
    normalize_text,
    score_paradigm_generations,
    token_f1_and_recall,
)
from carp_rag.evaluation.reporting import (
    export_latex_table,
    print_e2e_and_pareto,
    print_paradigm_type_f1,
    print_router_table,
    save_raw_generations,
)

__all__ = [
    "compute_router_metrics",
    "eval_e2e_policy",
    "export_latex_table",
    "normalize_text",
    "print_e2e_and_pareto",
    "print_paradigm_type_f1",
    "print_router_table",
    "save_raw_generations",
    "score_paradigm_generations",
    "token_f1_and_recall",
]
