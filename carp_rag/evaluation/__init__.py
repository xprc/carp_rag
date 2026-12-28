"""Evaluation metrics, CPU latency benchmarks, controlled protocols, figures, and tables."""

from carp_rag.evaluation.controlled import (
    build_e5a_counterfactual_cases,
    run_e4_uniform_format,
    run_e5a_gpu_generation,
    run_e5a_probe_diagnostic_cpu,
    run_e6_live_serving_benchmark,
)
from carp_rag.evaluation.figures import generate_all_figures
from carp_rag.evaluation.latency import (
    benchmark_cpu_routing_latency,
    measure_csr_memory_mib,
    measure_process_rss_mib,
)
from carp_rag.evaluation.metrics import (
    beneficial_m3_metrics,
    clf_summary,
    exact_match,
    mcnemar_exact_p,
    normalize_text,
    oracle_tie_breakdown,
    paired_bootstrap_ci_and_p,
    paired_bootstrap_delta_ci,
    per_pipeline_r2_and_mae,
    score_paradigm_generations,
    token_f1_and_recall,
    word_count,
)
from carp_rag.evaluation.tables import export_paper_tables_markdown

__all__ = [
    "benchmark_cpu_routing_latency",
    "beneficial_m3_metrics",
    "build_e5a_counterfactual_cases",
    "clf_summary",
    "exact_match",
    "export_paper_tables_markdown",
    "generate_all_figures",
    "mcnemar_exact_p",
    "measure_csr_memory_mib",
    "measure_process_rss_mib",
    "normalize_text",
    "oracle_tie_breakdown",
    "paired_bootstrap_ci_and_p",
    "paired_bootstrap_delta_ci",
    "per_pipeline_r2_and_mae",
    "run_e4_uniform_format",
    "run_e5a_gpu_generation",
    "run_e5a_probe_diagnostic_cpu",
    "run_e6_live_serving_benchmark",
    "score_paradigm_generations",
    "token_f1_and_recall",
    "word_count",
]
