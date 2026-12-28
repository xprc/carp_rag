"""Global constants, feature schemas, and experiment configuration dataclass."""

import os
from dataclasses import dataclass
from typing import List

import numpy as np

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(PACKAGE_DIR)

DOMAINS: List[str] = [
    "musique",
    "quality",
    "ultraDomain_legal",
    "graphragBench_medical",
]

DOMAIN_SHORT = {
    "musique": "Wiki",
    "quality": "Lit",
    "ultraDomain_legal": "Legal",
    "graphragBench_medical": "Med",
}

LABELS: List[str] = ["single_hop", "multi_hop", "summary"]
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}

# Relative computational costs used in router-level theoretical cost reporting
# from RAGRouter-Bench (Wang et al., 2026).
PARADIGM_COSTS = np.array([1.4, 2.8, 3.5], dtype=np.float64)
ITERATIVE_COST = 3.5

DATASET_REPO = "Chaplain0908/RAGRouter"

SPARSE_PROBE_NAMES: List[str] = [
    "probe_s1",
    "probe_s2",
    "probe_s3",
    "probe_mean_top5",
    "probe_mean_top10",
    "probe_mean_top25",
    "probe_std_top10",
    "probe_margin_1_2",
    "probe_margin_1_5",
    "probe_ratio_1_2",
    "probe_ratio_1_10",
    "probe_entropy_top5",
    "probe_entropy_top10",
    "probe_entropy_top25",
    "probe_gini_top20",
    "probe_hit_ratio",
    "probe_log_nnz",
    "spec_oov_ratio",
    "spec_in_vocab_cnt",
    "spec_idf_max",
    "spec_idf_min",
    "spec_idf_mean",
    "spec_idf_std",
    "spec_idf_range",
    "spec_rare_term_ratio",
    "spec_mid_term_ratio",
    "spec_broad_term_ratio",
    "cov_top1",
    "cov_best_single_5",
    "cov_union2",
    "cov_union5",
    "cov_union10",
    "cov_multihop_gain_1_2",
    "cov_multihop_gain_5",
    "cov_multihop_gain_10",
    "cov_uncovered_residual_5",
    "cov_greedy_set_cover_80",
    "disp_top5_sim_mean",
    "disp_top5_sim_min",
    "disp_top5_pos_std",
    "disp_top5_pos_range",
]

MACRO_NAMES: List[str] = [
    "macro_log_n_passages",
    "macro_log_n_raw_docs",
    "macro_avg_passage_len",
    "macro_std_passage_len",
    "macro_vocab_ratio",
    "macro_sim_mean",
    "macro_sim_std",
    "macro_knn5_mean",
    "macro_hubness_skew",
]

DENSE_PROBE_NAMES: List[str] = [
    "dense_s1",
    "dense_s2",
    "dense_mean5",
    "dense_margin_1_2",
    "dense_entropy_10",
    "dense_gini_20",
    "dense_top5_inter_sim",
    "dense_sparse_jaccard_top5",
]

SURFACE_NAMES: List[str] = [
    "surf_word_count",
    "surf_char_count",
    "surf_avg_word_len",
    "surf_punct_clause_count",
]

PARETO_LAMBDAS: List[float] = [
    0.0,
    0.01,
    0.02,
    0.03,
    0.04,
    0.05,
    0.06,
    0.08,
    0.10,
    0.14,
    0.20,
]


@dataclass
class ExperimentConfig:
    """Configuration options controlling dataset paths, models, and runtime."""

    mode: str = "router_only"
    embedder: str = "BAAI/bge-m3"
    llm: str = "Qwen/Qwen3.5-9B"
    no_vllm: bool = False
    gpu_mem_util: float = 0.93
    max_model_len: int = 6144
    data_dir: str = os.path.join(PROJECT_ROOT, "data")
    out_dir: str = os.path.join(PROJECT_ROOT, "outputs")
    seed: int = 2026
    m1_retrieval: str = "dense"
    subset_size: int = 0
    policy_decisions_json: str = ""
