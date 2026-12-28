"""Canonical constants, feature definitions, and run configuration for CARP-RAG."""

from dataclasses import dataclass
import os
from typing import Dict, List, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_REPO = "Junjie-Wang/RAGRouter-Bench"

DOMAINS: List[str] = [
    "musique",
    "quality",
    "ultraDomain_legal",
    "graphragBench_medical",
]

DOMAIN_SHORT: Dict[str, str] = {
    "musique": "Wiki",
    "quality": "Lit",
    "ultraDomain_legal": "Legal",
    "graphragBench_medical": "Med",
}

LABELS: List[str] = ["single_hop", "multi_hop", "summary"]
LABEL_TO_ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(LABELS)}

# Canonical Stage-I / Stage-II experiment grids
DEPTH_SWEEP_KS: Tuple[int, ...] = (1, 3, 5, 10, 15, 25, 50)
DEFAULT_PROBE_K: int = 3
ETA_GRID: Tuple[float, ...] = (
    0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.14, 0.20,
)
TARGET_SAVINGS: Tuple[float, ...] = (45.0, 50.0, 55.0)
DECODE_GAMMAS: Tuple[float, ...] = (1.0, 4.0, 8.0)

BACKBONE_SPECS: List[Tuple[str, str, str, str]] = [
    ("qwen35_9b", "Qwen3.5-9B", "raw_gens_Qwen3.5-9B.json.gz", "gpu_71d_Qwen3.5-9B.json"),
    ("gemma4_12b", "Gemma-4-12B-it", "raw_gens_gemma-4-12B-it.json.gz", "gpu_71d_gemma-4-12B-it.json"),
]

# Offline batch-amortized generation timers (ms/query, RTX 5090 vLLM greedy T=0)
BATCH_AMORTIZED_GEN_MS: Dict[str, Dict[str, float]] = {
    "qwen35_9b": {"m1": 44.05, "m2": 81.16, "m3": 195.61},
    "gemma4_12b": {"m1": 70.69, "m2": 187.42, "m3": 532.97},
}

# 41-D zero-GPU sparse retrieval probe features (G1:17, G2:10, G3:10, G4:4)
SPARSE_PROBE_NAMES: List[str] = [
    # G1: Score-Decay Geometry & Entropy (17-D)
    "probe_s1", "probe_s2", "probe_s3",
    "probe_mean5", "probe_mean10", "probe_mean25", "probe_std10",
    "probe_margin_1_2", "probe_margin_1_5", "probe_ratio_1_2", "probe_ratio_1_10",
    "probe_entropy_top5", "probe_entropy_top10", "probe_entropy_top25",
    "probe_gini_top20", "probe_hit_ratio", "probe_log_nnz",
    # G2: IDF Specificity Profile (10-D)
    "idf_oov_ratio", "idf_in_vocab_cnt",
    "idf_max", "idf_min", "idf_mean", "idf_std", "idf_range",
    "idf_rare_ratio", "idf_mid_ratio", "idf_broad_ratio",
    # G3: Weighted Query-Term Set-Cover (10-D)
    "cov_top1", "cov_best_single_5", "cov_union_2", "cov_union_5", "cov_union_10",
    "cov_gain_1_to_2", "cov_multihop_gain_5", "cov_gain_2_to_10",
    "cov_residual_5", "cov_greedy_set_cover_80",
    # G4: Top-5 Passage Density & Index Spread (4-D)
    "disp_top5_sim_mean", "disp_top5_sim_min",
    "disp_top5_pos_std", "disp_top5_pos_range",
]

# 9-D static domain-level corpus topology features
MACRO_NAMES: List[str] = [
    "macro_log_passages", "macro_log_docs",
    "macro_len_mean", "macro_len_std", "macro_vocab_per_word",
    "macro_sim_mean", "macro_sim_std", "macro_knn5_mean", "macro_hubness_skew",
]

# 4-D query surface counts
SURFACE_NAMES: List[str] = [
    "surf_word_count", "surf_char_count", "surf_avg_word_len", "surf_punct_clauses",
]

# 6-D train-only 4-fold OOF lexical prior names
LEXICAL_PRIOR_NAMES: List[str] = [
    "lex_lr_0", "lex_lr_1", "lex_lr_2",
    "lex_lsvc_0", "lex_lsvc_1", "lex_lsvc_2",
]

# Canonical 60-D zero-GPU feature ordering used identically across Stage I and Stage II
CANONICAL_60D_NAMES: List[str] = (
    LEXICAL_PRIOR_NAMES + SURFACE_NAMES + SPARSE_PROBE_NAMES + MACRO_NAMES
)

# Optional GPU BGE-M3 dense alignment features (+8-D alignment; +3-D dense OOF = +11-D)
DENSE_PROBE_NAMES: List[str] = [
    "dense_s1", "dense_s2", "dense_mean5", "dense_margin_1_2",
    "dense_entropy_top10", "dense_gini_top10",
    "dense_disp_top5_mean", "sparse_dense_jaccard_top5",
]


@dataclass
class RunConfig:
    """Configuration for CLI execution."""

    data_dir: str = os.path.join(PROJECT_ROOT, "data")
    out_dir: str = os.path.join(PROJECT_ROOT, "outputs")
    seed: int = 2026
    embedder: str = "BAAI/bge-m3"
    llm: str = "Qwen/Qwen3.5-9B"
    no_vllm: bool = False
    gpu_mem_util: float = 0.93
    max_model_len: int = 6144
    m1_retrieval: str = "dense"
    subset_size: int = 0
    policy_decisions_json: str = ""
