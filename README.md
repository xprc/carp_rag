# CARP-RAG: Shallow Corpus Probing for Budget-Aware RAG Routing

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-11%20passing-brightgreen.svg)](#running-unit-tests)

A modular, reproducible Python benchmark suite for **CARP-RAG** (**C**orpus-**A**ware **R**etrieval **P**robing for Adaptive RAG Routing), evaluated across four domains of RAGRouter-Bench (`musique`, `quality`, `ultraDomain_legal`, `graphragBench_medical`) and two open-weight LLMs (`Qwen3.5-9B` and `Gemma-4-12B-it`).

## Key Methodological & Reproducibility Features

1. **Zero-GPU Shallow CSR Evidence Probing (Stage I)**: Constructs a 60-D corpus-aware profile from a 44.03 MiB `float32` CSR TF-IDF index (score-decay G1, IDF specificity G2, weighted query-term set-cover G3, top-5 dispersion G4, 9-D corpus topology, 6-D leak-free 4-fold OOF lexical priors, and 4-D surface counts), extensible to 71-D with cached BGE-M3 dense embeddings.
2. **Unified Parameterization & True Zero-Retrain Asymmetric Cost Calibration (Stage II)**:
   - Canonical scale: $q_{im} = F_{im}^{(100)}/100 \in [0, 1]$, $W_{im}^{(\gamma)} = L^{\mathrm{in}}_{im} + \gamma L^{\mathrm{out}}_{im}$, normalized strictly by outer training-fold Always-$m_3$ mean $D_\gamma = \mathrm{mean}_{i\in\mathrm{train}} W_{i3}^{(\gamma)}$.
   - Decoupled hybrid shrinkage heads (`0.5 LightGBM + 0.5 RidgeCV`): 6 target heads at $\gamma=1$ (or 9 heads splitting prefill and decode) fitted **once** per fold, enabling verified zero-retrain recombination across $\gamma \in \{1, 4, 8\}$ and leakage-free nested inner-3-fold target-savings calibration.
3. **Complete Auditable Experiment Suite (E0–E6)**:
   - **Offline CPU suite (`--mode revision_offline`)**: Reproduces E0 (per-query ledger, duplicate audit, worked numerical example), E1 (canonical-order Stage-I/II ablations & fair same-learner baselines), E2 (nested equal-budget target-savings calibration, true zero-retrain vs. refitted $\gamma$, fixed-price $\gamma_{\mathrm{eval}}=8$ replay, cross-backbone transfer), E3 (5-way oracle tie breakdown, beneficial-$m_3$ recall, decision regret), E5-A CPU counterfactual probe diagnostic, and E5-B Leave-One-Domain-Out (LODO) transfer.
   - **Turnkey GPU controlled protocols**: E4 (`--mode e4_uniform_format`, uniform final-answer formatting across $m_1/m_2/m_3$ + controlled `m1_retrieval` dense vs. RRF), E5-A (`--mode e5a_gpu`, same-question counterfactual corpora), and E6 (`--mode e6_live_serving`, live vLLM QPS/P50/P95/VRAM benchmark), plus ready-to-run Colab notebook `notebooks/CARP_RAG_GPU_E4_E5_E6.ipynb`.

## Project Structure

```text
.
├── LICENSE
├── README.md
├── REPRODUCIBILITY.md
├── pyproject.toml
├── requirements.txt
├── requirements-gpu.txt
├── run.py
├── carp_rag/
│   ├── __init__.py
│   ├── __main__.py
│   ├── config.py
│   ├── cli.py
│   ├── pipeline.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── downloader.py
│   │   └── loader.py
│   ├── features/
│   │   ├── __init__.py
│   │   ├── surface.py
│   │   ├── sparse_probe.py
│   │   ├── dense_probe.py
│   │   └── meta_oof.py
│   ├── routers/
│   │   ├── __init__.py
│   │   ├── classifiers.py
│   │   └── utility.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── embedder.py
│   │   └── llm.py
│   ├── paradigms/
│   │   ├── __init__.py
│   │   ├── retrieval.py
│   │   └── executor.py
│   └── evaluation/
│       ├── __init__.py
│       ├── metrics.py
│       ├── reporting.py
│       ├── revision_experiments.py
│       └── gpu_controlled_experiments.py
├── notebooks/
│   └── CARP_RAG_GPU_E4_E5_E6.ipynb
├── outputs/
│   ├── revision_e0_e3_e5b_results.json
│   ├── traceability_ledger.json
│   ├── worked_numerical_example.json
│   └── e6_policy_decisions_export.json
├── scripts/
│   └── generate_figures.py
└── tests/
    ├── __init__.py
    ├── test_core.py
    └── test_revision_suite.py
```

## Installation

### CPU Reproduction (Stage I + Full Offline E0–E3 / E5-B Suite)

```bash
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

### GPU End-to-End & Controlled Experiments (E4 / E5-A / E6 via vLLM)

```bash
pip install -r requirements-gpu.txt
pip install --no-build-isolation --no-deps -e .
```

## Running Unit Tests

```bash
python3 -m unittest discover -s tests -v
```

## Reproducing Paper Experiments

### 1. Stage-I CPU Router Benchmark (~45s)

```bash
python3 -m carp_rag --mode router_only --data_dir ./data --out_dir ./outputs
```

### 2. Full Offline Revision & Audit Suite (E0–E3, E5-A CPU, E5-B LODO, ~3 min on 2 vCPUs)

Requires archived per-query generation logs `outputs/raw_gens_full_Qwen3.5-9B.json` and `outputs/raw_gens_full_gemma-4-12B-it.json`:

```bash
python3 -m carp_rag --mode revision_offline --data_dir ./data --out_dir ./outputs
```

Writes single-source artifacts:
- `outputs/revision_e0_e3_e5b_results.json`
- `outputs/traceability_ledger.json`
- `outputs/worked_numerical_example.json`
- `outputs/e6_policy_decisions_export.json`

### 3. GPU End-to-End & Controlled Experiments (RTX 5090 / A100 / Colab)

```bash
# Full 1,546-query profiling (original workflow protocol)
python3 -m carp_rag \
  --mode full \
  --embedder BAAI/bge-m3 \
  --llm Qwen/Qwen3.5-9B \
  --gpu_mem_util 0.93 \
  --max_model_len 4096 \
  --data_dir ./data \
  --out_dir ./outputs

# E4: Uniform output-format controlled experiment (dense or rrf m1)
python3 -m carp_rag \
  --mode e4_uniform_format \
  --embedder BAAI/bge-m3 \
  --llm Qwen/Qwen3.5-9B \
  --m1_retrieval dense \
  --data_dir ./data \
  --out_dir ./outputs

# E5-A (GPU): Same-question counterfactual evidence distribution test
python3 -m carp_rag \
  --mode e5a_gpu \
  --embedder BAAI/bge-m3 \
  --llm Qwen/Qwen3.5-9B \
  --subset_size 100 \
  --data_dir ./data \
  --out_dir ./outputs

# E6 (GPU): Live vLLM serving replay (wall-clock QPS, P50/P95, VRAM)
python3 -m carp_rag \
  --mode e6_live_serving \
  --embedder BAAI/bge-m3 \
  --llm Qwen/Qwen3.5-9B \
  --policy_decisions_json ./outputs/e6_policy_decisions_export.json \
  --data_dir ./data \
  --out_dir ./outputs
```

## License

Released under the MIT License for academic research and reproducibility.
