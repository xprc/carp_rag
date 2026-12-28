# CARP-RAG: Shallow Corpus Probing for Budget-Aware RAG Routing

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of **CARP-RAG**, a zero-GPU pre-generation routing framework that profiles a query's lexical evidence structure over a lightweight `float32` CSR TF-IDF index (`K=3`, `44.03 MiB`) and dispatches among three retrieval-augmented generation workflows (`m1` NaiveRAG, `m2` Bridge-HybridRAG, `m3` IterativeRAG) under unified-scale cost-quality utility calibration.

> **Pure-Code Repository**: This repository contains **source code, unit tests, and one unified reproduction notebook (`notebooks/reproduce_all.ipynb`) only** — no pre-computed results or cached LLM logs are committed under `outputs/`. Every table, ledger, controlled diagnostic, and publication figure is generated directly from scratch.

---

## One-Notebook End-to-End Reproduction (Recommended for Google Colab & Local GPU)

Open [`notebooks/reproduce_all.ipynb`](notebooks/reproduce_all.ipynb) and run cells top-to-bottom to reproduce **every CPU and GPU experiment in the paper** step by step:

1. **Step 0 — Conflict-Free Isolated Virtualenv Setup**: Automatically creates an isolated environment (`/content/carp_venv` on Colab via `uv` or `venv`) and verifies `pip check` exits `0`. This completely avoids Google Colab's global dependency conflicts between `vllm>=0.34.0` and Colab's preinstalled packages (`google-adk`, `cuml-cu13`, `cudf-cu13`, `bigframes`, `numba-cuda`, `datasets 5.0.1`, `ipython 7.34.0`) with **zero runtime restarts**.
2. **Step 1 — Auth & Unit Tests**: Loads `HF_TOKEN` (needed only for gated `google/gemma-4-12b-it`) and runs `tests/test_carp_rag.py` (`16/16` unit tests).
3. **Step 2 — CPU-Only Stage I + E0 + E5-A Verification**: Downloads `Junjie-Wang/RAGRouter-Bench` (7,727 queries, 68,690 passages) and runs `python -m carp_rag reproduce --stage1-only`.
4. **Steps 3–4 (GPU) — Workflow Profiling**: Generates `outputs/raw_gens_Qwen3.5-9B.json.gz`, `outputs/raw_gens_gemma-4-12b-it.json.gz`, and measured `profile_meta_*.json` timers via `BAAI/bge-m3` + `vLLM` (with automatic BGE-M3 CPU offloading to prevent CUDA OOM).
5. **Step 5 (GPU / Cached) — Optional 71-D Dense-Enhanced Track**: Runs `python -m carp_rag dense-track` for the Appendix C / Table 1 footnote 71-D track (`Dense-MLP`, `CARP-RAG 71-D`).
6. **Step 6 (CPU) — Full Paper Reproduction**: Runs `python -m carp_rag reproduce` to generate `outputs/paper_results.json`, `outputs/paper_tables.md`, `outputs/traceability_ledger.json`, `outputs/worked_numerical_example.json`, `outputs/e6_policy_decisions.json`, and all 4 figures (`outputs/figures/carp_fig{1..4}.{pdf,png}`).
7. **Steps 7–9 (GPU) — Controlled Protocols (Appendix D)**: Runs **E4** (uniform final output format), **E5-A GPU** (counterfactual evidence-distribution shift), and **E6** (live vLLM serving throughput & P50/P95 latency).

---

## Command-Line Quick Start

### 1. Create a Clean Virtual Environment

```bash
git clone https://github.com/xprc/carp_rag.git
cd carp_rag
python3 -m venv .venv
source .venv/bin/activate

# CPU-only (Stage I, E0, E5-A CPU, Stage-II analysis, figures):
pip install -r requirements.txt
pip install --no-deps -e .

# Or full GPU stack (adds vLLM + PyTorch + Transformers + Accelerate):
pip install -r requirements-gpu.txt
pip install --no-deps -e .

# Verify zero dependency conflicts and run unit tests:
pip check
python -m unittest discover -s tests -v
```

### 2. Run Experiments via CLI

```bash
# CPU-only: E0 audit, Stage I (Table 1 & App. B/D), Stage-I CPU latency, E5-A CPU diagnostic
python -m carp_rag reproduce --stage1-only

# GPU: Profile both LLM backbones over all 1,546 test queries (writes outputs/raw_gens_*.json.gz)
python -m carp_rag profile --llm Qwen/Qwen3.5-9B --embedder BAAI/bge-m3
python -m carp_rag profile --llm google/gemma-4-12b-it --embedder BAAI/bge-m3

# GPU (Optional): Separate 71-D BGE-M3 dense-enhanced track (Table 1 footnote & Appendix C)
python -m carp_rag dense-track --llm Qwen/Qwen3.5-9B --embedder BAAI/bge-m3
python -m carp_rag dense-track --llm google/gemma-4-12b-it --embedder BAAI/bge-m3

# Full Paper Reproduction: Tables 1-4, Appendices A-E, ledgers, worked example, and 4 PDF/PNG figures
python -m carp_rag reproduce

# Regenerate only the 4 PDF/PNG figures from outputs/paper_results.json
python -m carp_rag figures

# Controlled Protocols (Appendix D):
python -m carp_rag controlled --experiment e5a_cpu
python -m carp_rag controlled --experiment e4 --llm Qwen/Qwen3.5-9B
python -m carp_rag controlled --experiment e5a_gpu --llm Qwen/Qwen3.5-9B --max-cases 100
python -m carp_rag controlled --experiment e6 --llm Qwen/Qwen3.5-9B --backbone-key qwen35_9b
```

---

## Paper Reference Results

### Stage I: Query-Type Classification (`N = 1,546`, Zero-GPU 60-D)

| Method | Dim | Accuracy (%) | Dedup (`N=1,515`) | Macro-F1 | Med-F1 | Under (%) |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + RBF-SVM (Query-Only) | 3,000 | 90.62 | 90.76 | 0.9017 | 0.7861 | 5.64 |
| Lexical OOF + Surface | 10 | 92.50 | 92.48 | 0.9228 | 0.8357 | 3.79 |
| + Corpus Macro-Topology | 19 | 93.47 | 93.47 | 0.9310 | 0.8311 | 3.70 |
| **CARP-RAG (`K=3`, Default)** | **60** | **95.28** | **95.25** | **0.9489** | **0.8577** | **2.22** |
| CARP-RAG (`K=25`) | 60 | 95.15 | 95.12 | 0.9468 | 0.8470 | 2.59 |

### Stage II: Equal-Budget Nested Calibration (`tau = 50%`, 5-Fold OOF, Unified `D1` Scale)

| Policy | Qwen3.5-9B F1 | Qwen Save (%) | Gemma-4-12B-it F1 | Gemma Save (%) |
|---|---:|---:|---:|---:|
| Legacy TF-IDF Ridge | 33.03 | 53.40 | 34.16 | 51.87 |
| Fair Lexical + Surface (same learner) | 35.53 | 49.42 | 36.52 | 49.71 |
| Static-Cost Hybrid (60-D, `K=3`) | 35.69 | 49.42 | 36.48 | 49.76 |
| **CARP-RAG (`K=3`, 60-D)** | **35.72** | **49.24** | **36.79** | **49.84** |
| CARP-RAG (`K=25`, 60-D) | 35.85 | 50.00 | 36.67 | 49.78 |
| Stage-I Type Mapping (`K=3`, uncalibrated) | 36.70 | 46.13 | 37.27 | 45.68 |

---

## Repository Structure

```text
carp_rag/
├── carp_rag/
│   ├── cli.py                  # Unified CLI: reproduce, figures, profile, dense-track, controlled
│   ├── config.py               # Canonical constants, grids, and 60-D feature names
│   ├── data/
│   │   ├── downloader.py       # Automatic RAGRouter-Bench downloader (HF + mirror)
│   │   └── loader.py           # Stratified split, E0 duplicate audit, chunking, case-insensitive I/O
│   ├── features/
│   │   ├── lexical_priors.py   # Train-only 4-fold OOF lexical & dense probability encoders
│   │   ├── sparse_probe.py     # Unified float32 CSR index, 9-D topology, variable-K 41-D probe (G1-G4)
│   │   ├── surface.py          # 4-D query surface length & punctuation counts
│   │   └── dense_probe.py      # Optional BGE-M3 dense alignment (+11-D separate GPU track)
│   ├── routers/
│   │   ├── stage1.py           # 7-K sweep, canonical ablations, 5-learner invariance, McNemar, Holm, LODO
│   │   ├── stage2.py           # Workflow profiling, 5-way oracle, E1-E3, 9-head gamma, transfer, LODO
│   │   ├── dense_track.py      # Separate 71-D GPU dense-enhanced track (Table 1 footnote & App. C)
│   │   └── utility.py          # Unified-scale decoupled heads, zero-retrain gamma, nested CV calibration
│   ├── paradigms/
│   │   ├── retrieval.py        # RRF fusion, bridge-entity hop extraction, prompt templates
│   │   └── executor.py         # m1/m2/m3 execution, GPU backbone profiling & VRAM offloading
│   ├── models/
│   │   ├── embedder.py         # BGE-M3 wrapper with CPU/GPU offloading
│   │   └── llm.py              # vLLM / Transformers wrapper with thinking-tag stripping & cleanup
│   └── evaluation/
│       ├── metrics.py          # SQuAD F1/EM/Recall, 5-way oracle, E3 regret, bootstrap, McNemar, R^2
│       ├── latency.py          # Decomposed online/batched CPU timing & CSR/RSS footprint
│       ├── controlled.py       # Controlled protocols: E4, E5-A (CPU+GPU), E6 (live vLLM serving)
│       ├── figures.py          # Publication PDF/PNG figure generator from paper_results.json
│       └── tables.py           # Markdown paper table exporter
├── notebooks/
│   └── reproduce_all.ipynb     # Single Colab/Jupyter notebook reproducing ALL CPU + GPU experiments
├── outputs/
│   └── .gitkeep                # Empty in git; populated locally when you run experiments
├── tests/
│   └── test_carp_rag.py        # Unit test suite (16 tests)
├── pyproject.toml              # Package metadata & console entrypoint (`carp-rag`)
├── requirements.txt            # Verified minimal CPU dependencies (numpy<2.4 for vLLM parity)
├── requirements-gpu.txt        # Verified minimal CUDA dependencies (vLLM + Transformers + Accelerate)
└── REPRODUCIBILITY.md          # Detailed reproducibility & Google Colab troubleshooting guide
```

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for seed controls, Google Colab notes, and detailed experiment mapping.
