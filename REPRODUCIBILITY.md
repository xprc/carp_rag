# Reproducibility Guide

This guide documents how to reproduce **every CPU and GPU table, figure, ledger, and controlled experiment** in the CARP-RAG paper from scratch without any pre-computed results bundled in git.

---

## 1. Environment Setup (Local & Google Colab)

### Local Linux / macOS Virtual Environment
```bash
python3 -m venv .venv
source .venv/bin/activate

# CPU-only (Stage I, E0, E5-A CPU, Stage-II analysis, figures):
pip install -r requirements.txt
pip install --no-deps -e .

# Full GPU stack (adds vLLM, PyTorch, Transformers, Accelerate):
pip install -r requirements-gpu.txt
pip install --no-deps -e .

# Verify zero dependency conflicts and run all 16 unit tests:
pip check
python -m unittest discover -s tests -v
```

### Google Colab (Avoiding Colab's Preinstalled Global Conflicts)
Installing `vllm>=0.34.0` directly into Google Colab's global `/usr/local/lib/python3.12/dist-packages` triggers resolver warnings/conflicts against Colab's unrelated preinstalled packages (`google-adk`, `cuml-cu13`, `cudf-cu13`, `numba-cuda`, `bigframes`, `datasets 5.0.1`, `ipython 7.34.0`) because `vllm>=0.34.0` strictly requires `huggingface_hub>=2.0`, `numba>=0.65`, `cuda-core>=1.3`, `opentelemetry-*>=1.46`, and `numpy<2.4`.

**Fix (automated in [`notebooks/reproduce_all.ipynb`](notebooks/reproduce_all.ipynb) Step 0):**
1. Create a clean isolated virtual environment (`/content/carp_venv`) using `uv venv` (preferred, fast) or `python3 -m venv`.
2. Install `requirements-gpu.txt` and `-e . --no-deps` into `/content/carp_venv`.
3. Run all commands via `/content/carp_venv/bin/python -m carp_rag ...`.

This leaves Colab's global Python untouched, passes `pip check` with exit code `0`, and requires **zero runtime restarts**.

---

## 2. Complete Paper-to-Command Mapping

Every experiment reported in the current paper maps cleanly to a single command (all chained step-by-step in [`notebooks/reproduce_all.ipynb`](notebooks/reproduce_all.ipynb)):

| Paper Section / Artifact | Command | Compute | Output File(s) |
|---|---|---|---|
| **E0** Duplicate Audit + **Table 1** + **App. B** (7-K sweep, ablations, 5 learners, McNemar, Holm, label eff, LODO, CPU latency) + **App. D (E5-A CPU)** | `python -m carp_rag reproduce --stage1-only` | CPU | `outputs/stage1_results.json`, `outputs/stage1_tables.md` |
| **Table 2** Qwen3.5-9B workflow profiling (`m1`, `m2`, `m3`) | `python -m carp_rag profile --llm Qwen/Qwen3.5-9B` | GPU (>=24 GB) | `outputs/raw_gens_Qwen3.5-9B.json.gz`, `outputs/profile_meta_Qwen3.5-9B.json` |
| **Table 2** Gemma-4-12B-it workflow profiling (`m1`, `m2`, `m3`) | `python -m carp_rag profile --llm google/gemma-4-12b-it --max-model-len 4096` | GPU (>=32 GB / A100) | `outputs/raw_gens_gemma-4-12b-it.json.gz`, `outputs/profile_meta_gemma-4-12b-it.json` |
| **Table 1 footnote & App. C** Separate 71-D GPU dense-enhanced track (`Dense-MLP`, `CARP-RAG 71-D`) | `python -m carp_rag dense-track --llm Qwen/Qwen3.5-9B` (and Gemma) | GPU / cached `.npz` | `outputs/gpu_71d_Qwen3.5-9B.json`, `outputs/gpu_71d_gemma-4-12b-it.json` |
| **All Main Tables 1–4, App. A–E, Worked Example, Qualitative Cases, Offline Latency Ratios & Figs. 1–4** | `python -m carp_rag reproduce` | CPU (reads `raw_gens_*.json.gz`) | `outputs/paper_results.json`, `outputs/paper_tables.md`, `outputs/traceability_ledger.json`, `outputs/worked_numerical_example.json`, `outputs/e6_policy_decisions.json`, `outputs/figures/carp_fig{1..4}.{pdf,png}` |
| **Figures 1–4** standalone regeneration | `python -m carp_rag figures` | CPU | `outputs/figures/carp_fig{1..4}.{pdf,png}` |
| **App. D (E4)** Uniform final output format | `python -m carp_rag controlled --experiment e4 --llm Qwen/Qwen3.5-9B` | GPU | `outputs/e4_uniform_summary_*.json`, `outputs/e4_uniform_raw_*.json` |
| **App. D (E5-A CPU)** Counterfactual evidence-shift probe diagnostic | `python -m carp_rag controlled --experiment e5a_cpu` | CPU | `outputs/e5a_cpu_diagnostic.json` |
| **App. D (E5-A GPU)** Counterfactual evidence-shift generation | `python -m carp_rag controlled --experiment e5a_gpu --llm Qwen/Qwen3.5-9B` | GPU | `outputs/e5a_gpu_counterfactual_*.json` |
| **App. D (E6)** Live vLLM serving throughput & P50/P95 latency | `python -m carp_rag controlled --experiment e6 --llm Qwen/Qwen3.5-9B --backbone-key qwen35_9b` | GPU | `outputs/e6_live_serving_*.json` |

---

## 3. Determinism, Seeds, and GPU Memory Safety

- **Fixed seed (`--seed 2026`)**: Controls the stratified 60/20/20 split (`4,635 / 1,546 / 1,546`), Stage-I lexical OOF folds, LightGBM/Ridge/RF/MLP models, Stage-II outer-5 / inner-3 nested folds, paired bootstraps (`10,000` resamples), and E5-A counterfactual sampling.
- **Greedy LLM decoding**: `LLMGenerator` uses `temperature=0.0` (`vLLM`) and disables implicit reasoning chains (`enable_thinking=False`, `reasoning_effort="off"`, with regex cleanup for `<think>` and Gemma 4 `<|channel>thought...<channel|>` blocks).
- **CUDA VRAM safety**: `profile_backbone`, `run_e4_uniform_format`, `run_e5a_gpu_generation`, and `run_e6_live_serving_benchmark` all offload `BAAI/bge-m3` to CPU (or free it) before initializing `vLLM`, and call `llm.close()` to tear down GPU memory cleanly before semantic similarity scoring or subsequent steps.
- **HuggingFace Gated Models**: `google/gemma-4-12b-it` requires accepting the model license on HuggingFace and exporting `HF_TOKEN`. `Qwen/Qwen3.5-9B`, `BAAI/bge-m3`, and `Junjie-Wang/RAGRouter-Bench` are public.
- **Measured Timers**: `profile_backbone` records hardware-specific batch-amortized generation timers to `outputs/profile_meta_<tag>.json`, which `python -m carp_rag reproduce` reads dynamically (falling back to the paper's RTX 5090 timers if no metadata file is present).

---

## 4. Unit Test Suite

```bash
python -m unittest discover -s tests -v
```

Tests cover: SQuAD normalization/F1/EM/Recall, Qwen/Gemma thinking-tag stripping, RRF fusion & bridge-entity extraction, batched vs. single-query CSR sparse probe parity, 5-way ex-post oracle accounting, E3 beneficial-`m3` regret, exact McNemar / bootstrap / per-pipeline $R^2$, stratified splitting & E0 duplicate audit, zero-retraining asymmetric cost recombination, single vs. multi-target nested calibration parity, parameter-conditioned 3-head shapes, gzipped & case-insensitive file resolution + `profile_meta` timer loading, missing-log error guidance, and all CLI subcommands (`reproduce --stage1-only`, `figures`, `profile`, `dense-track`, `controlled`).
