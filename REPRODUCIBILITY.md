# CARP-RAG Reproducibility & Artifact Documentation

This document records the exact indexing, retrieval, generation, hardware, software, and evaluation protocols for reproducing all results in **CARP-RAG: Shallow Corpus Probing for Budget-Aware RAG Routing**.

## 1. Datasets, Licensing, and Splits

All experiments evaluate on **RAGRouter-Bench** (`Chaplain0908/RAGRouter` on HuggingFace), aggregating four public English QA corpora:

| Domain | Source Benchmark | Passages (`N_c`) | Queries | License / Access |
| :--- | :--- | ---: | ---: | :--- |
| `musique` (Wiki) | MuSiQue (Trivedi et al., TACL 2022) | 22,911 | 3,356 | CC BY 4.0 |
| `quality` (Lit) | QuALITY (Pang et al., NAACL 2022) | 11,073 | 1,198 | CC BY 4.0 |
| `ultraDomain_legal` (Legal) | UltraDomain Legal | 32,719 | 1,277 | Public academic benchmark |
| `graphragBench_medical` (Med) | GraphRAG-Bench Medical | 1,746 | 1,896 | Public academic benchmark |
| **Total** | — | **68,449** | **7,727** | No raw corpus redistributed in this repo |

- **Passage Segmentation** (`carp_rag/data/loader.py:segment_corpus`): Documents with `<= 160` words are kept intact; longer documents use a sliding window of **120 words** with **20-word overlap** (`step = 100`, dropping trailing fragments `< 20` words).
- **Stage-I Split** (`seed = 2026`): Stratified 60 / 20 / 20 by `(domain, query_type)` yielding `4,635` Train / `1,546` Val / `1,546` Test (`465` single-hop, `817` multi-hop, `264` summary; Wiki `672`, Lit `239`, Legal `255`, Med `380`).
- **Duplicate Audit**: After SQuAD-style normalization (`normalize_text`), the 7,727 queries contain 7,612 unique strings (115 duplicate rows): `23` test rows overlap Train, `8` overlap Val (`31` unique overlapping test rows total). All main metrics are reported on both the full `N = 1,546` test split and the strictly deduplicated `N = 1,515` subset.
- **Stage-II Evaluation Protocol**: End-to-end vLLM profiling executes all 3 workflows on all `1,546` Stage-I test queries for both `Qwen3.5-9B` and `Gemma-4-12B-it` (`9,276` workflow executions; `12,368` LLM completions counting $m_3$'s 2 calls). Utility regressors are evaluated via **5-fold stratified out-of-fold (OOF) cross-validation** on these `1,546` profiled queries, with **inner-3-fold calibration** nested strictly inside each outer training fold.

## 2. Sparse CSR Index & Feature Extraction Details

- **Per-Domain TF-IDF Vectorizer** (`carp_rag/features/sparse_probe.py`): `TfidfVectorizer(lowercase=True, stop_words="english", token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b", sublinear_tf=True, max_features=50000)` stored in `float32` CSR (`M_c` + `M_c^T` = `44.03 MiB` across all 4 domains; full Python process peak RSS `483.13 MiB`).
- **Canonical 60-D Feature Order** (`lex`, `surf`, `g1`, `g2`, `g3`, `g4`, `macro`):
  - `lex` (6-D): 4-fold OOF class probabilities from `LogisticRegression(C=2.0)` + `CalibratedClassifierCV(LinearSVC(C=0.5), cv=3)` over word `(1,2)` + `char_wb` `(3,5)` TF-IDF fitted strictly on Train (`4,635`), refitted on full Train to score Val/Test.
  - `surf` (4-D): word count, character count, mean word length, punctuation clause count.
  - `g1` (17-D): top-3 scores, clamped window means/std, rank gaps/ratios, normalized positive score entropies ($H_5, H_{10}, H_K$), Gini, hit ratio, $\ln(1+n_+)$.
  - `g2` (10-D): OOV share, $|T_u|$, 5 normalized IDF moments, 3 DF-band shares.
  - `g3` (10-D): weighted query-term coverage ($C_1, B_5, C_2, C_5, C_{10}$), multi-chunk gains ($G_{1\to 2}, G_5, G_{10}$), residual $R_5$, greedy 80%-of-$C_{10}$ set-cover step count $\kappa_{0.8}$.
  - `g4` (4-D): top-5 off-diagonal cosine mean/min and normalized passage-index std/range.
  - `macro` (9-D): domain-level collection statistics ($\ln(1+N_c)$, $\ln(1+N_{\mathrm{doc}})$, length mean/std, vocab ratio, and 200-chunk uniformly sampled cosine mean/std, 5-NN similarity, and 5-NN in-degree skewness).
- **Optional 71-D GPU Dense Track** (kept strictly separate from 60-D zero-GPU results): appends 3-D dense OOF LR probabilities + 8-D dense–sparse alignment features using `BAAI/bge-m3`.

## 3. Workflow Implementations & Timing Boundaries

- **$m_1$ (Single-Pass)**: Top-3 **BGE-M3 dense** passages (`d_rank[:3]`), extractive short-answer prompt (1–15 words, `max_new_tokens=48`, greedy $T=0$). Note: controlled `--m1_retrieval rrf` option is also supported in E4.
- **$m_2$ (Entity-Bridged)**: Top-3 dense+sparse RRF seed + rule-based regex bridge entity extraction (`extract_bridge_entities`) + top-3 deduplicated sparse passages (6 chunks total), two-line `Hop:` + `Answer:` prompt (`max_new_tokens=80`, scoring regex-extracted `Answer:` while billing all `Hop+Answer` tokens).
- **$m_3$ (Iterative Synthesis)**: Top-5 RRF seed → LLM call #1 (`max_new_tokens=48`) generating one follow-up query → BGE-M3 + TF-IDF Round-2 RRF top-5 merged & deduplicated up to 10 chunks → LLM call #2 (`max_new_tokens=240`, 80–120 word paragraph synthesis), billing `pt1+pt2` and `ct1+ct2`.
- **Archived Timer Boundary Disclosure**: In archived full-batch vLLM logs (`outputs/full_*.json`), `m1` and `m2` timers wrap `llm.generate_batch` only (excluding seed/bridge retrieval), whereas `m3` wraps both LLM calls plus Round-2 encoding and retrieval; all derived speedups are therefore labeled *offline estimated speedups* rather than live serving QPS. Updated `carp_rag/paradigms/executor.py` records symmetric per-stage timers for all new runs, and `e6_live_serving` provides a live end-to-end replay benchmark.

## 4. Hardware, Software, and Commands

- **CPU Environment (Stage I & Offline Suite)**: Intel Xeon @ 2.30 GHz (`x86_64`, 2 vCPUs, AVX2/FMA, 45 MiB L3), 7.8 GiB RAM, Ubuntu 24.04, Python 3.12, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.9.1, LightGBM 4.7.0.
- **GPU Environment (Archived E2E Profiling)**: Single NVIDIA RTX 5090 (32 GiB VRAM), vLLM BF16, greedy decoding (`temperature=0.0`), thinking/channel reasoning disabled (`enable_thinking=False`, `reasoning_effort="off"`).
- **Exact Reproduction Commands**:
  ```bash
  # Unit tests (11 deterministic checks)
  python3 -m unittest discover -s tests -v

  # Offline E0–E3, E5-A CPU diagnostic, E5-B LODO, and latency breakdown
  python3 -m carp_rag --mode revision_offline --data_dir ./data --out_dir ./outputs

  # Regenerate all 4 paper figures strictly from canonical JSON
  python3 scripts/generate_carp_ccf_figures.py
  ```
