# CARP-RAG: Corpus-Aware Retrieval-Probing Adaptive Routing

A modular, leak-free Python benchmark suite for **CARP-RAG** (**C**orpus-**A**ware **R**etrieval-**P**robing Adaptive Router), evaluated on a four-domain RAG routing benchmark (`musique`, `quality`, `ultraDomain_legal`, `graphragBench_medical`).

## Key Methodological Guarantees

1. **Zero Heuristic Phrase Regexes**: Query surface descriptors use only 4 length/punctuation counts. All routing signals come from mathematical pre-retrieval distributions and inner-CV calibrated OOF priors.
2. **Strict 60 / 20 / 20 Lockbox Protocol (`seed=2026`)**: Vectorizers, scalers, inner-CV meta-learners, LightGBM models, and validation blend weights are fitted strictly on `Train` + `Val`. `Lockbox-Test` (`N = 1,546`) is evaluated once.
3. **Fair Utility Calibration & Pareto Frontier**: Both Query-Only baselines (`Bansal-Utility`, `Dense-Utility`) and `CARP-RAG Utility` use identical 5-fold OOF expected-F1 and expected-token predictors across an 11-point cost penalty grid (`lambda in [0.00, 0.20]`).

## Project Structure

```text
.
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
│       └── reporting.py
└── tests/
    └── test_core.py
```

## Installation

### CPU Router Verification

```bash
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

### GPU End-to-End Evaluation (RTX 5090 / vLLM)

```bash
pip install -r requirements-gpu.txt
pip install --no-build-isolation --no-deps -e .
```

## Usage

### 1. Fast CPU Router Reproduction (~45s)

```bash
python -m carp_rag --mode router_only
```

### 2. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

### 3. End-to-End Evaluation with Qwen 3.5 or Gemma 4 / Gemma 3

```bash
# Pilot subset (200 stratified Lockbox queries)
python -m carp_rag \
  --mode pilot \
  --embedder /root/autodl-tmp/models/bge-m3 \
  --llm /root/autodl-tmp/models/gemma-4-12B-it \
  --gpu_mem_util 0.88 \
  --data_dir /root/autodl-tmp/data \
  --out_dir /root/autodl-tmp/outputs

# Full Lockbox evaluation (1,546 queries)
python -m carp_rag \
  --mode full \
  --embedder /root/autodl-tmp/models/bge-m3 \
  --llm /root/autodl-tmp/models/gemma-4-12B-it \
  --gpu_mem_util 0.88 \
  --data_dir /root/autodl-tmp/data \
  --out_dir /root/autodl-tmp/outputs
```
