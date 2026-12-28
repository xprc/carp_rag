"""Controlled experiment protocols:
  - E4: Uniform final-answer output format (GPU)
  - E5-A: Identical-question counterfactual evidence-distribution shift (CPU diagnostic + GPU)
  - E6: Live vLLM serving replay under unified timing boundaries (GPU)
"""

import gc
import json
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from carp_rag.config import DOMAINS, LABELS
from carp_rag.data.loader import (
    load_all_queries,
    make_stratified_split,
    sample_stratified_subset,
    segment_corpus,
)
from carp_rag.evaluation.metrics import (
    exact_match,
    normalize_text,
    oracle_tie_breakdown,
    token_f1_and_recall,
    word_count,
)
from carp_rag.features.sparse_probe import (
    build_corpus_probe_index,
    build_index_from_passages,
    precompute_top50_candidates,
    run_sparse_inverted_probe,
)
from carp_rag.paradigms.executor import (
    MAX_TOK_HYBRID,
    MAX_TOK_ITER,
    MAX_TOK_NAIVE,
    SUFFIX_HYBRID,
    SUFFIX_ITER,
    SUFFIX_NAIVE,
    SYS_HYBRID,
    SYS_ITER,
    SYS_NAIVE,
    UNIFORM_FINAL_SYSTEM_PROMPT,
    run_all_paradigms,
)


def build_e5a_counterfactual_cases(
    data_dir: str,
    max_cases: int = 100,
    corpus_size: int = 200,
    seed: int = 2026,
) -> List[Dict]:
    """Construct controlled E5-A same-question evidence-distribution cases from MuSiQue test split.

    For each MuSiQue multi-hop test query with >= 2 distinct supporting facts:
      - C1 (concentrated): merges the 2 supporting facts into ONE passage + background.
      - C2 (split_2): places the 2 supporting facts into TWO separate passages + background.
      - C3 (split_2_distractors): places the 2 supporting facts separately AND adds 3 high-lexical-
        overlap distractor passages from MuSiQue that do NOT contain the gold answer.

    Total corpus size is strictly matched (``corpus_size`` passages) across C1, C2, and C3.
    """
    _, _, y_all, domains_all = load_all_queries(data_dir)
    _, _, test_idx = make_stratified_split(y_all, domains_all, seed=seed)
    test_set = set(test_idx.tolist())

    musique_q_path = os.path.join(data_dir, "musique", "Question.json")
    musique_entries = []
    with open(musique_q_path, "r", encoding="utf-8") as f:
        for local_i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if local_i in test_set and obj.get("type") == "multi_hop":
                raw_sfs = obj.get("supporting_facts", [])
                sfs = []
                for s in raw_sfs:
                    txt = s.get("text", "") if isinstance(s, dict) else (s if isinstance(s, str) else "")
                    txt = txt.strip()
                    if txt:
                        sfs.append(txt)
                if len(sfs) >= 2:
                    musique_entries.append((local_i, obj, sfs[:2]))

    passages_all, _, _ = segment_corpus(os.path.join(data_dir, "musique", "Corpus.json"))
    rng = np.random.default_rng(seed)

    bg_vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
        sublinear_tf=True,
        max_features=30000,
    )
    bg_mat = bg_vec.fit_transform(passages_all).astype(np.float32)

    chosen_order = rng.permutation(len(musique_entries))
    cases: List[Dict] = []

    for idx_in_list in chosen_order:
        if len(cases) >= max_cases:
            break
        global_idx, obj, (sf1, sf2) = musique_entries[int(idx_in_list)]
        q_text = obj["question"]
        gold = obj.get("answer", "")
        gold_norm = normalize_text(gold)
        if not gold_norm or normalize_text(sf1) == normalize_text(sf2):
            continue

        q_v = bg_vec.transform([q_text]).astype(np.float32)
        sims = (q_v @ bg_mat.T).toarray().ravel()
        top_cand = np.argsort(sims)[::-1][:80]
        sf1_prefix = normalize_text(sf1[:80])
        sf2_prefix = normalize_text(sf2[:80])
        distractors: List[str] = []
        distractor_ids = set()
        for pid in top_cand:
            p_txt = passages_all[int(pid)]
            p_norm = normalize_text(p_txt)
            if gold_norm in p_norm:
                continue
            if sf1_prefix and sf1_prefix in p_norm:
                continue
            if sf2_prefix and sf2_prefix in p_norm:
                continue
            distractors.append(p_txt)
            distractor_ids.add(int(pid))
            if len(distractors) >= 3:
                break
        if len(distractors) < 3:
            continue

        bg_pool: List[str] = []
        n_bg_needed = corpus_size - 1
        rand_ids = rng.choice(len(passages_all), size=min(len(passages_all), n_bg_needed + 150), replace=False)
        for pid in rand_ids:
            pid_i = int(pid)
            if pid_i in distractor_ids:
                continue
            p_txt = passages_all[pid_i]
            p_norm = normalize_text(p_txt)
            if gold_norm in p_norm:
                continue
            if sf1_prefix and sf1_prefix in p_norm:
                continue
            if sf2_prefix and sf2_prefix in p_norm:
                continue
            bg_pool.append(p_txt)
            if len(bg_pool) >= n_bg_needed:
                break
        if len(bg_pool) < n_bg_needed:
            continue

        merged_sf = f"{sf1} {sf2}"
        cases.append({
            "query_id": obj.get("id", f"musique_{global_idx}"),
            "global_idx": int(global_idx),
            "question": q_text,
            "gold_answer": gold,
            "supporting_facts": [sf1, sf2],
            "conditions": {
                "C1_concentrated": [merged_sf] + bg_pool[: corpus_size - 1],
                "C2_split_2": [sf1, sf2] + bg_pool[: corpus_size - 2],
                "C3_split_2_distractors": [sf1, sf2] + distractors[:3] + bg_pool[: corpus_size - 5],
            },
        })

    return cases


def run_e5a_probe_diagnostic_cpu(
    data_dir: str,
    max_cases: int = 100,
    corpus_size: int = 200,
    top_k: int = 3,
    seed: int = 2026,
) -> Dict:
    """CPU diagnostic for E5-A: measure shallow CSR probe shifts on identical questions across C1/C2/C3."""
    cases = build_e5a_counterfactual_cases(
        data_dir=data_dir, max_cases=max_cases, corpus_size=corpus_size, seed=seed
    )
    cond_names = ("C1_concentrated", "C2_split_2", "C3_split_2_distractors")
    tracked = {"s1": 0, "margin_1_2": 7, "C1": 27, "B5": 28, "G1_2": 32, "G5": 33, "kappa_08": 36}
    vals: Dict[str, Dict[str, List[float]]] = {c: {k: [] for k in tracked} for c in cond_names}
    per_case_records: List[Dict] = []

    for case in cases:
        q = case["question"]
        rec = {"query_id": case["query_id"], "question": q, "gold_answer": case["gold_answer"]}
        for cname in cond_names:
            idx_obj = build_index_from_passages(case["conditions"][cname], n_raw_docs=corpus_size, domain=cname)
            row41 = run_sparse_inverted_probe([q], idx_obj, top_k=top_k, batch_size=1)[0]
            rec[cname] = {k: round(float(row41[pos]), 4) for k, pos in tracked.items()}
            for k, pos in tracked.items():
                vals[cname][k].append(float(row41[pos]))
        per_case_records.append(rec)

    summary = {
        cname: {
            k: {"mean": round(float(np.mean(vals[cname][k])), 4), "std": round(float(np.std(vals[cname][k])), 4)}
            for k in tracked
        }
        for cname in cond_names
    }

    c1_b5, c2_b5, c3_b5 = (np.array(vals[c]["B5"]) for c in cond_names)
    c1_g5, c2_g5, c3_g5 = (np.array(vals[c]["G5"]) for c in cond_names)
    c1_kap, c2_kap, c3_kap = (np.array(vals[c]["kappa_08"]) for c in cond_names)

    return {
        "protocol": "E5-A CPU Probe Counterfactual Diagnostic (Identical Questions, Varying Evidence Layout)",
        "n_cases": len(cases),
        "corpus_size_per_condition": corpus_size,
        "top_k": top_k,
        "query_only_sensitivity_pct": 0.0,
        "condition_means": summary,
        "paired_shifts": {
            "C2_vs_C1_delta_B5": round(float(np.mean(c2_b5 - c1_b5)), 4),
            "C2_vs_C1_delta_G5": round(float(np.mean(c2_g5 - c1_g5)), 4),
            "C2_vs_C1_delta_kappa08": round(float(np.mean(c2_kap - c1_kap)), 4),
            "C2_vs_C1_G5_increased_pct": round(float(np.mean(c2_g5 > c1_g5 + 1e-6)) * 100.0, 2),
            "C2_vs_C1_B5_decreased_pct": round(float(np.mean(c2_b5 < c1_b5 - 1e-6)) * 100.0, 2),
            "C3_vs_C1_delta_B5": round(float(np.mean(c3_b5 - c1_b5)), 4),
            "C3_vs_C1_delta_G5": round(float(np.mean(c3_g5 - c1_g5)), 4),
            "C3_vs_C1_delta_kappa08": round(float(np.mean(c3_kap - c1_kap)), 4),
            "C3_vs_C1_G5_increased_pct": round(float(np.mean(c3_g5 > c1_g5 + 1e-6)) * 100.0, 2),
        },
        "sample_cases": per_case_records[:5],
        "gpu_llm_verification_status": (
            "Run `python -m carp_rag controlled --experiment e5a_gpu` or notebooks/reproduce_all.ipynb on a CUDA GPU"
        ),
    }


def run_e4_uniform_format(
    data_dir: str,
    out_dir: str,
    embedder_name: str,
    llm_name: str,
    m1_retrieval: str = "dense",
    uniform_max_new_tokens: int = 160,
    subset_size: Optional[int] = None,
    gpu_mem_util: float = 0.93,
    max_model_len: int = 4096,
    seed: int = 2026,
) -> Dict:
    """GPU Protocol E4: Re-run m1, m2, m3 with identical final-answer formatting instructions."""
    from carp_rag.features.dense_probe import load_or_compute_dense_artifacts
    from carp_rag.models.embedder import DenseEmbedder
    from carp_rag.models.llm import LLMGenerator

    os.makedirs(out_dir, exist_ok=True)
    queries, answers, y_all, domains_all = load_all_queries(data_dir)
    _, _, test_idx = make_stratified_split(y_all, domains_all, seed=seed)

    if subset_size is not None and subset_size > 0 and subset_size < len(test_idx):
        eval_global_idx = sample_stratified_subset(
            test_idx, y_all, domains_all, per_domain=max(1, subset_size // 4), seed=seed
        )
    else:
        eval_global_idx = test_idx

    eval_q = [queries[i] for i in eval_global_idx]
    eval_gold = [answers[i] for i in eval_global_idx]
    eval_y = y_all[eval_global_idx]
    eval_d = domains_all[eval_global_idx]

    domain_indexes = {d: build_corpus_probe_index(data_dir, d) for d in DOMAINS}
    sparse_top50_all: List[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(len(queries))]
    for d in DOMAINS:
        pos = np.where(domains_all == d)[0]
        c50_idx, _, _ = precompute_top50_candidates([queries[i] for i in pos], domain_indexes[d])
        for loc_i, gi in enumerate(pos):
            sparse_top50_all[gi] = c50_idx[loc_i]

    embedder, _, _, dense_top50_all, domain_passage_embs = load_or_compute_dense_artifacts(
        queries, domains_all, domain_indexes, sparse_top50_all, embedder_name, out_dir
    )
    if embedder is None:
        embedder = DenseEmbedder(embedder_name, force_cpu=True)
    else:
        embedder.to_cpu()

    llm = LLMGenerator(
        llm_name,
        use_vllm=True,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
    )
    try:
        paradigm_outputs, timings = run_all_paradigms(
            eval_global_idx=eval_global_idx,
            eval_q=eval_q,
            eval_d=eval_d,
            domains_all=domains_all,
            domain_indexes=domain_indexes,
            dense_top50_all=dense_top50_all,
            sparse_top50_all=sparse_top50_all,
            domain_passage_embs=domain_passage_embs,
            embedder=embedder,
            llm=llm,
            m1_retrieval=m1_retrieval,
            uniform_output_format=True,
            uniform_max_new_tokens=uniform_max_new_tokens,
        )
    finally:
        llm.close()
        del llm

    n_eval = len(eval_global_idx)
    f1_mat = np.zeros((n_eval, 3), dtype=np.float64)
    em_mat = np.zeros((n_eval, 3), dtype=np.float64)
    rec_mat = np.zeros((n_eval, 3), dtype=np.float64)
    ptok_mat = np.zeros((n_eval, 3), dtype=np.float64)
    ctok_mat = np.zeros((n_eval, 3), dtype=np.float64)
    wlen_mat = np.zeros((n_eval, 3), dtype=np.float64)
    trunc_mat = np.zeros((n_eval, 3), dtype=np.float64)

    records = []
    pnames = ("naive", "hybrid", "iterative")
    for i in range(n_eval):
        row = {
            "global_idx": int(eval_global_idx[i]),
            "domain": str(eval_d[i]),
            "true_type": LABELS[int(eval_y[i])],
            "question": eval_q[i],
            "gold_answer": eval_gold[i],
            "prompt_version": "E4_uniform_final_answer",
            "m1_retrieval": m1_retrieval,
            "paradigms": {},
        }
        for pid, pname in enumerate(pnames):
            ans, pt, ct = paradigm_outputs[pid][i]
            f1_v, rec_v = token_f1_and_recall(ans, eval_gold[i])
            em_v = exact_match(ans, eval_gold[i])
            wc = word_count(ans)
            f1_mat[i, pid] = f1_v
            em_mat[i, pid] = em_v
            rec_mat[i, pid] = rec_v
            ptok_mat[i, pid] = float(pt)
            ctok_mat[i, pid] = float(ct)
            wlen_mat[i, pid] = float(wc)
            trunc_mat[i, pid] = float(ct >= uniform_max_new_tokens)
            row["paradigms"][pname] = {
                "answer": ans,
                "prompt_tokens": int(pt),
                "completion_tokens": int(ct),
                "token_f1": round(f1_v * 100.0, 2),
                "exact_match": round(em_v * 100.0, 2),
                "ans_recall": round(rec_v * 100.0, 2),
                "word_count": wc,
            }
        records.append(row)

    summary = {
        "protocol": "E4_uniform_output_format",
        "system_prompt": UNIFORM_FINAL_SYSTEM_PROMPT,
        "m1_retrieval": m1_retrieval,
        "uniform_max_new_tokens": uniform_max_new_tokens,
        "llm": llm_name,
        "n_eval": n_eval,
        "timings_sec": timings,
        "oracle_breakdown": oracle_tie_breakdown(f1_mat, eval_y),
        "by_pipeline": {
            pname: {
                "overall_f1": round(float(np.mean(f1_mat[:, pid])) * 100.0, 2),
                "overall_em": round(float(np.mean(em_mat[:, pid])) * 100.0, 2),
                "overall_recall": round(float(np.mean(rec_mat[:, pid])) * 100.0, 2),
                "mean_tokens": round(float(np.mean(ptok_mat[:, pid] + ctok_mat[:, pid])), 1),
                "mean_decode_tokens": round(float(np.mean(ctok_mat[:, pid])), 1),
                "mean_pred_words": round(float(np.mean(wlen_mat[:, pid])), 1),
                "truncation_rate_pct": round(float(np.mean(trunc_mat[:, pid])) * 100.0, 2),
                "f1_by_class": {LABELS[c]: round(float(np.mean(f1_mat[eval_y == c, pid])) * 100.0, 2) for c in range(3)},
                "em_by_class": {LABELS[c]: round(float(np.mean(em_mat[eval_y == c, pid])) * 100.0, 2) for c in range(3)},
            }
            for pid, pname in enumerate(pnames)
        },
    }

    tag = os.path.basename(llm_name.rstrip("/")).replace("/", "_")
    with open(os.path.join(out_dir, f"e4_uniform_raw_{tag}_{m1_retrieval}.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    with open(os.path.join(out_dir, f"e4_uniform_summary_{tag}_{m1_retrieval}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_e5a_gpu_generation(
    data_dir: str,
    out_dir: str,
    embedder_name: str,
    llm_name: str,
    max_cases: int = 100,
    corpus_size: int = 200,
    gpu_mem_util: float = 0.93,
    max_model_len: int = 4096,
    seed: int = 2026,
) -> Dict:
    """GPU Protocol E5-A: Execute m1/m2 under uniform output formatting across C1/C2/C3 corpora.

    Stages BGE-M3 dense retrieval BEFORE releasing VRAM and loading vLLM to avoid GPU OOM.
    """
    from carp_rag.models.embedder import DenseEmbedder
    from carp_rag.models.llm import LLMGenerator
    from carp_rag.paradigms.retrieval import extract_bridge_entities, format_rag_prompt, rrf_merge

    os.makedirs(out_dir, exist_ok=True)
    cases = build_e5a_counterfactual_cases(
        data_dir=data_dir, max_cases=max_cases, corpus_size=corpus_size, seed=seed
    )
    cond_names = ("C1_concentrated", "C2_split_2", "C3_split_2_distractors")
    questions = [c["question"] for c in cases]

    # Stage 1: Encode queries & condition corpora on GPU, then free embedder VRAM completely
    embedder = DenseEmbedder(embedder_name)
    q_embs = embedder.encode(questions)
    prompts_by_cond: Dict[str, Dict[str, List[str]]] = {}
    for cname in cond_names:
        m1_prompts, m2_prompts = [], []
        for ci, case in enumerate(cases):
            passages = case["conditions"][cname]
            idx_obj = build_index_from_passages(passages, n_raw_docs=corpus_size, domain=cname)
            p_embs = embedder.encode(passages)
            d_rank = np.argsort(q_embs[ci] @ p_embs.T)[::-1]
            s_vec = (idx_obj["vectorizer"].transform([case["question"]]) @ idx_obj["M_d_T"]).toarray().ravel()
            s_rank = np.argsort(s_vec)[::-1]

            m1_ids = d_rank[:3].tolist()
            h_seed = rrf_merge(d_rank, s_rank, top_k=3)
            bridge_q = extract_bridge_entities(case["question"], [passages[p] for p in h_seed])
            b_scores = (idx_obj["vectorizer"].transform([bridge_q]) @ idx_obj["M_d_T"]).toarray().ravel()
            merged_m2 = list(h_seed)
            for pid in np.argsort(b_scores)[::-1]:
                if int(pid) not in merged_m2:
                    merged_m2.append(int(pid))
                if len(merged_m2) >= 6:
                    break

            m1_prompts.append(format_rag_prompt(case["question"], [passages[p] for p in m1_ids], "Final answer:"))
            m2_prompts.append(format_rag_prompt(case["question"], [passages[p] for p in merged_m2], "Final answer:"))
        prompts_by_cond[cname] = {"m1": m1_prompts, "m2": m2_prompts}

    embedder.to_cpu()
    del embedder
    gc.collect()

    # Stage 2: Load vLLM with clean VRAM and evaluate all 3 conditions
    llm = LLMGenerator(
        llm_name,
        use_vllm=True,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
    )
    results_by_cond: Dict[str, List[Dict]] = {c: [] for c in cond_names}
    try:
        for cname in cond_names:
            m1_outs = llm.generate_batch(
                prompts_by_cond[cname]["m1"], max_new_tokens=128, system_prompt=UNIFORM_FINAL_SYSTEM_PROMPT
            )
            m2_outs = llm.generate_batch(
                prompts_by_cond[cname]["m2"], max_new_tokens=128, system_prompt=UNIFORM_FINAL_SYSTEM_PROMPT
            )
            for ci, case in enumerate(cases):
                f1_1, _ = token_f1_and_recall(m1_outs[ci][0], case["gold_answer"])
                f1_2, _ = token_f1_and_recall(m2_outs[ci][0], case["gold_answer"])
                results_by_cond[cname].append({
                    "query_id": case["query_id"],
                    "m1_f1": round(f1_1 * 100.0, 2),
                    "m2_f1": round(f1_2 * 100.0, 2),
                    "m1_em": round(exact_match(m1_outs[ci][0], case["gold_answer"]) * 100.0, 2),
                    "m2_em": round(exact_match(m2_outs[ci][0], case["gold_answer"]) * 100.0, 2),
                    "m1_tokens": int(m1_outs[ci][1] + m1_outs[ci][2]),
                    "m2_tokens": int(m2_outs[ci][1] + m2_outs[ci][2]),
                    "m2_strictly_better": bool(f1_2 > f1_1 + 1e-6),
                })
    finally:
        llm.close()
        del llm

    summary = {
        "protocol": "E5-A_gpu_counterfactual_generation",
        "llm": llm_name,
        "n_cases": len(cases),
        "by_condition": {
            cname: {
                "m1_mean_f1": round(float(np.mean([r["m1_f1"] for r in rows])), 2),
                "m2_mean_f1": round(float(np.mean([r["m2_f1"] for r in rows])), 2),
                "m1_mean_em": round(float(np.mean([r["m1_em"] for r in rows])), 2),
                "m2_mean_em": round(float(np.mean([r["m2_em"] for r in rows])), 2),
                "m2_strictly_better_pct": round(float(np.mean([r["m2_strictly_better"] for r in rows])) * 100.0, 2),
            }
            for cname, rows in results_by_cond.items()
        },
        "records": results_by_cond,
    }
    tag = os.path.basename(llm_name.rstrip("/")).replace("/", "_")
    with open(os.path.join(out_dir, f"e5a_gpu_counterfactual_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_e6_live_serving_benchmark(
    data_dir: str,
    out_dir: str,
    embedder_name: str,
    llm_name: str,
    policy_decisions_json: str,
    backbone_key: str = "qwen35_9b",
    n_warmup: int = 16,
    batch_sizes: Sequence[int] = (1, 16),
    gpu_mem_util: float = 0.93,
    max_model_len: int = 4096,
    seed: int = 2026,
) -> Dict:
    """GPU Protocol E6: Replay exported policy vectors with real retrieval + real m1/m2/m3 execution."""
    import torch

    from carp_rag.features.dense_probe import load_or_compute_dense_artifacts
    from carp_rag.models.embedder import DenseEmbedder
    from carp_rag.models.llm import LLMGenerator
    from carp_rag.paradigms.retrieval import extract_bridge_entities, format_rag_prompt, rrf_merge

    os.makedirs(out_dir, exist_ok=True)
    with open(policy_decisions_json, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    policy_map = loaded[backbone_key] if backbone_key in loaded and isinstance(loaded[backbone_key], dict) else loaded

    queries, _, y_all, domains_all = load_all_queries(data_dir)
    _, _, test_idx = make_stratified_split(y_all, domains_all, seed=seed)
    eval_q = [queries[i] for i in test_idx]
    eval_d = domains_all[test_idx]

    domain_indexes = {d: build_corpus_probe_index(data_dir, d) for d in DOMAINS}
    sparse_top50_all: List[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(len(queries))]
    for d in DOMAINS:
        pos = np.where(domains_all == d)[0]
        c50_idx, _, _ = precompute_top50_candidates([queries[i] for i in pos], domain_indexes[d])
        for loc_i, gi in enumerate(pos):
            sparse_top50_all[gi] = c50_idx[loc_i]

    embedder, _, _, dense_top50_all, domain_passage_embs = load_or_compute_dense_artifacts(
        queries, domains_all, domain_indexes, sparse_top50_all, embedder_name, out_dir
    )
    if embedder is None:
        embedder = DenseEmbedder(embedder_name, force_cpu=True)
    else:
        embedder.to_cpu()

    llm = LLMGenerator(
        llm_name,
        use_vllm=True,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
    )
    try:
        _ = llm.generate_batch(
            [format_rag_prompt(q, ["Warmup context."], SUFFIX_NAIVE) for q in eval_q[:n_warmup]],
            max_new_tokens=32,
            system_prompt=SYS_NAIVE,
        )

        results = {"protocol": "E6_live_serving", "llm": llm_name, "n_queries": len(eval_q), "runs": []}
        for bs in batch_sizes:
            for pname, chosen_list in policy_map.items():
                chosen = np.asarray(chosen_list, dtype=np.int64)
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                per_req_lat_ms: List[float] = []
                t_start = time.perf_counter()

                for s in range(0, len(eval_q), bs):
                    e = min(s + bs, len(eval_q))
                    tb0 = time.perf_counter()

                    # 1. Online routing probe for routed policies (skip for static always_m* baselines)
                    if not pname.startswith("always_"):
                        for pos in range(s, e):
                            _ = run_sparse_inverted_probe(
                                [eval_q[pos]], domain_indexes[eval_d[pos]], top_k=3, batch_size=1
                            )

                    # 2. Group batch queries by routed workflow and execute real retrieval + generation
                    m1_prompts, m2_prompts = [], []
                    m3_positions, m3_r1_ctx, m3_followup_prompts = [], [], []

                    for pos in range(s, e):
                        gi = int(test_idx[pos])
                        dom = str(eval_d[pos])
                        sp_info = domain_indexes[dom]
                        passages_d = sp_info["passages"]
                        d_rank = dense_top50_all[gi]
                        s_rank = sparse_top50_all[gi]
                        route = int(chosen[pos])

                        if route == 0:
                            ctx = [passages_d[int(pid)] for pid in d_rank[:3]]
                            m1_prompts.append(format_rag_prompt(eval_q[pos], ctx, SUFFIX_NAIVE))
                        elif route == 1:
                            h_seed = rrf_merge(d_rank, s_rank, top_k=3)
                            bridge_q = extract_bridge_entities(
                                eval_q[pos], [passages_d[pid] for pid in h_seed]
                            )
                            s_b = (sp_info["vectorizer"].transform([bridge_q]) @ sp_info["M_d_T"]).toarray().ravel()
                            merged = list(h_seed)
                            for pid in np.argsort(s_b)[::-1]:
                                pid_i = int(pid)
                                if pid_i not in merged:
                                    merged.append(pid_i)
                                if len(merged) >= 6:
                                    break
                            m2_prompts.append(
                                format_rag_prompt(eval_q[pos], [passages_d[pid] for pid in merged], SUFFIX_HYBRID)
                            )
                        else:
                            r1_ids = rrf_merge(d_rank, s_rank, top_k=5)
                            r1_ctx = [passages_d[pid] for pid in r1_ids]
                            m3_positions.append(pos)
                            m3_r1_ctx.append(r1_ctx)
                            m3_followup_prompts.append(
                                "Based on the partial context below, write ONE concise follow-up search query to "
                                "gather missing facts, broader aspects, or related themes needed to comprehensively "
                                "answer the question.\n\n"
                                + "\n".join(f"- {c[:350]}" for c in r1_ctx)
                                + f"\n\nOriginal Question: {eval_q[pos]}\nFollow-up search query:"
                            )

                    if m1_prompts:
                        _ = llm.generate_batch(m1_prompts, max_new_tokens=MAX_TOK_NAIVE, system_prompt=SYS_NAIVE)
                    if m2_prompts:
                        _ = llm.generate_batch(m2_prompts, max_new_tokens=MAX_TOK_HYBRID, system_prompt=SYS_HYBRID)
                    if m3_followup_prompts:
                        fq_outs = llm.generate_batch(m3_followup_prompts, max_new_tokens=48)
                        fq_texts = [ans for ans, _, _ in fq_outs]
                        fq_embs = embedder.encode(fq_texts)
                        m3_final_prompts = []
                        for loc_i, pos in enumerate(m3_positions):
                            dom = str(eval_d[pos])
                            sp_info = domain_indexes[dom]
                            passages_d = sp_info["passages"]
                            d_r2 = np.argsort(fq_embs[loc_i] @ domain_passage_embs[dom].T)[::-1]
                            s_r2 = np.argsort(
                                (sp_info["vectorizer"].transform([fq_texts[loc_i]]) @ sp_info["M_d_T"]).toarray().ravel()
                            )[::-1]
                            r2_ids = rrf_merge(d_r2, s_r2, top_k=5)
                            merged = list(m3_r1_ctx[loc_i])
                            seen = set(merged)
                            for pid in r2_ids:
                                txt = passages_d[pid]
                                if txt not in seen:
                                    merged.append(txt)
                                    seen.add(txt)
                            m3_final_prompts.append(
                                format_rag_prompt(eval_q[pos], merged[:10], SUFFIX_ITER)
                            )
                        _ = llm.generate_batch(
                            m3_final_prompts, max_new_tokens=MAX_TOK_ITER, system_prompt=SYS_ITER
                        )

                    elapsed_ms = (time.perf_counter() - tb0) * 1000.0
                    per_req_lat_ms.extend([elapsed_ms / float(e - s)] * (e - s))

                total_sec = time.perf_counter() - t_start
                peak_vram_gb = (
                    round(float(torch.cuda.max_memory_allocated()) / (1024**3), 2)
                    if torch.cuda.is_available()
                    else 0.0
                )
                results["runs"].append({
                    "policy": pname,
                    "batch_size": int(bs),
                    "wall_sec": round(total_sec, 2),
                    "qps": round(float(len(eval_q)) / max(1e-6, total_sec), 2),
                    "p50_ms": round(float(np.percentile(per_req_lat_ms, 50)), 2),
                    "p95_ms": round(float(np.percentile(per_req_lat_ms, 95)), 2),
                    "peak_vram_gb": peak_vram_gb,
                })
    finally:
        llm.close()
        del llm

    tag = os.path.basename(llm_name.rstrip("/")).replace("/", "_")
    with open(os.path.join(out_dir, f"e6_live_serving_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results
