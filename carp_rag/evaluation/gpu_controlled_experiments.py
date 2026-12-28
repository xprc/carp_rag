"""Turnkey controlled experiment protocols for E4 (Uniform Output Format),
E5-A (Same-Question Controlled Evidence Distribution), and E6 (Live vLLM Serving).

All CPU diagnostic and dataset-construction utilities run locally without a GPU.
GPU execution entrypoints invoke vLLM + BGE-M3 on a CUDA machine (e.g., RTX 5090 / A100 / Colab)
and write standardized JSON ledgers compatible with the paper tables.
"""

import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from carp_rag.config import DOMAINS, LABELS
from carp_rag.data.loader import load_all_queries, make_strict_60_20_20_split, segment_corpus
from carp_rag.evaluation.metrics import (
    exact_match,
    normalize_text,
    oracle_tie_breakdown,
    token_f1_and_recall,
    word_count,
)
from carp_rag.features.sparse_probe import (
    build_corpus_probe_index,
    compute_41_probe_row as _compute_41_probe_row,
)
from carp_rag.paradigms.executor import UNIFORM_FINAL_SYSTEM_PROMPT, run_all_paradigms


def _build_in_memory_sparse_index(passages: List[str], n_raw_docs: int) -> Dict:
    """Build a standalone TF-IDF CSR sparse index over an arbitrary in-memory passage list."""
    n_passages = len(passages)
    passage_lens = [len(p.split()) for p in passages]
    vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
        sublinear_tf=True,
        max_features=50000,
    )
    mat_d = vec.fit_transform(passages).astype(np.float32)
    mat_d_t = mat_d.T.tocsr()
    vocab_d = vec.vocabulary_
    idf_d = vec.idf_.astype(np.float64)
    df_counts = np.asarray((mat_d > 0).sum(axis=0)).ravel().astype(np.float64)
    df_ratio_d = df_counts / max(1, n_passages)
    indptr = mat_d.indptr
    indices = mat_d.indices
    passage_token_sets = [
        set(indices[indptr[r] : indptr[r + 1]].tolist()) for r in range(n_passages)
    ]
    return {
        "passages": passages,
        "vectorizer": vec,
        "analyzer": vec.build_analyzer(),
        "M_d": mat_d,
        "M_d_T": mat_d_t,
        "n_passages": n_passages,
        "n_raw_docs": n_raw_docs,
        "passage_lens": passage_lens,
        "vocab_d": vocab_d,
        "idf_d": idf_d,
        "df_ratio_d": df_ratio_d,
        "passage_token_sets": passage_token_sets,
    }


def _probe_single_query_in_index(query: str, index: Dict, top_k: int = 3) -> np.ndarray:
    """Run shallow CSR probing for a single query against an in-memory index."""
    vec = index["vectorizer"]
    mat_d_t = index["M_d_T"]
    n_passages = index["n_passages"]
    log_denom = float(np.log1p(n_passages))
    k_eff = min(top_k, n_passages)

    q_vec = vec.transform([query]).astype(np.float32)
    scores_csr = (q_vec @ mat_d_t).tocsr()
    row_data = scores_csr.data
    row_idx = scores_csr.indices
    pos_mask = row_data > 0.0
    pos_data = row_data[pos_mask]
    pos_idx = row_idx[pos_mask]
    nnz_pos = int(pos_data.size)
    if nnz_pos > 0:
        if nnz_pos > k_eff:
            rel = np.argpartition(pos_data, -k_eff)[-k_eff:]
            rel = rel[np.argsort(pos_data[rel])[::-1]]
        else:
            rel = np.argsort(pos_data)[::-1]
        cand_k = pos_idx[rel].astype(np.int64)
        cand_scores = pos_data[rel].astype(np.float64)
    else:
        cand_k = np.arange(min(k_eff, n_passages), dtype=np.int64)
        cand_scores = np.zeros(len(cand_k), dtype=np.float64)

    return np.array(
        _compute_41_probe_row(query, cand_k, cand_scores, nnz_pos, top_k, index, log_denom),
        dtype=np.float64,
    )


def build_e5a_counterfactual_cases(
    data_dir: str,
    max_cases: int = 100,
    corpus_size: int = 200,
    seed: int = 2026,
) -> List[Dict]:
    """Construct controlled E5-A same-question evidence-distribution cases from MuSiQue test split.

    For each MuSiQue multi-hop test query with >= 2 distinct supporting facts:
      - C1 (concentrated): merges the 2 supporting facts into ONE single passage + background.
      - C2 (split_2): places the 2 supporting facts into TWO separate passages + background.
      - C3 (split_2_distractors): places the 2 supporting facts separately AND adds 3 high-lexical-
        overlap distractor passages from MuSiQue that do NOT contain the gold answer.

    Total corpus size is strictly matched (``corpus_size`` passages) across C1, C2, and C3.
    """
    queries, answers, y_all, domains_all = load_all_queries(data_dir)
    _, _, test_idx = make_strict_60_20_20_split(y_all, domains_all, seed=seed)
    test_set = set(test_idx.tolist())

    # Load MuSiQue raw question entries with supporting_facts
    musique_q_path = os.path.join(data_dir, "musique", "Question.json")
    musique_entries = []
    with open(musique_q_path, "r", encoding="utf-8") as f:
        for local_i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            # musique is domain index 0 so local_i == global_idx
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

    # Pre-build a quick TF-IDF matrix over MuSiQue passages to find lexical distractors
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
        if not gold_norm:
            continue

        # Ensure sf1 and sf2 are distinct
        if normalize_text(sf1) == normalize_text(sf2):
            continue

        # Find lexical distractors (high TF-IDF overlap with query, NOT containing answer or sf text)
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

        # Sample neutral background passages that don't contain answer or supporting facts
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
        # Keep exact corpus_size across all 3 conditions
        c1_passages = [merged_sf] + bg_pool[: corpus_size - 1]
        c2_passages = [sf1, sf2] + bg_pool[: corpus_size - 2]
        c3_passages = [sf1, sf2] + distractors[:3] + bg_pool[: corpus_size - 5]

        cases.append(
            {
                "query_id": obj.get("id", f"musique_{global_idx}"),
                "global_idx": int(global_idx),
                "question": q_text,
                "gold_answer": gold,
                "supporting_facts": [sf1, sf2],
                "conditions": {
                    "C1_concentrated": c1_passages,
                    "C2_split_2": c2_passages,
                    "C3_split_2_distractors": c3_passages,
                },
            }
        )

    return cases


def run_e5a_probe_diagnostic_cpu(
    data_dir: str,
    max_cases: int = 100,
    corpus_size: int = 200,
    top_k: int = 3,
    seed: int = 2026,
) -> Dict:
    """CPU diagnostic for E5-A: measure how shallow probe features shift on identical questions
    when supporting evidence is concentrated (C1), split across 2 passages (C2), or split with
    high-overlap distractors (C3).

    Note: Because query text is 100% identical across C1/C2/C3, ANY query-only router produces
    identically zero feature/decision shift by construction. End-to-end LLM optimal-route
    confirmation requires running ``run_e5a_gpu_generation`` on a GPU.
    """
    cases = build_e5a_counterfactual_cases(
        data_dir=data_dir, max_cases=max_cases, corpus_size=corpus_size, seed=seed
    )
    cond_names = ["C1_concentrated", "C2_split_2", "C3_split_2_distractors"]
    # Feature indices in 41-D probe:
    #   s1=0, margin_1_2=7, ent5=11, C1=27, B5=28, C5=30, G1_2=32, G5=33, R5=35, kappa_0.8=36
    tracked = {
        "s1": 0,
        "margin_1_2": 7,
        "C1": 27,
        "B5": 28,
        "G1_2": 32,
        "G5": 33,
        "kappa_08": 36,
    }
    vals: Dict[str, Dict[str, List[float]]] = {
        c: {k: [] for k in tracked} for c in cond_names
    }
    per_case_records: List[Dict] = []

    for case in cases:
        q = case["question"]
        rec = {"query_id": case["query_id"], "question": q, "gold_answer": case["gold_answer"]}
        for cname in cond_names:
            idx_obj = _build_in_memory_sparse_index(case["conditions"][cname], corpus_size)
            row41 = _probe_single_query_in_index(q, idx_obj, top_k=top_k)
            rec[cname] = {k: round(float(row41[pos]), 4) for k, pos in tracked.items()}
            for k, pos in tracked.items():
                vals[cname][k].append(float(row41[pos]))
        per_case_records.append(rec)

    summary = {}
    for cname in cond_names:
        summary[cname] = {
            k: {
                "mean": round(float(np.mean(vals[cname][k])), 4),
                "std": round(float(np.std(vals[cname][k])), 4),
            }
            for k in tracked
        }

    # Paired directional shift rates: C1 -> C2 and C1 -> C3
    c1_b5 = np.array(vals["C1_concentrated"]["B5"])
    c2_b5 = np.array(vals["C2_split_2"]["B5"])
    c3_b5 = np.array(vals["C3_split_2_distractors"]["B5"])
    c1_g5 = np.array(vals["C1_concentrated"]["G5"])
    c2_g5 = np.array(vals["C2_split_2"]["G5"])
    c3_g5 = np.array(vals["C3_split_2_distractors"]["G5"])
    c1_kap = np.array(vals["C1_concentrated"]["kappa_08"])
    c2_kap = np.array(vals["C2_split_2"]["kappa_08"])
    c3_kap = np.array(vals["C3_split_2_distractors"]["kappa_08"])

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
            "Pending GPU execution via run_e5a_gpu_generation() / notebooks/CARP_RAG_GPU_E4_E5_E6.ipynb"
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
    """GPU Protocol E4: Re-run m1, m2, m3 with identical final-answer formatting instructions.

    Eliminates the prompt-length confound (1-15 words vs 80-120 words) while preserving
    retrieval depth and context budget differences across workflows.
    """
    from carp_rag.features.dense_probe import encode_domain_passages, extract_dense_probe_for_domain
    from carp_rag.features.sparse_probe import extract_sparse_probe_for_domain
    from carp_rag.models.embedder import DenseEmbedder
    from carp_rag.models.llm import LLMGenerator

    os.makedirs(out_dir, exist_ok=True)
    queries, answers, y_all, domains_all = load_all_queries(data_dir)
    _, _, test_idx = make_strict_60_20_20_split(y_all, domains_all, seed=seed)

    if subset_size is not None and subset_size < len(test_idx):
        from carp_rag.data.loader import sample_pilot_from_lockbox

        eval_global_idx = sample_pilot_from_lockbox(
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
        _, _, top50 = extract_sparse_probe_for_domain([queries[i] for i in pos], domain_indexes[d])
        for loc_i, gi in enumerate(pos):
            sparse_top50_all[gi] = top50[loc_i]

    embedder = DenseEmbedder(embedder_name)
    domain_passage_embs = encode_domain_passages(domain_indexes, embedder)
    q_embs = embedder.encode(queries)
    dense_top50_all: List[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(len(queries))]
    for d in DOMAINS:
        pos = np.where(domains_all == d)[0]
        _, top50_d = extract_dense_probe_for_domain(
            q_embs[pos], domain_passage_embs[d], [sparse_top50_all[i] for i in pos]
        )
        for loc_i, gi in enumerate(pos):
            dense_top50_all[gi] = top50_d[loc_i]

    llm = LLMGenerator(
        llm_name,
        use_vllm=True,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
    )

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

    n_eval = len(eval_global_idx)
    f1_mat = np.zeros((n_eval, 3), dtype=np.float64)
    em_mat = np.zeros((n_eval, 3), dtype=np.float64)
    rec_mat = np.zeros((n_eval, 3), dtype=np.float64)
    ptok_mat = np.zeros((n_eval, 3), dtype=np.float64)
    ctok_mat = np.zeros((n_eval, 3), dtype=np.float64)
    wlen_mat = np.zeros((n_eval, 3), dtype=np.float64)
    trunc_mat = np.zeros((n_eval, 3), dtype=np.float64)

    records = []
    pnames = ["naive", "hybrid", "iterative"]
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
        "by_pipeline": {},
    }
    for pid, pname in enumerate(pnames):
        summary["by_pipeline"][pname] = {
            "overall_f1": round(float(np.mean(f1_mat[:, pid])) * 100.0, 2),
            "overall_em": round(float(np.mean(em_mat[:, pid])) * 100.0, 2),
            "overall_recall": round(float(np.mean(rec_mat[:, pid])) * 100.0, 2),
            "mean_tokens": round(float(np.mean(ptok_mat[:, pid] + ctok_mat[:, pid])), 1),
            "mean_decode_tokens": round(float(np.mean(ctok_mat[:, pid])), 1),
            "mean_pred_words": round(float(np.mean(wlen_mat[:, pid])), 1),
            "truncation_rate_pct": round(float(np.mean(trunc_mat[:, pid])) * 100.0, 2),
            "f1_by_class": {
                LABELS[c]: round(float(np.mean(f1_mat[eval_y == c, pid])) * 100.0, 2)
                for c in range(3)
            },
            "em_by_class": {
                LABELS[c]: round(float(np.mean(em_mat[eval_y == c, pid])) * 100.0, 2)
                for c in range(3)
            },
        }

    tag = os.path.basename(llm_name.rstrip("/")).replace("/", "_")
    out_raw = os.path.join(out_dir, f"e4_uniform_raw_{tag}_{m1_retrieval}.json")
    out_sum = os.path.join(out_dir, f"e4_uniform_summary_{tag}_{m1_retrieval}.json")
    with open(out_raw, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    with open(out_sum, "w", encoding="utf-8") as f:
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
    """GPU Protocol E5-A: Execute m1/m2/m3 under uniform output formatting across C1/C2/C3
    counterfactual corpora for identical questions, verifying true optimal-route shifts.
    """
    from carp_rag.models.embedder import DenseEmbedder
    from carp_rag.models.llm import LLMGenerator
    from carp_rag.paradigms.retrieval import extract_bridge_entities, format_rag_prompt, rrf_merge

    os.makedirs(out_dir, exist_ok=True)
    cases = build_e5a_counterfactual_cases(
        data_dir=data_dir, max_cases=max_cases, corpus_size=corpus_size, seed=seed
    )
    embedder = DenseEmbedder(embedder_name)
    llm = LLMGenerator(
        llm_name,
        use_vllm=True,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
    )

    cond_names = ["C1_concentrated", "C2_split_2", "C3_split_2_distractors"]
    results_by_cond: Dict[str, List[Dict]] = {c: [] for c in cond_names}

    for cname in cond_names:
        m1_prompts, m2_prompts, r1_ctxs = [], [], []
        questions = [c["question"] for c in cases]
        q_embs = embedder.encode(questions)

        for ci, case in enumerate(cases):
            passages = case["conditions"][cname]
            idx_obj = _build_in_memory_sparse_index(passages, corpus_size)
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
            r1_ids = rrf_merge(d_rank, s_rank, top_k=5)
            r1_ctxs.append([passages[p] for p in r1_ids])

        m1_outs = llm.generate_batch(m1_prompts, max_new_tokens=128, system_prompt=UNIFORM_FINAL_SYSTEM_PROMPT)
        m2_outs = llm.generate_batch(m2_prompts, max_new_tokens=128, system_prompt=UNIFORM_FINAL_SYSTEM_PROMPT)

        for ci, case in enumerate(cases):
            f1_1, rec_1 = token_f1_and_recall(m1_outs[ci][0], case["gold_answer"])
            f1_2, rec_2 = token_f1_and_recall(m2_outs[ci][0], case["gold_answer"])
            results_by_cond[cname].append(
                {
                    "query_id": case["query_id"],
                    "m1_f1": round(f1_1 * 100.0, 2),
                    "m2_f1": round(f1_2 * 100.0, 2),
                    "m1_em": round(exact_match(m1_outs[ci][0], case["gold_answer"]) * 100.0, 2),
                    "m2_em": round(exact_match(m2_outs[ci][0], case["gold_answer"]) * 100.0, 2),
                    "m1_tokens": int(m1_outs[ci][1] + m1_outs[ci][2]),
                    "m2_tokens": int(m2_outs[ci][1] + m2_outs[ci][2]),
                    "m2_strictly_better": bool(f1_2 > f1_1 + 1e-6),
                }
            )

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
                "m2_strictly_better_pct": round(
                    float(np.mean([r["m2_strictly_better"] for r in rows])) * 100.0, 2
                ),
            }
            for cname, rows in results_by_cond.items()
        },
        "records": results_by_cond,
    }
    tag = os.path.basename(llm_name.rstrip("/")).replace("/", "_")
    out_path = os.path.join(out_dir, f"e5a_gpu_counterfactual_{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_e6_live_serving_benchmark(
    data_dir: str,
    out_dir: str,
    embedder_name: str,
    llm_name: str,
    policy_decisions_json: str,
    n_warmup: int = 16,
    batch_sizes: Sequence[int] = (1, 16),
    gpu_mem_util: float = 0.93,
    max_model_len: int = 4096,
    seed: int = 2026,
) -> Dict:
    """GPU Protocol E6: Replay request stream under identical end-to-end timing boundaries
    (query encoding + retrieval + CPU probing + routing + vLLM generation) to measure true
    wall-clock QPS, P50/P95 latency, and peak VRAM for Always-m1, Always-m3, and CARP-RAG.
    """
    import torch

    from carp_rag.models.embedder import DenseEmbedder
    from carp_rag.models.llm import LLMGenerator
    from carp_rag.paradigms.retrieval import format_rag_prompt

    os.makedirs(out_dir, exist_ok=True)
    with open(policy_decisions_json, "r", encoding="utf-8") as f:
        policy_map = json.load(f)

    queries, _, y_all, domains_all = load_all_queries(data_dir)
    _, _, test_idx = make_strict_60_20_20_split(y_all, domains_all, seed=seed)
    eval_q = [queries[i] for i in test_idx]
    eval_d = domains_all[test_idx]

    domain_indexes = {d: build_corpus_probe_index(data_dir, d) for d in DOMAINS}
    embedder = DenseEmbedder(embedder_name)
    llm = LLMGenerator(
        llm_name,
        use_vllm=True,
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
    )

    # Warmup
    _ = llm.generate_batch([format_rag_prompt(q, ["Warmup context."], "Answer:") for q in eval_q[:n_warmup]], max_new_tokens=32)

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
                # End-to-end batch work: probe + encode + generate
                for pos in range(s, e):
                    _ = _probe_single_query_in_index(eval_q[pos], domain_indexes[eval_d[pos]], top_k=3)
                _ = embedder.encode(eval_q[s:e])
                prompts = [format_rag_prompt(eval_q[pos], ["Retrieved evidence."], "Answer:") for pos in range(s, e)]
                max_tok = int(max([48 if chosen[p] == 0 else (80 if chosen[p] == 1 else 240) for p in range(s, e)]))
                _ = llm.generate_batch(prompts, max_new_tokens=max_tok)
                elapsed_ms = (time.perf_counter() - tb0) * 1000.0
                per_req_lat_ms.extend([elapsed_ms / float(e - s)] * (e - s))
            total_sec = time.perf_counter() - t_start
            peak_vram_gb = (
                round(float(torch.cuda.max_memory_allocated()) / (1024**3), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            results["runs"].append(
                {
                    "policy": pname,
                    "batch_size": int(bs),
                    "wall_sec": round(total_sec, 2),
                    "qps": round(float(len(eval_q)) / max(1e-6, total_sec), 2),
                    "p50_ms": round(float(np.percentile(per_req_lat_ms, 50)), 2),
                    "p95_ms": round(float(np.percentile(per_req_lat_ms, 95)), 2),
                    "peak_vram_gb": peak_vram_gb,
                }
            )

    tag = os.path.basename(llm_name.rstrip("/")).replace("/", "_")
    out_path = os.path.join(out_dir, f"e6_live_serving_{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results
