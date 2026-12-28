"""Execution of the three specialized RAG paradigms: Naive, Bridge-Hybrid, Iterative."""

import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from carp_rag.config import DOMAINS
from carp_rag.models.embedder import DenseEmbedder
from carp_rag.models.llm import LLMGenerator
from carp_rag.paradigms.retrieval import (
    extract_bridge_entities,
    extract_final_answer_field,
    format_rag_prompt,
    rrf_merge,
)

GenerationTuple = Tuple[str, int, int]


UNIFORM_FINAL_SYSTEM_PROMPT = (
    "Answer the question using the supplied evidence. Give a concise answer for a factual "
    "question. If the question asks for a synthesis, include the key supported points. "
    "If the evidence is insufficient, say so. Return only the final answer."
)

SYS_NAIVE = (
    "You are an extractive factual QA assistant. Output ONLY the exact direct answer "
    "(a short entity, phrase, or single concise factual statement of 1 to 15 words) "
    "strictly from the context, with NO preamble or explanation."
)
SYS_HYBRID = (
    "You are a multi-hop reasoning QA assistant. Connect bridge facts across the "
    "passages strictly using two lines:\n"
    "Hop: <one concise reasoning sentence under 20 words connecting the bridge entity>\n"
    "Answer: <ONLY the exact short final answer, 1 to 15 words>"
)
SYS_ITER = (
    "You are a comprehensive multi-document synthesis assistant. Synthesize all relevant "
    "key points, factors, mechanisms, and themes across the provided passages into a "
    "thorough, well-structured paragraph of 80 to 120 words grounded strictly in the context."
)
MAX_TOK_NAIVE = 48
MAX_TOK_HYBRID = 80
MAX_TOK_ITER = 240
SUFFIX_NAIVE = "Direct short answer:"
SUFFIX_HYBRID = "Hop and exact short answer:"
SUFFIX_ITER = "Comprehensive synthesis:"


def run_all_paradigms(
    eval_global_idx: np.ndarray,
    eval_q: List[str],
    eval_d: np.ndarray,
    domains_all: np.ndarray,
    domain_indexes: Dict[str, Dict],
    dense_top50_all: Sequence[np.ndarray],
    sparse_top50_all: Sequence[np.ndarray],
    domain_passage_embs: Dict[str, np.ndarray],
    embedder: DenseEmbedder,
    llm: LLMGenerator,
    m1_retrieval: str = "dense",
    uniform_output_format: bool = False,
    uniform_max_new_tokens: int = 160,
) -> Tuple[Dict[int, List[GenerationTuple]], Dict[str, float]]:
    """Build contexts and execute NaiveRAG (m1), Bridge-HybridRAG (m2), and IterativeRAG (m3).

    Args:
        m1_retrieval: ``'dense'`` (default, top-3 BGE-M3 dense chunks matching archived logs)
            or ``'rrf'`` (top-3 dense+sparse RRF chunks).
        uniform_output_format: If True (E4 controlled experiment), all three pipelines share
            the exact same final-answer prompt template (``UNIFORM_FINAL_SYSTEM_PROMPT``),
            extraction rule, and ``uniform_max_new_tokens`` cap while preserving retrieval
            and context budget differences.
    """
    t_ret_m1_0 = time.perf_counter()
    naive_ctx: List[List[str]] = []
    hybrid_seed_ids: List[List[int]] = []
    iter_r1_ctx: List[List[str]] = []

    for gi in eval_global_idx:
        domain = domains_all[gi]
        passages_d = domain_indexes[domain]["passages"]
        d_rank = dense_top50_all[gi]
        s_rank = sparse_top50_all[gi]

        if m1_retrieval == "rrf":
            naive_ids = rrf_merge(d_rank, s_rank, top_k=3)
        elif m1_retrieval == "dense":
            naive_ids = d_rank[:3].tolist()
        else:
            raise ValueError(f"Unsupported m1_retrieval: {m1_retrieval}")

        h_seed = rrf_merge(d_rank, s_rank, top_k=3)
        r1_ids = rrf_merge(d_rank, s_rank, top_k=5)

        naive_ctx.append([passages_d[pid] for pid in naive_ids])
        hybrid_seed_ids.append(h_seed)
        iter_r1_ctx.append([passages_d[pid] for pid in r1_ids])
    t_ret_seed = time.perf_counter() - t_ret_m1_0

    t_ret_m2_0 = time.perf_counter()
    hybrid_ctx: List[List[str]] = [[] for _ in range(len(eval_global_idx))]
    for domain in DOMAINS:
        loc_pos = [pos for pos, dm in enumerate(eval_d) if dm == domain]
        if not loc_pos:
            continue
        sp_info = domain_indexes[domain]
        passages_d = sp_info["passages"]
        bridge_qs = [
            extract_bridge_entities(
                eval_q[pos], [passages_d[pid] for pid in hybrid_seed_ids[pos][:3]]
            )
            for pos in loc_pos
        ]
        s_bridge = (sp_info["vectorizer"].transform(bridge_qs) @ sp_info["M_d"].T).toarray()
        for row_i, pos in enumerate(loc_pos):
            b_rank = np.argsort(s_bridge[row_i])[::-1]
            merged_ids = list(hybrid_seed_ids[pos])
            for pid in b_rank:
                pid_int = int(pid)
                if pid_int not in merged_ids:
                    merged_ids.append(pid_int)
                if len(merged_ids) >= 6:
                    break
            hybrid_ctx[pos] = [passages_d[pid] for pid in merged_ids]
    t_ret_m2_bridge = time.perf_counter() - t_ret_m2_0

    if uniform_output_format:
        sys_naive = UNIFORM_FINAL_SYSTEM_PROMPT
        sys_hybrid = UNIFORM_FINAL_SYSTEM_PROMPT
        sys_iter = UNIFORM_FINAL_SYSTEM_PROMPT
        max_tok_naive = uniform_max_new_tokens
        max_tok_hybrid = uniform_max_new_tokens
        max_tok_iter = uniform_max_new_tokens
        suffix_naive = "Final answer:"
        suffix_hybrid = "Final answer:"
        suffix_iter = "Final answer:"
    else:
        sys_naive = SYS_NAIVE
        sys_hybrid = SYS_HYBRID
        sys_iter = SYS_ITER
        max_tok_naive = MAX_TOK_NAIVE
        max_tok_hybrid = MAX_TOK_HYBRID
        max_tok_iter = MAX_TOK_ITER
        suffix_naive = SUFFIX_NAIVE
        suffix_hybrid = SUFFIX_HYBRID
        suffix_iter = SUFFIX_ITER

    # Paradigm 0: NaiveRAG (m1)
    t_n0 = time.perf_counter()
    naive_outs = llm.generate_batch(
        [format_rag_prompt(q, c, suffix_naive) for q, c in zip(eval_q, naive_ctx)],
        max_new_tokens=max_tok_naive,
        system_prompt=sys_naive,
    )
    t_naive_gen = time.perf_counter() - t_n0

    # Paradigm 1: Bridge-HybridRAG (m2)
    t_h0 = time.perf_counter()
    hybrid_raw_outs = llm.generate_batch(
        [format_rag_prompt(q, c, suffix_hybrid) for q, c in zip(eval_q, hybrid_ctx)],
        max_new_tokens=max_tok_hybrid,
        system_prompt=sys_hybrid,
    )
    if uniform_output_format:
        hybrid_outs = list(hybrid_raw_outs)
    else:
        hybrid_outs = [(extract_final_answer_field(ans), pt, ct) for ans, pt, ct in hybrid_raw_outs]
    t_hybrid_gen = time.perf_counter() - t_h0

    # Paradigm 2: IterativeRAG (m3: Round-1 RRF + follow-up LLM + Round-2 RRF + final LLM)
    t_i_gen1_0 = time.perf_counter()
    followup_prompts = [
        "Based on the partial context below, write ONE concise follow-up search query to gather "
        "missing facts, broader aspects, or related themes needed to comprehensively answer the question.\n\n"
        + "\n".join(f"- {c[:350]}" for c in c_list)
        + f"\n\nOriginal Question: {q}\nFollow-up search query:"
        for q, c_list in zip(eval_q, iter_r1_ctx)
    ]
    followup_outs = llm.generate_batch(followup_prompts, max_new_tokens=48)
    t_i_gen1 = time.perf_counter() - t_i_gen1_0

    t_i_ret2_0 = time.perf_counter()
    followup_queries = [ans for ans, _, _ in followup_outs]
    fq_embs = embedder.encode(followup_queries)

    iter_final_ctx: List[List[str]] = [[] for _ in range(len(eval_global_idx))]
    for domain in DOMAINS:
        loc_pos = [pos for pos, dm in enumerate(eval_d) if dm == domain]
        if not loc_pos:
            continue
        sub_fq = [followup_queries[pos] for pos in loc_pos]
        sub_fq_emb = fq_embs[loc_pos]
        dense_sims2 = sub_fq_emb @ domain_passage_embs[domain].T
        sp_info = domain_indexes[domain]
        sparse_sims2 = (sp_info["vectorizer"].transform(sub_fq) @ sp_info["M_d"].T).toarray()
        passages_d = sp_info["passages"]
        for row_i, pos in enumerate(loc_pos):
            d_r2 = np.argsort(dense_sims2[row_i])[::-1]
            s_r2 = np.argsort(sparse_sims2[row_i])[::-1]
            r2_ids = rrf_merge(d_r2, s_r2, top_k=5)
            merged = list(iter_r1_ctx[pos])
            seen = set(merged)
            for pid in r2_ids:
                txt = passages_d[pid]
                if txt not in seen:
                    merged.append(txt)
                    seen.add(txt)
            iter_final_ctx[pos] = merged[:10]
    t_i_ret2 = time.perf_counter() - t_i_ret2_0

    t_i_gen2_0 = time.perf_counter()
    iter_step2_outs = llm.generate_batch(
        [format_rag_prompt(q, c, suffix_iter) for q, c in zip(eval_q, iter_final_ctx)],
        max_new_tokens=max_tok_iter,
        system_prompt=sys_iter,
    )
    t_i_gen2 = time.perf_counter() - t_i_gen2_0

    iter_outs = [
        (ans2, pt1 + pt2, ct1 + ct2)
        for (_, pt1, ct1), (ans2, pt2, ct2) in zip(followup_outs, iter_step2_outs)
    ]

    paradigm_outputs = {0: naive_outs, 1: hybrid_outs, 2: iter_outs}
    gen_timings = {
        "naive": round(t_naive_gen, 2),
        "hybrid": round(t_hybrid_gen, 2),
        "iterative": round(t_i_gen1 + t_i_ret2 + t_i_gen2, 2),
        "naive_gen_only": round(t_naive_gen, 2),
        "hybrid_gen_only": round(t_hybrid_gen, 2),
        "iterative_gen_only": round(t_i_gen1 + t_i_gen2, 2),
        "seed_retrieval_shared": round(t_ret_seed, 2),
        "hybrid_bridge_retrieval": round(t_ret_m2_bridge, 2),
        "iterative_r2_retrieval": round(t_i_ret2, 2),
    }
    return paradigm_outputs, gen_timings


def profile_backbone(
    data_dir: str,
    out_dir: str,
    embedder_name: str = "BAAI/bge-m3",
    llm_name: str = "Qwen/Qwen3.5-9B",
    use_vllm: bool = True,
    gpu_mem_util: float = 0.93,
    max_model_len: int = 6144,
    m1_retrieval: str = "dense",
    subset_size: int = 0,
    seed: int = 2026,
) -> str:
    """Profile all three RAG workflows on GPU and write ``outputs/raw_gens_<tag>.json.gz``.

    Offloads BGE-M3 to CPU before starting vLLM (preventing CUDA OOM on 24 GB GPUs),
    releases vLLM before moving BGE-M3 back to GPU for semantic similarity scoring,
    and writes measured batch-amortized timers to ``outputs/profile_meta_<tag>.json``.
    """
    import gzip
    import json
    import os
    import re

    from carp_rag.config import LABELS
    from carp_rag.data import (
        ensure_data_downloaded,
        load_all_queries,
        make_stratified_split,
        sample_stratified_subset,
    )
    from carp_rag.evaluation.metrics import score_paradigm_generations
    from carp_rag.features import (
        build_corpus_probe_index,
        load_or_compute_dense_artifacts,
        precompute_top50_candidates,
    )

    os.makedirs(out_dir, exist_ok=True)
    ensure_data_downloaded(data_dir)
    queries, answers, y_all, domains_all = load_all_queries(data_dir)
    _, _, test_idx = make_stratified_split(y_all, domains_all, seed=seed)

    if subset_size > 0 and subset_size < len(test_idx):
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

    gpu_name = "CPU"
    try:
        import torch

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    llm = LLMGenerator(
        llm_name,
        use_vllm=use_vllm,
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
        )
    finally:
        llm.close()
        del llm

    embedder.to_gpu()
    f1_mat, rec_mat, sim_mat, _, _ = score_paradigm_generations(
        paradigm_outputs, eval_gold, eval_y, embedder=embedder
    )

    pnames = ("naive", "hybrid", "iterative")
    records = []
    for i, gidx in enumerate(eval_global_idx):
        row = {
            "global_idx": int(gidx),
            "domain": str(eval_d[i]),
            "true_type": LABELS[int(eval_y[i])],
            "question": eval_q[i],
            "gold_answer": eval_gold[i],
            "paradigms": {},
        }
        for pid, pname in enumerate(pnames):
            ans, pt, ct = paradigm_outputs[pid][i]
            row["paradigms"][pname] = {
                "answer": ans,
                "prompt_tokens": int(pt),
                "completion_tokens": int(ct),
                "token_f1": round(float(f1_mat[i, pid]) * 100.0, 2),
                "ans_recall": round(float(rec_mat[i, pid]) * 100.0, 2),
                "semantic_sim": round(float(sim_mat[i, pid]) * 100.0, 2),
            }
        records.append(row)

    tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", os.path.basename(llm_name.rstrip("/")))
    out_path = os.path.join(out_dir, f"raw_gens_{tag}.json.gz")
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        json.dump(records, f, separators=(",", ":"))

    n_eval = max(1, len(records))
    meta_path = os.path.join(out_dir, f"profile_meta_{tag}.json")
    meta_payload = {
        "llm": llm_name,
        "embedder": embedder_name,
        "gpu_name": gpu_name,
        "n_queries": len(records),
        "m1_retrieval": m1_retrieval,
        "timings_sec": timings,
        "batch_amortized_gen_ms": {
            "m1": round(float(timings["naive_gen_only"]) * 1000.0 / float(n_eval), 2),
            "m2": round(float(timings["hybrid_gen_only"]) * 1000.0 / float(n_eval), 2),
            "m3": round(float(timings["iterative_gen_only"]) * 1000.0 / float(n_eval), 2),
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_payload, f, indent=2)

    print(f"Profiled {len(records)} queries on {gpu_name} in {timings} -> {out_path} (+ {meta_path})")
    return out_path
