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
) -> Tuple[Dict[int, List[GenerationTuple]], Dict[str, float]]:
    """Build contexts and execute NaiveRAG, Bridge-HybridRAG, and IterativeRAG."""
    # Build contexts:
    #   - NaiveRAG: k=3 dense chunks
    #   - Bridge-HybridRAG: k=3 RRF seed + k=3 1-hop entity-bridge chunks (total 6)
    #   - IterativeRAG R1: k=5 RRF seed chunks
    naive_ctx: List[List[str]] = []
    hybrid_seed_ids: List[List[int]] = []
    iter_r1_ctx: List[List[str]] = []

    for gi in eval_global_idx:
        domain = domains_all[gi]
        passages_d = domain_indexes[domain]["passages"]
        d_rank = dense_top50_all[gi]
        s_rank = sparse_top50_all[gi]

        naive_ids = d_rank[:3].tolist()
        h_seed = rrf_merge(d_rank, s_rank, top_k=3)
        r1_ids = rrf_merge(d_rank, s_rank, top_k=5)

        naive_ctx.append([passages_d[pid] for pid in naive_ids])
        hybrid_seed_ids.append(h_seed)
        iter_r1_ctx.append([passages_d[pid] for pid in r1_ids])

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

    sys_naive = (
        "You are an extractive factual QA assistant. Output ONLY the exact direct answer "
        "(a short entity, phrase, or single concise factual statement of 1 to 15 words) "
        "strictly from the context, with NO preamble or explanation."
    )
    sys_hybrid = (
        "You are a multi-hop reasoning QA assistant. Connect bridge facts across the "
        "passages strictly using two lines:\n"
        "Hop: <one concise reasoning sentence under 20 words connecting the bridge entity>\n"
        "Answer: <ONLY the exact short final answer, 1 to 15 words>"
    )
    sys_iter = (
        "You are a comprehensive multi-document synthesis assistant. Synthesize all relevant "
        "key points, factors, mechanisms, and themes across the provided passages into a "
        "thorough, well-structured paragraph of 80 to 120 words grounded strictly in the context."
    )

    # Paradigm 0: NaiveRAG
    t_n0 = time.perf_counter()
    naive_outs = llm.generate_batch(
        [format_rag_prompt(q, c, "Direct short answer:") for q, c in zip(eval_q, naive_ctx)],
        max_new_tokens=48,
        system_prompt=sys_naive,
    )
    t_naive = time.perf_counter() - t_n0

    # Paradigm 1: Bridge-HybridRAG (score Answer field while accounting all Hop+Answer tokens)
    t_h0 = time.perf_counter()
    hybrid_raw_outs = llm.generate_batch(
        [
            format_rag_prompt(q, c, "Hop and exact short answer:")
            for q, c in zip(eval_q, hybrid_ctx)
        ],
        max_new_tokens=80,
        system_prompt=sys_hybrid,
    )
    hybrid_outs = [(extract_final_answer_field(ans), pt, ct) for ans, pt, ct in hybrid_raw_outs]
    t_hybrid = time.perf_counter() - t_h0

    # Paradigm 2: IterativeRAG (2-round RRF retrieval + synthesis)
    t_i0 = time.perf_counter()
    followup_prompts = [
        "Based on the partial context below, write ONE concise follow-up search query to gather "
        "missing facts, broader aspects, or related themes needed to comprehensively answer the question.\n\n"
        + "\n".join(f"- {c[:350]}" for c in c_list)
        + f"\n\nOriginal Question: {q}\nFollow-up search query:"
        for q, c_list in zip(eval_q, iter_r1_ctx)
    ]
    followup_outs = llm.generate_batch(followup_prompts, max_new_tokens=48)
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

    iter_step2_outs = llm.generate_batch(
        [
            format_rag_prompt(q, c, "Comprehensive synthesis:")
            for q, c in zip(eval_q, iter_final_ctx)
        ],
        max_new_tokens=240,
        system_prompt=sys_iter,
    )
    t_iter = time.perf_counter() - t_i0
    iter_outs = [
        (ans2, pt1 + pt2, ct1 + ct2)
        for (_, pt1, ct1), (ans2, pt2, ct2) in zip(followup_outs, iter_step2_outs)
    ]

    paradigm_outputs = {0: naive_outs, 1: hybrid_outs, 2: iter_outs}
    gen_timings = {
        "naive": round(t_naive, 2),
        "hybrid": round(t_hybrid, 2),
        "iterative": round(t_iter, 2),
    }
    return paradigm_outputs, gen_timings
