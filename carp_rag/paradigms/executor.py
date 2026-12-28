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
        max_tok_naive = 48
        max_tok_hybrid = 80
        max_tok_iter = 240
        suffix_naive = "Direct short answer:"
        suffix_hybrid = "Hop and exact short answer:"
        suffix_iter = "Comprehensive synthesis:"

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
