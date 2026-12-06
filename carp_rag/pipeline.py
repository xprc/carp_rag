"""End-to-end experiment orchestration for router_only, pilot, and full modes."""

import gc
import json
import os
import re
import time
from typing import Dict, List, Optional

import numpy as np

from carp_rag.config import DOMAINS, ExperimentConfig
from carp_rag.data import (
    ensure_data_downloaded,
    load_all_queries,
    make_strict_60_20_20_split,
    sample_pilot_from_lockbox,
)
from carp_rag.evaluation import (
    compute_router_metrics,
    export_latex_table,
    print_e2e_and_pareto,
    print_paradigm_type_f1,
    print_router_table,
    save_raw_generations,
    score_paradigm_generations,
)
from carp_rag.features import (
    build_corpus_probe_index,
    extract_basic_surface_counts,
    extract_sparse_probe_for_domain,
    load_or_compute_dense_artifacts,
)
from carp_rag.models import DenseEmbedder, LLMGenerator
from carp_rag.paradigms import run_all_paradigms
from carp_rag.routers import compute_utility_and_pareto, train_and_evaluate_routers


def run_experiment(cfg: ExperimentConfig) -> Dict:
    """Execute Stage-1 routing benchmark and optional Stage-2 GPU end-to-end RAG evaluation."""
    t0 = time.perf_counter()
    os.makedirs(cfg.out_dir, exist_ok=True)
    ensure_data_downloaded(cfg.data_dir)

    queries, answers, y_all, domains_all = load_all_queries(cfg.data_dir)
    n_total = len(queries)
    train_idx, val_idx, test_idx = make_strict_60_20_20_split(
        y_all, domains_all, seed=cfg.seed
    )
    print(
        f"Loaded {n_total} queries -> Strict Split: "
        f"Train={len(train_idx)} (60%), Val={len(val_idx)} (20%), Lockbox-Test={len(test_idx)} (20%)"
    )

    # Stage 1a: Unsupervised corpus indexing & 41D sparse retrieval-probe extraction
    x_sparse_probe = np.zeros((n_total, 41), dtype=np.float64)
    x_macro = np.zeros((n_total, 9), dtype=np.float64)
    domain_indexes: Dict[str, Dict] = {}
    sparse_top50_all: List[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(n_total)]

    t_probe0 = time.perf_counter()
    for domain in DOMAINS:
        idx_info = build_corpus_probe_index(cfg.data_dir, domain)
        domain_indexes[domain] = idx_info
        d_pos = np.where(domains_all == domain)[0]
        xp_d, xm_d, top50_d = extract_sparse_probe_for_domain(
            [queries[i] for i in d_pos], idx_info
        )
        x_sparse_probe[d_pos] = xp_d
        x_macro[d_pos] = xm_d
        for local_i, gi in enumerate(d_pos):
            sparse_top50_all[gi] = top50_d[local_i]
        print(f"  [{domain}] passages={idx_info['n_passages']}, queries={len(d_pos)} indexed.")

    x_surface = extract_basic_surface_counts(queries)
    sparse_probe_ms = (time.perf_counter() - t_probe0) / n_total * 1000.0

    # Stage 1b: Optional GPU dense embeddings & 8D dense-sparse probe (cached to disk)
    use_dense = cfg.mode in ("pilot", "full")
    embedder: Optional[DenseEmbedder] = None
    q_embs_all: Optional[np.ndarray] = None
    x_dense_probe = np.zeros((n_total, 8), dtype=np.float64)
    dense_top50_all: List[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(n_total)]
    domain_passage_embs: Dict[str, np.ndarray] = {}

    if use_dense:
        (
            embedder,
            q_embs_all,
            x_dense_probe,
            dense_top50_all,
            domain_passage_embs,
        ) = load_or_compute_dense_artifacts(
            queries=queries,
            domains_all=domains_all,
            domain_indexes=domain_indexes,
            sparse_top50_all=sparse_top50_all,
            embedder_name=cfg.embedder,
            out_dir=cfg.out_dir,
        )

    # Stage 1c: Train all routers strictly on Train+Val and evaluate once on Lockbox-Test
    router_out = train_and_evaluate_routers(
        queries=queries,
        y_all=y_all,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        x_sparse_probe=x_sparse_probe,
        x_macro=x_macro,
        x_surface=x_surface,
        use_dense=use_dense,
        q_embs_all=q_embs_all,
        x_dense_probe=x_dense_probe,
        seed=cfg.seed,
    )

    y_te = y_all[test_idx]
    d_te = domains_all[test_idx]
    router_table = {}
    for name, yp in router_out["router_preds_test"].items():
        metrics = compute_router_metrics(y_te, yp, d_te)
        metrics["track"] = router_out["router_tracks"][name]
        router_table[name] = metrics

    print_router_table(router_table)

    if cfg.mode == "router_only":
        out_json = os.path.join(cfg.out_dir, "router_lockbox_results.json")
        payload = {
            "mode": cfg.mode,
            "split_sizes": {
                "train": int(len(train_idx)),
                "val": int(len(val_idx)),
                "lockbox_test": int(len(test_idx)),
            },
            "tuned_alphas": router_out["tuned_alphas"],
            "sparse_probe_ms_per_query": round(sparse_probe_ms, 3),
            "lockbox_router_table": router_table,
            "top_15_features_by_gain": router_out["top_15_features_by_gain"],
            "runtime_sec": round(time.perf_counter() - t0, 2),
        }
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        export_latex_table(
            router_table, None, os.path.join(cfg.out_dir, "paper_main_table.tex")
        )
        print(f"\nSaved Lockbox router results to {out_json}")
        return payload

    # Stage 2: GPU End-to-End RAG Execution (pilot: 200 or full: 1,546 Lockbox queries)
    if cfg.mode == "pilot":
        eval_global_idx = sample_pilot_from_lockbox(
            test_idx, y_all, domains_all, per_domain=50, seed=cfg.seed
        )
    else:
        eval_global_idx = test_idx

    test_pos_map = {int(gi): pos for pos, gi in enumerate(test_idx)}
    eval_in_test_pos = np.array(
        [test_pos_map[int(gi)] for gi in eval_global_idx], dtype=np.int64
    )
    eval_q = [queries[i] for i in eval_global_idx]
    eval_gold = [answers[i] for i in eval_global_idx]
    eval_y = y_all[eval_global_idx]
    eval_d = domains_all[eval_global_idx]

    # Free GPU VRAM from BGE-M3 before initializing vLLM.
    if embedder is None:
        embedder = DenseEmbedder(cfg.embedder, force_cpu=True)
    else:
        embedder.to_cpu()

    llm = LLMGenerator(
        model_name=cfg.llm,
        use_vllm=not cfg.no_vllm,
        gpu_memory_utilization=cfg.gpu_mem_util,
        max_model_len=cfg.max_model_len,
    )

    paradigm_outputs, gen_timings = run_all_paradigms(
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
    )

    # Free LLM VRAM and move BGE-M3 back to GPU for answer similarity scoring.
    del llm
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        embedder.to_gpu()
    except Exception:
        embedder.to_cpu()

    f1_mat, rec_mat, sim_mat, tok_mat, paradigm_by_type_f1 = score_paradigm_generations(
        paradigm_outputs=paradigm_outputs,
        eval_gold=eval_gold,
        eval_y=eval_y,
        embedder=embedder,
    )

    n_eval = len(eval_global_idx)
    print_paradigm_type_f1(paradigm_by_type_f1, n_eval)

    e2e_rows, pareto_curve = compute_utility_and_pareto(
        eval_global_idx=eval_global_idx,
        eval_in_test_pos=eval_in_test_pos,
        eval_y=eval_y,
        router_preds_test=router_out["router_preds_test"],
        xb_te=router_out["Xb_te"],
        xcarp_te=router_out["Xcarp_te"],
        q_embs_all=q_embs_all,
        use_dense=use_dense,
        f1_mat=f1_mat,
        rec_mat=rec_mat,
        sim_mat=sim_mat,
        tok_mat=tok_mat,
        seed=cfg.seed,
    )

    print_e2e_and_pareto(cfg.mode, n_eval, cfg.llm, e2e_rows, pareto_curve)

    out_name = "e2e_pilot_200.json" if cfg.mode == "pilot" else "e2e_full_lockbox.json"
    out_json = os.path.join(cfg.out_dir, out_name)
    llm_tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", cfg.llm.split("/")[-1])
    out_json_tagged = os.path.join(cfg.out_dir, f"{cfg.mode}_{llm_tag}.json")
    raw_gens_path = os.path.join(cfg.out_dir, f"raw_gens_{cfg.mode}_{llm_tag}.json")

    save_raw_generations(
        out_path=raw_gens_path,
        eval_global_idx=eval_global_idx,
        eval_d=eval_d,
        eval_y=eval_y,
        eval_q=eval_q,
        eval_gold=eval_gold,
        paradigm_outputs=paradigm_outputs,
        f1_mat=f1_mat,
        rec_mat=rec_mat,
        sim_mat=sim_mat,
    )

    payload = {
        "mode": cfg.mode,
        "embedder": cfg.embedder,
        "llm": cfg.llm,
        "n_eval_queries": int(n_eval),
        "split_sizes": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "lockbox_test": int(len(test_idx)),
        },
        "lockbox_router_table": router_table,
        "paradigm_by_type_f1": paradigm_by_type_f1,
        "e2e_results": e2e_rows,
        "pareto_curve": pareto_curve,
        "paradigm_gen_sec": gen_timings,
        "top_15_features_by_gain": router_out["top_15_features_by_gain"],
        "raw_generations_file": raw_gens_path,
        "total_wall_sec": round(time.perf_counter() - t0, 2),
    }
    for path in (out_json, out_json_tagged):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    tex_path = os.path.join(cfg.out_dir, f"paper_table_{cfg.mode}_{llm_tag}.tex")
    export_latex_table(router_table, e2e_rows, tex_path)
    print(
        f"Saved results to {out_json}, {out_json_tagged}, {raw_gens_path}, and LaTeX table {tex_path}"
    )
    return payload
