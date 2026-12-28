"""Unified command-line interface for CARP-RAG reproduction, figures, profiling, and controlled protocols.

Subcommands:
  python -m carp_rag reproduce    # Reproduce paper tables, ledgers, worked example, and 4 figures
  python -m carp_rag figures      # Regenerate all 4 PDF/PNG figures from outputs/paper_results.json
  python -m carp_rag profile      # (GPU) Generate raw_gens_<llm>.json.gz via vLLM + BGE-M3
  python -m carp_rag dense-track  # (GPU) Optional 71-D BGE-M3 dense-enhanced track (Appendix C)
  python -m carp_rag controlled   # Run E4 (uniform format), E5-A (counterfactual), or E6 (live serving)
"""

import argparse
import json
import os
import time
import warnings
from typing import Dict, List, Optional

import numpy as np

from carp_rag.config import BACKBONE_SPECS, DEPTH_SWEEP_KS, DOMAINS, PROJECT_ROOT, TARGET_SAVINGS
from carp_rag.data import (
    audit_query_duplicates,
    ensure_data_downloaded,
    load_all_queries,
    make_stratified_split,
    resolve_output_file,
    sample_stratified_subset,
)
from carp_rag.evaluation import (
    benchmark_cpu_routing_latency,
    export_paper_tables_markdown,
    generate_all_figures,
    run_e4_uniform_format,
    run_e5a_gpu_generation,
    run_e5a_probe_diagnostic_cpu,
    run_e6_live_serving_benchmark,
)
from carp_rag.features import (
    build_corpus_probe_index,
    extract_probe_at_k,
    extract_surface_features,
    fit_lexical_bundle,
    precompute_top50_candidates,
)
from carp_rag.routers import (
    CANONICAL_BLOCKS,
    run_dense_71d_track,
    run_stage1_suite,
    run_stage2_suite,
)


def _compute_offline_latency_ratios(stage2_results: Dict, cpu_latency: Dict) -> Dict:
    """Compute Section 5.4 offline estimated latency ratios over Always-m3."""
    k3_lat = cpu_latency["by_k"]["3"]
    cpu_onl = float(k3_lat["stage2_6head_e2e_online_ms"])
    cpu_bat = float(k3_lat["stage2_6head_e2e_batched_ms"])
    out: Dict = {}
    for llm_key in ("qwen35_9b", "gemma4_12b"):
        if llm_key not in stage2_results:
            continue
        t2 = stage2_results[llm_key]["table2_profiling"]
        ms = {p: float(t2[p]["batch_amortized_timer_ms"]) for p in ("m1", "m2", "m3")}
        per_tau: Dict = {}
        for tau in TARGET_SAVINGS:
            tau_key = f"tau_{int(tau)}"
            row = stage2_results[llm_key]["equal_budget_nested_calibration"][tau_key]["carp_k3_60d"]
            dp = row["dispatch_pct"]
            gen_weighted = (
                (float(dp["m1"]) / 100.0) * ms["m1"]
                + (float(dp["m2"]) / 100.0) * ms["m2"]
                + (float(dp["m3"]) / 100.0) * ms["m3"]
            )
            onl_ms = gen_weighted + cpu_onl
            bat_ms = gen_weighted + cpu_bat
            per_tau[tau_key] = {
                "weighted_gen_ms": round(gen_weighted, 2),
                "online_total_ms": round(onl_ms, 2),
                "online_ratio_vs_m3": round(ms["m3"] / max(1e-6, onl_ms), 2),
                "batched_total_ms": round(bat_ms, 2),
                "batched_ratio_vs_m3": round(ms["m3"] / max(1e-6, bat_ms), 2),
            }
        out[llm_key] = {
            "always_m3_ms": ms["m3"],
            "stage2_cpu_online_ms": cpu_onl,
            "stage2_cpu_batched_ms": cpu_bat,
            "by_tau": per_tau,
        }
    return out


def run_reproduce(
    data_dir: str,
    out_dir: str,
    seed: int = 2026,
    skip_figures: bool = False,
    stage1_only: bool = False,
) -> Dict:
    """Reproduce paper tables, ledgers, worked example, and figures.

    When ``stage1_only=True``, runs E0 + full Stage I + Stage-I CPU latency + E5-A CPU
    without requiring GPU-generated ``raw_gens_*.json.gz`` files.
    """
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)

    if not stage1_only:
        missing = []
        for _, llm_display, raw_fn, _ in BACKBONE_SPECS:
            resolved = resolve_output_file(out_dir, raw_fn)
            if not os.path.exists(resolved):
                missing.append((llm_display, raw_fn))
        if missing:
            missing_str = ", ".join(f"{fn} ({disp})" for disp, fn in missing)
            raise FileNotFoundError(
                f"Missing GPU workflow profiling logs in {out_dir}: {missing_str}.\n"
                "Generate them from scratch on a CUDA GPU first:\n"
                "  python -m carp_rag profile --llm Qwen/Qwen3.5-9B\n"
                "  python -m carp_rag profile --llm google/gemma-4-12b-it\n"
                "Or run all CPU + GPU steps in order via notebooks/reproduce_all.ipynb.\n"
                "For CPU-only Stage-I + E0 + E5-A verification without GPU logs, pass --stage1-only."
            )

    print("=" * 72)
    if stage1_only:
        print("CARP-RAG Stage-I CPU Reproduction (E0, Table 1, Appendices B/D, E5-A CPU)")
    else:
        print("CARP-RAG End-to-End Reproduction (Tables 1-4, Appendices A-E, Figures 1-4)")
    print("=" * 72)

    # 1. Dataset, stratified split, and E0 duplicate audit
    ensure_data_downloaded(data_dir)
    queries, _, y_all, domains_all = load_all_queries(data_dir)
    n_total = len(queries)
    train_idx, val_idx, test_idx = make_stratified_split(y_all, domains_all, seed=seed)
    tr_q = [queries[i] for i in train_idx]
    y_tr, y_te = y_all[train_idx], y_all[test_idx]
    d_te = domains_all[test_idx]

    duplicate_audit, dedup_te_mask = audit_query_duplicates(queries, train_idx, val_idx, test_idx)
    print(
        f"[1/6] E0 audit: {duplicate_audit['total_queries']} queries, "
        f"{duplicate_audit['total_duplicate_entries']} duplicates, "
        f"{duplicate_audit['test_queries_with_any_train_or_val_overlap']} test overlaps "
        f"(dedup N={duplicate_audit['dedup_test_size']}).",
        flush=True,
    )

    # 2. Build 4-domain float32 CSR indices, 9-D macro topology, and 41-D probes for 7 K values
    print("[2/6] Building 4-domain float32 CSR indices and 7-point probe sweep...", flush=True)
    domain_indices: Dict[str, Dict] = {}
    x_macro_all = np.zeros((n_total, 9), dtype=np.float64)
    dom_onehot_all = np.zeros((n_total, len(DOMAINS)), dtype=np.float64)
    x_surface = extract_surface_features(queries)
    precomputed_cands: Dict[str, tuple] = {}
    domain_positions: Dict[str, np.ndarray] = {}

    for di, dom in enumerate(DOMAINS):
        idx_obj = build_corpus_probe_index(data_dir, dom)
        domain_indices[dom] = idx_obj
        mask = domains_all == dom
        x_macro_all[mask] = idx_obj["corpus_macro"]
        dom_onehot_all[mask, di] = 1.0
        pos = np.where(mask)[0]
        domain_positions[dom] = pos
        precomputed_cands[dom] = precompute_top50_candidates([queries[i] for i in pos], idx_obj)

    probe_by_k: Dict[int, np.ndarray] = {}
    for top_k in DEPTH_SWEEP_KS:
        xp_k = np.zeros((n_total, 41), dtype=np.float64)
        for dom in DOMAINS:
            pos = domain_positions[dom]
            c50_i, c50_s, nnz_c = precomputed_cands[dom]
            xp_k[pos] = extract_probe_at_k(
                [queries[i] for i in pos], domain_indices[dom], c50_i, c50_s, nnz_c, top_k=top_k
            )
        probe_by_k[top_k] = xp_k

    # 3. Stage I: Classification, ablations, 5-learner invariance, McNemar, Holm, label eff, LODO
    print("[3/6] Running Stage-I suite (7-K sweep, ablations, 5 learners, label eff, LODO)...", flush=True)
    stage1_results, stage1_artifacts = run_stage1_suite(
        queries=queries,
        y_all=y_all,
        domains_all=domains_all,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        dedup_te_mask=dedup_te_mask,
        probe_by_k=probe_by_k,
        x_surface=x_surface,
        x_macro_all=x_macro_all,
        seed=seed,
    )

    # 4. Optional Stage II (skipped if --stage1-only)
    s2_bundle = None
    if stage1_only:
        print("[4/6] Skipping Stage-II suite (--stage1-only).", flush=True)
    else:
        print("[4/6] Running Stage-II suite (E1-E3, nested calibration, 9-head gamma, LODO, transfer)...", flush=True)
        s2_bundle = run_stage2_suite(
            out_dir=out_dir,
            test_idx=test_idx,
            y_te=y_te,
            d_te=d_te,
            dedup_te_mask=dedup_te_mask,
            probe_by_k=probe_by_k,
            x_surface=x_surface,
            x_macro_all=x_macro_all,
            dom_onehot_all=dom_onehot_all,
            stage1_artifacts=stage1_artifacts,
            seed=seed,
        )

    # 5. Decomposed CPU latency & CSR memory footprint
    print("[5/6] Measuring decomposed CPU latency (online batch=1 & batched=64) and CSR memory...", flush=True)
    pilot_idx = sample_stratified_subset(test_idx, y_all, domains_all, per_domain=50, seed=seed)
    domain_pilot_queries = {dom: [queries[i] for i in pilot_idx if domains_all[i] == dom] for dom in DOMAINS}
    domain_test_queries = {dom: [queries[i] for i in test_idx if domains_all[i] == dom] for dom in DOMAINS}
    lex_bundle = fit_lexical_bundle(tr_q, y_tr, seed=seed)
    sample_stage2_models, sample_stage2_scaler = (
        s2_bundle["timing_models"] if s2_bundle is not None else (None, None)
    )
    cpu_latency = benchmark_cpu_routing_latency(
        domain_pilot_queries=domain_pilot_queries,
        n_pilot=len(pilot_idx),
        domain_test_queries=domain_test_queries,
        n_test=len(test_idx),
        domain_indices=domain_indices,
        lex_bundle=lex_bundle,
        stage1_clf=stage1_artifacts["stage1_clf_k3"],
        stage2_regressors=sample_stage2_models,
        stage2_scaler=sample_stage2_scaler,
        top_k_list=(1, 3, 25),
    )

    # 6. E5-A CPU Counterfactual Evidence-Shift Diagnostic
    print("[6/6] Running E5-A counterfactual evidence-shift diagnostic (100 MuSiQue queries)...", flush=True)
    e5a_cpu_diag = run_e5a_probe_diagnostic_cpu(
        data_dir=data_dir, max_cases=100, corpus_size=200, top_k=3, seed=seed
    )

    total_elapsed = round(time.perf_counter() - t0, 1)
    if stage1_only:
        results = {
            "metadata": {
                "command": "python -m carp_rag reproduce --stage1-only",
                "seed": seed,
                "stage1_only": True,
                "canonical_feature_order": list(CANONICAL_BLOCKS),
                "total_elapsed_sec": total_elapsed,
            },
            "e0_duplicate_audit": duplicate_audit,
            "stage1": stage1_results,
            "cpu_latency_breakdown": cpu_latency,
            "e5a_cpu_counterfactual_diagnostic": e5a_cpu_diag,
        }
        s1_path = os.path.join(out_dir, "stage1_results.json")
        s1_md = os.path.join(out_dir, "stage1_tables.md")
        with open(s1_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        export_paper_tables_markdown(results, s1_md)
        k3_row = [r for r in results["stage1"]["depth_sweep_7k"] if r["k"] == 3][0]
        print("-" * 72)
        print(f"Stage-I reproduced in {total_elapsed:.1f}s:")
        print(f"  Stage I (K=3, 60-D): Acc={k3_row['acc_pct']:.2f}% ({k3_row['n_correct']}/1546), Mac-F1={k3_row['macro_f1']:.4f}, Under={k3_row['under_routing_pct']:.2f}%")
        print(f"  Written: {s1_path}, {s1_md}")
        print("=" * 72)
        return results

    offline_latency = _compute_offline_latency_ratios(s2_bundle["stage2"], cpu_latency)
    results = {
        "metadata": {
            "command": "python -m carp_rag reproduce",
            "seed": seed,
            "canonical_feature_order": list(CANONICAL_BLOCKS),
            "unified_utility_formula": (
                "m* = argmax_m [q_hat_{im} - eta * W_hat_{im}^{(gamma)} / D_gamma], "
                "q in [0,1], D_gamma = mean_{train} W_{i3}^{(gamma)}"
            ),
            "total_elapsed_sec": total_elapsed,
        },
        "e0_duplicate_audit": duplicate_audit,
        "stage1": stage1_results,
        "stage2": s2_bundle["stage2"],
        "cross_backbone_transfer": s2_bundle["cross_backbone_transfer"],
        "cpu_latency_breakdown": cpu_latency,
        "offline_estimated_latency_ratios": offline_latency,
        "e5a_cpu_counterfactual_diagnostic": e5a_cpu_diag,
        "qualitative_cases": s2_bundle["qualitative_cases"],
        "separate_71d_gpu_track_provenance": s2_bundle["separate_71d_gpu_track_provenance"],
    }

    # Traceability ledger linking paper headline numbers directly to JSON keys
    q_t50 = results["stage2"]["qwen35_9b"]["equal_budget_nested_calibration"]["tau_50"]
    g_t50 = results["stage2"]["gemma4_12b"]["equal_budget_nested_calibration"]["tau_50"]
    depth_rows = results["stage1"]["depth_sweep_7k"]
    s1_abls = results["stage1"]["canonical_ablations"]
    ledger = {
        "description": "Single-source traceability ledger mapping headline paper metrics to outputs/paper_results.json.",
        "canonical_results_file": "outputs/paper_results.json",
        "entries": [
            {
                "metric_id": "stage1_k3_acc",
                "value": [r for r in depth_rows if r["k"] == 3][0]["acc_pct"],
                "n_samples": 1546,
                "config": "Zero-GPU 60-D, K=3, canonical order, LightGBM+alpha blend",
                "dedup_n1515_value": [r for r in s1_abls["K3"] if "Full Zero-GPU" in r["name"]][0]["dedup_acc_pct"],
                "source_key": "stage1.depth_sweep_7k[k=3].acc_pct",
            },
            {
                "metric_id": "stage1_k25_acc",
                "value": [r for r in depth_rows if r["k"] == 25][0]["acc_pct"],
                "n_samples": 1546,
                "config": "Zero-GPU 60-D, K=25, canonical order, LightGBM+alpha blend",
                "dedup_n1515_value": [r for r in s1_abls["K25"] if "Full Zero-GPU" in r["name"]][0]["dedup_acc_pct"],
                "source_key": "stage1.depth_sweep_7k[k=25].acc_pct",
            },
            {
                "metric_id": "stage1_cpu_probe_k3_online_ms",
                "value": cpu_latency["by_k"]["3"]["probe_41d_online_ms"],
                "e2e_stage1_online_ms": cpu_latency["by_k"]["3"]["stage1_e2e_online_ms"],
                "e2e_stage2_online_ms": cpu_latency["by_k"]["3"]["stage2_6head_e2e_online_ms"],
                "csr_mib": cpu_latency["csr_memory"]["total_csr_mib"],
                "source_key": "cpu_latency_breakdown.by_k.3",
            },
            {
                "metric_id": "qwen_tau50_carp_k3_vs_fair_lex",
                "carp_f1": q_t50["carp_k3_60d"]["answer_f1"],
                "carp_save_pct": q_t50["carp_k3_60d"]["realized_savings_pct"],
                "fair_lex_f1": q_t50["fair_lex_surf_10d"]["answer_f1"],
                "fair_lex_save_pct": q_t50["fair_lex_surf_10d"]["realized_savings_pct"],
                "delta_vs_fair_lex": q_t50["carp_k3_60d"]["vs_fair_lex"],
                "source_key": "stage2.qwen35_9b.equal_budget_nested_calibration.tau_50.carp_k3_60d",
            },
            {
                "metric_id": "gemma_tau50_carp_k3_vs_fair_lex",
                "carp_f1": g_t50["carp_k3_60d"]["answer_f1"],
                "carp_save_pct": g_t50["carp_k3_60d"]["realized_savings_pct"],
                "fair_lex_f1": g_t50["fair_lex_surf_10d"]["answer_f1"],
                "fair_lex_save_pct": g_t50["fair_lex_surf_10d"]["realized_savings_pct"],
                "delta_vs_fair_lex": g_t50["carp_k3_60d"]["vs_fair_lex"],
                "source_key": "stage2.gemma4_12b.equal_budget_nested_calibration.tau_50.carp_k3_60d",
            },
        ],
    }

    results_path = os.path.join(out_dir, "paper_results.json")
    tables_path = os.path.join(out_dir, "paper_tables.md")
    ledger_path = os.path.join(out_dir, "traceability_ledger.json")
    worked_path = os.path.join(out_dir, "worked_numerical_example.json")
    e6_path = os.path.join(out_dir, "e6_policy_decisions.json")

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(ledger_path, "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    if s2_bundle["worked_example"] is not None:
        with open(worked_path, "w", encoding="utf-8") as f:
            json.dump(s2_bundle["worked_example"], f, indent=2)
    with open(e6_path, "w", encoding="utf-8") as f:
        json.dump(s2_bundle["e6_policy_export"], f, indent=2)
    export_paper_tables_markdown(results, tables_path)

    fig_files: List[str] = []
    if not skip_figures:
        fig_dir = os.path.join(out_dir, "figures")
        fig_files = generate_all_figures(results_path, fig_dir)

    k3_row = [r for r in depth_rows if r["k"] == 3][0]
    print("-" * 72)
    print(f"Reproduced in {total_elapsed:.1f}s:")
    print(f"  Stage I (K=3, 60-D): Acc={k3_row['acc_pct']:.2f}% ({k3_row['n_correct']}/1546), Mac-F1={k3_row['macro_f1']:.4f}, Under={k3_row['under_routing_pct']:.2f}%")
    print(f"  Stage II Qwen (tau=50%): CARP K=3 F1={q_t50['carp_k3_60d']['answer_f1']:.2f} (Save {q_t50['carp_k3_60d']['realized_savings_pct']:.2f}%) vs Fair Lex {q_t50['fair_lex_surf_10d']['answer_f1']:.2f} vs Legacy {q_t50['legacy_tfidf_ridge']['answer_f1']:.2f}")
    print(f"  Stage II Gemma (tau=50%): CARP K=3 F1={g_t50['carp_k3_60d']['answer_f1']:.2f} (Save {g_t50['carp_k3_60d']['realized_savings_pct']:.2f}%) vs Fair Lex {g_t50['fair_lex_surf_10d']['answer_f1']:.2f} vs Legacy {g_t50['legacy_tfidf_ridge']['answer_f1']:.2f}")
    print(f"  Written: {results_path}, {tables_path}, {ledger_path}, {worked_path}, {e6_path}")
    if fig_files:
        print(f"  Figures: {len(fig_files)} files in {os.path.join(out_dir, 'figures')}")
    print("=" * 72)
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m carp_rag",
        description="CARP-RAG: Corpus-Aware Pre-Retrieval Probing & Decoupled Utility Routing",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. reproduce
    p_rep = sub.add_parser(
        "reproduce",
        help="Reproduce paper tables, ledgers, worked example, and 4 figures (or Stage I only with --stage1-only)",
    )
    p_rep.add_argument("--data-dir", default=os.path.join(PROJECT_ROOT, "data"))
    p_rep.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "outputs"))
    p_rep.add_argument("--seed", type=int, default=2026)
    p_rep.add_argument("--skip-figures", action="store_true", help="Skip PDF/PNG figure generation")
    p_rep.add_argument(
        "--stage1-only",
        action="store_true",
        help="Run CPU-only E0 + Stage I + Stage-I latency + E5-A CPU without GPU profiling logs",
    )

    # 2. figures
    p_fig = sub.add_parser(
        "figures",
        help="Regenerate all 4 publication PDF/PNG figures from outputs/paper_results.json",
    )
    p_fig.add_argument("--results", default=os.path.join(PROJECT_ROOT, "outputs", "paper_results.json"))
    p_fig.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "outputs", "figures"))

    # 3. profile (GPU)
    p_prof = sub.add_parser(
        "profile",
        help="(GPU) Generate raw_gens_<llm>.json.gz via vLLM + BGE-M3 over the 1,546 test queries",
    )
    p_prof.add_argument("--data-dir", default=os.path.join(PROJECT_ROOT, "data"))
    p_prof.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "outputs"))
    p_prof.add_argument("--embedder", default="BAAI/bge-m3")
    p_prof.add_argument("--llm", default="Qwen/Qwen3.5-9B")
    p_prof.add_argument("--no-vllm", action="store_true")
    p_prof.add_argument("--gpu-mem-util", type=float, default=0.93)
    p_prof.add_argument("--max-model-len", type=int, default=6144)
    p_prof.add_argument("--m1-retrieval", choices=["dense", "rrf"], default="dense")
    p_prof.add_argument("--subset-size", type=int, default=0)
    p_prof.add_argument("--seed", type=int, default=2026)

    # 4. dense-track (GPU optional Appendix C 71-D track)
    p_dense = sub.add_parser(
        "dense-track",
        help="(GPU) Reproduce optional separate 71-D BGE-M3 dense-enhanced track (Table 1 footnote & Appendix C)",
    )
    p_dense.add_argument("--data-dir", default=os.path.join(PROJECT_ROOT, "data"))
    p_dense.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "outputs"))
    p_dense.add_argument("--embedder", default="BAAI/bge-m3")
    p_dense.add_argument("--llm", default="Qwen/Qwen3.5-9B")
    p_dense.add_argument("--seed", type=int, default=2026)

    # 5. controlled (E4, E5-A CPU/GPU, E6)
    p_ctrl = sub.add_parser(
        "controlled",
        help="Run controlled experiment protocols: e4 (GPU), e5a_cpu (CPU), e5a_gpu (GPU), e6 (GPU)",
    )
    p_ctrl.add_argument("--experiment", choices=["e4", "e5a_cpu", "e5a_gpu", "e6"], required=True)
    p_ctrl.add_argument("--data-dir", default=os.path.join(PROJECT_ROOT, "data"))
    p_ctrl.add_argument("--out-dir", default=os.path.join(PROJECT_ROOT, "outputs"))
    p_ctrl.add_argument("--embedder", default="BAAI/bge-m3")
    p_ctrl.add_argument("--llm", default="Qwen/Qwen3.5-9B")
    p_ctrl.add_argument("--gpu-mem-util", type=float, default=0.93)
    p_ctrl.add_argument("--max-model-len", type=int, default=4096)
    p_ctrl.add_argument("--m1-retrieval", choices=["dense", "rrf"], default="dense")
    p_ctrl.add_argument("--subset-size", type=int, default=0)
    p_ctrl.add_argument("--max-cases", type=int, default=100)
    p_ctrl.add_argument("--corpus-size", type=int, default=200)
    p_ctrl.add_argument(
        "--policy-decisions",
        default=os.path.join(PROJECT_ROOT, "outputs", "e6_policy_decisions.json"),
    )
    p_ctrl.add_argument("--backbone-key", choices=["qwen35_9b", "gemma4_12b"], default="qwen35_9b")
    p_ctrl.add_argument("--seed", type=int, default=2026)

    return parser


def main(argv: Optional[List[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "reproduce":
        run_reproduce(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            seed=args.seed,
            skip_figures=args.skip_figures,
            stage1_only=args.stage1_only,
        )
    elif args.command == "figures":
        written = generate_all_figures(args.results, args.out_dir)
        print(f"Generated {len(written)} figure files in {args.out_dir}.")
    elif args.command == "profile":
        from carp_rag.paradigms.executor import profile_backbone

        profile_backbone(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            embedder_name=args.embedder,
            llm_name=args.llm,
            use_vllm=not args.no_vllm,
            gpu_mem_util=args.gpu_mem_util,
            max_model_len=args.max_model_len,
            m1_retrieval=args.m1_retrieval,
            subset_size=args.subset_size,
            seed=args.seed,
        )
    elif args.command == "dense-track":
        run_dense_71d_track(
            data_dir=args.data_dir,
            out_dir=args.out_dir,
            embedder_name=args.embedder,
            llm_name=args.llm,
            seed=args.seed,
        )
    elif args.command == "controlled":
        ensure_data_downloaded(args.data_dir)
        if args.experiment == "e5a_cpu":
            res = run_e5a_probe_diagnostic_cpu(
                data_dir=args.data_dir,
                max_cases=args.max_cases,
                corpus_size=args.corpus_size,
                seed=args.seed,
            )
            os.makedirs(args.out_dir, exist_ok=True)
            out_fp = os.path.join(args.out_dir, "e5a_cpu_diagnostic.json")
            with open(out_fp, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
            print(f"Saved E5-A CPU counterfactual diagnostic -> {out_fp}")
        elif args.experiment == "e4":
            run_e4_uniform_format(
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                embedder_name=args.embedder,
                llm_name=args.llm,
                m1_retrieval=args.m1_retrieval,
                subset_size=args.subset_size or None,
                gpu_mem_util=args.gpu_mem_util,
                max_model_len=args.max_model_len,
                seed=args.seed,
            )
        elif args.experiment == "e5a_gpu":
            run_e5a_gpu_generation(
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                embedder_name=args.embedder,
                llm_name=args.llm,
                max_cases=args.max_cases,
                corpus_size=args.corpus_size,
                gpu_mem_util=args.gpu_mem_util,
                max_model_len=args.max_model_len,
                seed=args.seed,
            )
        elif args.experiment == "e6":
            run_e6_live_serving_benchmark(
                data_dir=args.data_dir,
                out_dir=args.out_dir,
                embedder_name=args.embedder,
                llm_name=args.llm,
                policy_decisions_json=args.policy_decisions,
                backbone_key=args.backbone_key,
                gpu_mem_util=args.gpu_mem_util,
                max_model_len=args.max_model_len,
                seed=args.seed,
            )
