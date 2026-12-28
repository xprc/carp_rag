"""Export human-readable Markdown tables matching Paper Tables 1-4 and Appendices A-E."""

from pathlib import Path
from typing import Dict, List


def export_paper_tables_markdown(results: Dict, out_path: str) -> str:
    """Format all key results from ``paper_results.json`` into ``outputs/paper_tables.md``."""
    lines: List[str] = [
        "# CARP-RAG Reproduced Paper Tables",
        "",
        f"Generated automatically by `python -m carp_rag reproduce` (seed={results['metadata']['seed']}, "
        f"elapsed={results['metadata']['total_elapsed_sec']}s).",
        "",
    ]

    # E0 Audit
    e0 = results["e0_duplicate_audit"]
    lines.extend([
        "## E0. Dataset Duplicate & Split Audit",
        "",
        f"- Total queries: **{e0['total_queries']}** | Unique normalized: **{e0['unique_normalized_queries']}** | Duplicates: **{e0['total_duplicate_entries']}**",
        f"- Test overlap with Train: **{e0['train_test_overlap_count']}** | with Val: **{e0['val_test_overlap_count']}** | Any Train/Val overlap: **{e0['test_queries_with_any_train_or_val_overlap']}** | Dedup test size: **{e0['dedup_test_size']}**",
        "",
    ])

    # Table 1: Stage I
    s1 = results["stage1"]
    svm = s1["svm_baseline"]
    k3_abl = s1["canonical_ablations"]["K3"]
    k25_abl = s1["canonical_ablations"]["K25"]
    lines.extend([
        "## Table 1. Stage-I Query-Type Classification (N=1,546, Zero-GPU 60-D)",
        "",
        "| Method / Ablation | Dim | Acc (%) | Dedup (%) | Mac-F1 | Wiki | Lit | Legal | Med | Under (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| TF-IDF + RBF-SVM (Query-Only) | 3,000 | {svm['acc_pct']:.2f} | {svm['dedup_acc_pct']:.2f} | {svm['macro_f1']:.4f} | "
        f"{svm['domain_macro_f1']['Wiki']:.4f} | {svm['domain_macro_f1']['Lit']:.4f} | {svm['domain_macro_f1']['Legal']:.4f} | {svm['domain_macro_f1']['Med']:.4f} | {svm['under_routing_pct']:.2f} |",
    ])
    for r in k3_abl:
        d = r["domain_macro_f1"]
        lines.append(
            f"| [K=3] {r['name']} | {r['dim']} | {r['acc_pct']:.2f} | {r['dedup_acc_pct']:.2f} | {r['macro_f1']:.4f} | "
            f"{d['Wiki']:.4f} | {d['Lit']:.4f} | {d['Legal']:.4f} | {d['Med']:.4f} | {r['under_routing_pct']:.2f} |"
        )
    full25 = [r for r in k25_abl if "Full Zero-GPU" in r["name"]][0]
    d25 = full25["domain_macro_f1"]
    lines.append(
        f"| [K=25] {full25['name']} | {full25['dim']} | {full25['acc_pct']:.2f} | {full25['dedup_acc_pct']:.2f} | {full25['macro_f1']:.4f} | "
        f"{d25['Wiki']:.4f} | {d25['Lit']:.4f} | {d25['Legal']:.4f} | {d25['Med']:.4f} | {full25['under_routing_pct']:.2f} |"
    )

    mc = s1["mcnemar_exact"]
    lines.extend([
        "",
        f"- Exact McNemar `K=3 vs SVM`: **{mc['K3_vs_SVM']['a_only_correct']}:{mc['K3_vs_SVM']['b_only_correct']}** ($p={mc['K3_vs_SVM']['mcnemar_p']:.2e}$)",
        f"- Exact McNemar `K=3 vs Macro19`: **{mc['K3_vs_Macro19']['a_only_correct']}:{mc['K3_vs_Macro19']['b_only_correct']}** ($p={mc['K3_vs_Macro19']['mcnemar_p']:.2e}$)",
        f"- Exact McNemar `K=3 vs K=25`: **{mc['K3_vs_K25']['a_only_correct']}:{mc['K3_vs_K25']['b_only_correct']}** ($p={mc['K3_vs_K25']['mcnemar_p']:.3f}$)",
        "",
        "### Stage-I 5-Learner Family Invariance (60-D, K=25)",
        "",
        "| Classifier | Val Mac-F1 | Test Acc (%) | Test Mac-F1 | Under (%) |",
        "|---|---:|---:|---:|---:|",
    ])
    for r in s1["learner_invariance_k25"]:
        lines.append(
            f"| {r['name']} | {r['val_macro_f1']:.4f} | {r['acc_pct']:.2f} | {r['macro_f1']:.4f} | {r['under_routing_pct']:.2f} |"
        )

    # Stage-II sections (present on full reproduce; omitted on --stage1-only)
    if "stage2" in results:
        lines.extend(["", "## Table 2. Workflow Profiling & 5-Way Ex-Post Oracle Breakdown", ""])
        for llm_k, title in (("qwen35_9b", "Qwen3.5-9B"), ("gemma4_12b", "Gemma-4-12B-it")):
            s2 = results["stage2"][llm_k]
            t2 = s2["table2_profiling"]
            orb = s2["oracle_tie_breakdown"]
            lines.extend([
                f"### {title} (Gold words mean/med: {s2['gold_word_len_mean']}/{s2['gold_word_len_median']})",
                "",
                "| Pipeline | Tok/q (In/Out) | Words (Med) | F1 | EM | Recall | Loc F1 | Hop F1 | Syn F1 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for pid in ("m1", "m2", "m3"):
                r = t2[pid]
                lines.append(
                    f"| {pid} | {r['mean_tokens']:.1f} ({r['mean_prefill_tokens']:.1f}/{r['mean_decode_tokens']:.1f}) | "
                    f"{r['mean_pred_words']:.1f} ({r['median_pred_words']:.1f}) | {r['overall_f1']:.2f} | {r['overall_em']:.2f} | "
                    f"{r['overall_ans_recall']:.2f} | {r['f1_by_class']['single_hop']:.2f} | {r['f1_by_class']['multi_hop']:.2f} | {r['f1_by_class']['summary']:.2f} |"
                )
            ov = orb["overall"]
            os_ = orb["oracle_summary"]
            lines.append(
                f"- 5-Way Oracle (overall): Strict m1={ov['strict_m1_pct']}%, Strict m2={ov['strict_m2_pct']}%, "
                f"Strict m3={ov['strict_m3_pct']}%, Pos.Tie={ov['pos_ties_pct']}%, All-Zero={ov['all_zero_pct']}% | "
                f"Gold-Type F1={os_['gold_type_fixed_mapping_f1']:.2f}, Instance Oracle F1={os_['instance_oracle_f1']:.2f}"
            )
            lines.append("")

        # Table 3: Stage-II Equal-Budget Calibration (tau=50%)
        lines.extend([
            "## Table 3. Stage-II Equal-Budget Nested Calibration (tau=50%, 5-Fold OOF, Unified D1)",
            "",
        ])
        ordered_methods = [
            ("legacy_tfidf_ridge", "Legacy TF-IDF Ridge"),
            ("fair_lex_surf_10d", "Fair Lexical + Surface (10-D)"),
            ("lex_domid_14d", "Lex + Domain ID (14-D)"),
            ("lex_macro_19d", "Lex + 9-D Macro (19-D)"),
            ("static_g12_k3_46d", "Static + G1/G2 (46-D, K=3)"),
            ("static_cost_k3_60d", "Static-Cost Hybrid (60-D, K=3)"),
            ("carp_k3_60d", "**CARP-RAG (60-D, K=3)**"),
            ("carp_k25_60d", "CARP-RAG (60-D, K=25)"),
        ]
        for llm_k, title in (("qwen35_9b", "Qwen3.5-9B"), ("gemma4_12b", "Gemma-4-12B-it")):
            t50 = results["stage2"][llm_k]["equal_budget_nested_calibration"]["tau_50"]
            tr_k3 = results["stage2"][llm_k]["type_router_summary"]["stage1_k3_type_mapping"]
            lines.extend([
                f"### {title} (tau=50%)",
                "",
                "| Policy | F1 | Dedup F1 | Delta vs Fair Lex [95% CI] | Real Save (%) | Drift (pp) | m3 (%) | Benef. m3 Rec (%) | Regret |",
                "|---|---:|---:|---|---:|---:|---:|---:|---:|",
            ])
            for mk, mlabel in ordered_methods:
                r = t50[mk]
                ci = r["vs_fair_lex"]
                e3 = r["e3_lam010"]
                lines.append(
                    f"| {mlabel} | {r['answer_f1']:.2f} | {r['dedup_answer_f1']:.2f} | "
                    f"{ci['delta']:+.2f} [{ci['ci95'][0]:+.2f}, {ci['ci95'][1]:+.2f}] | "
                    f"{r['realized_savings_pct']:.2f} | {r['signed_drift_pp']:+.2f} | "
                    f"{r['dispatch_pct']['m3']:.1f} | {e3['beneficial_m3_recall_pct']:.2f} | {e3['overall_regret_pts']:.2f} |"
                )
            lines.append(
                f"| Stage-I Type Mapping (K=3, uncalibrated) | {tr_k3['f1']:.2f} | — | — | {tr_k3['save_pct']:.2f} | — | {tr_k3['m3_pct']:.1f} | — | — |"
            )
            lines.append("")

        # Table 4: Asymmetric Decode & Transfer
        lines.extend(["## Table 4. Frozen 9-Head Asymmetric Decode (eta=0.10) & Cross-Backbone Transfer", ""])
        for llm_k, title in (("qwen35_9b", "Qwen3.5-9B"), ("gemma4_12b", "Gemma-4-12B-it")):
            asym = results["stage2"][llm_k]["asymmetric_decode"]
            lines.extend([
                f"### {title} Frozen 9-Head (extra_model_fits=0) vs Refitted Per-gamma",
                "",
                "| gamma | Frozen F1 | Frozen W_g Save (%) | Frozen Decode Cut (%) | Refit F1 | Refit W_g Save (%) |",
                "|---:|---:|---:|---:|---:|---:|",
            ])
            for g in (1, 4, 8):
                fr = asym["frozen_9head_zero_retrain"][f"gamma_{g}"]
                rf = asym["refitted_per_gamma"][f"gamma_{g}"]
                lines.append(
                    f"| {g} | {fr['f1']:.2f} | {fr['w_gamma_save_pct']:.2f} | {fr['decode_save_pct']:.2f} | {rf['f1']:.2f} | {rf['w_gamma_save_pct']:.2f} |"
                )
            lines.append("")

        lines.extend([
            "### Cross-Backbone Transfer (Shared 1,546 Queries, tau=50%)",
            "",
            "| Direction | Regime 1 Zero-Data F1 (Save%) | Regime 2 Cost-Cal F1 (Save%) | Regime 3 Native CARP F1 (Save%) | Native Fair Lex F1 (Save%) |",
            "|---|---:|---:|---:|---:|",
        ])
        for dir_k in ("Gemma_to_Qwen", "Qwen_to_Gemma"):
            cb = results["cross_backbone_transfer"][dir_k]
            r1 = cb["regime1_zero_target_data_replay"]
            r2 = cb["regime2_target_cost_cal_only_tau50"]
            r3 = cb["regime3_native_target_carp_k3_tau50"]
            fl = cb["native_target_fair_lex_tau50"]
            lines.append(
                f"| {dir_k} | {r1['f1']:.2f} ({r1['save_pct']:.2f}%) | {r2['f1']:.2f} ({r2['save_pct']:.2f}%) | "
                f"{r3['f1']:.2f} ({r3['save_pct']:.2f}%) | {fl['f1']:.2f} ({fl['save_pct']:.2f}%) |"
            )

    # E5-A & LODO & CPU Timing & Offline Estimated Latency Ratios
    e5a = results["e5a_cpu_counterfactual_diagnostic"]
    lat = results["cpu_latency_breakdown"]
    k3_lat = lat["by_k"]["3"]
    s2_timing_str = (
        f", Stage-II 6-head E2E = **{k3_lat['stage2_6head_e2e_online_ms']:.2f} / {k3_lat['stage2_6head_e2e_batched_ms']:.2f} ms/q**"
        if "stage2_6head_e2e_online_ms" in k3_lat
        else ""
    )
    lines.extend([
        "",
        "## Appendix Summaries: E5-A Counterfactual, Stage-I LODO, and CPU Latency",
        "",
        f"- **E5-A CPU (n={e5a['n_cases']}, K={e5a['top_k']})**: "
        f"C1->C2 delta_B5={e5a['paired_shifts']['C2_vs_C1_delta_B5']:+.4f} ({e5a['paired_shifts']['C2_vs_C1_B5_decreased_pct']:.1f}% decreased), "
        f"delta_G5={e5a['paired_shifts']['C2_vs_C1_delta_G5']:+.4f} ({e5a['paired_shifts']['C2_vs_C1_G5_increased_pct']:.1f}% increased), "
        f"kappa_0.8: {e5a['condition_means']['C1_concentrated']['kappa_08']['mean']:.2f} -> {e5a['condition_means']['C2_split_2']['kappa_08']['mean']:.2f}; "
        f"C3 G5={e5a['condition_means']['C3_split_2_distractors']['G5']['mean']:.4f}.",
        f"- **CPU Footprint & Timing (K=3)**: CSR matrices = **{lat['csr_memory']['total_csr_mib']:.2f} MiB**, "
        f"process peak RSS = **{lat['process_peak_rss_mib']:.2f} MiB**; "
        f"41-D probe online/batched = **{k3_lat['probe_41d_online_ms']:.2f} / {k3_lat['probe_41d_batched_ms']:.2f} ms/q**, "
        f"Stage-I E2E = **{k3_lat['stage1_e2e_online_ms']:.2f} / {k3_lat['stage1_e2e_batched_ms']:.2f} ms/q**{s2_timing_str}.",
    ])
    if "offline_estimated_latency_ratios" in results:
        olr = results["offline_estimated_latency_ratios"]
        for llm_k, title in (("qwen35_9b", "Qwen3.5-9B"), ("gemma4_12b", "Gemma-4-12B-it")):
            if llm_k in olr:
                b50 = olr[llm_k]["by_tau"]["tau_50"]
                b55 = olr[llm_k]["by_tau"]["tau_55"]
                lines.append(
                    f"- **Offline Estimated Latency Ratio ({title}, tau=50%–55% vs Always-m3={olr[llm_k]['always_m3_ms']} ms/q)**: "
                    f"online **{b50['online_ratio_vs_m3']:.2f}x–{b55['online_ratio_vs_m3']:.2f}x** "
                    f"({b50['online_total_ms']:.1f}–{b55['online_total_ms']:.1f} ms/q); "
                    f"batched **{b50['batched_ratio_vs_m3']:.2f}x–{b55['batched_ratio_vs_m3']:.2f}x**."
                )
    lines.append("")

    md_text = "\n".join(lines) + "\n"
    Path(out_path).write_text(md_text, encoding="utf-8")
    return md_text
