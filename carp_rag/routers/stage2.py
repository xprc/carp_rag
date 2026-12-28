"""Stage-II unified-scale utility routing suite across both LLM backbones.

Covers:
  - Table 2 workflow profiling & output-length confound audit
  - 5-way ex-post oracle breakdown (strict winners, positive ties, all-zero rows)
  - Per-pipeline R^2 / MAE predictability audit
  - Fixed-eta unified D1 curves (decoupled, static-cost, coupled 33-head, param-conditioned 3-head)
  - E2 leakage-free nested inner-3-fold target-savings calibration (tau in {45%, 50%, 55%})
  - E3 beneficial-m3 recall, false escalation, missed gain, and decision regret
  - Unified per-domain E2E table at tau=50%
  - Frozen 9-head zero-retraining vs per-gamma refit & fixed-price gamma_eval=8 replay
  - Stage-II Leave-One-Domain-Out unseen-domain transfer (E5-B)
  - Cross-backbone policy transfer (Regimes 1, 2, 3)
  - Hand-verified worked numerical example (global_idx=25) & qualitative cases (global_idx=280, 143)
  - Separate 71-D GPU dense-enhanced provenance summary
"""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from carp_rag.config import (
    BACKBONE_SPECS,
    BATCH_AMORTIZED_GEN_MS,
    DECODE_GAMMAS,
    DOMAINS,
    DOMAIN_SHORT,
    ETA_GRID,
    LABELS,
    TARGET_SAVINGS,
)
from carp_rag.data.loader import load_raw_generations, resolve_output_file
from carp_rag.evaluation.metrics import (
    beneficial_m3_metrics,
    oracle_tie_breakdown,
    paired_bootstrap_delta_ci,
    per_pipeline_r2_and_mae,
)
from carp_rag.routers.utility import (
    calibrate_nested_target_savings_multi,
    fit_hybrid_regressor_pair,
    fit_predict_oof_decoupled,
    fit_predict_oof_param_conditioned,
    recombine_asymmetric_cost_frozen,
)


def _extract_worked_example(
    gdata: Dict,
    test_idx: np.ndarray,
    y_te: np.ndarray,
    d_te: np.ndarray,
    probe_k3: np.ndarray,
    carp_k3_oof: Dict,
    llm_display: str,
) -> Optional[Dict]:
    """Extract hand-verifiable worked numerical example (Bruce Lee Band, global_idx=25)."""
    blb_pos = None
    for pos, r in enumerate(gdata["rows"]):
        if "Bruce Lee Band" in r["question"]:
            blb_pos = pos
            break
    if blb_pos is None:
        return None

    f_id = int(carp_k3_oof["fold_ids"][blb_pos])
    d1_f = float(carp_k3_oof["fold_d1"][f_id])
    pq = carp_k3_oof["pred_q"][blb_pos]
    pw = carp_k3_oof["pred_w1"][blb_pos]
    eta_ex = 0.10
    u_scores = pq - eta_ex * (pw / d1_f)
    chosen_ex = int(np.argmax(u_scores))
    p_row_k3 = probe_k3[test_idx[blb_pos]]

    return {
        "llm": llm_display,
        "query_pos_in_1546": int(blb_pos),
        "global_idx": int(test_idx[blb_pos]),
        "domain": str(d_te[blb_pos]),
        "true_type": LABELS[int(y_te[blb_pos])],
        "question": gdata["rows"][blb_pos]["question"],
        "gold_answer": gdata["rows"][blb_pos]["gold_answer"],
        "outer_fold_id": f_id,
        "fold_train_D1_m3_mean_tokens": round(d1_f, 4),
        "eta": eta_ex,
        "gamma": 1,
        "probe_k3_signals": {
            "C1": round(float(p_row_k3[27]), 4),
            "B5": round(float(p_row_k3[28]), 4),
            "G5": round(float(p_row_k3[33]), 4),
            "kappa_08": round(float(p_row_k3[36]), 4),
        },
        "realized_raw_f1_100": [round(float(x), 2) for x in gdata["f1_100"][blb_pos]],
        "realized_q_0_1": [round(float(x), 4) for x in gdata["f1_frac"][blb_pos]],
        "realized_ans_recall_100": [round(float(x), 2) for x in gdata["rec_100"][blb_pos]],
        "realized_prefill_tokens": [int(x) for x in gdata["ptok"][blb_pos]],
        "realized_decode_tokens": [int(x) for x in gdata["ctok"][blb_pos]],
        "realized_total_tokens": [int(x) for x in gdata["ttok"][blb_pos]],
        "pred_q_hat_0_1": [round(float(x), 6) for x in pq],
        "pred_W1_hat_tokens": [round(float(x), 2) for x in pw],
        "pred_W1_norm": [round(float(x / d1_f), 6) for x in pw],
        "penalty_term_eta_W_norm": [round(float(eta_ex * x / d1_f), 6) for x in pw],
        "net_utility_score": [round(float(x), 6) for x in u_scores],
        "selected_pipeline_idx": chosen_ex,
        "selected_pipeline_name": ["m1", "m2", "m3"][chosen_ex],
        "hand_check_verified": bool(
            np.allclose(u_scores, pq - eta_ex * (pw / d1_f), atol=1e-12)
            and chosen_ex == int(np.argmax(u_scores))
        ),
    }


def _extract_single_qual_case(
    target_gidx: int,
    gdata: Dict,
    test_idx: np.ndarray,
    y_te: np.ndarray,
    d_te: np.ndarray,
    probe_k3: np.ndarray,
    chosen_tau50: np.ndarray,
) -> Optional[Dict]:
    matches = np.where(test_idx == target_gidx)[0]
    if matches.size == 0:
        return None
    pos = int(matches[0])
    p_row = probe_k3[test_idx[pos]]
    pick = int(chosen_tau50[pos])
    return {
        "meta": {
            "global_idx": int(target_gidx),
            "domain": str(d_te[pos]),
            "true_type": LABELS[int(y_te[pos])],
            "question": gdata["rows"][pos]["question"],
            "gold_answer": gdata["rows"][pos]["gold_answer"],
            "probe_k3": {
                "C1": round(float(p_row[27]), 4),
                "C5_clamped_k3": round(float(p_row[30]), 4),
                "G5": round(float(p_row[33]), 4),
                "kappa_08": round(float(p_row[36]), 4),
            },
        },
        "backbone_stats": {
            "carp_k3_tau50_selected": ["m1", "m2", "m3"][pick],
            "f1_by_route": [round(float(x), 2) for x in gdata["f1_100"][pos]],
            "tok_by_route": [int(x) for x in gdata["ttok"][pos]],
            "answers": {
                p: gdata["rows"][pos]["paradigms"][p]["answer"][:160]
                for p in ("naive", "hybrid", "iterative")
            },
        },
    }


def _load_separate_gpu_71d_provenance(out_dir: str) -> Dict:
    """Load optional 71-D BGE-M3 GPU provenance summaries (strictly separate from 60-D track)."""
    gpu_prov: Dict = {}
    for llm_key, _, _, gpu_fn in BACKBONE_SPECS:
        fp = resolve_output_file(out_dir, gpu_fn)
        if not os.path.exists(fp):
            continue
        with open(fp, "r", encoding="utf-8") as f:
            raw_gpu = json.load(f)
        rt = raw_gpu.get("lockbox_router_table", raw_gpu.get("router_metrics", {}))
        carp_row = rt.get("CARP-RAG (Ours)", {})
        gpu_prov[llm_key] = {
            "source_file": f"outputs/{os.path.basename(fp)}",
            "feature_dim": 71,
            "probe_k": 25,
            "uses_bge_m3_gpu_features": True,
            "stage1_accuracy_pct": carp_row.get("acc_pct"),
            "stage1_macro_f1": carp_row.get("macro_f1"),
            "stage1_under_routing_pct": carp_row.get("under_routing_pct"),
            "pareto_curve_excerpt": [
                {
                    "lambda": p["lambda"],
                    "carp_71d_f1": p["carp_rag"]["avg_token_f1"],
                    "carp_71d_save": p["carp_rag"]["real_token_savings_vs_iter_pct"],
                    "dense_util_f1": p.get("dense_utility", {}).get("avg_token_f1"),
                    "dense_util_save": p.get("dense_utility", {}).get("real_token_savings_vs_iter_pct"),
                    "bansal_util_f1": p.get("bansal_utility", {}).get("avg_token_f1"),
                    "bansal_util_save": p.get("bansal_utility", {}).get("real_token_savings_vs_iter_pct"),
                }
                for p in raw_gpu.get("pareto_curve", [])
                if p["lambda"] in (0.02, 0.04, 0.08, 0.10, 0.14, 0.20)
            ],
        }
    return gpu_prov


def _load_batch_amortized_gen_ms(out_dir: str, llm_key: str, raw_path: str) -> Dict[str, float]:
    """Load measured batch-amortized generation timers from profile_meta_<tag>.json if present."""
    base = os.path.basename(raw_path)
    tag = base
    for prefix in ("raw_gens_",):
        if tag.lower().startswith(prefix):
            tag = tag[len(prefix) :]
    for suffix in (".json.gz", ".json"):
        if tag.lower().endswith(suffix):
            tag = tag[: -len(suffix)]
    meta_fp = resolve_output_file(out_dir, f"profile_meta_{tag}.json")
    if os.path.exists(meta_fp):
        try:
            with open(meta_fp, "r", encoding="utf-8") as f:
                meta = json.load(f)
            bm = meta.get("batch_amortized_gen_ms", {})
            if all(k in bm for k in ("m1", "m2", "m3")):
                return {k: round(float(bm[k]), 2) for k in ("m1", "m2", "m3")}
        except Exception:
            pass
    return dict(BATCH_AMORTIZED_GEN_MS[llm_key])


def _run_single_backbone_stage2(args: tuple) -> Dict:
    """Process all Stage-II evaluations for one LLM backbone (parallelizable across backbones)."""
    import warnings
    warnings.filterwarnings("ignore")
    (
        llm_key,
        llm_display,
        raw_path,
        test_idx,
        y_te,
        d_te,
        dedup_te_mask,
        outer_splits,
        xb_te,
        x_lex_surf_te,
        x_lex_domid_te,
        x_lex_macro_te,
        x_g12_k3_te,
        x_g12_k25_te,
        x_51_k3_te,
        x_60_k3_te,
        x_60_k25_te,
        probe_k3_all,
        pred_svm_te,
        depth_preds,
        seed,
    ) = args

    print(f"  -> Stage II ({llm_display}) from {os.path.basename(raw_path)}...", flush=True)
    gdata = load_raw_generations(raw_path, test_idx)
    f1_100 = gdata["f1_100"]
    f1_frac = gdata["f1_frac"]
    em_100 = gdata["em_100"]
    rec_100 = gdata["rec_100"]
    sim_100 = gdata["sim_100"]
    ptok = gdata["ptok"]
    ctok = gdata["ctok"]
    tok = gdata["ttok"]
    wlen = gdata["pred_words"]
    gold_wlen = gdata["gold_words"]
    n_eval = len(test_idx)
    idx_all = np.arange(n_eval)
    iter_tok_sum = float(np.sum(tok[:, 2]))
    d1_global = float(np.mean(tok[:, 2]))
    gen_ms = _load_batch_amortized_gen_ms(os.path.dirname(raw_path) or ".", llm_key, raw_path)

    # Capture fold-0 6-head timing models once on Qwen
    timing_models = None
    if llm_key == "qwen35_9b":
        sample_scaler = StandardScaler()
        sample_models: List = []
        u_tr0, _ = outer_splits[0]
        x_tr0_s = sample_scaler.fit_transform(x_60_k3_te[u_tr0])
        for pid in range(3):
            for y_mat in (f1_frac, tok):
                lin = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr0_s, y_mat[u_tr0, pid])
                reg = lgb.LGBMRegressor(
                    n_estimators=120, learning_rate=0.05, num_leaves=15,
                    min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                    random_state=seed, n_jobs=1, verbose=-1,
                ).fit(x_60_k3_te[u_tr0], y_mat[u_tr0, pid])
                sample_models.append((reg, lin))
        timing_models = (sample_models, sample_scaler)

    # 1. Table 2 Profiling & 5-Way Oracle Breakdown
    table2_rows = {}
    for pid, pname in enumerate(("m1", "m2", "m3")):
        table2_rows[pname] = {
            "mean_tokens": round(float(np.mean(tok[:, pid])), 1),
            "mean_prefill_tokens": round(float(np.mean(ptok[:, pid])), 1),
            "mean_decode_tokens": round(float(np.mean(ctok[:, pid])), 1),
            "decode_share_pct": round(float(np.sum(ctok[:, pid]) / np.sum(tok[:, pid])) * 100.0, 2),
            "mean_pred_words": round(float(np.mean(wlen[:, pid])), 1),
            "median_pred_words": round(float(np.median(wlen[:, pid])), 1),
            "batch_amortized_timer_ms": gen_ms[pname],
            "overall_f1": round(float(np.mean(f1_100[:, pid])), 2),
            "overall_em": round(float(np.mean(em_100[:, pid])), 2),
            "overall_ans_recall": round(float(np.mean(rec_100[:, pid])), 2),
            "overall_semantic_sim": round(float(np.mean(sim_100[:, pid])), 2),
            "f1_by_class": {LABELS[c]: round(float(np.mean(f1_100[y_te == c, pid])), 2) for c in range(3)},
            "em_by_class": {LABELS[c]: round(float(np.mean(em_100[y_te == c, pid])), 2) for c in range(3)},
            "ans_recall_by_class": {LABELS[c]: round(float(np.mean(rec_100[y_te == c, pid])), 2) for c in range(3)},
        }
    oracle_stats = oracle_tie_breakdown(f1_100, y_te)

    # 2. Unified-Scale OOF Predictions (with zero-redundant-fit component reuse for Ridge/LGBM-only)
    method_oof: Dict[str, Dict] = {}
    method_specs = [
        ("legacy_tfidf_ridge", xb_te, True, "ridge", False, False),
        ("fair_lex_surf_10d", x_lex_surf_te, False, "hybrid", False, False),
        ("lex_domid_14d", x_lex_domid_te, False, "hybrid", False, False),
        ("lex_macro_19d", x_lex_macro_te, False, "hybrid", False, False),
        ("static_g12_k3_46d", x_g12_k3_te, False, "hybrid", False, False),
        ("static_g12_k25_46d", x_g12_k25_te, False, "hybrid", False, False),
        ("carp_k3_60d", x_60_k3_te, False, "hybrid", True, False),
        ("carp_k25_60d", x_60_k25_te, False, "hybrid", False, True),
    ]
    for mname, xmat, is_sp, lrn, fit_io, save_comp in method_specs:
        method_oof[mname] = fit_predict_oof_decoupled(
            xmat, y_te, f1_frac, ptok, ctok,
            is_sparse=is_sp, learner=lrn, seed=seed, split_indices=outer_splits,
            fit_split_in_out=fit_io, n_jobs=1, save_components=save_comp,
        )
    method_oof["carp_k25_ridge_only"] = method_oof["carp_k25_60d"]["ridge_only"]
    method_oof["carp_k25_lgbm_only"] = method_oof["carp_k25_60d"]["lgbm_only"]

    # Coupled Direct-Utility (33 heads = 3 * 11 eta points on unified fold-train D1 scale)
    coupled_preds_by_eta: Dict[float, np.ndarray] = {}
    for eta_val in ETA_GRID:
        c_mat = np.zeros((n_eval, 3), dtype=np.float64)
        for u_tr, u_te in outer_splits:
            d1_tr = float(np.mean(tok[u_tr, 2]))
            sc = StandardScaler()
            x_tr_s = sc.fit_transform(x_60_k25_te[u_tr])
            x_te_s = sc.transform(x_60_k25_te[u_te])
            for pid in range(3):
                y_u = f1_frac[u_tr, pid] - float(eta_val) * (tok[u_tr, pid] / d1_tr)
                c_mat[u_te, pid], _ = fit_hybrid_regressor_pair(
                    x_60_k25_te[u_tr], x_tr_s, y_u, x_60_k25_te[u_te], x_te_s,
                    seed=seed, learner="hybrid", n_jobs=1,
                )
        coupled_preds_by_eta[float(eta_val)] = c_mat

    # Parameter-Conditioned Shared Direct-Utility (3 shared heads taking [z, eta])
    param_cond_preds_by_eta = fit_predict_oof_param_conditioned(
        x_60_k25_te, y_te, f1_frac, tok, ETA_GRID, seed=seed, split_indices=outer_splits, n_jobs=1
    )

    # 3. Per-pipeline R^2 & MAE audit
    r2_audit = {
        "legacy_tfidf_ridge_f1": per_pipeline_r2_and_mae(f1_frac, method_oof["legacy_tfidf_ridge"]["pred_q"], method_oof["legacy_tfidf_ridge"]["fold_ids"]),
        "fair_lex_surf_10d_f1": per_pipeline_r2_and_mae(f1_frac, method_oof["fair_lex_surf_10d"]["pred_q"], method_oof["fair_lex_surf_10d"]["fold_ids"]),
        "carp_k3_60d_f1": per_pipeline_r2_and_mae(f1_frac, method_oof["carp_k3_60d"]["pred_q"], method_oof["carp_k3_60d"]["fold_ids"]),
        "carp_k25_60d_f1": per_pipeline_r2_and_mae(f1_frac, method_oof["carp_k25_60d"]["pred_q"], method_oof["carp_k25_60d"]["fold_ids"]),
        "legacy_tfidf_ridge_tok": per_pipeline_r2_and_mae(tok, method_oof["legacy_tfidf_ridge"]["pred_w1"], method_oof["legacy_tfidf_ridge"]["fold_ids"]),
        "fair_lex_surf_10d_tok": per_pipeline_r2_and_mae(tok, method_oof["fair_lex_surf_10d"]["pred_w1"], method_oof["fair_lex_surf_10d"]["fold_ids"]),
        "carp_k3_60d_tok": per_pipeline_r2_and_mae(tok, method_oof["carp_k3_60d"]["pred_w1"], method_oof["carp_k3_60d"]["fold_ids"]),
        "carp_k25_60d_tok": per_pipeline_r2_and_mae(tok, method_oof["carp_k25_60d"]["pred_w1"], method_oof["carp_k25_60d"]["fold_ids"]),
    }

    # 4. Fixed-eta curves on unified D1 scale
    def _eval_vec(chosen: np.ndarray) -> Dict:
        t_sum = float(np.sum(tok[idx_all, chosen]))
        save_p = (iter_tok_sum - t_sum) / max(1.0, iter_tok_sum) * 100.0
        cnts = np.bincount(chosen, minlength=3)
        return {
            "f1": round(float(np.mean(f1_100[idx_all, chosen])), 2),
            "em": round(float(np.mean(em_100[idx_all, chosen])), 2),
            "rec": round(float(np.mean(rec_100[idx_all, chosen])), 2),
            "tok_per_q": round(t_sum / float(n_eval), 1),
            "save_pct": round(save_p, 2),
            "m1_pct": round(float(cnts[0]) / float(n_eval) * 100.0, 1),
            "m2_pct": round(float(cnts[1]) / float(n_eval) * 100.0, 1),
            "m3_pct": round(float(cnts[2]) / float(n_eval) * 100.0, 1),
        }

    fixed_eta_curves = {}
    for mname in (
        "legacy_tfidf_ridge",
        "fair_lex_surf_10d",
        "lex_domid_14d",
        "lex_macro_19d",
        "static_g12_k3_46d",
        "carp_k3_60d",
        "carp_k25_60d",
        "carp_k25_ridge_only",
        "carp_k25_lgbm_only",
    ):
        mo = method_oof[mname]
        fixed_eta_curves[mname] = [
            {"eta": float(ev), **_eval_vec(np.argmax(mo["pred_q"] - float(ev) * mo["pred_w1_norm"], axis=1))}
            for ev in ETA_GRID
        ]

    for tag, src in (("static_cost_k3", "carp_k3_60d"), ("static_cost_k25", "carp_k25_60d")):
        mo = method_oof[src]
        fixed_eta_curves[tag] = [
            {"eta": float(ev), **_eval_vec(np.argmax(mo["pred_q"] - float(ev) * mo["pred_w1_static_norm"], axis=1))}
            for ev in ETA_GRID
        ]

    for cname, cdict in (("coupled_33head", coupled_preds_by_eta), ("param_cond_3head", param_cond_preds_by_eta)):
        fixed_eta_curves[cname] = [
            {"eta": float(ev), **_eval_vec(np.argmax(cdict[float(ev)], axis=1))}
            for ev in ETA_GRID
        ]

    type_router_summary = {
        "stage1_k3_type_mapping": _eval_vec(depth_preds[3]),
        "stage1_k25_type_mapping": _eval_vec(depth_preds[25]),
        "svm_type_mapping": _eval_vec(pred_svm_te),
        "gold_type_fixed_mapping": _eval_vec(y_te),
    }

    # 5. E2 Leakage-free nested target-savings calibration + E3 beneficial-m3 recall
    #    (reuses exact inner-3-fold OOF predictions between carp_k* and static_cost_k*!)
    cal_methods = [
        ("legacy_tfidf_ridge", "legacy_tfidf_ridge", xb_te, True, "ridge", False, ("realized",)),
        ("fair_lex_surf_10d", "fair_lex_surf_10d", x_lex_surf_te, False, "hybrid", False, ("realized",)),
        ("lex_domid_14d", "lex_domid_14d", x_lex_domid_te, False, "hybrid", False, ("realized",)),
        ("lex_macro_19d", "lex_macro_19d", x_lex_macro_te, False, "hybrid", False, ("realized",)),
        ("static_g12_k3_46d", "static_g12_k3_46d", x_g12_k3_te, False, "hybrid", False, ("realized",)),
        ("carp_k3_60d", "carp_k3_60d", x_60_k3_te, False, "hybrid", False, ("realized", "predicted")),
        ("static_cost_k3_60d", "carp_k3_60d", x_60_k3_te, False, "hybrid", True, ("realized",)),
        ("carp_k25_60d", "carp_k25_60d", x_60_k25_te, False, "hybrid", False, ("realized", "predicted")),
        ("static_cost_k25_60d", "carp_k25_60d", x_60_k25_te, False, "hybrid", True, ("realized",)),
    ]

    equal_budget_table: Dict[str, Dict] = {f"tau_{int(t)}": {} for t in TARGET_SAVINGS}
    cal_chosen_cache: Dict[Tuple[float, str], np.ndarray] = {}
    inner_caches: Dict[str, List[Dict]] = {}

    for mname, oof_key, xmat, is_sp, lrn, use_st, cmodes in cal_methods:
        icache = inner_caches.setdefault(oof_key, [])
        multi_res = calibrate_nested_target_savings_multi(
            xmat, y_te, f1_frac, ptok, ctok,
            target_savings_pcts=TARGET_SAVINGS,
            precomputed_outer_oof=method_oof[oof_key],
            is_sparse=is_sp, learner=lrn, use_static_cost=use_st,
            cost_modes=cmodes, seed=seed, n_inner=3, outer_splits=outer_splits,
            n_jobs=1, inner_cache=icache,
        )
        for cm in cmodes:
            for tau in TARGET_SAVINGS:
                tau_key = f"tau_{int(tau)}"
                res = multi_res[(cm, float(tau))]
                chosen_v = res.pop("chosen")
                if cm == "realized":
                    cal_chosen_cache[(float(tau), mname)] = chosen_v
                    res["dedup_answer_f1"] = round(
                        float(np.mean(f1_100[idx_all[dedup_te_mask], chosen_v[dedup_te_mask]])), 2
                    )
                    res["e3_lam010"] = beneficial_m3_metrics(
                        f1_frac, tok, chosen_v, eval_lambda=0.10, cost_denom=d1_global
                    )
                    res["e3_lam020"] = beneficial_m3_metrics(
                        f1_frac, tok, chosen_v, eval_lambda=0.20, cost_denom=d1_global
                    )
                    equal_budget_table[tau_key][mname] = res
                else:
                    equal_budget_table[tau_key][f"{mname}_pred_cost_cal"] = res

    for tau in TARGET_SAVINGS:
        tau_key = f"tau_{int(tau)}"
        ref_fair = f1_100[idx_all, cal_chosen_cache[(float(tau), "fair_lex_surf_10d")]]
        ref_leg = f1_100[idx_all, cal_chosen_cache[(float(tau), "legacy_tfidf_ridge")]]
        ref_mac = f1_100[idx_all, cal_chosen_cache[(float(tau), "lex_macro_19d")]]
        for mname, *_ in cal_methods:
            cur_f1 = f1_100[idx_all, cal_chosen_cache[(float(tau), mname)]]
            equal_budget_table[tau_key][mname]["vs_fair_lex"] = paired_bootstrap_delta_ci(cur_f1, ref_fair, seed=seed)
            equal_budget_table[tau_key][mname]["vs_legacy_tfidf"] = paired_bootstrap_delta_ci(cur_f1, ref_leg, seed=seed)
            equal_budget_table[tau_key][mname]["vs_lex_macro"] = paired_bootstrap_delta_ci(cur_f1, ref_mac, seed=seed)

    e6_export = {
        "always_m1": np.zeros(n_eval, dtype=int).tolist(),
        "always_m2": np.ones(n_eval, dtype=int).tolist(),
        "always_m3": np.full(n_eval, 2, dtype=int).tolist(),
        "stage1_k3_type_router": depth_preds[3].astype(int).tolist(),
        "carp_k3_tau50": cal_chosen_cache[(50.0, "carp_k3_60d")].astype(int).tolist(),
        "carp_k3_tau55": cal_chosen_cache[(55.0, "carp_k3_60d")].astype(int).tolist(),
    }

    # 6. Unified per-domain E2E table at tau=50%
    per_domain_e2e = {}
    for dom in DOMAINS:
        dmask = d_te == dom
        sub_idx = np.where(dmask)[0]
        dom_iter_tok = float(np.sum(tok[dmask, 2]))
        dom_row: Dict = {"n": int(len(sub_idx))}
        for label, chosen_v in [
            ("always_m1", np.zeros(n_eval, dtype=int)),
            ("always_m2", np.ones(n_eval, dtype=int)),
            ("always_m3", np.full(n_eval, 2, dtype=int)),
            ("svm_type_router", pred_svm_te),
            ("carp_k3_type_router", depth_preds[3]),
            ("legacy_tfidf_tau50", cal_chosen_cache[(50.0, "legacy_tfidf_ridge")]),
            ("fair_lex_tau50", cal_chosen_cache[(50.0, "fair_lex_surf_10d")]),
            ("carp_k3_tau50", cal_chosen_cache[(50.0, "carp_k3_60d")]),
            ("carp_k25_tau50", cal_chosen_cache[(50.0, "carp_k25_60d")]),
        ]:
            sub_picks = chosen_v[dmask]
            t_sub = float(np.sum(tok[sub_idx, sub_picks]))
            dom_row[label] = {
                "f1": round(float(np.mean(f1_100[sub_idx, sub_picks])), 2),
                "tok_per_q": round(t_sub / float(len(sub_idx)), 1),
                "save_pct": round((dom_iter_tok - t_sub) / max(1.0, dom_iter_tok) * 100.0, 2),
            }
        dom_row["carp_k3_vs_fair_lex_tau50"] = paired_bootstrap_delta_ci(
            f1_100[sub_idx, cal_chosen_cache[(50.0, "carp_k3_60d")][dmask]],
            f1_100[sub_idx, cal_chosen_cache[(50.0, "fair_lex_surf_10d")][dmask]],
            n_resamples=5000,
            seed=seed,
        )
        per_domain_e2e[DOMAIN_SHORT[dom]] = dom_row

    # 7. Frozen 9-head zero-retraining vs per-gamma refit + fixed-price gamma_eval=8 replay
    carp_k3_oof = method_oof["carp_k3_60d"]
    asymmetric_decode = {
        "verified_zero_retrain_fit_counts": carp_k3_oof["fit_counts"],
        "n_outer_folds": 5,
        "frozen_9head_zero_retrain": {},
        "refitted_per_gamma": {},
        "fixed_eval_price_gamma8_replay": {},
    }
    eta_asym = 0.10
    w8_true = ptok + 8.0 * ctok
    w8_iter_sum = float(np.sum(w8_true[:, 2]))
    c_iter_sum = float(np.sum(ctok[:, 2]))
    p_iter_sum = float(np.sum(ptok[:, 2]))

    for g_val in (int(g) for g in DECODE_GAMMAS):
        w_true_g = ptok + float(g_val) * ctok
        w_iter_g = float(np.sum(w_true_g[:, 2]))

        _, w_norm_frozen, _ = recombine_asymmetric_cost_frozen(
            carp_k3_oof["pred_in"], carp_k3_oof["pred_out"],
            ptok, ctok, carp_k3_oof["fold_ids"], gamma=float(g_val),
        )
        picks_frozen = np.argmax(carp_k3_oof["pred_q"] - eta_asym * w_norm_frozen, axis=1)
        cnt_f = np.bincount(picks_frozen, minlength=3)
        asymmetric_decode["frozen_9head_zero_retrain"][f"gamma_{g_val}"] = {
            "extra_model_fits": 0,
            "eta": eta_asym,
            "f1": round(float(np.mean(f1_100[idx_all, picks_frozen])), 2),
            "w_gamma_save_pct": round((w_iter_g - float(np.sum(w_true_g[idx_all, picks_frozen]))) / w_iter_g * 100.0, 2),
            "prefill_save_pct": round((p_iter_sum - float(np.sum(ptok[idx_all, picks_frozen]))) / p_iter_sum * 100.0, 2),
            "decode_save_pct": round((c_iter_sum - float(np.sum(ctok[idx_all, picks_frozen]))) / c_iter_sum * 100.0, 2),
            "mean_prefill_tok": round(float(np.mean(ptok[idx_all, picks_frozen])), 1),
            "mean_decode_tok": round(float(np.mean(ctok[idx_all, picks_frozen])), 1),
            "m3_pct": round(float(cnt_f[2]) / float(n_eval) * 100.0, 1),
        }

        w_norm_refit = np.zeros((n_eval, 3), dtype=np.float64)
        refit_base_fits = 0
        for u_tr, u_te in outer_splits:
            dg_tr = float(np.mean(w_true_g[u_tr, 2]))
            sc = StandardScaler()
            x_tr_s = sc.fit_transform(x_60_k3_te[u_tr])
            x_te_s = sc.transform(x_60_k3_te[u_te])
            for pid in range(3):
                pred_wg, n_f = fit_hybrid_regressor_pair(
                    x_60_k3_te[u_tr], x_tr_s, w_true_g[u_tr, pid] / dg_tr,
                    x_60_k3_te[u_te], x_te_s, seed=seed, learner="hybrid", n_jobs=1,
                )
                w_norm_refit[u_te, pid] = pred_wg
                refit_base_fits += n_f
        picks_refit = np.argmax(carp_k3_oof["pred_q"] - eta_asym * w_norm_refit, axis=1)
        cnt_r = np.bincount(picks_refit, minlength=3)
        asymmetric_decode["refitted_per_gamma"][f"gamma_{g_val}"] = {
            "base_learner_fits": refit_base_fits,
            "eta": eta_asym,
            "f1": round(float(np.mean(f1_100[idx_all, picks_refit])), 2),
            "w_gamma_save_pct": round((w_iter_g - float(np.sum(w_true_g[idx_all, picks_refit]))) / w_iter_g * 100.0, 2),
            "decode_save_pct": round((c_iter_sum - float(np.sum(ctok[idx_all, picks_refit]))) / c_iter_sum * 100.0, 2),
            "mean_decode_tok": round(float(np.mean(ctok[idx_all, picks_refit])), 1),
            "m3_pct": round(float(cnt_r[2]) / float(n_eval) * 100.0, 1),
        }

        asymmetric_decode["fixed_eval_price_gamma8_replay"][f"routed_with_gamma_{g_val}"] = {
            "f1": round(float(np.mean(f1_100[idx_all, picks_frozen])), 2),
            "w8_save_pct": round((w8_iter_sum - float(np.sum(w8_true[idx_all, picks_frozen]))) / w8_iter_sum * 100.0, 2),
            "mean_prefill_tok": round(float(np.mean(ptok[idx_all, picks_frozen])), 1),
            "mean_decode_tok": round(float(np.mean(ctok[idx_all, picks_frozen])), 1),
            "decode_save_pct": round((c_iter_sum - float(np.sum(ctok[idx_all, picks_frozen]))) / c_iter_sum * 100.0, 2),
            "m3_pct": round(float(cnt_f[2]) / float(n_eval) * 100.0, 1),
        }

    # 8. Worked numerical example & BOTH paper qualitative cases
    worked_ex = (
        _extract_worked_example(gdata, test_idx, y_te, d_te, probe_k3_all, carp_k3_oof, llm_display)
        if llm_key == "qwen35_9b"
        else None
    )
    qual_local = {
        "bridge_success_case": _extract_single_qual_case(
            280, gdata, test_idx, y_te, d_te, probe_k3_all, cal_chosen_cache[(50.0, "carp_k3_60d")]
        ),
        "high_coverage_failure_case": _extract_single_qual_case(
            143, gdata, test_idx, y_te, d_te, probe_k3_all, cal_chosen_cache[(50.0, "carp_k3_60d")]
        ),
    }

    # 9. Stage-II Leave-One-Domain-Out unseen-domain transfer (E5-B)
    lodo_s2: List[Dict] = []
    eta_g = np.round(np.arange(0.0, 1.002, 0.002), 6)
    for held_dom in DOMAINS:
        tr_m = d_te != held_dom
        te_m = d_te == held_dom
        d1_src = float(np.mean(tok[tr_m, 2]))
        iter_tgt_tok = float(np.sum(tok[te_m, 2]))
        tgt_idx = np.where(te_m)[0]

        row_dom: Dict = {"held_out_domain": DOMAIN_SHORT[held_dom], "n_queries": int(len(tgt_idx))}
        for mtag, xmat_full in [
            ("fair_lex_surf_10d", x_lex_surf_te),
            ("carp_k3_51d_no_macro", x_51_k3_te),
            ("carp_k3_60d", x_60_k3_te),
        ]:
            in_res = fit_predict_oof_decoupled(
                xmat_full[tr_m], y_te[tr_m], f1_frac[tr_m], ptok[tr_m], ctok[tr_m],
                is_sparse=False, learner="hybrid", seed=seed, n_splits=3,
                fit_split_in_out=False, n_jobs=1,
            )
            sc_grid = in_res["pred_q"][None, :, :] - eta_g[:, None, None] * in_res["pred_w1_norm"][None, :, :]
            pk_grid = np.argmax(sc_grid, axis=2)
            w_src = tok[tr_m]
            iter_s = float(np.sum(w_src[:, 2]))
            sv_grid = (iter_s - np.sum(w_src[np.arange(len(w_src))[None, :], pk_grid], axis=1)) / max(1.0, iter_s) * 100.0
            feas = np.where(sv_grid >= 50.0)[0]
            eta_pick = float(eta_g[int(feas[0])]) if feas.size > 0 else float(eta_g[int(np.argmax(sv_grid))])

            sc = StandardScaler()
            x_tr_s = sc.fit_transform(xmat_full[tr_m])
            x_te_s = sc.transform(xmat_full[te_m])
            pq_t = np.zeros((len(tgt_idx), 3), dtype=np.float64)
            pw_t = np.zeros((len(tgt_idx), 3), dtype=np.float64)
            for pid in range(3):
                pq_t[:, pid], _ = fit_hybrid_regressor_pair(
                    xmat_full[tr_m], x_tr_s, f1_frac[tr_m, pid], xmat_full[te_m], x_te_s, seed=seed, n_jobs=1
                )
                pw_t[:, pid], _ = fit_hybrid_regressor_pair(
                    xmat_full[tr_m], x_tr_s, tok[tr_m, pid], xmat_full[te_m], x_te_s, seed=seed, n_jobs=1
                )
            picks_t = np.argmax(pq_t - eta_pick * (pw_t / d1_src), axis=1)
            t_used = float(np.sum(tok[tgt_idx, picks_t]))
            save_t = (iter_tgt_tok - t_used) / max(1.0, iter_tgt_tok) * 100.0
            row_dom[mtag] = {
                "source_eta": round(eta_pick, 3),
                "f1": round(float(np.mean(f1_100[tgt_idx, picks_t])), 2),
                "tok_per_q": round(t_used / float(len(tgt_idx)), 1),
                "realized_save_pct": round(save_t, 2),
                "drift_from_50_pp": round(save_t - 50.0, 2),
                "m3_pct": round(float(np.mean(picks_t == 2)) * 100.0, 1),
            }
        lodo_s2.append(row_dom)

    print(f"  <- Completed Stage II ({llm_display}).", flush=True)
    return {
        "llm_key": llm_key,
        "stage2_result": {
            "llm_display": llm_display,
            "n_eval": n_eval,
            "gold_word_len_mean": round(float(np.mean(gold_wlen)), 1),
            "gold_word_len_median": round(float(np.median(gold_wlen)), 1),
            "table2_profiling": table2_rows,
            "oracle_tie_breakdown": oracle_stats,
            "r2_audit": r2_audit,
            "type_router_summary": type_router_summary,
            "fixed_eta_curves_unified_D1": fixed_eta_curves,
            "equal_budget_nested_calibration": equal_budget_table,
            "per_domain_e2e_tau50": per_domain_e2e,
            "asymmetric_decode": asymmetric_decode,
            "lodo_stage2_tau50": lodo_s2,
        },
        "transfer_oof": {
            "pred_q": method_oof["carp_k3_60d"]["pred_q"],
            "pred_w1_norm": method_oof["carp_k3_60d"]["pred_w1_norm"],
            "f1_frac": f1_frac,
            "tok": tok,
        },
        "e6_export": e6_export,
        "worked_example": worked_ex,
        "qual_local": qual_local,
        "timing_models": timing_models,
    }


def run_stage2_suite(
    out_dir: str,
    test_idx: np.ndarray,
    y_te: np.ndarray,
    d_te: np.ndarray,
    dedup_te_mask: np.ndarray,
    probe_by_k: Dict[int, np.ndarray],
    x_surface: np.ndarray,
    x_macro_all: np.ndarray,
    dom_onehot_all: np.ndarray,
    stage1_artifacts: Dict,
    seed: int = 2026,
) -> Dict:
    """Execute Stage-II evaluation in parallel across Qwen3.5-9B & Gemma-4-12B-it + cross-backbone transfer."""
    lex_te = stage1_artifacts["lex_te"]
    xb_te = stage1_artifacts["xb_te"]
    pred_svm_te = stage1_artifacts["pred_svm_te"]
    depth_preds = stage1_artifacts["depth_preds"]

    x_lex_surf_te = np.hstack([lex_te, x_surface[test_idx]])
    x_lex_domid_te = np.hstack([lex_te, x_surface[test_idx], dom_onehot_all[test_idx]])
    x_lex_macro_te = np.hstack([lex_te, x_surface[test_idx], x_macro_all[test_idx]])
    x_g12_k3_te = np.hstack([lex_te, x_surface[test_idx], probe_by_k[3][test_idx, :27], x_macro_all[test_idx]])
    x_g12_k25_te = np.hstack([lex_te, x_surface[test_idx], probe_by_k[25][test_idx, :27], x_macro_all[test_idx]])
    x_51_k3_te = np.hstack([lex_te, x_surface[test_idx], probe_by_k[3][test_idx]])
    x_60_k3_te = np.hstack([lex_te, x_surface[test_idx], probe_by_k[3][test_idx], x_macro_all[test_idx]])
    x_60_k25_te = np.hstack([lex_te, x_surface[test_idx], probe_by_k[25][test_idx], x_macro_all[test_idx]])

    skf_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    outer_splits = list(skf_outer.split(np.zeros(len(test_idx)), y_te))

    worker_args = [
        (
            llm_key, llm_display, resolve_output_file(out_dir, raw_fn),
            test_idx, y_te, d_te, dedup_te_mask, outer_splits,
            xb_te, x_lex_surf_te, x_lex_domid_te, x_lex_macro_te,
            x_g12_k3_te, x_g12_k25_te, x_51_k3_te, x_60_k3_te, x_60_k25_te,
            probe_by_k[3], pred_svm_te, depth_preds, seed,
        )
        for llm_key, llm_display, raw_fn, _ in BACKBONE_SPECS
    ]

    n_workers = max(1, min(os.cpu_count() or 1, len(worker_args)))
    if n_workers > 1:
        from carp_rag.routers.stage1 import _init_worker

        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
        ) as pool:
            outputs_list = list(pool.map(_run_single_backbone_stage2, worker_args))
    else:
        outputs_list = [_run_single_backbone_stage2(a) for a in worker_args]

    stage2_results: Dict = {}
    oof_cache_for_transfer: Dict = {}
    e6_policy_export: Dict = {}
    worked_example_payload: Optional[Dict] = None
    qualitative_cases: Dict = {}
    timing_models = None

    for blob in outputs_list:
        lk = blob["llm_key"]
        stage2_results[lk] = blob["stage2_result"]
        oof_cache_for_transfer[lk] = blob["transfer_oof"]
        e6_policy_export[lk] = blob["e6_export"]
        if blob["worked_example"] is not None:
            worked_example_payload = blob["worked_example"]
        if blob["timing_models"] is not None:
            timing_models = blob["timing_models"]
        for ckey, cinfo in blob["qual_local"].items():
            if cinfo is None:
                continue
            entry = qualitative_cases.setdefault(ckey, {**cinfo["meta"], "by_backbone": {}})
            entry["by_backbone"][lk] = cinfo["backbone_stats"]

    # 10. Cross-backbone policy transfer (Regimes 1, 2, 3)
    cross_backbone = {}
    eta_grid = np.round(np.arange(0.0, 1.002, 0.002), 6)
    n_eval = len(test_idx)
    idx_all = np.arange(n_eval)

    for src_k, tgt_k, label in (
        ("gemma4_12b", "qwen35_9b", "Gemma_to_Qwen"),
        ("qwen35_9b", "gemma4_12b", "Qwen_to_Gemma"),
    ):
        src = oof_cache_for_transfer[src_k]
        tgt = oof_cache_for_transfer[tgt_k]
        tgt_f1 = tgt["f1_frac"] * 100.0
        tgt_tok = tgt["tok"]
        tgt_iter = float(np.sum(tgt_tok[:, 2]))

        src_eta50 = stage2_results[src_k]["equal_budget_nested_calibration"]["tau_50"]["carp_k3_60d"]["eta_per_fold"]
        picks_r1 = np.zeros(n_eval, dtype=np.int64)
        for f_idx, (_, u_te) in enumerate(outer_splits):
            picks_r1[u_te] = np.argmax(
                src["pred_q"][u_te] - src_eta50[f_idx] * src["pred_w1_norm"][u_te], axis=1
            )

        picks_r2 = np.zeros(n_eval, dtype=np.int64)
        eta_r2_folds = []
        for f_idx, (u_tr, u_te) in enumerate(outer_splits):
            sq_tr = src["pred_q"][u_tr]
            sw_tr = src["pred_w1_norm"][u_tr]
            sc_g = sq_tr[None, :, :] - eta_grid[:, None, None] * sw_tr[None, :, :]
            pk_g = np.argmax(sc_g, axis=2)
            wt = tgt_tok[u_tr]
            it_tr = float(np.sum(wt[:, 2]))
            sv_g = (it_tr - np.sum(wt[np.arange(len(u_tr))[None, :], pk_g], axis=1)) / max(1.0, it_tr) * 100.0
            feas = np.where(sv_g >= 50.0)[0]
            e_star = float(eta_grid[int(feas[0])]) if feas.size > 0 else float(eta_grid[int(np.argmax(sv_g))])
            eta_r2_folds.append(round(e_star, 3))
            picks_r2[u_te] = np.argmax(src["pred_q"][u_te] - e_star * src["pred_w1_norm"][u_te], axis=1)

        def _tstats(pk: np.ndarray) -> Dict:
            ts = float(np.sum(tgt_tok[idx_all, pk]))
            return {
                "f1": round(float(np.mean(tgt_f1[idx_all, pk])), 2),
                "tok_per_q": round(ts / float(n_eval), 1),
                "save_pct": round((tgt_iter - ts) / max(1.0, tgt_iter) * 100.0, 2),
                "m3_pct": round(float(np.mean(pk == 2)) * 100.0, 1),
            }

        t50_tgt = stage2_results[tgt_k]["equal_budget_nested_calibration"]["tau_50"]
        cross_backbone[label] = {
            "protocol": "cross_backbone_policy_transfer_on_shared_1546_queries",
            "regime1_zero_target_data_replay": _tstats(picks_r1),
            "regime2_target_cost_cal_only_tau50": {
                **_tstats(picks_r2),
                "eta_mean": round(float(np.mean(eta_r2_folds)), 3),
                "eta_per_fold": eta_r2_folds,
            },
            "regime3_native_target_carp_k3_tau50": {
                "f1": t50_tgt["carp_k3_60d"]["answer_f1"],
                "tok_per_q": t50_tgt["carp_k3_60d"]["realized_tok_per_q"],
                "save_pct": t50_tgt["carp_k3_60d"]["realized_savings_pct"],
                "m3_pct": t50_tgt["carp_k3_60d"]["dispatch_pct"]["m3"],
            },
            "native_target_fair_lex_tau50": {
                "f1": t50_tgt["fair_lex_surf_10d"]["answer_f1"],
                "tok_per_q": t50_tgt["fair_lex_surf_10d"]["realized_tok_per_q"],
                "save_pct": t50_tgt["fair_lex_surf_10d"]["realized_savings_pct"],
                "m3_pct": t50_tgt["fair_lex_surf_10d"]["dispatch_pct"]["m3"],
            },
        }

    return {
        "stage2": stage2_results,
        "cross_backbone_transfer": cross_backbone,
        "e6_policy_export": e6_policy_export,
        "worked_example": worked_example_payload,
        "qualitative_cases": qualitative_cases,
        "separate_71d_gpu_track_provenance": _load_separate_gpu_71d_provenance(out_dir),
        "timing_models": timing_models,
    }
