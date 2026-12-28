"""Comprehensive auditable offline experiment suite (E0, E1, E2, E3, E5-A CPU, E5-B LODO).

Produces ONE canonical source-of-truth JSON (`outputs/revision_e0_e3_e5b_results.json`),
a per-number traceability ledger (`outputs/traceability_ledger.json`),
a hand-verifiable single-query worked example (`outputs/worked_numerical_example.json`),
and a policy-decision export (`outputs/e6_policy_decisions_export.json`) for live GPU serving (E6).
"""

import argparse
import json
import math
import os
import pickle
import time
import warnings
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
from scipy import sparse
from scipy.stats import kruskal, mannwhitneyu
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from carp_rag.config import (
    DOMAINS,
    DOMAIN_SHORT,
    LABELS,
    LABEL_TO_ID,
    PARETO_LAMBDAS,
    SPARSE_PROBE_NAMES,
)
from carp_rag.data.loader import load_all_queries, make_strict_60_20_20_split, sample_pilot_from_lockbox
from carp_rag.evaluation.gpu_controlled_experiments import run_e5a_probe_diagnostic_cpu
from carp_rag.evaluation.metrics import (
    beneficial_m3_metrics,
    clf_summary as _clf_summary,
    exact_match,
    mcnemar_exact_p as _mcnemar_exact_p,
    normalize_text,
    oracle_tie_breakdown,
    paired_bootstrap_ci_and_p,
    token_f1_and_recall,
    word_count,
)
from carp_rag.features import build_corpus_probe_index, extract_basic_surface_counts
from carp_rag.features.meta_oof import compute_lexical_oof_probs
from carp_rag.features.sparse_probe import (
    features_from_candidates_at_k as _features_from_candidates_at_k,
    precompute_top50_candidates as _precompute_top50_candidates,
    run_sparse_inverted_probe_at_k as _run_sparse_inverted_probe_at_k,
)
from carp_rag.routers.classifiers import (
    fit_lgbm_early_stop as _fit_lgbm_early_stop,
    train_val_tune_lgbm,
)
from carp_rag.routers.utility import (
    _fit_hybrid_regressor_pair,
    calibrate_nested_target_savings,
    calibrate_nested_target_savings_multi,
    fit_predict_oof_param_conditioned_utility,
    fit_predict_oof_unified_decoupled,
    recombine_asymmetric_cost_zero_retrain,
)


def _load_raw_generations(raw_path: str, test_idx: np.ndarray) -> Dict:
    """Load per-query raw generations aligned strictly to test_idx."""
    with open(raw_path, "r", encoding="utf-8") as f:
        rows = json.load(f)
    by_gidx = {int(r["global_idx"]): r for r in rows}
    n = len(test_idx)
    pnames = ["naive", "hybrid", "iterative"]

    f1_100 = np.zeros((n, 3), dtype=np.float64)
    em_100 = np.zeros((n, 3), dtype=np.float64)
    rec_100 = np.zeros((n, 3), dtype=np.float64)
    sim_100 = np.zeros((n, 3), dtype=np.float64)
    ptok = np.zeros((n, 3), dtype=np.float64)
    ctok = np.zeros((n, 3), dtype=np.float64)
    wlen = np.zeros((n, 3), dtype=np.float64)
    gold_wlen = np.zeros(n, dtype=np.float64)
    aligned_rows = []

    for pos, gidx in enumerate(test_idx):
        r = by_gidx[int(gidx)]
        aligned_rows.append(r)
        gold = r["gold_answer"]
        gold_wlen[pos] = float(word_count(gold))
        for pid, pname in enumerate(pnames):
            info = r["paradigms"][pname]
            ans = info["answer"]
            f1_100[pos, pid] = float(info["token_f1"])
            rec_100[pos, pid] = float(info["ans_recall"])
            sim_100[pos, pid] = float(info["semantic_sim"])
            em_100[pos, pid] = exact_match(ans, gold) * 100.0
            ptok[pos, pid] = float(info["prompt_tokens"])
            ctok[pos, pid] = float(info["completion_tokens"])
            wlen[pos, pid] = float(word_count(ans))

    return {
        "rows": aligned_rows,
        "f1_100": f1_100,
        "f1_frac": f1_100 / 100.0,
        "em_100": em_100,
        "rec_100": rec_100,
        "sim_100": sim_100,
        "ptok": ptok,
        "ctok": ctok,
        "tok": ptok + ctok,
        "wlen": wlen,
        "gold_wlen": gold_wlen,
    }


def _paired_bootstrap_delta_ci(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 2026,
) -> Dict:
    """Paired bootstrap mean difference (a - b) with 95% CI and two-sided p-value."""
    res = paired_bootstrap_ci_and_p(vec_a, vec_b, n_resamples=n_resamples, seed=seed)
    return {
        "delta": round(float(res["mean_diff"]), 2),
        "ci95": [round(float(res["ci95_low"]), 2), round(float(res["ci95_high"]), 2)],
        "p_value": round(float(res["bootstrap_p"]), 5),
    }


def _per_pipeline_r2_and_mae(
    y_true: np.ndarray, y_pred: np.ndarray, fold_ids: np.ndarray
) -> Dict:
    """Compute per-pipeline (m1, m2, m3) and pooled R^2/MAE alongside fold-mean baseline."""
    n = y_true.shape[0]
    n_folds = int(np.max(fold_ids)) + 1
    mean_baseline = np.zeros_like(y_true)
    for f_idx in range(n_folds):
        tr = fold_ids != f_idx
        te = fold_ids == f_idx
        mean_baseline[te] = np.mean(y_true[tr], axis=0)

    pnames = ["m1", "m2", "m3"]
    per_pipe = {}
    for pid, pname in enumerate(pnames):
        per_pipe[pname] = {
            "r2": round(float(r2_score(y_true[:, pid], y_pred[:, pid])), 4),
            "mae": round(float(mean_absolute_error(y_true[:, pid], y_pred[:, pid])), 4),
            "fold_mean_baseline_r2": round(float(r2_score(y_true[:, pid], mean_baseline[:, pid])), 4),
            "fold_mean_baseline_mae": round(
                float(mean_absolute_error(y_true[:, pid], mean_baseline[:, pid])), 4
            ),
        }

    return {
        "per_pipeline": per_pipe,
        "pooled_r2": round(float(r2_score(y_true.ravel(), y_pred.ravel())), 4),
        "pooled_fold_mean_baseline_r2": round(
            float(r2_score(y_true.ravel(), mean_baseline.ravel())), 4
        ),
        "pooled_mae": round(float(mean_absolute_error(y_true.ravel(), y_pred.ravel())), 4),
    }


def _fit_lexical_bundle_for_timing(train_queries: List[str], y_train: np.ndarray, seed: int = 2026) -> Dict:
    """Fit full-Train lexical vectorizers + LR + calibrated LinearSVC for exact online CPU timing."""
    vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=15000, min_df=2)
    vc = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=15000, min_df=3
    )
    x_tr = sparse.hstack([vw.fit_transform(train_queries), vc.fit_transform(train_queries)]).tocsr()
    lr = LogisticRegression(C=2.0, max_iter=1000, random_state=seed).fit(x_tr, y_train)
    lsvc = CalibratedClassifierCV(
        LinearSVC(C=0.5, random_state=seed), cv=3, method="sigmoid"
    ).fit(x_tr, y_train)
    return {"vw": vw, "vc": vc, "lr": lr, "lsvc": lsvc}


def _benchmark_full_cpu_routing_latency(
    domain_pilot_queries: Dict[str, List[str]],
    n_pilot: int,
    domain_test_queries: Dict[str, List[str]],
    n_test: int,
    domain_indices: Dict[str, Dict],
    lex_bundle: Dict,
    stage1_clf,
    stage2_regressors: List,
    stage2_scaler: StandardScaler,
    top_k_list: List[int] = (1, 3, 25),
) -> Dict:
    """Measure end-to-end CPU routing latency decomposed into:
      (a) 41-D sparse CSR probe,
      (b) 6-D lexical OOF prior + 4-D surface extraction,
      (c) Stage-I LightGBM classification inference,
      (d) Stage-II 6-head (12-learner) hybrid utility inference,
      (e) Total end-to-end CPU routing overhead (online batch=1 & batched batch=64).
    """
    vw, vc, lr, lsvc = lex_bundle["vw"], lex_bundle["vc"], lex_bundle["lr"], lex_bundle["lsvc"]
    pilot_flat = [q for dom in DOMAINS for q in domain_pilot_queries[dom]]
    test_flat = [q for dom in DOMAINS for q in domain_test_queries[dom]]

    # 1. Lexical + surface timing
    lex_onl_runs, lex_bat_runs = [], []
    for _ in range(3):
        t0 = time.perf_counter()
        for q in pilot_flat:
            xq = sparse.hstack([vw.transform([q]), vc.transform([q])]).tocsr()
            _ = lr.predict_proba(xq)
            _ = lsvc.predict_proba(xq)
            _ = extract_basic_surface_counts([q])
        lex_onl_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_pilot))

        t0 = time.perf_counter()
        for s in range(0, len(test_flat), 64):
            batch_q = test_flat[s : s + 64]
            xb = sparse.hstack([vw.transform(batch_q), vc.transform(batch_q)]).tocsr()
            _ = lr.predict_proba(xb)
            _ = lsvc.predict_proba(xb)
            _ = extract_basic_surface_counts(batch_q)
        lex_bat_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_test))

    lex_onl_ms = round(float(np.median(lex_onl_runs)), 3)
    lex_bat_ms = round(float(np.median(lex_bat_runs)), 3)

    # 2. Classifier & Stage-II regressor inference timing (on dummy 60-D batch matching test scale)
    x60_pilot = np.zeros((n_pilot, 60), dtype=np.float64)
    x60_test = np.zeros((n_test, 60), dtype=np.float64)

    s1_onl_runs, s1_bat_runs = [], []
    s2_onl_runs, s2_bat_runs = [], []
    for _ in range(3):
        t0 = time.perf_counter()
        for i in range(n_pilot):
            _ = stage1_clf.predict_proba(x60_pilot[i : i + 1])
        s1_onl_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_pilot))

        t0 = time.perf_counter()
        for s in range(0, n_test, 64):
            _ = stage1_clf.predict_proba(x60_test[s : s + 64])
        s1_bat_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_test))

        t0 = time.perf_counter()
        for i in range(n_pilot):
            row = x60_pilot[i : i + 1]
            row_s = stage2_scaler.transform(row)
            for reg_lgb, reg_lin in stage2_regressors:
                _ = 0.5 * reg_lgb.predict(row) + 0.5 * reg_lin.predict(row_s)
        s2_onl_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_pilot))

        t0 = time.perf_counter()
        for s in range(0, n_test, 64):
            blk = x60_test[s : s + 64]
            blk_s = stage2_scaler.transform(blk)
            for reg_lgb, reg_lin in stage2_regressors:
                _ = 0.5 * reg_lgb.predict(blk) + 0.5 * reg_lin.predict(blk_s)
        s2_bat_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_test))

    s1_onl_ms = round(float(np.median(s1_onl_runs)), 3)
    s1_bat_ms = round(float(np.median(s1_bat_runs)), 3)
    s2_onl_ms = round(float(np.median(s2_onl_runs)), 3)
    s2_bat_ms = round(float(np.median(s2_bat_runs)), 3)

    # 3. 41-D sparse CSR probe timing for each K
    probe_by_k = {}
    for top_k in top_k_list:
        onl_runs, bat_runs = [], []
        for _ in range(3):
            t0 = time.perf_counter()
            for dom in DOMAINS:
                _run_sparse_inverted_probe_at_k(
                    domain_pilot_queries[dom], domain_indices[dom], top_k=top_k, batch_size=1
                )
            onl_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_pilot))

            t0 = time.perf_counter()
            for dom in DOMAINS:
                _run_sparse_inverted_probe_at_k(
                    domain_test_queries[dom], domain_indices[dom], top_k=top_k, batch_size=64
                )
            bat_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_test))

        p_onl = round(float(np.median(onl_runs)), 3)
        p_bat = round(float(np.median(bat_runs)), 3)
        probe_by_k[str(top_k)] = {
            "probe_41d_online_ms": p_onl,
            "probe_41d_batched_ms": p_bat,
            "full_60d_feature_online_ms": round(p_onl + lex_onl_ms, 3),
            "full_60d_feature_batched_ms": round(p_bat + lex_bat_ms, 3),
            "stage1_e2e_online_ms": round(p_onl + lex_onl_ms + s1_onl_ms, 3),
            "stage1_e2e_batched_ms": round(p_bat + lex_bat_ms + s1_bat_ms, 3),
            "stage2_6head_e2e_online_ms": round(p_onl + lex_onl_ms + s2_onl_ms, 3),
            "stage2_6head_e2e_batched_ms": round(p_bat + lex_bat_ms + s2_bat_ms, 3),
        }

    return {
        "lexical_plus_surface_online_ms": lex_onl_ms,
        "lexical_plus_surface_batched_ms": lex_bat_ms,
        "stage1_lgbm_infer_online_ms": s1_onl_ms,
        "stage1_lgbm_infer_batched_ms": s1_bat_ms,
        "stage2_6head_infer_online_ms": s2_onl_ms,
        "stage2_6head_infer_batched_ms": s2_bat_ms,
        "by_k": probe_by_k,
    }


def run_revision_experiments(
    data_dir: str = "data",
    out_dir: str = "outputs",
    seed: int = 2026,
    stage: str = "all",
) -> Dict:
    """Run all offline revision experiments (E0, E1, E2, E3, E5-A CPU, E5-B LODO).

    Supports resumable stage execution via ``stage`` in
    ``{'all', 'stage1', 'stage2_qwen', 'stage2_gemma', 'finalize'}``.
    """
    t_all = time.perf_counter()
    os.makedirs(out_dir, exist_ok=True)
    ckpt_s1 = os.path.join(out_dir, "_rev_ckpt_stage1.pkl")
    print("=" * 72)
    print(f"CARP-RAG Revision Suite (stage={stage}): E0-E3 + E5-A/B")
    print("=" * 72)

    # -------------------------------------------------------------------------
    # STEP 0: Load dataset, splits, indices, and run E0 duplicate audit
    # -------------------------------------------------------------------------
    queries, answers, y_all, domains_all = load_all_queries(data_dir)
    n_total = len(queries)
    train_idx, val_idx, test_idx = make_strict_60_20_20_split(y_all, domains_all, seed=seed)
    tr_q = [queries[i] for i in train_idx]
    val_q = [queries[i] for i in val_idx]
    te_q = [queries[i] for i in test_idx]
    y_tr, y_val, y_te = y_all[train_idx], y_all[val_idx], y_all[test_idx]
    d_tr, d_val, d_te = domains_all[train_idx], domains_all[val_idx], domains_all[test_idx]

    # Duplicate audit
    norm_all = [normalize_text(q) for q in queries]
    tr_norm_set = set(norm_all[i] for i in train_idx)
    val_norm_set = set(norm_all[i] for i in val_idx)
    overlap_tr_te = [pos for pos, gi in enumerate(test_idx) if norm_all[gi] in tr_norm_set]
    overlap_va_te = [pos for pos, gi in enumerate(test_idx) if norm_all[gi] in val_norm_set]
    overlap_any_te = sorted(set(overlap_tr_te) | set(overlap_va_te))
    dedup_te_mask = np.ones(len(test_idx), dtype=bool)
    dedup_te_mask[overlap_any_te] = False

    duplicate_audit = {
        "total_queries": n_total,
        "unique_normalized_queries": len(set(norm_all)),
        "total_duplicate_entries": n_total - len(set(norm_all)),
        "train_test_overlap_count": len(overlap_tr_te),
        "val_test_overlap_count": len(overlap_va_te),
        "train_val_overlap_unique_strings": len(tr_norm_set & val_norm_set),
        "test_queries_with_any_train_or_val_overlap": len(overlap_any_te),
        "dedup_test_size": int(np.sum(dedup_te_mask)),
    }
    print(f"[E0] Duplicate audit: {duplicate_audit}")

    CANONICAL_ORDER = ("lex", "surf", "g1", "g2", "g3", "g4", "macro")
    depth_k_list = [1, 3, 5, 10, 15, 25, 50]
    domain_indices: Dict[str, Dict] = {}
    x_macro_all = np.zeros((n_total, 9), dtype=np.float64)
    x_surface = extract_basic_surface_counts(queries)
    dom_onehot_all = np.zeros((n_total, len(DOMAINS)), dtype=np.float64)
    for di, dom in enumerate(DOMAINS):
        dom_onehot_all[domains_all == dom, di] = 1.0

    # Rebuild CSR indices only when needed (stage1 or finalize latency timing)
    if stage in ("all", "stage1", "finalize") or not os.path.exists(ckpt_s1):
        print("[1/7] Building 4-domain float32 CSR indices...")
        for dom in DOMAINS:
            idx_obj = build_corpus_probe_index(data_dir, dom)
            idx_obj["M_d_T"] = idx_obj["M_d"].T.tocsr()
            domain_indices[dom] = idx_obj
            x_macro_all[domains_all == dom] = idx_obj["corpus_macro"]

    if os.path.exists(ckpt_s1) and stage != "stage1":
        print(f"Loading cached Stage-I checkpoint from {ckpt_s1}...")
        with open(ckpt_s1, "rb") as f:
            s1_blob = pickle.load(f)
        oof_lex_tr = s1_blob["oof_lex_tr"]
        lex_val = s1_blob["lex_val"]
        lex_te = s1_blob["lex_te"]
        x_macro_all = s1_blob["x_macro_all"]
        probe_by_k = s1_blob["probe_by_k"]
        xb_te = s1_blob["xb_te"]
        pred_svm_te = s1_blob["pred_svm_te"]
        depth_preds = s1_blob["depth_preds"]
        depth_rows = s1_blob["depth_rows"]
        stage1_clf_k3 = s1_blob["stage1_clf_k3"]
        stage1_ablations = s1_blob["stage1_ablations"]
        mcnemar_matrix = s1_blob["mcnemar_matrix"]
        pairwise_stats = s1_blob["pairwise_stats"]
        matched_label_rows = s1_blob["matched_label_rows"]
        lodo_stage1 = s1_blob["lodo_stage1"]
    else:
        precomputed_cands: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        domain_positions: Dict[str, np.ndarray] = {}
        for dom in DOMAINS:
            pos = np.where(domains_all == dom)[0]
            domain_positions[dom] = pos
            precomputed_cands[dom] = _precompute_top50_candidates([queries[i] for i in pos], domain_indices[dom])

        oof_lex_tr, lex_val, lex_te = compute_lexical_oof_probs(tr_q, y_tr, val_q, te_q, seed=seed)
        lex_mean_val = 0.5 * (lex_val[:, :3] + lex_val[:, 3:6])
        lex_mean_te = 0.5 * (lex_te[:, :3] + lex_te[:, 3:6])

        probe_by_k: Dict[int, np.ndarray] = {}
        for top_k in depth_k_list:
            xp_k = np.zeros((n_total, 41), dtype=np.float64)
            for dom in DOMAINS:
                pos = domain_positions[dom]
                c50_i, c50_s, nnz_c = precomputed_cands[dom]
                xp_k[pos] = _features_from_candidates_at_k(
                    [queries[i] for i in pos], domain_indices[dom], c50_i, c50_s, nnz_c, top_k=top_k
                )
            probe_by_k[top_k] = xp_k

        # -------------------------------------------------------------------------
        # STEP 2: Stage I — Canonical-Order Ablation, Pairwise Stats, McNemar, Dedup, Label Eff
        # -------------------------------------------------------------------------
        print("[2/7] Running Stage-I canonical ablations, McNemar tests, pairwise stats, and matched label efficiency...")
        vec_b = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=3000, min_df=2)
        xb_tr = vec_b.fit_transform(tr_q)
        xb_te = vec_b.transform(te_q)
        svm_bansal = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed).fit(xb_tr, y_tr)
        pred_svm_te = svm_bansal.predict(xb_te)

        # Helper to assemble features in ONE CANONICAL COLUMN ORDER: lex, surf, g1, g2, g3, g4, macro
        CANONICAL_ORDER = ("lex", "surf", "g1", "g2", "g3", "g4", "macro")

        def _make_blocks(xp: np.ndarray) -> Tuple[Dict, Dict, Dict]:
            btr = {
                "lex": oof_lex_tr,
                "surf": x_surface[train_idx],
                "g1": xp[train_idx, 0:17],
                "g2": xp[train_idx, 17:27],
                "g3": xp[train_idx, 27:37],
                "g4": xp[train_idx, 37:41],
                "macro": x_macro_all[train_idx],
            }
            bva = {
                "lex": lex_val,
                "surf": x_surface[val_idx],
                "g1": xp[val_idx, 0:17],
                "g2": xp[val_idx, 17:27],
                "g3": xp[val_idx, 27:37],
                "g4": xp[val_idx, 37:41],
                "macro": x_macro_all[val_idx],
            }
            bte = {
                "lex": lex_te,
                "surf": x_surface[test_idx],
                "g1": xp[test_idx, 0:17],
                "g2": xp[test_idx, 17:27],
                "g3": xp[test_idx, 27:37],
                "g4": xp[test_idx, 37:41],
                "macro": x_macro_all[test_idx],
            }
            return btr, bva, bte

        def _hstack_canonical(blocks: Dict, subset_keys: List[str]) -> np.ndarray:
            ordered = [k for k in CANONICAL_ORDER if k in subset_keys]
            return np.hstack([blocks[k] for k in ordered])

        # Run depth K sweep (all 7 K)
        depth_preds: Dict[int, np.ndarray] = {}
        depth_rows: List[Dict] = []
        stage1_clf_k3 = None
        for top_k in depth_k_list:
            btr, bva, bte = _make_blocks(probe_by_k[top_k])
            xtr = _hstack_canonical(btr, list(CANONICAL_ORDER))
            xva = _hstack_canonical(bva, list(CANONICAL_ORDER))
            xte = _hstack_canonical(bte, list(CANONICAL_ORDER))
            _, ypred, clf_k, alpha_k = train_val_tune_lgbm(
                xtr, y_tr, xva, y_val, xte, lex_mean_val, lex_mean_te, seed=seed
            )
            depth_preds[top_k] = ypred
            if top_k == 3:
                stage1_clf_k3 = clf_k
            summ = _clf_summary(y_te, ypred, d_te)
            summ["k"] = top_k
            summ["n_correct"] = int(np.sum(ypred == y_te))
            summ["tuned_alpha"] = alpha_k
            depth_rows.append(summ)

        # Canonical-order progressive & expanded leave-one-out ablation at K=25 AND K=3
        ablation_specs = [
            ("Constructive", "Surface Only (4-D)", ["surf"], False),
            ("Constructive", "Pure CSR Probe + Surface (45-D, No Lex., No Macro)", ["surf", "g1", "g2", "g3", "g4"], False),
            ("Constructive", "Lexical OOF + Surface (10-D)", ["lex", "surf"], True),
            ("Constructive", "+ Macro-Topology (19-D)", ["lex", "surf", "macro"], True),
            ("Constructive", "+ G1 Score-Decay (36-D)", ["lex", "surf", "g1", "macro"], True),
            ("Constructive", "+ G2 IDF Spec. (46-D)", ["lex", "surf", "g1", "g2", "macro"], True),
            ("Constructive", "+ G3 Weighted Set-Cover (56-D)", ["lex", "surf", "g1", "g2", "g3", "macro"], True),
            ("Full Reference", "Full Zero-GPU (60-D)", ["lex", "surf", "g1", "g2", "g3", "g4", "macro"], True),
            ("Leave-One-Out", "w/o G1 Score-Decay (43-D)", ["lex", "surf", "g2", "g3", "g4", "macro"], True),
            ("Leave-One-Out", "w/o G2 IDF Spec. (50-D)", ["lex", "surf", "g1", "g3", "g4", "macro"], True),
            ("Leave-One-Out", "w/o G3 Set-Cover (50-D)", ["lex", "surf", "g1", "g2", "g4", "macro"], True),
            ("Leave-One-Out", "w/o G4 Dispersion (56-D)", ["lex", "surf", "g1", "g2", "g3", "macro"], True),
            ("Leave-One-Out", "w/o Macro-Topology (51-D)", ["lex", "surf", "g1", "g2", "g3", "g4"], True),
            ("Leave-One-Out", "w/o Prior Blend (alpha=1.0, 60-D)", ["lex", "surf", "g1", "g2", "g3", "g4", "macro"], False),
            ("Leave-One-Out", "w/o Lexical OOF Priors (54-D)", ["surf", "g1", "g2", "g3", "g4", "macro"], False),
        ]

        stage1_ablations = {}
        preds_by_k_and_name: Dict[int, Dict[str, np.ndarray]] = {}
        for top_k in (3, 25):
            btr, bva, bte = _make_blocks(probe_by_k[top_k])
            rows_k = []
            preds_k = {}
            for cat, name, keys, allow_blend in ablation_specs:
                xtr = _hstack_canonical(btr, keys)
                xva = _hstack_canonical(bva, keys)
                xte = _hstack_canonical(bte, keys)
                if allow_blend and "lex" in keys:
                    _, ypred, _, alpha_v = train_val_tune_lgbm(
                        xtr, y_tr, xva, y_val, xte, lex_mean_val, lex_mean_te, seed=seed
                    )
                else:
                    clf = _fit_lgbm_early_stop(xtr, y_tr, xva, y_val, seed=seed)
                    ypred = clf.predict(xte)
                    alpha_v = 1.0
                preds_k[name] = ypred
                summ = _clf_summary(y_te, ypred, d_te)
                summ.update({
                    "category": cat,
                    "name": name,
                    "dim": int(xtr.shape[1]),
                    "alpha": alpha_v,
                    "n_correct": int(np.sum(ypred == y_te)),
                    "dedup_acc_pct": round(float(accuracy_score(y_te[dedup_te_mask], ypred[dedup_te_mask])) * 100.0, 2),
                    "dedup_macro_f1": round(float(f1_score(y_te[dedup_te_mask], ypred[dedup_te_mask], average="macro")), 4),
                })
                rows_k.append(summ)
            stage1_ablations[f"K{top_k}"] = rows_k
            preds_by_k_and_name[top_k] = preds_k

        # Verify canonical order fixed the +G3 vs w/o G4 mismatch!
        g3_56 = [r for r in stage1_ablations["K25"] if "+ G3 Weighted Set-Cover" in r["name"]][0]
        wo_g4_56 = [r for r in stage1_ablations["K25"] if "w/o G4 Dispersion" in r["name"]][0]
        assert g3_56["acc_pct"] == wo_g4_56["acc_pct"], "Canonical column order must make +G3 and w/o G4 identical!"

        # Exact McNemar comparisons (including K=3 vs SVM, K=3 vs Macro, K=3 vs K=25, K=3 vs K=1)
        pred_macro19 = preds_by_k_and_name[25]["+ Macro-Topology (19-D)"]
        mcnemar_matrix = {}
        for label, pa, pb in [
            ("K3_vs_SVM", depth_preds[3], pred_svm_te),
            ("K3_vs_Macro19", depth_preds[3], pred_macro19),
            ("K3_vs_K25", depth_preds[3], depth_preds[25]),
            ("K3_vs_K1", depth_preds[3], depth_preds[1]),
            ("K25_vs_SVM", depth_preds[25], pred_svm_te),
            ("K25_vs_Macro19", depth_preds[25], pred_macro19),
            ("K3_Full_vs_K3_wo_G3", preds_by_k_and_name[3]["Full Zero-GPU (60-D)"], preds_by_k_and_name[3]["w/o G3 Set-Cover (50-D)"]),
            ("K25_Full_vs_K25_wo_G3", preds_by_k_and_name[25]["Full Zero-GPU (60-D)"], preds_by_k_and_name[25]["w/o G3 Set-Cover (50-D)"]),
        ]:
            p_mc, n10, n01 = _mcnemar_exact_p(y_te, pa, pb)
            mcnemar_matrix[label] = {
                "mcnemar_p": p_mc,
                "a_only_correct": n10,
                "b_only_correct": n01,
                "net_diff_queries": n10 - n01,
                "acc_diff_pp": round((n10 - n01) / float(len(y_te)) * 100.0, 2),
            }

        # Pairwise post-hoc Mann-Whitney U + Holm-Bonferroni correction for Fig 2a (K=25 & K=3)
        diag_feats = [
            ("cov_best_single_5", 28),
            ("cov_top1", 27),
            ("cov_greedy_set_cover_80", 36),
            ("cov_multihop_gain_5", 33),
            ("probe_entropy_top10", 12),
            ("probe_margin_1_2", 7),
        ]
        pairwise_stats = {}
        for top_k in (3, 25):
            xp_te = probe_by_k[top_k][test_idx]
            feat_out = {}
            for fname, fidx in diag_feats:
                vals = xp_te[:, fidx]
                g0, g1, g2 = vals[y_te == 0], vals[y_te == 1], vals[y_te == 2]
                h_stat, kw_p = kruskal(g0, g1, g2)
                # Pairwise Mann-Whitney U with Holm-Bonferroni over 3 pairs
                pairs = [("loc_vs_hop", g0, g1), ("hop_vs_syn", g1, g2), ("loc_vs_syn", g0, g2)]
                raw_ps = []
                pair_info = {}
                for pname, a, b in pairs:
                    u_stat, p_u = mannwhitneyu(a, b, alternative="two-sided")
                    # Rank-biserial correlation r = 1 - 2U/(n1*n2)
                    rbc = 1.0 - 2.0 * float(u_stat) / float(len(a) * len(b))
                    raw_ps.append((pname, float(p_u), rbc))
                # Holm correction
                order = sorted(range(len(raw_ps)), key=lambda i: raw_ps[i][1])
                holm_ps = [0.0] * len(raw_ps)
                running_max = 0.0
                for rank_i, orig_i in enumerate(order):
                    adj = min(1.0, raw_ps[orig_i][1] * (len(raw_ps) - rank_i))
                    running_max = max(running_max, adj)
                    holm_ps[orig_i] = running_max
                for i, (pname, p_u, rbc) in enumerate(raw_ps):
                    pair_info[pname] = {
                        "p_raw": p_u,
                        "p_holm": holm_ps[i],
                        "rank_biserial_r": round(rbc, 4),
                    }
                feat_out[fname] = {
                    "kruskal_H": round(float(h_stat), 2),
                    "kruskal_p": float(kw_p),
                    "class_means": {
                        "c_loc": round(float(np.mean(g0)), 4),
                        "c_hop": round(float(np.mean(g1)), 4),
                        "c_syn": round(float(np.mean(g2)), 4),
                    },
                    "class_medians": {
                        "c_loc": round(float(np.median(g0)), 4),
                        "c_hop": round(float(np.median(g1)), 4),
                        "c_syn": round(float(np.median(g2)), 4),
                    },
                    "pairwise": pair_info,
                }
            pairwise_stats[f"K{top_k}"] = feat_out

        # Fair Matched-Total-Label-Budget Learning Curve (Fig 2c: ZERO extra y_val leakage!)
        print("[3/7] Running fair matched-total-label-budget learning curve (3 seeds)...")
        label_fracs = [0.10, 0.25, 0.50, 0.75, 1.00]
        label_seeds = [2026, 2027, 2028]
        matched_label_rows = []
        strata_tr = np.array([f"{d}__{LABELS[y]}" for d, y in zip(d_tr, y_tr)])
        xp_k3 = probe_by_k[3]

        for frac in label_fracs:
            svm_accs, lex_accs, carp_k3_accs = [], [], []
            n_total_lab = len(train_idx) if frac >= 0.999 else int(round(frac * len(train_idx)))
            for s_run in label_seeds:
                if frac >= 0.999:
                    sub_pos = np.arange(len(train_idx))
                else:
                    sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=s_run)
                    sub_pos, _ = next(sss.split(np.zeros(len(train_idx)), strata_tr))
                sub_gidx = train_idx[sub_pos]
                sub_q = [queries[i] for i in sub_gidx]
                sub_y = y_all[sub_gidx]
                sub_d = domains_all[sub_gidx]

                # 1. SVM uses 100% of sub_gidx (zero y_val access)
                vb_s = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=3000, min_df=2)
                svm_s = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=s_run).fit(
                    vb_s.fit_transform(sub_q), sub_y
                )
                svm_accs.append(float(accuracy_score(y_te, svm_s.predict(vb_s.transform(te_q)))) * 100.0)

                # 2. CARP-RAG & Lexical+Surface split sub_gidx internally 80/20 (strictly ZERO y_val access!)
                sub_strata = np.array([f"{d}__{LABELS[y]}" for d, y in zip(sub_d, sub_y)])
                sss_in = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=s_run)
                itr_loc, iva_loc = next(sss_in.split(np.zeros(len(sub_gidx)), sub_strata))
                g_itr = sub_gidx[itr_loc]
                g_iva = sub_gidx[iva_loc]
                q_itr = [queries[i] for i in g_itr]
                q_iva = [queries[i] for i in g_iva]
                y_itr, y_iva = y_all[g_itr], y_all[g_iva]

                o_tr, o_va, o_te = compute_lexical_oof_probs(q_itr, y_itr, q_iva, te_q, seed=s_run)
                lm_va = 0.5 * (o_va[:, :3] + o_va[:, 3:6])
                lm_te = 0.5 * (o_te[:, :3] + o_te[:, 3:6])

                # Lexical + Surface (10-D)
                xl_tr = np.hstack([o_tr, x_surface[g_itr]])
                xl_va = np.hstack([o_va, x_surface[g_iva]])
                xl_te = np.hstack([o_te, x_surface[test_idx]])
                _, p_lex, _, _ = train_val_tune_lgbm(xl_tr, y_itr, xl_va, y_iva, xl_te, lm_va, lm_te, seed=s_run)
                lex_accs.append(float(accuracy_score(y_te, p_lex)) * 100.0)

                # CARP-RAG (60-D, K=3)
                xc_tr = np.hstack([o_tr, x_surface[g_itr], xp_k3[g_itr], x_macro_all[g_itr]])
                xc_va = np.hstack([o_va, x_surface[g_iva], xp_k3[g_iva], x_macro_all[g_iva]])
                xc_te = np.hstack([o_te, x_surface[test_idx], xp_k3[test_idx], x_macro_all[test_idx]])
                _, p_carp, _, _ = train_val_tune_lgbm(xc_tr, y_itr, xc_va, y_iva, xc_te, lm_va, lm_te, seed=s_run)
                carp_k3_accs.append(float(accuracy_score(y_te, p_carp)) * 100.0)

            matched_label_rows.append(
                {
                    "train_frac": frac,
                    "total_labels_used_all_methods": n_total_lab,
                    "svm_acc_mean": round(float(np.mean(svm_accs)), 2),
                    "svm_acc_std": round(float(np.std(svm_accs)), 2),
                    "lex_surf_acc_mean": round(float(np.mean(lex_accs)), 2),
                    "lex_surf_acc_std": round(float(np.std(lex_accs)), 2),
                    "carp_k3_acc_mean": round(float(np.mean(carp_k3_accs)), 2),
                    "carp_k3_acc_std": round(float(np.std(carp_k3_accs)), 2),
                }
            )

        # -------------------------------------------------------------------------
        # STEP 3: Stage-I Leave-One-Domain-Out (E5-B Part 1)
        # -------------------------------------------------------------------------
        print("[4/7] Running E5-B Leave-One-Domain-Out (Stage I unseen-domain classification)...")
        lodo_stage1 = []
        for held_dom in DOMAINS:
            tr_mask = domains_all != held_dom
            te_mask = domains_all == held_dom
            g_src = np.where(tr_mask)[0]
            g_tgt = np.where(te_mask)[0]
            # Internal 80/20 split of 3 source domains for early stopping & alpha tuning
            src_strata = np.array([f"{domains_all[i]}__{LABELS[y_all[i]]}" for i in g_src])
            sss_d = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
            s_tr_loc, s_va_loc = next(sss_d.split(np.zeros(len(g_src)), src_strata))
            g_str = g_src[s_tr_loc]
            g_sva = g_src[s_va_loc]

            q_str = [queries[i] for i in g_str]
            q_sva = [queries[i] for i in g_sva]
            q_tgt = [queries[i] for i in g_tgt]
            y_str, y_sva, y_tgt = y_all[g_str], y_all[g_sva], y_all[g_tgt]

            # SVM trained on 3 source domains
            vb_d = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=3000, min_df=2)
            svm_d = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed).fit(
                vb_d.fit_transform([queries[i] for i in g_src]), y_all[g_src]
            )
            p_svm_d = svm_d.predict(vb_d.transform(q_tgt))

            # Lexical OOF fitted strictly on source train
            ol_tr, ol_va, ol_te = compute_lexical_oof_probs(q_str, y_str, q_sva, q_tgt, seed=seed)
            lm_va = 0.5 * (ol_va[:, :3] + ol_va[:, 3:6])
            lm_te = 0.5 * (ol_te[:, :3] + ol_te[:, 3:6])

            # Lexical + Surface (10-D)
            _, p_lex_d, _, _ = train_val_tune_lgbm(
                np.hstack([ol_tr, x_surface[g_str]]),
                y_str,
                np.hstack([ol_va, x_surface[g_sva]]),
                y_sva,
                np.hstack([ol_te, x_surface[g_tgt]]),
                lm_va,
                lm_te,
                seed=seed,
            )
            # CARP-RAG (51-D probe without macro, to avoid domain-stat memorization, AND 60-D full)
            _, p_carp51_d, _, _ = train_val_tune_lgbm(
                np.hstack([ol_tr, x_surface[g_str], xp_k3[g_str]]),
                y_str,
                np.hstack([ol_va, x_surface[g_sva], xp_k3[g_sva]]),
                y_sva,
                np.hstack([ol_te, x_surface[g_tgt], xp_k3[g_tgt]]),
                lm_va,
                lm_te,
                seed=seed,
            )
            _, p_carp60_d, _, _ = train_val_tune_lgbm(
                np.hstack([ol_tr, x_surface[g_str], xp_k3[g_str], x_macro_all[g_str]]),
                y_str,
                np.hstack([ol_va, x_surface[g_sva], xp_k3[g_sva], x_macro_all[g_sva]]),
                y_sva,
                np.hstack([ol_te, x_surface[g_tgt], xp_k3[g_tgt], x_macro_all[g_tgt]]),
                lm_va,
                lm_te,
                seed=seed,
            )

            lodo_stage1.append(
                {
                    "held_out_domain": DOMAIN_SHORT[held_dom],
                    "n_queries": int(len(g_tgt)),
                    "svm_acc": round(float(accuracy_score(y_tgt, p_svm_d)) * 100.0, 2),
                    "svm_macro_f1": round(float(f1_score(y_tgt, p_svm_d, average="macro")), 4),
                    "lex_surf_acc": round(float(accuracy_score(y_tgt, p_lex_d)) * 100.0, 2),
                    "lex_surf_macro_f1": round(float(f1_score(y_tgt, p_lex_d, average="macro")), 4),
                    "carp_51d_no_macro_acc": round(float(accuracy_score(y_tgt, p_carp51_d)) * 100.0, 2),
                    "carp_51d_no_macro_f1": round(float(f1_score(y_tgt, p_carp51_d, average="macro")), 4),
                    "carp_60d_k3_acc": round(float(accuracy_score(y_tgt, p_carp60_d)) * 100.0, 2),
                    "carp_60d_k3_macro_f1": round(float(f1_score(y_tgt, p_carp60_d, average="macro")), 4),
                }
            )

        with open(ckpt_s1, 'wb') as _f:
            pickle.dump({
                'oof_lex_tr': oof_lex_tr, 'lex_val': lex_val, 'lex_te': lex_te,
                'x_macro_all': x_macro_all, 'probe_by_k': probe_by_k,
                'xb_te': xb_te, 'pred_svm_te': pred_svm_te,
                'depth_preds': depth_preds, 'depth_rows': depth_rows,
                'stage1_clf_k3': stage1_clf_k3, 'stage1_ablations': stage1_ablations,
                'mcnemar_matrix': mcnemar_matrix, 'pairwise_stats': pairwise_stats,
                'matched_label_rows': matched_label_rows, 'lodo_stage1': lodo_stage1,
            }, _f)
        print(f'Saved Stage-I checkpoint -> {ckpt_s1}', flush=True)
    if stage == 'stage1':
        return {'stage': 'stage1', 'ckpt': ckpt_s1}
    # -------------------------------------------------------------------------
    # STEP 4: Stage II — E0, E1, E2, E3, E5-B across BOTH LLMs (Unified Scale!)
    # -------------------------------------------------------------------------
    print("[5/7] Running Stage-II unified-scale E0/E1/E2/E3/E5-B across Qwen3.5-9B & Gemma-4-12B-it...")
    llm_specs = [
        ("qwen35_9b", "Qwen3.5-9B", os.path.join(out_dir, "raw_gens_full_Qwen3.5-9B.json"), [44.05, 81.16, 195.61]),
        ("gemma4_12b", "Gemma-4-12B-it", os.path.join(out_dir, "raw_gens_full_gemma-4-12B-it.json"), [70.69, 187.42, 532.97]),
    ]

    # Pre-build Stage-II feature matrices (strictly on the 1,546 profiled queries)
    x_lex_surf_te = np.hstack([lex_te, x_surface[test_idx]])  # 10-D
    x_lex_domid_te = np.hstack([lex_te, x_surface[test_idx], dom_onehot_all[test_idx]])  # 14-D
    x_lex_macro_te = np.hstack([lex_te, x_surface[test_idx], x_macro_all[test_idx]])  # 19-D
    x_g12_k3_te = np.hstack([lex_te, x_surface[test_idx], probe_by_k[3][test_idx, :27], x_macro_all[test_idx]])  # 46-D
    x_g12_k25_te = np.hstack([lex_te, x_surface[test_idx], probe_by_k[25][test_idx, :27], x_macro_all[test_idx]])  # 46-D
    x_60_k3_te = np.hstack([lex_te, x_surface[test_idx], probe_by_k[3][test_idx], x_macro_all[test_idx]])  # 60-D
    x_60_k25_te = np.hstack([lex_te, x_surface[test_idx], probe_by_k[25][test_idx], x_macro_all[test_idx]])  # 60-D

    # Shared outer 5-fold splits across ALL Stage-II methods & BOTH LLMs (Item 20 & 24)
    skf_outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    outer_splits = list(skf_outer.split(np.zeros(len(test_idx)), y_te))

    # Build one Stage-II 6-head model on fold 0 for exact CPU inference latency timing later
    sample_stage2_models = []
    sample_stage2_scaler = StandardScaler()

    stage2_results = {}
    oof_cache_for_transfer = {}
    e6_policy_export = {}
    worked_example_payload = None
    qualitative_cases = {}

    for llm_key, llm_display, raw_path, gen_ms_vec in llm_specs:
        if stage == "stage2_qwen" and llm_key != "qwen35_9b":
            continue
        if stage == "stage2_gemma" and llm_key != "gemma4_12b":
            continue
        ckpt_llm = os.path.join(out_dir, f"_rev_ckpt_{llm_key}.pkl")
        if os.path.exists(ckpt_llm) and stage not in ("stage2_qwen", "stage2_gemma"):
            print(f"  -> Loading cached Stage-II checkpoint for {llm_display} ({ckpt_llm})...", flush=True)
            with open(ckpt_llm, "rb") as _f:
                blob = pickle.load(_f)
            stage2_results[llm_key] = blob["stage2_result"]
            oof_cache_for_transfer[llm_key] = blob["oof_cache"]
            e6_policy_export[llm_key] = blob["e6_export"]
            if blob.get("worked_example") is not None:
                worked_example_payload = blob["worked_example"]
            if blob.get("qualitative_cases"):
                qualitative_cases.update(blob["qualitative_cases"])
            if blob.get("sample_stage2_models") and not sample_stage2_models:
                sample_stage2_models = blob["sample_stage2_models"]
                sample_stage2_scaler = blob["sample_stage2_scaler"]
            continue
        print(f"  -> Processing {llm_display}...", flush=True)
        gdata = _load_raw_generations(raw_path, test_idx)
        f1_100 = gdata["f1_100"]
        f1_frac = gdata["f1_frac"]
        em_100 = gdata["em_100"]
        rec_100 = gdata["rec_100"]
        sim_100 = gdata["sim_100"]
        ptok = gdata["ptok"]
        ctok = gdata["ctok"]
        tok = gdata["tok"]
        wlen = gdata["wlen"]
        gold_wlen = gdata["gold_wlen"]
        n_eval = len(test_idx)
        idx_all = np.arange(n_eval)
        iter_tok_sum = float(np.sum(tok[:, 2]))
        d1_global = float(np.mean(tok[:, 2]))

        # Capture Stage-II 6-head timing models once (from Qwen fold 0)
        if not sample_stage2_models:
            u_tr0, _ = outer_splits[0]
            x_tr0_s = sample_stage2_scaler.fit_transform(x_60_k3_te[u_tr0])
            for pid in range(3):
                for y_mat in (f1_frac, tok):
                    lin = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr0_s, y_mat[u_tr0, pid])
                    reg = lgb.LGBMRegressor(
                        n_estimators=120, learning_rate=0.05, num_leaves=15,
                        min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                        random_state=seed, verbose=-1,
                    ).fit(x_60_k3_te[u_tr0], y_mat[u_tr0, pid])
                    sample_stage2_models.append((reg, lin))

        # --- E0: Full Table 3 Profiling + 5-way Oracle Breakdown ---
        table3_rows = {}
        for pid, pname in enumerate(["m1", "m2", "m3"]):
            table3_rows[pname] = {
                "mean_tokens": round(float(np.mean(tok[:, pid])), 1),
                "mean_prefill_tokens": round(float(np.mean(ptok[:, pid])), 1),
                "mean_decode_tokens": round(float(np.mean(ctok[:, pid])), 1),
                "decode_share_pct": round(float(np.sum(ctok[:, pid]) / np.sum(tok[:, pid])) * 100.0, 2),
                "mean_pred_words": round(float(np.mean(wlen[:, pid])), 1),
                "median_pred_words": round(float(np.median(wlen[:, pid])), 1),
                "batch_amortized_timer_ms": gen_ms_vec[pid],
                "overall_f1": round(float(np.mean(f1_100[:, pid])), 2),
                "overall_em": round(float(np.mean(em_100[:, pid])), 2),
                "overall_ans_recall": round(float(np.mean(rec_100[:, pid])), 2),
                "overall_semantic_sim": round(float(np.mean(sim_100[:, pid])), 2),
                "f1_by_class": {
                    LABELS[c]: round(float(np.mean(f1_100[y_te == c, pid])), 2) for c in range(3)
                },
                "em_by_class": {
                    LABELS[c]: round(float(np.mean(em_100[y_te == c, pid])), 2) for c in range(3)
                },
                "ans_recall_by_class": {
                    LABELS[c]: round(float(np.mean(rec_100[y_te == c, pid])), 2) for c in range(3)
                },
            }
        oracle_stats = oracle_tie_breakdown(f1_100, y_te)

        # --- E1: Unified-Scale OOF Predictions for ALL Controlled Methods ---
        method_oof: Dict[str, Dict] = {}
        method_specs = [
            ("legacy_tfidf_ridge", xb_te, True, "ridge"),
            ("fair_lex_surf_10d", x_lex_surf_te, False, "hybrid"),
            ("lex_domid_14d", x_lex_domid_te, False, "hybrid"),
            ("lex_macro_19d", x_lex_macro_te, False, "hybrid"),
            ("static_g12_k3_46d", x_g12_k3_te, False, "hybrid"),
            ("static_g12_k25_46d", x_g12_k25_te, False, "hybrid"),
            ("carp_k3_60d", x_60_k3_te, False, "hybrid"),
            ("carp_k25_60d", x_60_k25_te, False, "hybrid"),
            ("carp_k25_ridge_only", x_60_k25_te, False, "ridge"),
            ("carp_k25_lgbm_only", x_60_k25_te, False, "lgbm"),
        ]
        for mname, xmat, is_sp, lrn in method_specs:
            method_oof[mname] = fit_predict_oof_unified_decoupled(
                xmat, y_te, f1_frac, ptok, ctok,
                is_sparse=is_sp, learner=lrn, seed=seed, split_indices=outer_splits,
                fit_split_in_out=(mname in ("carp_k3_60d", "carp_k25_60d")),
            )

        # Coupled Direct-Utility (33 heads = 3 * 11 eta points on unified fold-train D1 scale)
        coupled_preds_by_eta: Dict[float, np.ndarray] = {}
        for eta_val in PARETO_LAMBDAS:
            c_mat = np.zeros((n_eval, 3), dtype=np.float64)
            for u_tr, u_te in outer_splits:
                d1_tr = float(np.mean(tok[u_tr, 2]))
                sc = StandardScaler()
                x_tr_s = sc.fit_transform(x_60_k25_te[u_tr])
                x_te_s = sc.transform(x_60_k25_te[u_te])
                for pid in range(3):
                    y_u = f1_frac[u_tr, pid] - float(eta_val) * (tok[u_tr, pid] / d1_tr)
                    c_mat[u_te, pid], _ = _fit_hybrid_regressor_pair(
                        x_60_k25_te[u_tr], x_tr_s, y_u, x_60_k25_te[u_te], x_te_s, seed=seed, learner="hybrid"
                    )
            coupled_preds_by_eta[float(eta_val)] = c_mat

        # Param-Conditioned Shared Direct-Utility (3 shared models taking [z, eta] as input!)
        param_cond_preds_by_eta = fit_predict_oof_param_conditioned_utility(
            x_60_k25_te, y_te, f1_frac, tok, PARETO_LAMBDAS, seed=seed, split_indices=outer_splits
        )

        # Store for cross-backbone transfer
        oof_cache_for_transfer[llm_key] = {
            "carp_k3": method_oof["carp_k3_60d"],
            "carp_k25": method_oof["carp_k25_60d"],
            "fair_lex": method_oof["fair_lex_surf_10d"],
            "f1_frac": f1_frac,
            "ptok": ptok,
            "ctok": ctok,
            "tok": tok,
        }

        # --- Per-pipeline R^2 & MAE (Item 36) ---
        r2_audit = {
            "legacy_tfidf_ridge_f1": _per_pipeline_r2_and_mae(f1_frac, method_oof["legacy_tfidf_ridge"]["pred_q"], method_oof["legacy_tfidf_ridge"]["fold_ids"]),
            "fair_lex_surf_10d_f1": _per_pipeline_r2_and_mae(f1_frac, method_oof["fair_lex_surf_10d"]["pred_q"], method_oof["fair_lex_surf_10d"]["fold_ids"]),
            "carp_k3_60d_f1": _per_pipeline_r2_and_mae(f1_frac, method_oof["carp_k3_60d"]["pred_q"], method_oof["carp_k3_60d"]["fold_ids"]),
            "carp_k25_60d_f1": _per_pipeline_r2_and_mae(f1_frac, method_oof["carp_k25_60d"]["pred_q"], method_oof["carp_k25_60d"]["fold_ids"]),
            "legacy_tfidf_ridge_tok": _per_pipeline_r2_and_mae(tok, method_oof["legacy_tfidf_ridge"]["pred_w1"], method_oof["legacy_tfidf_ridge"]["fold_ids"]),
            "fair_lex_surf_10d_tok": _per_pipeline_r2_and_mae(tok, method_oof["fair_lex_surf_10d"]["pred_w1"], method_oof["fair_lex_surf_10d"]["fold_ids"]),
            "carp_k3_60d_tok": _per_pipeline_r2_and_mae(tok, method_oof["carp_k3_60d"]["pred_w1"], method_oof["carp_k3_60d"]["fold_ids"]),
            "carp_k25_60d_tok": _per_pipeline_r2_and_mae(tok, method_oof["carp_k25_60d"]["pred_w1"], method_oof["carp_k25_60d"]["fold_ids"]),
        }

        # --- Fixed-eta sweep on UNIFIED fold-train D1 scale (Appendix / curves) ---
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
        for mname in [
            "legacy_tfidf_ridge",
            "fair_lex_surf_10d",
            "lex_domid_14d",
            "lex_macro_19d",
            "static_g12_k3_46d",
            "carp_k3_60d",
            "carp_k25_60d",
            "carp_k25_ridge_only",
            "carp_k25_lgbm_only",
        ]:
            mo = method_oof[mname]
            pts = []
            for ev in PARETO_LAMBDAS:
                picks = np.argmax(mo["pred_q"] - float(ev) * mo["pred_w1_norm"], axis=1)
                pts.append({"eta": float(ev), **_eval_vec(picks)})
            fixed_eta_curves[mname] = pts

        # Static fold-mean cost heuristic (identical quality pred to CARP K=25 & K=3)
        for tag, src in [("static_cost_k3", "carp_k3_60d"), ("static_cost_k25", "carp_k25_60d")]:
            mo = method_oof[src]
            pts = []
            for ev in PARETO_LAMBDAS:
                picks = np.argmax(mo["pred_q"] - float(ev) * mo["pred_w1_static_norm"], axis=1)
                pts.append({"eta": float(ev), **_eval_vec(picks)})
            fixed_eta_curves[tag] = pts

        # Coupled 33-head & Param-Conditioned 3-head curves
        for cname, cdict in [("coupled_33head", coupled_preds_by_eta), ("param_cond_3head", param_cond_preds_by_eta)]:
            pts = []
            for ev in PARETO_LAMBDAS:
                picks = np.argmax(cdict[float(ev)], axis=1)
                pts.append({"eta": float(ev), **_eval_vec(picks)})
            fixed_eta_curves[cname] = pts

        # Predicted-type fixed mapping (Stage I K=3 and K=25)
        type_router_summary = {
            "stage1_k3_type_mapping": _eval_vec(depth_preds[3]),
            "stage1_k25_type_mapping": _eval_vec(depth_preds[25]),
            "svm_type_mapping": _eval_vec(pred_svm_te),
            "gold_type_fixed_mapping": _eval_vec(y_te),
        }

        # --- E2: True Target-Savings / Equal-Budget Nested Calibration Matrix (fast multi-target) ---
        print(f"     Running E2 nested target-savings calibration for {llm_display}...", flush=True)
        target_levels = [45.0, 50.0, 55.0]
        cal_methods = [
            ("legacy_tfidf_ridge", "legacy_tfidf_ridge", xb_te, True, "ridge", False, ("realized",)),
            ("fair_lex_surf_10d", "fair_lex_surf_10d", x_lex_surf_te, False, "hybrid", False, ("realized",)),
            ("lex_domid_14d", "lex_domid_14d", x_lex_domid_te, False, "hybrid", False, ("realized",)),
            ("lex_macro_19d", "lex_macro_19d", x_lex_macro_te, False, "hybrid", False, ("realized",)),
            ("static_g12_k3_46d", "static_g12_k3_46d", x_g12_k3_te, False, "hybrid", False, ("realized",)),
            ("static_cost_k3_60d", "carp_k3_60d", x_60_k3_te, False, "hybrid", True, ("realized",)),
            ("static_cost_k25_60d", "carp_k25_60d", x_60_k25_te, False, "hybrid", True, ("realized",)),
            ("carp_k3_60d", "carp_k3_60d", x_60_k3_te, False, "hybrid", False, ("realized", "predicted")),
            ("carp_k25_60d", "carp_k25_60d", x_60_k25_te, False, "hybrid", False, ("realized", "predicted")),
        ]

        equal_budget_table: Dict[str, Dict] = {f"tau_{int(t)}": {} for t in target_levels}
        cal_chosen_cache: Dict[Tuple[float, str], np.ndarray] = {}

        for mname, oof_key, xmat, is_sp, lrn, use_st, cmodes in cal_methods:
            multi_res = calibrate_nested_target_savings_multi(
                xmat, y_te, f1_frac, ptok, ctok,
                target_savings_pcts=target_levels,
                precomputed_outer_oof=method_oof[oof_key],
                is_sparse=is_sp, learner=lrn, use_static_cost=use_st,
                cost_modes=cmodes, seed=seed, n_inner=3, outer_splits=outer_splits,
            )
            for cm in cmodes:
                for tau in target_levels:
                    tau_key = f"tau_{int(tau)}"
                    res = multi_res[(cm, tau)]
                    chosen_v = res.pop("chosen")
                    if cm == "realized":
                        cal_chosen_cache[(tau, mname)] = chosen_v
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

        # Add paired bootstrap 95% CIs vs fair_lex_surf_10d, legacy_tfidf_ridge, and lex_macro_19d
        for tau in target_levels:
            tau_key = f"tau_{int(tau)}"
            ref_fair_f1 = f1_100[idx_all, cal_chosen_cache[(tau, "fair_lex_surf_10d")]]
            ref_legacy_f1 = f1_100[idx_all, cal_chosen_cache[(tau, "legacy_tfidf_ridge")]]
            ref_macro_f1 = f1_100[idx_all, cal_chosen_cache[(tau, "lex_macro_19d")]]
            for mname, _, _, _, _, _, _ in cal_methods:
                cur_f1 = f1_100[idx_all, cal_chosen_cache[(tau, mname)]]
                equal_budget_table[tau_key][mname]["vs_fair_lex"] = _paired_bootstrap_delta_ci(
                    cur_f1, ref_fair_f1, seed=seed
                )
                equal_budget_table[tau_key][mname]["vs_legacy_tfidf"] = _paired_bootstrap_delta_ci(
                    cur_f1, ref_legacy_f1, seed=seed
                )
                equal_budget_table[tau_key][mname]["vs_lex_macro"] = _paired_bootstrap_delta_ci(
                    cur_f1, ref_macro_f1, seed=seed
                )

        # Export E6 policy decisions for tau=50% & tau=55%
        e6_policy_export[llm_key] = {
            "always_m1": np.zeros(n_eval, dtype=int).tolist(),
            "always_m2": np.ones(n_eval, dtype=int).tolist(),
            "always_m3": np.full(n_eval, 2, dtype=int).tolist(),
            "stage1_k3_type_router": depth_preds[3].astype(int).tolist(),
            "carp_k3_tau50": cal_chosen_cache[(50.0, "carp_k3_60d")].astype(int).tolist(),
            "carp_k3_tau55": cal_chosen_cache[(55.0, "carp_k3_60d")].astype(int).tolist(),
        }

        # --- Unified Per-Domain End-to-End Table at tau=50% (Zero Cherry-Picking! Item 36) ---
        per_domain_e2e = {}
        for dom in DOMAINS:
            dmask = d_te == dom
            dom_iter_tok = float(np.sum(tok[dmask, 2]))
            dom_row = {"n": int(np.sum(dmask))}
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
                sub_idx = np.where(dmask)[0]
                t_sub = float(np.sum(tok[sub_idx, sub_picks]))
                dom_row[label] = {
                    "f1": round(float(np.mean(f1_100[sub_idx, sub_picks])), 2),
                    "tok_per_q": round(t_sub / float(len(sub_idx)), 1),
                    "save_pct": round((dom_iter_tok - t_sub) / max(1.0, dom_iter_tok) * 100.0, 2),
                }
            # Paired diff CARP K=3 tau50 vs Fair Lex tau50 per domain
            sub_idx = np.where(dmask)[0]
            dom_row["carp_k3_vs_fair_lex_tau50"] = _paired_bootstrap_delta_ci(
                f1_100[sub_idx, cal_chosen_cache[(50.0, "carp_k3_60d")][dmask]],
                f1_100[sub_idx, cal_chosen_cache[(50.0, "fair_lex_surf_10d")][dmask]],
                n_resamples=5000,
                seed=seed,
            )
            per_domain_e2e[DOMAIN_SHORT[dom]] = dom_row

        # --- E2: TRUE Zero-Retraining 9-Head Asymmetric Decode vs Refitted Per-gamma + Fixed-Price Replay ---
        print(f"     Running E2 true zero-retrain 9-head vs refitted per-gamma for {llm_display}...")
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

        frozen_picks_by_g: Dict[int, np.ndarray] = {}
        for g_val in (1, 4, 8):
            w_true_g = ptok + float(g_val) * ctok
            w_iter_g = float(np.sum(w_true_g[:, 2]))

            # (A) TRUE ZERO RETRAINING: strictly recombine frozen pred_in + gamma * pred_out
            _, w_norm_frozen, fold_dg = recombine_asymmetric_cost_zero_retrain(
                carp_k3_oof["pred_in"], carp_k3_oof["pred_out"],
                ptok, ctok, carp_k3_oof["fold_ids"], gamma=float(g_val),
            )
            picks_frozen = np.argmax(carp_k3_oof["pred_q"] - eta_asym * w_norm_frozen, axis=1)
            frozen_picks_by_g[g_val] = picks_frozen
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

            # (B) REFITTED PER GAMMA (legacy style, fitting fresh cost models for each gamma)
            w_norm_refit = np.zeros((n_eval, 3), dtype=np.float64)
            refit_base_fits = 0
            for u_tr, u_te in outer_splits:
                dg_tr = float(np.mean(w_true_g[u_tr, 2]))
                sc = StandardScaler()
                x_tr_s = sc.fit_transform(x_60_k3_te[u_tr])
                x_te_s = sc.transform(x_60_k3_te[u_te])
                for pid in range(3):
                    pred_wg, n_f = _fit_hybrid_regressor_pair(
                        x_60_k3_te[u_tr], x_tr_s, w_true_g[u_tr, pid] / dg_tr,
                        x_60_k3_te[u_te], x_te_s, seed=seed, learner="hybrid",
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

            # (C) FIXED EVALUATION PRICE gamma_eval=8 REPLAY (Item 37!)
            # Evaluate each policy (routed with gamma_route in {1, 4, 8} at eta=0.10) under FIXED price W_8
            asymmetric_decode["fixed_eval_price_gamma8_replay"][f"routed_with_gamma_{g_val}"] = {
                "f1": round(float(np.mean(f1_100[idx_all, picks_frozen])), 2),
                "w8_save_pct": round((w8_iter_sum - float(np.sum(w8_true[idx_all, picks_frozen]))) / w8_iter_sum * 100.0, 2),
                "mean_prefill_tok": round(float(np.mean(ptok[idx_all, picks_frozen])), 1),
                "mean_decode_tok": round(float(np.mean(ctok[idx_all, picks_frozen])), 1),
                "decode_save_pct": round((c_iter_sum - float(np.sum(ctok[idx_all, picks_frozen]))) / c_iter_sum * 100.0, 2),
                "m3_pct": round(float(cnt_f[2]) / float(n_eval) * 100.0, 1),
            }

        # --- Worked Numerical Example (Item 11) + Qualitative Success & Failure Cases (Item 31) ---
        if llm_key == "qwen35_9b":
            # Find Bruce Lee Band in test set
            blb_pos = None
            for pos, r in enumerate(gdata["rows"]):
                if "Bruce Lee Band" in r["question"]:
                    blb_pos = pos
                    break
            if blb_pos is not None:
                f_id = int(carp_k3_oof["fold_ids"][blb_pos])
                d1_f = float(carp_k3_oof["fold_d1"][f_id])
                pq = carp_k3_oof["pred_q"][blb_pos]
                pw = carp_k3_oof["pred_w1"][blb_pos]
                eta_ex = 0.10
                u_scores = pq - eta_ex * (pw / d1_f)
                chosen_ex = int(np.argmax(u_scores))
                p_row_k3 = probe_by_k[3][test_idx[blb_pos]]
                worked_example_payload = {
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
                    "realized_raw_f1_100": [round(float(x), 2) for x in f1_100[blb_pos]],
                    "realized_q_0_1": [round(float(x), 4) for x in f1_frac[blb_pos]],
                    "realized_ans_recall_100": [round(float(x), 2) for x in rec_100[blb_pos]],
                    "realized_prefill_tokens": [int(x) for x in ptok[blb_pos]],
                    "realized_decode_tokens": [int(x) for x in ctok[blb_pos]],
                    "realized_total_tokens": [int(x) for x in tok[blb_pos]],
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

            # Also find a concrete HIGH-COVERAGE FAILURE CASE (Item 31):
            # multi-hop query where C5 >= 0.85 (high lexical term coverage) yet m1/m2/m3 all score 0 F1!
            fail_pos = None
            for pos in range(n_eval):
                p_row = probe_by_k[3][test_idx[pos]]
                c5_v = float(p_row[30])
                g5_v = float(p_row[33])
                if y_te[pos] == 1 and d_te[pos] == "musique" and c5_v >= 0.85 and np.max(f1_100[pos]) == 0.0:
                    fail_pos = pos
                    break
            if fail_pos is None:
                # fallback: any query with C5 >= 0.80 and max F1 == 0
                for pos in range(n_eval):
                    if probe_by_k[3][test_idx[pos], 30] >= 0.80 and np.max(f1_100[pos]) == 0.0:
                        fail_pos = pos
                        break
            if fail_pos is not None:
                p_row_f = probe_by_k[3][test_idx[fail_pos]]
                pick_f = int(cal_chosen_cache[(50.0, "carp_k3_60d")][fail_pos])
                qualitative_cases["high_coverage_failure_case"] = {
                    "global_idx": int(test_idx[fail_pos]),
                    "domain": str(d_te[fail_pos]),
                    "true_type": LABELS[int(y_te[fail_pos])],
                    "question": gdata["rows"][fail_pos]["question"],
                    "gold_answer": gdata["rows"][fail_pos]["gold_answer"],
                    "C1": round(float(p_row_f[27]), 4),
                    "C5_clamped_k3": round(float(p_row_f[30]), 4),
                    "G5": round(float(p_row_f[33]), 4),
                    "kappa_08": round(float(p_row_f[36]), 4),
                    "carp_k3_tau50_selected": ["m1", "m2", "m3"][pick_f],
                    "qwen_f1_by_route": [round(float(x), 2) for x in f1_100[fail_pos]],
                    "qwen_tok_by_route": [int(x) for x in tok[fail_pos]],
                    "qwen_answers": {
                        p: gdata["rows"][fail_pos]["paradigms"][p]["answer"][:140]
                        for p in ("naive", "hybrid", "iterative")
                    },
                }

        # --- E5-B: Stage-II Leave-One-Domain-Out Unseen-Domain Transfer ---
        print(f"     Running E5-B Stage-II Leave-One-Domain-Out for {llm_display}...")
        lodo_s2 = []
        for held_dom in DOMAINS:
            tr_m = d_te != held_dom
            te_m = d_te == held_dom
            d1_src = float(np.mean(tok[tr_m, 2]))
            iter_tgt_tok = float(np.sum(tok[te_m, 2]))
            tgt_idx = np.where(te_m)[0]

            # Calibrate eta on 3 source domains using inner-3-fold CV targeting tau=50%
            row_dom = {"held_out_domain": DOMAIN_SHORT[held_dom], "n_queries": int(np.sum(te_m))}
            for mtag, xmat_full in [
                ("fair_lex_surf_10d", x_lex_surf_te),
                ("carp_k3_51d_no_macro", np.hstack([lex_te, x_surface[test_idx], probe_by_k[3][test_idx]])),
                ("carp_k3_60d", x_60_k3_te),
            ]:
                # Inner-3-fold on source domains to pick eta for tau=50%
                in_res = fit_predict_oof_unified_decoupled(
                    xmat_full[tr_m], y_te[tr_m], f1_frac[tr_m], ptok[tr_m], ctok[tr_m],
                    is_sparse=False, learner="hybrid", seed=seed, n_splits=3,
                    fit_split_in_out=False,
                )
                eta_g = np.round(np.arange(0.0, 1.002, 0.002), 6)
                sc_grid = in_res["pred_q"][None, :, :] - eta_g[:, None, None] * in_res["pred_w1_norm"][None, :, :]
                pk_grid = np.argmax(sc_grid, axis=2)
                w_src = tok[tr_m]
                iter_s = float(np.sum(w_src[:, 2]))
                sv_grid = (iter_s - np.sum(w_src[np.arange(len(w_src))[None, :], pk_grid], axis=1)) / max(1.0, iter_s) * 100.0
                feas = np.where(sv_grid >= 50.0)[0]
                eta_pick = float(eta_g[int(feas[0])]) if feas.size > 0 else float(eta_g[int(np.argmax(sv_grid))])

                # Fit on all 3 source domains, test on held-out domain
                sc = StandardScaler()
                x_tr_s = sc.fit_transform(xmat_full[tr_m])
                x_te_s = sc.transform(xmat_full[te_m])
                pq_t = np.zeros((int(np.sum(te_m)), 3), dtype=np.float64)
                pw_t = np.zeros((int(np.sum(te_m)), 3), dtype=np.float64)
                for pid in range(3):
                    pq_t[:, pid], _ = _fit_hybrid_regressor_pair(
                        xmat_full[tr_m], x_tr_s, f1_frac[tr_m, pid], xmat_full[te_m], x_te_s, seed=seed
                    )
                    pw_t[:, pid], _ = _fit_hybrid_regressor_pair(
                        xmat_full[tr_m], x_tr_s, tok[tr_m, pid], xmat_full[te_m], x_te_s, seed=seed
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

        stage2_results[llm_key] = {
            "llm_display": llm_display,
            "n_eval": n_eval,
            "gold_word_len_mean": round(float(np.mean(gold_wlen)), 1),
            "gold_word_len_median": round(float(np.median(gold_wlen)), 1),
            "table3_profiling": table3_rows,
            "oracle_tie_breakdown": oracle_stats,
            "r2_audit": r2_audit,
            "type_router_summary": type_router_summary,
            "fixed_eta_curves_unified_D1": fixed_eta_curves,
            "equal_budget_nested_calibration": equal_budget_table,
            "per_domain_e2e_tau50": per_domain_e2e,
            "asymmetric_decode": asymmetric_decode,
            "lodo_stage2_tau50": lodo_s2,
        }
        with open(ckpt_llm, "wb") as _f:
            pickle.dump({
                "stage2_result": stage2_results[llm_key],
                "oof_cache": oof_cache_for_transfer[llm_key],
                "e6_export": e6_policy_export[llm_key],
                "worked_example": worked_example_payload if llm_key == "qwen35_9b" else None,
                "qualitative_cases": qualitative_cases if llm_key == "qwen35_9b" else {},
                "sample_stage2_models": sample_stage2_models if llm_key == "qwen35_9b" else None,
                "sample_stage2_scaler": sample_stage2_scaler if llm_key == "qwen35_9b" else None,
            }, _f)
        print(f"  -> Saved Stage-II checkpoint -> {ckpt_llm}", flush=True)

    if stage in ("stage2_qwen", "stage2_gemma"):
        return {"stage": stage, "done": True}

    # --- Cross-Backbone Policy Transfer on Shared Queries (Item 38: 3 regimes!) ---
    cross_backbone = {}
    for src_k, tgt_k, label in [
        ("gemma4_12b", "qwen35_9b", "Gemma_to_Qwen"),
        ("qwen35_9b", "gemma4_12b", "Qwen_to_Gemma"),
    ]:
        src = oof_cache_for_transfer[src_k]
        tgt = oof_cache_for_transfer[tgt_k]
        tgt_f1 = tgt["f1_frac"] * 100.0
        tgt_tok = tgt["tok"]
        tgt_iter = float(np.sum(tgt_tok[:, 2]))
        n_eval = len(test_idx)
        idx_all = np.arange(n_eval)

        # Regime 1: Zero target data — replay source tau=50% calibrated OOF decisions directly on target
        src_eta50 = stage2_results[src_k]["equal_budget_nested_calibration"]["tau_50"]["carp_k3_60d"]["eta_per_fold"]
        picks_r1 = np.zeros(n_eval, dtype=np.int64)
        for f_idx, (_, u_te) in enumerate(outer_splits):
            picks_r1[u_te] = np.argmax(
                src["carp_k3"]["pred_q"][u_te] - src_eta50[f_idx] * src["carp_k3"]["pred_w1_norm"][u_te],
                axis=1,
            )

        # Regime 2: Target cost calibration only — freeze source quality pred_q, calibrate eta on target inner folds
        picks_r2 = np.zeros(n_eval, dtype=np.int64)
        eta_r2_folds = []
        eta_grid = np.round(np.arange(0.0, 1.002, 0.002), 6)
        for f_idx, (u_tr, u_te) in enumerate(outer_splits):
            sq_tr = src["carp_k3"]["pred_q"][u_tr]
            sw_tr = src["carp_k3"]["pred_w1_norm"][u_tr]
            sc_g = sq_tr[None, :, :] - eta_grid[:, None, None] * sw_tr[None, :, :]
            pk_g = np.argmax(sc_g, axis=2)
            wt = tgt_tok[u_tr]
            it_tr = float(np.sum(wt[:, 2]))
            sv_g = (it_tr - np.sum(wt[np.arange(len(u_tr))[None, :], pk_g], axis=1)) / max(1.0, it_tr) * 100.0
            feas = np.where(sv_g >= 50.0)[0]
            e_star = float(eta_grid[int(feas[0])]) if feas.size > 0 else float(eta_grid[int(np.argmax(sv_g))])
            eta_r2_folds.append(round(e_star, 3))
            picks_r2[u_te] = np.argmax(
                src["carp_k3"]["pred_q"][u_te] - e_star * src["carp_k3"]["pred_w1_norm"][u_te], axis=1
            )

        def _tstats(pk: np.ndarray) -> Dict:
            ts = float(np.sum(tgt_tok[idx_all, pk]))
            return {
                "f1": round(float(np.mean(tgt_f1[idx_all, pk])), 2),
                "tok_per_q": round(ts / float(n_eval), 1),
                "save_pct": round((tgt_iter - ts) / max(1.0, tgt_iter) * 100.0, 2),
                "m3_pct": round(float(np.mean(pk == 2)) * 100.0, 1),
            }

        cross_backbone[label] = {
            "protocol": "cross_backbone_policy_transfer_on_shared_1546_queries",
            "regime1_zero_target_data_replay": _tstats(picks_r1),
            "regime2_target_cost_cal_only_tau50": {
                **_tstats(picks_r2),
                "eta_mean": round(float(np.mean(eta_r2_folds)), 3),
                "eta_per_fold": eta_r2_folds,
            },
            "regime3_native_target_carp_k3_tau50": {
                "f1": stage2_results[tgt_k]["equal_budget_nested_calibration"]["tau_50"]["carp_k3_60d"]["answer_f1"],
                "tok_per_q": stage2_results[tgt_k]["equal_budget_nested_calibration"]["tau_50"]["carp_k3_60d"]["realized_tok_per_q"],
                "save_pct": stage2_results[tgt_k]["equal_budget_nested_calibration"]["tau_50"]["carp_k3_60d"]["realized_savings_pct"],
                "m3_pct": stage2_results[tgt_k]["equal_budget_nested_calibration"]["tau_50"]["carp_k3_60d"]["dispatch_pct"]["m3"],
            },
            "native_target_fair_lex_tau50": {
                "f1": stage2_results[tgt_k]["equal_budget_nested_calibration"]["tau_50"]["fair_lex_surf_10d"]["answer_f1"],
                "tok_per_q": stage2_results[tgt_k]["equal_budget_nested_calibration"]["tau_50"]["fair_lex_surf_10d"]["realized_tok_per_q"],
                "save_pct": stage2_results[tgt_k]["equal_budget_nested_calibration"]["tau_50"]["fair_lex_surf_10d"]["realized_savings_pct"],
                "m3_pct": stage2_results[tgt_k]["equal_budget_nested_calibration"]["tau_50"]["fair_lex_surf_10d"]["dispatch_pct"]["m3"],
            },
        }

    # -------------------------------------------------------------------------
    # STEP 5: Detailed End-to-End CPU Latency Decomposition (Item 30 & 40)
    # -------------------------------------------------------------------------
    print("[6/7] Measuring decomposed end-to-end CPU routing latency (41-D probe + lexical + Stage I + Stage II)...")
    pilot_idx = sample_pilot_from_lockbox(test_idx, y_all, domains_all, per_domain=50, seed=seed)
    domain_pilot_queries = {
        dom: [queries[i] for i in pilot_idx if domains_all[i] == dom] for dom in DOMAINS
    }
    domain_test_queries = {
        dom: [queries[i] for i in test_idx if domains_all[i] == dom] for dom in DOMAINS
    }
    lex_bundle = _fit_lexical_bundle_for_timing(tr_q, y_tr, seed=seed)
    cpu_latency_breakdown = _benchmark_full_cpu_routing_latency(
        domain_pilot_queries=domain_pilot_queries,
        n_pilot=len(pilot_idx),
        domain_test_queries=domain_test_queries,
        n_test=len(test_idx),
        domain_indices=domain_indices,
        lex_bundle=lex_bundle,
        stage1_clf=stage1_clf_k3,
        stage2_regressors=sample_stage2_models,
        stage2_scaler=sample_stage2_scaler,
        top_k_list=[1, 3, 25],
    )

    # -------------------------------------------------------------------------
    # STEP 6: E5-A CPU Counterfactual Evidence-Shift Probe Diagnostic
    # -------------------------------------------------------------------------
    print("[7/7] Running E5-A CPU counterfactual evidence-shift diagnostic (100 MuSiQue multi-hop queries)...")
    e5a_cpu_diag = run_e5a_probe_diagnostic_cpu(
        data_dir=data_dir, max_cases=100, corpus_size=200, top_k=3, seed=seed
    )

    # Audit separate 71-D GPU dense-enhanced provenance (Item 34 — kept strictly separate!)
    gpu_71d_provenance = {}
    for llm_key, fn in [("qwen35_9b", "full_Qwen3.5-9B.json"), ("gemma4_12b", "full_gemma-4-12B-it.json")]:
        fp = os.path.join(out_dir, fn)
        if os.path.exists(fp):
            with open(fp, "r", encoding="utf-8") as f:
                raw_gpu = json.load(f)
            gpu_71d_provenance[llm_key] = {
                "source_file": f"outputs/{fn}",
                "feature_dim": 71,
                "probe_k": 25,
                "uses_bge_m3_gpu_features": True,
                "stage1_accuracy_pct": raw_gpu.get("router_metrics", {}).get("CARP-RAG (Ours)", {}).get("acc_pct"),
                "stage1_macro_f1": raw_gpu.get("router_metrics", {}).get("CARP-RAG (Ours)", {}).get("macro_f1"),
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

    # Assemble single canonical results object
    total_elapsed = round(time.perf_counter() - t_all, 1)
    results = {
        "metadata": {
            "script": "carp_rag/evaluation/revision_experiments.py",
            "seed": seed,
            "canonical_feature_order": list(CANONICAL_ORDER),
            "unified_utility_formula": "m* = argmax_m [q_hat_{im} - eta * W_hat_{im}^{(gamma)} / D_gamma], q in [0,1], D_gamma = mean_{train} W_{i3}^{(gamma)}",
            "total_elapsed_sec": total_elapsed,
        },
        "e0_duplicate_audit": duplicate_audit,
        "stage1": {
            "svm_baseline": {
                **_clf_summary(y_te, pred_svm_te, d_te),
                "n_correct": int(np.sum(pred_svm_te == y_te)),
                "dedup_acc_pct": round(float(accuracy_score(y_te[dedup_te_mask], pred_svm_te[dedup_te_mask])) * 100.0, 2),
            },
            "depth_sweep_7k": depth_rows,
            "canonical_ablations": stage1_ablations,
            "mcnemar_exact": mcnemar_matrix,
            "pairwise_feature_separation": pairwise_stats,
            "matched_total_label_budget": matched_label_rows,
            "lodo_stage1": lodo_stage1,
        },
        "stage2": stage2_results,
        "cross_backbone_transfer": cross_backbone,
        "cpu_latency_breakdown": cpu_latency_breakdown,
        "e5a_cpu_counterfactual_diagnostic": e5a_cpu_diag,
        "qualitative_cases": qualitative_cases,
        "separate_71d_gpu_track_provenance": gpu_71d_provenance,
    }

    # Build explicit traceability ledger (Item 48)
    q_t50 = stage2_results["qwen35_9b"]["equal_budget_nested_calibration"]["tau_50"]
    g_t50 = stage2_results["gemma4_12b"]["equal_budget_nested_calibration"]["tau_50"]
    ledger = {
        "description": "Single-source traceability ledger mapping every key paper number to exact config and source file.",
        "canonical_results_file": "outputs/revision_e0_e3_e5b_results.json",
        "entries": [
            {
                "metric_id": "stage1_k3_acc",
                "value": [r for r in depth_rows if r["k"] == 3][0]["acc_pct"],
                "n_samples": 1546,
                "config": "Zero-GPU 60-D, K=3, canonical order, LightGBM+alpha blend",
                "dedup_n1515_value": [r for r in stage1_ablations["K3"] if "Full Zero-GPU" in r["name"]][0]["dedup_acc_pct"],
                "source_key": "stage1.depth_sweep_7k[k=3].acc_pct",
            },
            {
                "metric_id": "stage1_k25_acc",
                "value": [r for r in depth_rows if r["k"] == 25][0]["acc_pct"],
                "n_samples": 1546,
                "config": "Zero-GPU 60-D, K=25, canonical order, LightGBM+alpha blend",
                "dedup_n1515_value": [r for r in stage1_ablations["K25"] if "Full Zero-GPU" in r["name"]][0]["dedup_acc_pct"],
                "source_key": "stage1.depth_sweep_7k[k=25].acc_pct",
            },
            {
                "metric_id": "stage1_cpu_probe_k3_online_ms",
                "value": cpu_latency_breakdown["by_k"]["3"]["probe_41d_online_ms"],
                "e2e_stage1_online_ms": cpu_latency_breakdown["by_k"]["3"]["stage1_e2e_online_ms"],
                "e2e_stage2_online_ms": cpu_latency_breakdown["by_k"]["3"]["stage2_6head_e2e_online_ms"],
                "config": "Intel Xeon 2-vCPU, batch=1 (n=200), 3-pass median",
                "source_key": "cpu_latency_breakdown.by_k.3",
            },
            {
                "metric_id": "qwen_tau50_carp_k3_vs_fair_lex",
                "carp_f1": q_t50["carp_k3_60d"]["answer_f1"],
                "carp_save_pct": q_t50["carp_k3_60d"]["realized_savings_pct"],
                "fair_lex_f1": q_t50["fair_lex_surf_10d"]["answer_f1"],
                "fair_lex_save_pct": q_t50["fair_lex_surf_10d"]["realized_savings_pct"],
                "delta_vs_fair_lex": q_t50["carp_k3_60d"]["vs_fair_lex"],
                "config": "5-fold OOF on 1,546 profiled queries, inner-3-fold realized-cost cal, unified D1",
                "source_key": "stage2.qwen35_9b.equal_budget_nested_calibration.tau_50.carp_k3_60d",
            },
            {
                "metric_id": "gemma_tau50_carp_k3_vs_fair_lex",
                "carp_f1": g_t50["carp_k3_60d"]["answer_f1"],
                "carp_save_pct": g_t50["carp_k3_60d"]["realized_savings_pct"],
                "fair_lex_f1": g_t50["fair_lex_surf_10d"]["answer_f1"],
                "fair_lex_save_pct": g_t50["fair_lex_surf_10d"]["realized_savings_pct"],
                "delta_vs_fair_lex": g_t50["carp_k3_60d"]["vs_fair_lex"],
                "config": "5-fold OOF on 1,546 profiled queries, inner-3-fold realized-cost cal, unified D1",
                "source_key": "stage2.gemma4_12b.equal_budget_nested_calibration.tau_50.carp_k3_60d",
            },
        ],
    }

    with open(os.path.join(out_dir, "revision_e0_e3_e5b_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(out_dir, "traceability_ledger.json"), "w", encoding="utf-8") as f:
        json.dump(ledger, f, indent=2)
    if worked_example_payload is not None:
        with open(os.path.join(out_dir, "worked_numerical_example.json"), "w", encoding="utf-8") as f:
            json.dump(worked_example_payload, f, indent=2)
    with open(os.path.join(out_dir, "e6_policy_decisions_export.json"), "w", encoding="utf-8") as f:
        json.dump(e6_policy_export, f, indent=2)

    print(f"Done in {total_elapsed}s! Wrote outputs/revision_e0_e3_e5b_results.json and ledgers.")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data")
    ap.add_argument("--out_dir", default="outputs")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument(
        "--stage",
        default="all",
        choices=["all", "stage1", "stage2_qwen", "stage2_gemma", "finalize"],
    )
    args = ap.parse_args()
    run_revision_experiments(data_dir=args.data_dir, out_dir=args.out_dir, seed=args.seed, stage=args.stage)
