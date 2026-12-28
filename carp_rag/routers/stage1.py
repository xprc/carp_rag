"""Stage-I query-type classification suite: 7-point K sweep, canonical ablations,
5-learner family invariance, exact McNemar, Holm pairwise separation,
matched-label learning curve, and Leave-One-Domain-Out (E5-B).
"""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
from scipy.stats import kruskal, mannwhitneyu
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC

from carp_rag.config import DEPTH_SWEEP_KS, DOMAINS, DOMAIN_SHORT, LABELS
from carp_rag.evaluation.metrics import clf_summary, mcnemar_exact_p
from carp_rag.features.lexical_priors import compute_lexical_oof_probs

CANONICAL_BLOCKS: Tuple[str, ...] = ("lex", "surf", "g1", "g2", "g3", "g4", "macro")


def _init_worker() -> None:
    """Keep per-worker BLAS/OpenMP single-threaded to avoid oversubscription across processes."""
    import warnings

    warnings.filterwarnings("ignore")
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"


def fit_lgbm_early_stop(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 2026,
    n_jobs: int = 1,
) -> lgb.LGBMClassifier:
    """Fit an early-stopped LightGBM multi-class classifier on (x_tr, y_tr)."""
    clf = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=20,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
    )
    clf.fit(
        x_tr,
        y_tr,
        eval_set=[(x_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return clf


def train_val_tune_lgbm(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_te: np.ndarray,
    lex_probs_val: np.ndarray,
    lex_probs_te: np.ndarray,
    seed: int = 2026,
    n_jobs: int = 1,
) -> Tuple[np.ndarray, np.ndarray, lgb.LGBMClassifier, float]:
    """Fit an early-stopped LightGBM classifier on Train and tune blend weight alpha on Val."""
    clf = fit_lgbm_early_stop(x_tr, y_tr, x_val, y_val, seed=seed, n_jobs=n_jobs)
    p_lgb_val = clf.predict_proba(x_val)
    p_lgb_te = clf.predict_proba(x_te)

    best_alpha = 1.0
    best_f1 = -1.0
    for alpha in (0.5, 0.65, 0.75, 0.85, 0.9, 1.0):
        p_mix_val = alpha * p_lgb_val + (1.0 - alpha) * lex_probs_val
        f1_v = float(f1_score(y_val, np.argmax(p_mix_val, axis=1), average="macro"))
        if f1_v > best_f1:
            best_f1 = f1_v
            best_alpha = alpha

    p_final_val = best_alpha * p_lgb_val + (1.0 - best_alpha) * lex_probs_val
    p_final_te = best_alpha * p_lgb_te + (1.0 - best_alpha) * lex_probs_te
    return np.argmax(p_final_val, axis=1), np.argmax(p_final_te, axis=1), clf, best_alpha


def _make_split_blocks(
    xp: np.ndarray,
    oof_lex_tr: np.ndarray,
    lex_val: np.ndarray,
    lex_te: np.ndarray,
    x_surface: np.ndarray,
    x_macro_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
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


def _hstack_canonical(blocks: Dict[str, np.ndarray], subset_keys: List[str]) -> np.ndarray:
    ordered = [k for k in CANONICAL_BLOCKS if k in subset_keys]
    return np.hstack([blocks[k] for k in ordered])


def _fit_lgbm_task_worker(args: tuple) -> tuple:
    """Worker fitting one Stage-I LightGBM classifier (depth sweep or canonical ablation)."""
    key, xtr, y_tr, xva, y_val, xte, lex_mean_val, lex_mean_te, allow_blend, keep_clf, seed = args
    if allow_blend:
        _, ypred, clf, alpha_v = train_val_tune_lgbm(
            xtr, y_tr, xva, y_val, xte, lex_mean_val, lex_mean_te, seed=seed, n_jobs=1
        )
    else:
        clf = fit_lgbm_early_stop(xtr, y_tr, xva, y_val, seed=seed, n_jobs=1)
        ypred = clf.predict(xte)
        alpha_v = 1.0
    return key, ypred, alpha_v, (clf if keep_clf else None)


def _fit_alt_learner_worker(args: tuple) -> Dict:
    """Worker fitting one alternative Stage-I classifier for 5-learner family invariance."""
    lname, kind, xtr, y_tr, xva, y_val, xte, y_te, d_te, seed = args
    if kind == "lsvc":
        model = CalibratedClassifierCV(LinearSVC(C=1.0, max_iter=5000, random_state=seed), cv=3)
    elif kind == "logreg":
        model = LogisticRegression(C=1.0, max_iter=1000, random_state=seed)
    elif kind == "rf":
        model = RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=1)
    elif kind == "mlp":
        model = MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True, max_iter=200, random_state=seed)
    else:
        raise ValueError(f"Unknown learner kind: {kind}")
    model.fit(xtr, y_tr)
    val_mac = round(float(f1_score(y_val, model.predict(xva), average="macro")), 4)
    return {"name": lname, "val_macro_f1": val_mac, **clf_summary(y_te, model.predict(xte), d_te)}


def _run_matched_label_single_worker(args: tuple) -> tuple:
    """Worker computing one (frac, seed) cell of the matched-total-label learning curve."""
    (
        frac,
        s_run,
        queries,
        y_all,
        domains_all,
        train_idx,
        test_idx,
        te_q,
        y_te,
        strata_tr,
        x_surface,
        xp_k3,
        x_macro_all,
        full_svm_acc,
    ) = args
    if frac >= 0.999:
        sub_pos = np.arange(len(train_idx))
    else:
        sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=s_run)
        sub_pos, _ = next(sss.split(np.zeros(len(train_idx)), strata_tr))
    sub_gidx = train_idx[sub_pos]
    sub_q = [queries[i] for i in sub_gidx]
    sub_y = y_all[sub_gidx]
    sub_d = domains_all[sub_gidx]

    if frac >= 0.999 and full_svm_acc is not None:
        svm_acc = full_svm_acc
    else:
        vb_s = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=3000, min_df=2)
        svm_s = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=s_run).fit(
            vb_s.fit_transform(sub_q), sub_y
        )
        svm_acc = float(accuracy_score(y_te, svm_s.predict(vb_s.transform(te_q)))) * 100.0

    sub_strata = np.array([f"{d}__{LABELS[y]}" for d, y in zip(sub_d, sub_y)])
    sss_in = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=s_run)
    itr_loc, iva_loc = next(sss_in.split(np.zeros(len(sub_gidx)), sub_strata))
    g_itr, g_iva = sub_gidx[itr_loc], sub_gidx[iva_loc]
    q_itr = [queries[i] for i in g_itr]
    q_iva = [queries[i] for i in g_iva]
    y_itr, y_iva = y_all[g_itr], y_all[g_iva]

    o_tr, o_va, o_te = compute_lexical_oof_probs(q_itr, y_itr, q_iva, te_q, seed=s_run)
    lm_va = 0.5 * (o_va[:, :3] + o_va[:, 3:6])
    lm_te = 0.5 * (o_te[:, :3] + o_te[:, 3:6])

    _, p_lex, _, _ = train_val_tune_lgbm(
        np.hstack([o_tr, x_surface[g_itr]]), y_itr,
        np.hstack([o_va, x_surface[g_iva]]), y_iva,
        np.hstack([o_te, x_surface[test_idx]]), lm_va, lm_te, seed=s_run, n_jobs=1,
    )
    lex_acc = float(accuracy_score(y_te, p_lex)) * 100.0

    _, p_carp, _, _ = train_val_tune_lgbm(
        np.hstack([o_tr, x_surface[g_itr], xp_k3[g_itr], x_macro_all[g_itr]]), y_itr,
        np.hstack([o_va, x_surface[g_iva], xp_k3[g_iva], x_macro_all[g_iva]]), y_iva,
        np.hstack([o_te, x_surface[test_idx], xp_k3[test_idx], x_macro_all[test_idx]]), lm_va, lm_te,
        seed=s_run, n_jobs=1,
    )
    carp_acc = float(accuracy_score(y_te, p_carp)) * 100.0
    return frac, s_run, svm_acc, lex_acc, carp_acc


def _run_lodo_stage1_domain_worker(args: tuple) -> Dict:
    """Worker computing one held-out domain for Stage-I LODO (E5-B)."""
    held_dom, queries, y_all, domains_all, x_surface, xp_k3, x_macro_all, seed = args
    g_src = np.where(domains_all != held_dom)[0]
    g_tgt = np.where(domains_all == held_dom)[0]
    src_strata = np.array([f"{domains_all[i]}__{LABELS[y_all[i]]}" for i in g_src])
    sss_d = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    s_tr_loc, s_va_loc = next(sss_d.split(np.zeros(len(g_src)), src_strata))
    g_str, g_sva = g_src[s_tr_loc], g_src[s_va_loc]

    q_str = [queries[i] for i in g_str]
    q_sva = [queries[i] for i in g_sva]
    q_tgt = [queries[i] for i in g_tgt]
    y_str, y_sva, y_tgt = y_all[g_str], y_all[g_sva], y_all[g_tgt]

    vb_d = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=3000, min_df=2)
    svm_d = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed).fit(
        vb_d.fit_transform([queries[i] for i in g_src]), y_all[g_src]
    )
    p_svm_d = svm_d.predict(vb_d.transform(q_tgt))

    ol_tr, ol_va, ol_te = compute_lexical_oof_probs(q_str, y_str, q_sva, q_tgt, seed=seed)
    lm_va = 0.5 * (ol_va[:, :3] + ol_va[:, 3:6])
    lm_te = 0.5 * (ol_te[:, :3] + ol_te[:, 3:6])

    _, p_lex_d, _, _ = train_val_tune_lgbm(
        np.hstack([ol_tr, x_surface[g_str]]), y_str,
        np.hstack([ol_va, x_surface[g_sva]]), y_sva,
        np.hstack([ol_te, x_surface[g_tgt]]), lm_va, lm_te, seed=seed, n_jobs=1,
    )
    _, p_carp51_d, _, _ = train_val_tune_lgbm(
        np.hstack([ol_tr, x_surface[g_str], xp_k3[g_str]]), y_str,
        np.hstack([ol_va, x_surface[g_sva], xp_k3[g_sva]]), y_sva,
        np.hstack([ol_te, x_surface[g_tgt], xp_k3[g_tgt]]), lm_va, lm_te, seed=seed, n_jobs=1,
    )
    _, p_carp60_d, _, _ = train_val_tune_lgbm(
        np.hstack([ol_tr, x_surface[g_str], xp_k3[g_str], x_macro_all[g_str]]), y_str,
        np.hstack([ol_va, x_surface[g_sva], xp_k3[g_sva], x_macro_all[g_sva]]), y_sva,
        np.hstack([ol_te, x_surface[g_tgt], xp_k3[g_tgt], x_macro_all[g_tgt]]), lm_va, lm_te, seed=seed, n_jobs=1,
    )

    return {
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


def run_stage1_suite(
    queries: List[str],
    y_all: np.ndarray,
    domains_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    dedup_te_mask: np.ndarray,
    probe_by_k: Dict[int, np.ndarray],
    x_surface: np.ndarray,
    x_macro_all: np.ndarray,
    seed: int = 2026,
) -> Tuple[Dict, Dict]:
    """Execute the full Stage-I evaluation suite with balanced multi-process parallelism."""
    n_workers = max(1, min(os.cpu_count() or 1, 4))
    tr_q = [queries[i] for i in train_idx]
    val_q = [queries[i] for i in val_idx]
    te_q = [queries[i] for i in test_idx]
    y_tr, y_val, y_te = y_all[train_idx], y_all[val_idx], y_all[test_idx]
    d_tr, d_te = domains_all[train_idx], domains_all[test_idx]

    # 1. Leak-free 4-fold lexical OOF priors
    oof_lex_tr, lex_val, lex_te = compute_lexical_oof_probs(tr_q, y_tr, val_q, te_q, seed=seed)
    lex_mean_val = 0.5 * (lex_val[:, :3] + lex_val[:, 3:6])
    lex_mean_te = 0.5 * (lex_te[:, :3] + lex_te[:, 3:6])

    # 2. Reimplemented query-only TF-IDF + RBF-SVM baseline
    vec_b = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=3000, min_df=2)
    xb_tr = vec_b.fit_transform(tr_q)
    xb_te = vec_b.transform(te_q)
    svm_bansal = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed).fit(xb_tr, y_tr)
    pred_svm_te = svm_bansal.predict(xb_te)
    full_svm_acc = float(accuracy_score(y_te, pred_svm_te)) * 100.0

    # Prepare ALL unique LightGBM tasks across depth sweep + canonical ablations (zero redundant fits!)
    ablation_specs = [
        ("Constructive", "Surface Only (4-D)", ["surf"], False),
        ("Constructive", "Pure CSR Probe + Surface (45-D, No Lex., No Macro)", ["surf", "g1", "g2", "g3", "g4"], False),
        ("Constructive", "Lexical OOF + Surface (10-D)", ["lex", "surf"], True),
        ("Constructive", "+ Macro-Topology (19-D)", ["lex", "surf", "macro"], True),
        ("Constructive", "+ G1 Score-Decay (36-D)", ["lex", "surf", "g1", "macro"], True),
        ("Constructive", "+ G2 IDF Spec. (46-D)", ["lex", "surf", "g1", "g2", "macro"], True),
        ("Constructive", "+ G3 Weighted Set-Cover (56-D)", ["lex", "surf", "g1", "g2", "g3", "macro"], True),
        ("Full Reference", "Full Zero-GPU (60-D)", list(CANONICAL_BLOCKS), True),
        ("Leave-One-Out", "w/o G1 Score-Decay (43-D)", ["lex", "surf", "g2", "g3", "g4", "macro"], True),
        ("Leave-One-Out", "w/o G2 IDF Spec. (50-D)", ["lex", "surf", "g1", "g3", "g4", "macro"], True),
        ("Leave-One-Out", "w/o G3 Set-Cover (50-D)", ["lex", "surf", "g1", "g2", "g4", "macro"], True),
        ("Leave-One-Out", "w/o G4 Dispersion (56-D)", ["lex", "surf", "g1", "g2", "g3", "macro"], True),
        ("Leave-One-Out", "w/o Macro-Topology (51-D)", ["lex", "surf", "g1", "g2", "g3", "g4"], True),
        ("Leave-One-Out", "w/o Prior Blend (alpha=1.0, 60-D)", list(CANONICAL_BLOCKS), False),
        ("Leave-One-Out", "w/o Lexical OOF Priors (54-D)", ["surf", "g1", "g2", "g3", "g4", "macro"], False),
    ]

    lgbm_tasks: Dict[tuple, tuple] = {}
    blocks_by_k: Dict[int, tuple] = {}
    for top_k in DEPTH_SWEEP_KS:
        btr, bva, bte = _make_split_blocks(
            probe_by_k[top_k], oof_lex_tr, lex_val, lex_te,
            x_surface, x_macro_all, train_idx, val_idx, test_idx,
        )
        blocks_by_k[top_k] = (btr, bva, bte)
        key = (top_k, CANONICAL_BLOCKS, True)
        lgbm_tasks[key] = (
            key,
            _hstack_canonical(btr, list(CANONICAL_BLOCKS)), y_tr,
            _hstack_canonical(bva, list(CANONICAL_BLOCKS)), y_val,
            _hstack_canonical(bte, list(CANONICAL_BLOCKS)),
            lex_mean_val, lex_mean_te, True, top_k in (3, 25), seed,
        )

    for top_k in (3, 25):
        btr, bva, bte = blocks_by_k[top_k]
        for _, _, keys, allow_blend in ablation_specs:
            ordered_keys = tuple(k for k in CANONICAL_BLOCKS if k in keys)
            if ordered_keys == CANONICAL_BLOCKS and not allow_blend:
                continue  # Computed directly from depth_clfs[top_k] (bit-identical!)
            uses_probe = any(k in ordered_keys for k in ("g1", "g2", "g3", "g4"))
            use_blend = bool(allow_blend and "lex" in ordered_keys)
            ckey = (top_k if uses_probe else 0, ordered_keys, use_blend)
            if ckey not in lgbm_tasks:
                lgbm_tasks[ckey] = (
                    ckey,
                    _hstack_canonical(btr, keys), y_tr,
                    _hstack_canonical(bva, keys), y_val,
                    _hstack_canonical(bte, keys),
                    lex_mean_val, lex_mean_te, use_blend, False, seed,
                )

    # 5-learner family invariance inputs (K=25)
    btr25, bva25, bte25 = blocks_by_k[25]
    x60_tr = _hstack_canonical(btr25, list(CANONICAL_BLOCKS))
    x60_val = _hstack_canonical(bva25, list(CANONICAL_BLOCKS))
    x60_te = _hstack_canonical(bte25, list(CANONICAL_BLOCKS))
    sc60 = StandardScaler()
    x60_tr_s = sc60.fit_transform(x60_tr)
    x60_val_s = sc60.transform(x60_val)
    x60_te_s = sc60.transform(x60_te)
    alt_learner_args = [
        ("Calibrated LinearSVC (60-D)", "lsvc", x60_tr_s, y_tr, x60_val_s, y_val, x60_te_s, y_te, d_te, seed),
        ("Logistic Regression (60-D)", "logreg", x60_tr_s, y_tr, x60_val_s, y_val, x60_te_s, y_te, d_te, seed),
        ("Random Forest (60-D)", "rf", x60_tr, y_tr, x60_val, y_val, x60_te, y_te, d_te, seed),
        ("MLP (128-64, 60-D)", "mlp", x60_tr_s, y_tr, x60_val_s, y_val, x60_te_s, y_te, d_te, seed),
    ]

    # Matched-total-label tasks ordered largest-first so workers finish evenly
    strata_tr = np.array([f"{d}__{LABELS[y]}" for d, y in zip(d_tr, y_tr)])
    xp_k3 = probe_by_k[3]
    matched_single_args = [
        (frac, s_run, queries, y_all, domains_all, train_idx, test_idx, te_q, y_te, strata_tr, x_surface, xp_k3, x_macro_all, full_svm_acc)
        for frac in (1.00, 0.75, 0.50, 0.25, 0.10)
        for s_run in (2026, 2027, 2028)
    ]
    lodo_args = [
        (held_dom, queries, y_all, domains_all, x_surface, xp_k3, x_macro_all, seed)
        for held_dom in DOMAINS
    ]

    # Execute all Stage-I tasks through ONE balanced process pool
    fit_results: Dict[tuple, Tuple[np.ndarray, float, object]] = {}
    if n_workers > 1:
        with ProcessPoolExecutor(
            max_workers=n_workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker,
        ) as pool:
            for ckey, ypred, alpha_v, clf_obj in pool.map(_fit_lgbm_task_worker, lgbm_tasks.values()):
                fit_results[ckey] = (ypred, alpha_v, clf_obj)
            learner_invariance_k25 = list(pool.map(_fit_alt_learner_worker, alt_learner_args))
            print(f"     Running matched-label learning curve & Stage-I LODO (workers={n_workers})...", flush=True)
            matched_cells = list(pool.map(_run_matched_label_single_worker, matched_single_args))
            lodo_stage1 = list(pool.map(_run_lodo_stage1_domain_worker, lodo_args))
    else:
        for t in lgbm_tasks.values():
            ckey, ypred, alpha_v, clf_obj = _fit_lgbm_task_worker(t)
            fit_results[ckey] = (ypred, alpha_v, clf_obj)
        learner_invariance_k25 = [_fit_alt_learner_worker(a) for a in alt_learner_args]
        print("     Running matched-label learning curve & Stage-I LODO (workers=1)...", flush=True)
        matched_cells = [_run_matched_label_single_worker(a) for a in matched_single_args]
        lodo_stage1 = [_run_lodo_stage1_domain_worker(a) for a in lodo_args]

    # Assemble 7-point depth sweep
    depth_preds: Dict[int, np.ndarray] = {}
    depth_rows: List[Dict] = []
    depth_clfs: Dict[int, lgb.LGBMClassifier] = {}
    depth_alphas: Dict[int, float] = {}
    for top_k in DEPTH_SWEEP_KS:
        ypred, alpha_k, clf_k = fit_results[(top_k, CANONICAL_BLOCKS, True)]
        depth_preds[top_k] = ypred
        depth_alphas[top_k] = alpha_k
        if clf_k is not None:
            depth_clfs[top_k] = clf_k
        summ = clf_summary(y_te, ypred, d_te)
        summ["k"] = top_k
        summ["n_correct"] = int(np.sum(ypred == y_te))
        summ["tuned_alpha"] = alpha_k
        depth_rows.append(summ)

    # Assemble canonical ablations at K=3 and K=25
    stage1_ablations: Dict[str, List[Dict]] = {}
    preds_by_k_and_name: Dict[int, Dict[str, np.ndarray]] = {}
    for top_k in (3, 25):
        btr, _, bte = blocks_by_k[top_k]
        rows_k: List[Dict] = []
        preds_k: Dict[str, np.ndarray] = {}
        for cat, name, keys, allow_blend in ablation_specs:
            ordered_keys = tuple(k for k in CANONICAL_BLOCKS if k in keys)
            dim = int(_hstack_canonical(btr, keys).shape[1])
            if ordered_keys == CANONICAL_BLOCKS and not allow_blend:
                ypred = depth_clfs[top_k].predict(_hstack_canonical(bte, keys))
                alpha_v = 1.0
            else:
                uses_probe = any(k in ordered_keys for k in ("g1", "g2", "g3", "g4"))
                use_blend = bool(allow_blend and "lex" in ordered_keys)
                ckey = (top_k if uses_probe else 0, ordered_keys, use_blend)
                ypred, alpha_v, _ = fit_results[ckey]
            preds_k[name] = ypred
            summ = clf_summary(y_te, ypred, d_te)
            summ.update({
                "category": cat,
                "name": name,
                "dim": dim,
                "alpha": alpha_v,
                "n_correct": int(np.sum(ypred == y_te)),
                "dedup_acc_pct": round(float(accuracy_score(y_te[dedup_te_mask], ypred[dedup_te_mask])) * 100.0, 2),
                "dedup_macro_f1": round(float(f1_score(y_te[dedup_te_mask], ypred[dedup_te_mask], average="macro")), 4),
            })
            rows_k.append(summ)
        stage1_ablations[f"K{top_k}"] = rows_k
        preds_by_k_and_name[top_k] = preds_k

    g3_56 = [r for r in stage1_ablations["K25"] if "+ G3 Weighted Set-Cover" in r["name"]][0]
    wo_g4_56 = [r for r in stage1_ablations["K25"] if "w/o G4 Dispersion" in r["name"]][0]
    assert g3_56["acc_pct"] == wo_g4_56["acc_pct"]

    # Complete 5-learner invariance + alpha sweep using depth_clfs[25]
    lgb_60 = depth_clfs[25]
    p_lgb60_val = lgb_60.predict_proba(x60_val)
    p_lgb60_te = lgb_60.predict_proba(x60_te)
    learner_invariance_k25.append({
        "name": "LightGBM (Unblended, alpha=1.0)",
        "val_macro_f1": round(float(f1_score(y_val, np.argmax(p_lgb60_val, axis=1), average="macro")), 4),
        **clf_summary(y_te, np.argmax(p_lgb60_te, axis=1), d_te),
    })
    alpha_k25 = depth_alphas[25]
    learner_invariance_k25.append({
        "name": "LightGBM + Prior Calib. (Val-Tuned)",
        "val_macro_f1": round(float(f1_score(y_val, np.argmax(alpha_k25 * p_lgb60_val + (1.0 - alpha_k25) * lex_mean_val, axis=1), average="macro")), 4),
        "tuned_alpha": alpha_k25,
        **clf_summary(y_te, depth_preds[25], d_te),
    })

    alpha_sweep_k25: List[Dict] = []
    for alpha in (0.00, 0.25, 0.50, 0.65, 0.75, 0.85, 0.90, 1.00):
        pmix_val = alpha * p_lgb60_val + (1.0 - alpha) * lex_mean_val
        pmix_te = alpha * p_lgb60_te + (1.0 - alpha) * lex_mean_te
        summ = clf_summary(y_te, np.argmax(pmix_te, axis=1), d_te)
        summ.update({"alpha": alpha, "val_macro_f1": round(float(f1_score(y_val, np.argmax(pmix_val, axis=1), average="macro")), 4)})
        alpha_sweep_k25.append(summ)

    # Exact two-sided McNemar matrix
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
        p_mc, n10, n01 = mcnemar_exact_p(y_te, pa, pb)
        mcnemar_matrix[label] = {
            "mcnemar_p": p_mc,
            "a_only_correct": n10,
            "b_only_correct": n01,
            "net_diff_queries": n10 - n01,
            "acc_diff_pp": round((n10 - n01) / float(len(y_te)) * 100.0, 2),
        }

    # Kruskal-Wallis + Holm-Bonferroni pairwise separation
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
            pairs = [("loc_vs_hop", g0, g1), ("hop_vs_syn", g1, g2), ("loc_vs_syn", g0, g2)]
            raw_ps = []
            for pname, a, b in pairs:
                u_stat, p_u = mannwhitneyu(a, b, alternative="two-sided")
                rbc = 1.0 - 2.0 * float(u_stat) / float(len(a) * len(b))
                raw_ps.append((pname, float(p_u), rbc))
            order = sorted(range(len(raw_ps)), key=lambda i: raw_ps[i][1])
            holm_ps = [0.0] * len(raw_ps)
            running_max = 0.0
            for rank_i, orig_i in enumerate(order):
                adj = min(1.0, raw_ps[orig_i][1] * (len(raw_ps) - rank_i))
                running_max = max(running_max, adj)
                holm_ps[orig_i] = running_max
            pair_info = {
                pname: {"p_raw": p_u, "p_holm": holm_ps[i], "rank_biserial_r": round(rbc, 4)}
                for i, (pname, p_u, rbc) in enumerate(raw_ps)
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

    # Aggregate matched-total-label rows in ascending frac order
    by_frac: Dict[float, List[tuple]] = {f: [] for f in (0.10, 0.25, 0.50, 0.75, 1.00)}
    for frac, s_run, svm_a, lex_a, carp_a in matched_cells:
        by_frac[frac].append((s_run, svm_a, lex_a, carp_a))
    matched_label_rows = []
    for frac in (0.10, 0.25, 0.50, 0.75, 1.00):
        rows_f = sorted(by_frac[frac], key=lambda x: x[0])
        svm_accs = [r[1] for r in rows_f]
        lex_accs = [r[2] for r in rows_f]
        carp_accs = [r[3] for r in rows_f]
        n_total_lab = len(train_idx) if frac >= 0.999 else int(round(frac * len(train_idx)))
        matched_label_rows.append({
            "train_frac": frac,
            "total_labels_used_all_methods": n_total_lab,
            "svm_acc_mean": round(float(np.mean(svm_accs)), 2),
            "svm_acc_std": round(float(np.std(svm_accs)), 2),
            "lex_surf_acc_mean": round(float(np.mean(lex_accs)), 2),
            "lex_surf_acc_std": round(float(np.std(lex_accs)), 2),
            "carp_k3_acc_mean": round(float(np.mean(carp_accs)), 2),
            "carp_k3_acc_std": round(float(np.std(carp_accs)), 2),
        })

    stage1_results = {
        "svm_baseline": {
            **clf_summary(y_te, pred_svm_te, d_te),
            "n_correct": int(np.sum(pred_svm_te == y_te)),
            "dedup_acc_pct": round(float(accuracy_score(y_te[dedup_te_mask], pred_svm_te[dedup_te_mask])) * 100.0, 2),
        },
        "depth_sweep_7k": depth_rows,
        "canonical_ablations": stage1_ablations,
        "learner_invariance_k25": learner_invariance_k25,
        "alpha_sweep_k25": alpha_sweep_k25,
        "mcnemar_exact": mcnemar_matrix,
        "pairwise_feature_separation": pairwise_stats,
        "matched_total_label_budget": matched_label_rows,
        "lodo_stage1": lodo_stage1,
    }
    stage1_artifacts = {
        "oof_lex_tr": oof_lex_tr,
        "lex_val": lex_val,
        "lex_te": lex_te,
        "xb_te": xb_te,
        "pred_svm_te": pred_svm_te,
        "depth_preds": depth_preds,
        "stage1_clf_k3": depth_clfs[3],
    }
    return stage1_results, stage1_artifacts
