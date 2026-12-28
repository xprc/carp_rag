"""Leak-free Track 1 (Query-Only) and Track 2 (Corpus-Aware) router training."""

from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from carp_rag.config import (
    DENSE_PROBE_NAMES,
    MACRO_NAMES,
    SPARSE_PROBE_NAMES,
    SURFACE_NAMES,
)
from carp_rag.features.meta_oof import compute_dense_oof_probs, compute_lexical_oof_probs


def fit_lgbm_early_stop(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 2026,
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
) -> Tuple[np.ndarray, np.ndarray, lgb.LGBMClassifier, float]:
    """Fit an early-stopped LightGBM classifier on Train and tune blend weight alpha on Val."""
    clf = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=20,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=seed,
        verbose=-1,
    )
    clf.fit(
        x_tr,
        y_tr,
        eval_set=[(x_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    p_lgb_val = clf.predict_proba(x_val)
    p_lgb_te = clf.predict_proba(x_te)

    best_alpha = 1.0
    best_f1 = -1.0
    for alpha in [0.5, 0.65, 0.75, 0.85, 0.9, 1.0]:
        p_mix_val = alpha * p_lgb_val + (1.0 - alpha) * lex_probs_val
        f1_v = float(f1_score(y_val, np.argmax(p_mix_val, axis=1), average="macro"))
        if f1_v > best_f1:
            best_f1 = f1_v
            best_alpha = alpha

    p_final_val = best_alpha * p_lgb_val + (1.0 - best_alpha) * lex_probs_val
    p_final_te = best_alpha * p_lgb_te + (1.0 - best_alpha) * lex_probs_te
    return np.argmax(p_final_val, axis=1), np.argmax(p_final_te, axis=1), clf, best_alpha


def train_and_evaluate_routers(
    queries: List[str],
    y_all: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    x_sparse_probe: np.ndarray,
    x_macro: np.ndarray,
    x_surface: np.ndarray,
    use_dense: bool,
    q_embs_all: Optional[np.ndarray],
    x_dense_probe: np.ndarray,
    seed: int = 2026,
) -> Dict:
    """Train all baseline and CARP-RAG routers strictly on Train+Val and predict on Test."""
    tr_q = [queries[i] for i in train_idx]
    val_q = [queries[i] for i in val_idx]
    te_q = [queries[i] for i in test_idx]
    y_tr, y_val = y_all[train_idx], y_all[val_idx]

    router_preds_test: Dict[str, np.ndarray] = {}
    router_tracks: Dict[str, str] = {}

    # Track 1a: Bansal (2026) SOTA [Query-Only]
    vec_b = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=3000, min_df=2)
    xb_tr = vec_b.fit_transform(tr_q)
    xb_te = vec_b.transform(te_q)
    svm_b = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed)
    svm_b.fit(xb_tr, y_tr)
    router_preds_test["Bansal (2026) SOTA: TF-IDF+SVM"] = svm_b.predict(xb_te)
    router_tracks["Bansal (2026) SOTA: TF-IDF+SVM"] = "Query-Only"

    # Leak-free lexical OOF probabilities
    oof_lex_tr, lex_val, lex_te = compute_lexical_oof_probs(tr_q, y_tr, val_q, te_q, seed=seed)
    lex_mean_val = 0.5 * (lex_val[:, :3] + lex_val[:, 3:6])
    lex_mean_te = 0.5 * (lex_te[:, :3] + lex_te[:, 3:6])

    if use_dense and q_embs_all is not None:
        # Track 1b: Dense-MLP [Query-Only]
        sc_d = StandardScaler()
        xd_tr = sc_d.fit_transform(q_embs_all[train_idx])
        xd_te = sc_d.transform(q_embs_all[test_idx])
        mlp_d = MLPClassifier(
            hidden_layer_sizes=(256, 128), early_stopping=True, max_iter=200, random_state=seed
        )
        mlp_d.fit(xd_tr, y_tr)
        router_preds_test["Dense-MLP (BGE-M3)"] = mlp_d.predict(xd_te)
        router_tracks["Dense-MLP (BGE-M3)"] = "Query-Only"

        oof_den_tr, den_val, den_te = compute_dense_oof_probs(
            q_embs_all[train_idx], y_tr, q_embs_all[val_idx], q_embs_all[test_idx], seed=seed
        )
        q_meta_tr = np.hstack([oof_lex_tr, oof_den_tr, x_surface[train_idx]])
        q_meta_val = np.hstack([lex_val, den_val, x_surface[val_idx]])
        q_meta_te = np.hstack([lex_te, den_te, x_surface[test_idx]])
        base_meta_names = (
            [f"lex_lr_{i}" for i in range(3)]
            + [f"lex_lsvc_{i}" for i in range(3)]
            + [f"dense_lr_{i}" for i in range(3)]
            + SURFACE_NAMES
        )
        probe_tr = np.hstack([x_sparse_probe[train_idx], x_dense_probe[train_idx]])
        probe_val = np.hstack([x_sparse_probe[val_idx], x_dense_probe[val_idx]])
        probe_te = np.hstack([x_sparse_probe[test_idx], x_dense_probe[test_idx]])
        probe_names = SPARSE_PROBE_NAMES + DENSE_PROBE_NAMES
    else:
        q_meta_tr = np.hstack([oof_lex_tr, x_surface[train_idx]])
        q_meta_val = np.hstack([lex_val, x_surface[val_idx]])
        q_meta_te = np.hstack([lex_te, x_surface[test_idx]])
        base_meta_names = (
            [f"lex_lr_{i}" for i in range(3)]
            + [f"lex_lsvc_{i}" for i in range(3)]
            + SURFACE_NAMES
        )
        probe_tr = x_sparse_probe[train_idx]
        probe_val = x_sparse_probe[val_idx]
        probe_te = x_sparse_probe[test_idx]
        probe_names = SPARSE_PROBE_NAMES

    # Track 2a: Equal-Input Corpus-Macro Joint Baseline (no per-query probe)
    xmac_tr = np.hstack([q_meta_tr, x_macro[train_idx]])
    xmac_val = np.hstack([q_meta_val, x_macro[val_idx]])
    xmac_te = np.hstack([q_meta_te, x_macro[test_idx]])
    _, pred_macro_te, _, alpha_macro = train_val_tune_lgbm(
        xmac_tr, y_tr, xmac_val, y_val, xmac_te, lex_mean_val, lex_mean_te, seed=seed
    )
    router_preds_test["Corpus-Macro Joint Baseline"] = pred_macro_te
    router_tracks["Corpus-Macro Joint Baseline"] = "Query+Macro"

    # Track 2b: Ablation — Pure Mathematical Retrieval Probe + Surface Only
    xpure_tr = np.hstack([x_surface[train_idx], probe_tr])
    xpure_val = np.hstack([x_surface[val_idx], probe_val])
    xpure_te = np.hstack([x_surface[test_idx], probe_te])
    clf_pure = lgb.LGBMClassifier(
        n_estimators=1000,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=20,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=seed,
        verbose=-1,
    )
    clf_pure.fit(
        xpure_tr,
        y_tr,
        eval_set=[(xpure_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    router_preds_test["Ablation: Pure Probe (No Lexical)"] = clf_pure.predict(xpure_te)
    router_tracks["Ablation: Pure Probe (No Lexical)"] = "Probe-Only"

    # Track 2c: CARP-RAG (Full Proposed Method)
    xcarp_tr = np.hstack([q_meta_tr, probe_tr, x_macro[train_idx]])
    xcarp_val = np.hstack([q_meta_val, probe_val, x_macro[val_idx]])
    xcarp_te = np.hstack([q_meta_te, probe_te, x_macro[test_idx]])
    _, pred_carp_te, clf_carp, alpha_carp = train_val_tune_lgbm(
        xcarp_tr, y_tr, xcarp_val, y_val, xcarp_te, lex_mean_val, lex_mean_te, seed=seed
    )
    router_preds_test["CARP-RAG (Ours)"] = pred_carp_te
    router_tracks["CARP-RAG (Ours)"] = "Query+Probe"

    carp_feature_names = base_meta_names + probe_names + MACRO_NAMES
    gains = clf_carp.booster_.feature_importance(importance_type="gain")
    top_probe_imp = sorted(
        [(carp_feature_names[i], round(float(gains[i]), 2)) for i in range(len(carp_feature_names))],
        key=lambda x: x[1],
        reverse=True,
    )[:15]

    return {
        "router_preds_test": router_preds_test,
        "router_tracks": router_tracks,
        "tuned_alphas": {"corpus_macro": alpha_macro, "carp_rag": alpha_carp},
        "top_15_features_by_gain": top_probe_imp,
        "Xb_te": xb_te,
        "Xcarp_te": xcarp_te,
    }
