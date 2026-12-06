"""Out-of-fold cost-quality utility calibration and Pareto frontier computation."""

from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from carp_rag.config import PARETO_LAMBDAS
from carp_rag.evaluation.metrics import eval_e2e_policy


def fit_predict_oof_f1_tok(
    x_feat,
    eval_y: np.ndarray,
    f1_mat: np.ndarray,
    tok_norm_mat: np.ndarray,
    is_sparse: bool = False,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict per-paradigm expected F1 and normalized token cost via 5-fold OOF regression."""
    n_eval = f1_mat.shape[0]
    pred_f1 = np.zeros((n_eval, 3), dtype=np.float64)
    pred_tok = np.zeros((n_eval, 3), dtype=np.float64)
    skf_util = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    for u_tr, u_te in skf_util.split(x_feat, eval_y):
        x_tr_f, x_te_f = x_feat[u_tr], x_feat[u_te]
        if not is_sparse:
            sc_u = StandardScaler()
            x_tr_s = sc_u.fit_transform(x_tr_f)
            x_te_s = sc_u.transform(x_te_f)
        for pid in range(3):
            for target_mat, pred_out in ((f1_mat, pred_f1), (tok_norm_mat, pred_tok)):
                y_fold = target_mat[u_tr, pid]
                lin = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3)
                if is_sparse:
                    lin.fit(x_tr_f, y_fold)
                    pred_out[u_te, pid] = lin.predict(x_te_f)
                else:
                    lin.fit(x_tr_s, y_fold)
                    reg = lgb.LGBMRegressor(
                        n_estimators=120,
                        learning_rate=0.05,
                        num_leaves=15,
                        min_child_samples=10,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=seed,
                        verbose=-1,
                    )
                    reg.fit(x_tr_f, y_fold)
                    pred_out[u_te, pid] = 0.5 * reg.predict(x_te_f) + 0.5 * lin.predict(x_te_s)
    return pred_f1, pred_tok


def compute_utility_and_pareto(
    eval_global_idx: np.ndarray,
    eval_in_test_pos: np.ndarray,
    eval_y: np.ndarray,
    router_preds_test: Dict[str, np.ndarray],
    xb_te,
    xcarp_te: np.ndarray,
    q_embs_all: Optional[np.ndarray],
    use_dense: bool,
    f1_mat: np.ndarray,
    rec_mat: np.ndarray,
    sim_mat: np.ndarray,
    tok_mat: np.ndarray,
    seed: int = 2026,
) -> Tuple[List[Dict], List[Dict]]:
    """Evaluate all static, classification, and OOF utility policies across the Pareto grid."""
    n_eval = len(eval_global_idx)
    tok_norm_mat = tok_mat / 2000.0
    iter_total_tok = float(np.sum(tok_mat[:, 2]))

    x_eval_bansal = xb_te[eval_in_test_pos]
    bansal_f1_oof, bansal_tok_oof = fit_predict_oof_f1_tok(
        x_eval_bansal, eval_y, f1_mat, tok_norm_mat, is_sparse=True, seed=seed
    )

    dense_f1_oof = dense_tok_oof = None
    if use_dense and q_embs_all is not None:
        x_eval_dense = q_embs_all[eval_global_idx]
        dense_f1_oof, dense_tok_oof = fit_predict_oof_f1_tok(
            x_eval_dense, eval_y, f1_mat, tok_norm_mat, is_sparse=False, seed=seed
        )

    x_eval_carp = xcarp_te[eval_in_test_pos]
    carp_f1_oof, carp_tok_oof = fit_predict_oof_f1_tok(
        x_eval_carp, eval_y, f1_mat, tok_norm_mat, is_sparse=False, seed=seed
    )

    bansal_utility_chosen = np.argmax(bansal_f1_oof - 0.02 * bansal_tok_oof, axis=1)
    carp_utility_chosen = np.argmax(carp_f1_oof - 0.02 * carp_tok_oof, axis=1)
    carp_frugal_chosen = np.argmax(carp_f1_oof - 0.08 * carp_tok_oof, axis=1)
    true_empirical_oracle = np.argmax(f1_mat, axis=1)

    policies: Dict[str, np.ndarray] = {
        "Always-NaiveRAG": np.zeros(n_eval, dtype=np.int64),
        "Always-BridgeHybridRAG": np.ones(n_eval, dtype=np.int64),
        "Always-IterativeRAG": np.full(n_eval, 2, dtype=np.int64),
        "Bansal-Router (Query-Only)": router_preds_test["Bansal (2026) SOTA: TF-IDF+SVM"][
            eval_in_test_pos
        ],
        "Bansal-Utility (Query-Only, \u03bb=0.02)": bansal_utility_chosen,
    }
    if "Dense-MLP (BGE-M3)" in router_preds_test:
        policies["Dense-MLP Router (Query-Only)"] = router_preds_test["Dense-MLP (BGE-M3)"][
            eval_in_test_pos
        ]
    if dense_f1_oof is not None and dense_tok_oof is not None:
        policies["Dense-Utility (Query-Only, \u03bb=0.02)"] = np.argmax(
            dense_f1_oof - 0.02 * dense_tok_oof, axis=1
        )
    policies.update(
        {
            "Corpus-Macro Router (Joint)": router_preds_test["Corpus-Macro Joint Baseline"][
                eval_in_test_pos
            ],
            "CARP-RAG Type-Router (Ours)": router_preds_test["CARP-RAG (Ours)"][
                eval_in_test_pos
            ],
            "CARP-RAG Utility (Ours, \u03bb=0.02)": carp_utility_chosen,
            "CARP-RAG Frugal (Ours, \u03bb=0.08)": carp_frugal_chosen,
            "Oracle Type-Router": eval_y,
            "True Empirical Oracle (Max-F1)": true_empirical_oracle,
        }
    )

    def _score(name: str, chosen: np.ndarray) -> Dict:
        return eval_e2e_policy(
            name, chosen, f1_mat, rec_mat, sim_mat, tok_mat, iter_total_tok
        )

    e2e_rows = [_score(pname, pids) for pname, pids in policies.items()]

    pareto_curve: List[Dict] = []
    for lam in PARETO_LAMBDAS:
        c_pick = np.argmax(carp_f1_oof - lam * carp_tok_oof, axis=1)
        b_pick = np.argmax(bansal_f1_oof - lam * bansal_tok_oof, axis=1)
        entry = {
            "lambda": lam,
            "carp_rag": _score(f"CARP-RAG (\u03bb={lam})", c_pick),
            "bansal_utility": _score(f"Bansal-Utility (\u03bb={lam})", b_pick),
        }
        if dense_f1_oof is not None and dense_tok_oof is not None:
            d_pick = np.argmax(dense_f1_oof - lam * dense_tok_oof, axis=1)
            entry["dense_utility"] = _score(f"Dense-Utility (\u03bb={lam})", d_pick)
        pareto_curve.append(entry)

    return e2e_rows, pareto_curve
