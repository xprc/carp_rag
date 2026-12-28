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


def _fit_hybrid_regressor_pair(
    x_tr: np.ndarray,
    x_tr_s: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    x_te_s: np.ndarray,
    seed: int = 2026,
    learner: str = "hybrid",
) -> Tuple[np.ndarray, int]:
    """Fit RidgeCV, LightGBM, or 0.5/0.5 hybrid regressor and return (preds, n_base_fits)."""
    if learner == "ridge":
        lin = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr_s, y_tr)
        return lin.predict(x_te_s), 1
    if learner == "lgbm":
        reg = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
        ).fit(x_tr, y_tr)
        return reg.predict(x_te), 1
    lin = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr_s, y_tr)
    reg = lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        verbose=-1,
    ).fit(x_tr, y_tr)
    return 0.5 * reg.predict(x_te) + 0.5 * lin.predict(x_te_s), 2


def fit_predict_oof_unified_decoupled(
    x_feat,
    eval_y: np.ndarray,
    f1_frac: np.ndarray,
    ptok_mat: np.ndarray,
    ctok_mat: np.ndarray,
    is_sparse: bool = False,
    learner: str = "hybrid",
    seed: int = 2026,
    n_splits: int = 5,
    split_indices: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    fit_split_in_out: bool = True,
) -> Dict:
    """Fit unified OOF decoupled quality, total-token, prefill-token, and decode-token heads.

    Follows the canonical parameterization:
      q_{im} = F_{im}^{(100)} / 100 in [0, 1],
      W_{im}^{(gamma)} = L^{in}_{im} + gamma * L^{out}_{im},
      D_gamma = mean_{i in train_fold} W_{i3}^{(gamma)}.

    Crucially, prefill (L^{in}) and decode (L^{out}) heads are fitted ONCE per outer fold
    (9 target heads total: 3 quality + 3 prefill + 3 decode), enabling verified zero-retrain
    analytical recombination across arbitrary decode multipliers gamma >= 1.
    """
    n_eval = f1_frac.shape[0]
    w1_mat = ptok_mat + ctok_mat

    pred_q = np.zeros((n_eval, 3), dtype=np.float64)
    pred_w1 = np.zeros((n_eval, 3), dtype=np.float64)
    pred_in = np.zeros((n_eval, 3), dtype=np.float64)
    pred_out = np.zeros((n_eval, 3), dtype=np.float64)
    pred_w1_static = np.zeros((n_eval, 3), dtype=np.float64)
    fold_ids = np.full(n_eval, -1, dtype=np.int64)
    fold_d1: List[float] = []

    if split_indices is None:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(skf.split(np.zeros(n_eval), eval_y))
    else:
        splits = split_indices

    fit_counts = {"quality_base_fits": 0, "w1_base_fits": 0, "split_in_out_base_fits": 0}
    model_ids: List[str] = []

    for f_idx, (u_tr, u_te) in enumerate(splits):
        fold_ids[u_te] = f_idx
        d1_tr = float(np.mean(w1_mat[u_tr, 2]))
        fold_d1.append(d1_tr)
        x_tr_f, x_te_f = x_feat[u_tr], x_feat[u_te]
        if not is_sparse:
            sc = StandardScaler()
            x_tr_s = sc.fit_transform(x_tr_f)
            x_te_s = sc.transform(x_te_f)
        for pid in range(3):
            yq = f1_frac[u_tr, pid]
            yw1 = w1_mat[u_tr, pid]
            yin = ptok_mat[u_tr, pid]
            yout = ctok_mat[u_tr, pid]

            if is_sparse:
                lin_q = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr_f, yq)
                lin_w1 = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr_f, yw1)
                pred_q[u_te, pid] = lin_q.predict(x_te_f)
                pred_w1[u_te, pid] = lin_w1.predict(x_te_f)
                fit_counts["quality_base_fits"] += 1
                fit_counts["w1_base_fits"] += 1
                if fit_split_in_out:
                    lin_in = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr_f, yin)
                    lin_out = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr_f, yout)
                    pred_in[u_te, pid] = lin_in.predict(x_te_f)
                    pred_out[u_te, pid] = lin_out.predict(x_te_f)
                    fit_counts["split_in_out_base_fits"] += 2
            else:
                pq, fq = _fit_hybrid_regressor_pair(
                    x_tr_f, x_tr_s, yq, x_te_f, x_te_s, seed=seed, learner=learner
                )
                pw1, fw1 = _fit_hybrid_regressor_pair(
                    x_tr_f, x_tr_s, yw1, x_te_f, x_te_s, seed=seed, learner=learner
                )
                pred_q[u_te, pid] = pq
                pred_w1[u_te, pid] = pw1
                fit_counts["quality_base_fits"] += fq
                fit_counts["w1_base_fits"] += fw1
                if fit_split_in_out:
                    pin, fin = _fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, yin, x_te_f, x_te_s, seed=seed, learner=learner
                    )
                    pout, fout = _fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, yout, x_te_f, x_te_s, seed=seed, learner=learner
                    )
                    pred_in[u_te, pid] = pin
                    pred_out[u_te, pid] = pout
                    fit_counts["split_in_out_base_fits"] += fin + fout

            pred_w1_static[u_te, pid] = float(np.mean(yw1))
            model_ids.append(f"fold{f_idx}_p{pid}_{learner}_seed{seed}")

    d1_per_query = np.array([fold_d1[f] for f in fold_ids], dtype=np.float64)
    return {
        "pred_q": pred_q,
        "pred_w1": pred_w1,
        "pred_w1_norm": pred_w1 / d1_per_query[:, None],
        "pred_w1_static": pred_w1_static,
        "pred_w1_static_norm": pred_w1_static / d1_per_query[:, None],
        "pred_in": pred_in,
        "pred_out": pred_out,
        "fold_ids": fold_ids,
        "fold_d1": fold_d1,
        "d1_per_query": d1_per_query,
        "fit_counts": fit_counts,
        "model_ids": model_ids,
    }


def recombine_asymmetric_cost_zero_retrain(
    pred_in: np.ndarray,
    pred_out: np.ndarray,
    ptok_mat: np.ndarray,
    ctok_mat: np.ndarray,
    fold_ids: np.ndarray,
    gamma: float,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Analytically recombine frozen prefill/decode predictions for decode weight gamma >= 1.

    Performs zero model refitting: computes ``W_hat_gamma = pred_in + gamma * pred_out``
    and normalizes each outer test fold strictly by its training-fold mean ``D_gamma``
    for ``m_3``.
    """
    w_true_gamma = ptok_mat + float(gamma) * ctok_mat
    w_hat_gamma = pred_in + float(gamma) * pred_out
    n_folds = int(np.max(fold_ids)) + 1
    fold_d_gamma: List[float] = []
    d_per_query = np.zeros(len(fold_ids), dtype=np.float64)
    for f_idx in range(n_folds):
        tr_mask = fold_ids != f_idx
        te_mask = fold_ids == f_idx
        d_tr = float(np.mean(w_true_gamma[tr_mask, 2]))
        fold_d_gamma.append(d_tr)
        d_per_query[te_mask] = d_tr
    w_hat_norm = w_hat_gamma / d_per_query[:, None]
    return w_hat_gamma, w_hat_norm, fold_d_gamma


def fit_predict_oof_param_conditioned_utility(
    x_feat: np.ndarray,
    eval_y: np.ndarray,
    f1_frac: np.ndarray,
    w1_mat: np.ndarray,
    eta_grid: List[float],
    seed: int = 2026,
    n_splits: int = 5,
    split_indices: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
) -> Dict[float, np.ndarray]:
    """Fit a parameter-conditioned shared direct-utility model taking [z_i, eta] as input.

    Uses only 3 shared hybrid models per fold (one per pipeline) trained across stacked
    ``(z_i, eta)`` tuples rather than 3 * |eta_grid| separate coupled models.
    """
    n_eval = f1_frac.shape[0]
    eta_arr = np.asarray(eta_grid, dtype=np.float64)
    n_eta = len(eta_arr)
    preds_by_eta: Dict[float, np.ndarray] = {
        float(e): np.zeros((n_eval, 3), dtype=np.float64) for e in eta_arr
    }

    if split_indices is None:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(skf.split(np.zeros(n_eval), eval_y))
    else:
        splits = split_indices

    for u_tr, u_te in splits:
        d1_tr = float(np.mean(w1_mat[u_tr, 2]))
        w1_norm_tr = w1_mat[u_tr] / d1_tr

        x_tr_base = x_feat[u_tr]
        x_te_base = x_feat[u_te]
        n_tr = len(u_tr)
        n_te = len(u_te)

        # Stack across eta grid: (n_tr * n_eta, d + 1)
        x_tr_stack = np.vstack(
            [np.column_stack([x_tr_base, np.full(n_tr, e, dtype=np.float64)]) for e in eta_arr]
        )
        sc = StandardScaler()
        x_tr_stack_s = sc.fit_transform(x_tr_stack)

        x_te_by_eta = {}
        x_te_by_eta_s = {}
        for e in eta_arr:
            xe = np.column_stack([x_te_base, np.full(n_te, e, dtype=np.float64)])
            x_te_by_eta[float(e)] = xe
            x_te_by_eta_s[float(e)] = sc.transform(xe)

        for pid in range(3):
            y_stack = np.concatenate(
                [f1_frac[u_tr, pid] - float(e) * w1_norm_tr[:, pid] for e in eta_arr]
            )
            lin = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr_stack_s, y_stack)
            reg = lgb.LGBMRegressor(
                n_estimators=160,
                learning_rate=0.05,
                num_leaves=15,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                verbose=-1,
            ).fit(x_tr_stack, y_stack)
            for e in eta_arr:
                ef = float(e)
                preds_by_eta[ef][u_te, pid] = 0.5 * reg.predict(
                    x_te_by_eta[ef]
                ) + 0.5 * lin.predict(x_te_by_eta_s[ef])

    return preds_by_eta


def calibrate_nested_target_savings(
    x_feat,
    eval_y: np.ndarray,
    f1_frac: np.ndarray,
    ptok_mat: np.ndarray,
    ctok_mat: np.ndarray,
    target_savings_pct: float,
    is_sparse: bool = False,
    learner: str = "hybrid",
    use_static_cost: bool = False,
    cost_mode: str = "realized",
    gamma: float = 1.0,
    seed: int = 2026,
    n_outer: int = 5,
    n_inner: int = 3,
    eta_grid: Optional[np.ndarray] = None,
    outer_splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
) -> Dict:
    """Leakage-free nested inner-CV target-savings calibration on unified scale.

    For each outer fold:
      1. Produces inner-CV OOF quality/cost predictions strictly inside the outer train fold.
      2. Sweeps ``eta_grid`` to compute inner savings ``S_V(eta)`` using either realized
         inner-train costs (``cost_mode='realized'``, primary) or predicted costs
         (``cost_mode='predicted'``, sensitivity).
      3. Selects the smallest ``eta in eta_grid`` achieving ``S_V(eta) >= target_savings_pct``;
         if unreachable on the grid, falls back to the ``eta`` maximizing ``S_V(eta)`` and
         records ``reachable=False`` for that fold.
      4. Fits outer-train heads once and dispatches outer-test queries using that fold's ``eta``.
    """
    if eta_grid is None:
        eta_grid = np.round(np.arange(0.0, 1.002, 0.002), 6)

    n_eval = f1_frac.shape[0]
    w_mat = ptok_mat + float(gamma) * ctok_mat
    if outer_splits is None:
        skf_out = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
        splits = list(skf_out.split(np.zeros(n_eval), eval_y))
    else:
        splits = outer_splits

    chosen_all = np.zeros(n_eval, dtype=np.int64)
    chosen_eta_per_fold: List[float] = []
    fold_reachable: List[bool] = []
    fold_inner_save_pct: List[float] = []

    for f_idx, (u_tr, u_te) in enumerate(splits):
        # 1. Inner-CV OOF predictions strictly inside outer training fold
        inner_res = fit_predict_oof_unified_decoupled(
            x_feat[u_tr],
            eval_y[u_tr],
            f1_frac[u_tr],
            ptok_mat[u_tr],
            ctok_mat[u_tr],
            is_sparse=is_sparse,
            learner=learner,
            seed=seed + 100 + f_idx,
            n_splits=n_inner,
            fit_split_in_out=(abs(gamma - 1.0) >= 1e-9),
        )
        in_q = inner_res["pred_q"]
        if abs(gamma - 1.0) < 1e-9:
            in_w_hat = inner_res["pred_w1_static"] if use_static_cost else inner_res["pred_w1"]
            in_w_norm = (
                inner_res["pred_w1_static_norm"] if use_static_cost else inner_res["pred_w1_norm"]
            )
        else:
            in_w_hat, in_w_norm, _ = recombine_asymmetric_cost_zero_retrain(
                inner_res["pred_in"],
                inner_res["pred_out"],
                ptok_mat[u_tr],
                ctok_mat[u_tr],
                inner_res["fold_ids"],
                gamma=gamma,
            )
            if use_static_cost:
                # Replace with inner fold static means normalized by D_gamma
                n_in = len(u_tr)
                w_tr_sub = w_mat[u_tr]
                st_norm = np.zeros((n_in, 3), dtype=np.float64)
                st_raw = np.zeros((n_in, 3), dtype=np.float64)
                for inf_id in range(n_inner):
                    m_tr = inner_res["fold_ids"] != inf_id
                    m_te = inner_res["fold_ids"] == inf_id
                    d_g = float(np.mean(w_tr_sub[m_tr, 2]))
                    means = np.mean(w_tr_sub[m_tr], axis=0)
                    st_raw[m_te] = means
                    st_norm[m_te] = means / max(1e-9, d_g)
                in_w_hat = st_raw
                in_w_norm = st_norm

        # Vectorized sweep over eta_grid: (n_eta, n_tr, 3)
        scores_grid = in_q[None, :, :] - eta_grid[:, None, None] * in_w_norm[None, :, :]
        picks_grid = np.argmax(scores_grid, axis=2)  # (n_eta, n_tr)
        row_idx = np.arange(len(u_tr))[None, :]

        if cost_mode == "realized":
            cost_src = w_mat[u_tr]
        elif cost_mode == "predicted":
            cost_src = np.maximum(in_w_hat, 1.0)
        else:
            raise ValueError(f"Unknown cost_mode: {cost_mode}")

        iter_cost_in = float(np.sum(cost_src[:, 2]))
        tot_cost_grid = np.sum(cost_src[row_idx, picks_grid], axis=1)
        save_grid = (iter_cost_in - tot_cost_grid) / max(1.0, iter_cost_in) * 100.0

        feasible = np.where(save_grid >= float(target_savings_pct))[0]
        if feasible.size > 0:
            best_i = int(feasible[0])  # smallest eta hitting target
            fold_reachable.append(True)
        else:
            best_i = int(np.argmax(save_grid))  # fallback: max achievable savings
            fold_reachable.append(False)

        eta_star = float(eta_grid[best_i])
        chosen_eta_per_fold.append(round(eta_star, 4))
        fold_inner_save_pct.append(round(float(save_grid[best_i]), 2))

        # 2. Fit outer-train heads once & dispatch outer-test
        d_outer = float(np.mean(w_mat[u_tr, 2]))
        x_tr_f, x_te_f = x_feat[u_tr], x_feat[u_te]
        if not is_sparse:
            sc = StandardScaler()
            x_tr_s = sc.fit_transform(x_tr_f)
            x_te_s = sc.transform(x_te_f)

        out_q = np.zeros((len(u_te), 3), dtype=np.float64)
        out_w = np.zeros((len(u_te), 3), dtype=np.float64)
        for pid in range(3):
            yq = f1_frac[u_tr, pid]
            if is_sparse:
                out_q[:, pid] = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr_f, yq).predict(x_te_f)
                if use_static_cost:
                    out_w[:, pid] = float(np.mean(w_mat[u_tr, pid]))
                elif abs(gamma - 1.0) < 1e-9:
                    out_w[:, pid] = (
                        RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3)
                        .fit(x_tr_f, w_mat[u_tr, pid])
                        .predict(x_te_f)
                    )
                else:
                    pin = (
                        RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3)
                        .fit(x_tr_f, ptok_mat[u_tr, pid])
                        .predict(x_te_f)
                    )
                    pout = (
                        RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3)
                        .fit(x_tr_f, ctok_mat[u_tr, pid])
                        .predict(x_te_f)
                    )
                    out_w[:, pid] = pin + float(gamma) * pout
            else:
                out_q[:, pid], _ = _fit_hybrid_regressor_pair(
                    x_tr_f, x_tr_s, yq, x_te_f, x_te_s, seed=seed, learner=learner
                )
                if use_static_cost:
                    out_w[:, pid] = float(np.mean(w_mat[u_tr, pid]))
                elif abs(gamma - 1.0) < 1e-9:
                    out_w[:, pid], _ = _fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, w_mat[u_tr, pid], x_te_f, x_te_s, seed=seed, learner=learner
                    )
                else:
                    pin, _ = _fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, ptok_mat[u_tr, pid], x_te_f, x_te_s, seed=seed, learner=learner
                    )
                    pout, _ = _fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, ctok_mat[u_tr, pid], x_te_f, x_te_s, seed=seed, learner=learner
                    )
                    out_w[:, pid] = pin + float(gamma) * pout

        chosen_all[u_te] = np.argmax(out_q - eta_star * (out_w / d_outer), axis=1)

    idx = np.arange(n_eval)
    iter_cost = float(np.sum(w_mat[:, 2]))
    realized_cost = float(np.sum(w_mat[idx, chosen_all]))
    realized_save_pct = (iter_cost - realized_cost) / max(1.0, iter_cost) * 100.0
    counts = np.bincount(chosen_all, minlength=3)

    return {
        "target_savings_pct": float(target_savings_pct),
        "cost_mode": cost_mode,
        "gamma": float(gamma),
        "eta_per_fold": chosen_eta_per_fold,
        "eta_mean": round(float(np.mean(chosen_eta_per_fold)), 3),
        "eta_std": round(float(np.std(chosen_eta_per_fold)), 3),
        "all_folds_reachable": bool(all(fold_reachable)),
        "fold_reachable": fold_reachable,
        "fold_inner_save_pct": fold_inner_save_pct,
        "answer_f1": round(float(np.mean(f1_frac[idx, chosen_all])) * 100.0, 2),
        "realized_tok_per_q": round(realized_cost / float(n_eval), 1),
        "realized_savings_pct": round(realized_save_pct, 2),
        "signed_drift_pp": round(realized_save_pct - float(target_savings_pct), 2),
        "abs_drift_pp": round(abs(realized_save_pct - float(target_savings_pct)), 2),
        "dispatch_pct": {
            "m1": round(float(counts[0]) / float(n_eval) * 100.0, 1),
            "m2": round(float(counts[1]) / float(n_eval) * 100.0, 1),
            "m3": round(float(counts[2]) / float(n_eval) * 100.0, 1),
        },
        "chosen": chosen_all,
    }


def calibrate_nested_target_savings_multi(
    x_feat,
    eval_y: np.ndarray,
    f1_frac: np.ndarray,
    ptok_mat: np.ndarray,
    ctok_mat: np.ndarray,
    target_savings_pcts: List[float],
    precomputed_outer_oof: Dict,
    is_sparse: bool = False,
    learner: str = "hybrid",
    use_static_cost: bool = False,
    cost_modes: Tuple[str, ...] = ("realized",),
    seed: int = 2026,
    n_inner: int = 3,
    eta_grid: Optional[np.ndarray] = None,
    outer_splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
) -> Dict[Tuple[str, float], Dict]:
    """Fast mathematically identical nested calibration across multiple (cost_mode, tau) pairs.

    Reuses precomputed outer-fold OOF predictions (strictly trained on each outer fold's u_tr)
    and fits inner-3-fold models ONCE per outer fold, sweeping all targets and cost modes via
    vectorized numpy operations.
    """
    if eta_grid is None:
        eta_grid = np.round(np.arange(0.0, 1.002, 0.002), 6)

    n_eval = f1_frac.shape[0]
    w_mat = ptok_mat + ctok_mat
    if outer_splits is None:
        skf_out = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        splits = list(skf_out.split(np.zeros(n_eval), eval_y))
    else:
        splits = outer_splits

    out_q_all = precomputed_outer_oof["pred_q"]
    out_w_norm_all = (
        precomputed_outer_oof["pred_w1_static_norm"]
        if use_static_cost
        else precomputed_outer_oof["pred_w1_norm"]
    )

    acc: Dict[Tuple[str, float], Dict] = {
        (cm, float(tau)): {
            "chosen": np.zeros(n_eval, dtype=np.int64),
            "eta_per_fold": [],
            "fold_reachable": [],
            "fold_inner_save_pct": [],
        }
        for cm in cost_modes
        for tau in target_savings_pcts
    }

    for f_idx, (u_tr, u_te) in enumerate(splits):
        inner_res = fit_predict_oof_unified_decoupled(
            x_feat[u_tr],
            eval_y[u_tr],
            f1_frac[u_tr],
            ptok_mat[u_tr],
            ctok_mat[u_tr],
            is_sparse=is_sparse,
            learner=learner,
            seed=seed + 100 + f_idx,
            n_splits=n_inner,
            fit_split_in_out=False,
        )
        in_q = inner_res["pred_q"]
        in_w_hat = inner_res["pred_w1_static"] if use_static_cost else inner_res["pred_w1"]
        in_w_norm = (
            inner_res["pred_w1_static_norm"] if use_static_cost else inner_res["pred_w1_norm"]
        )

        scores_grid = in_q[None, :, :] - eta_grid[:, None, None] * in_w_norm[None, :, :]
        picks_grid = np.argmax(scores_grid, axis=2)
        row_idx = np.arange(len(u_tr))[None, :]

        for cm in cost_modes:
            cost_src = w_mat[u_tr] if cm == "realized" else np.maximum(in_w_hat, 1.0)
            iter_cost_in = float(np.sum(cost_src[:, 2]))
            tot_cost_grid = np.sum(cost_src[row_idx, picks_grid], axis=1)
            save_grid = (iter_cost_in - tot_cost_grid) / max(1.0, iter_cost_in) * 100.0

            for tau in target_savings_pcts:
                key = (cm, float(tau))
                feasible = np.where(save_grid >= float(tau))[0]
                if feasible.size > 0:
                    best_i = int(feasible[0])
                    acc[key]["fold_reachable"].append(True)
                else:
                    best_i = int(np.argmax(save_grid))
                    acc[key]["fold_reachable"].append(False)
                eta_star = float(eta_grid[best_i])
                acc[key]["eta_per_fold"].append(round(eta_star, 4))
                acc[key]["fold_inner_save_pct"].append(round(float(save_grid[best_i]), 2))
                acc[key]["chosen"][u_te] = np.argmax(
                    out_q_all[u_te] - eta_star * out_w_norm_all[u_te], axis=1
                )

    idx = np.arange(n_eval)
    iter_cost = float(np.sum(w_mat[:, 2]))
    results: Dict[Tuple[str, float], Dict] = {}
    for (cm, tau), st in acc.items():
        chosen_all = st["chosen"]
        realized_cost = float(np.sum(w_mat[idx, chosen_all]))
        realized_save_pct = (iter_cost - realized_cost) / max(1.0, iter_cost) * 100.0
        counts = np.bincount(chosen_all, minlength=3)
        results[(cm, tau)] = {
            "target_savings_pct": tau,
            "cost_mode": cm,
            "gamma": 1.0,
            "eta_per_fold": st["eta_per_fold"],
            "eta_mean": round(float(np.mean(st["eta_per_fold"])), 3),
            "eta_std": round(float(np.std(st["eta_per_fold"])), 3),
            "all_folds_reachable": bool(all(st["fold_reachable"])),
            "fold_reachable": st["fold_reachable"],
            "fold_inner_save_pct": st["fold_inner_save_pct"],
            "answer_f1": round(float(np.mean(f1_frac[idx, chosen_all])) * 100.0, 2),
            "realized_tok_per_q": round(realized_cost / float(n_eval), 1),
            "realized_savings_pct": round(realized_save_pct, 2),
            "signed_drift_pp": round(realized_save_pct - tau, 2),
            "abs_drift_pp": round(abs(realized_save_pct - tau), 2),
            "dispatch_pct": {
                "m1": round(float(counts[0]) / float(n_eval) * 100.0, 1),
                "m2": round(float(counts[1]) / float(n_eval) * 100.0, 1),
                "m3": round(float(counts[2]) / float(n_eval) * 100.0, 1),
            },
            "chosen": chosen_all,
        }
    return results
