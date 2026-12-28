"""Unified-scale Stage-II decoupled utility modeling, asymmetric recombination, and nested calibration.

Canonical formulation (Eqs. 7-11 of the paper):
  - Quality target: q_{im} = F_{im}^{(100)} / 100 in [0, 1]
  - Effective cost: W_{im}^{(gamma)} = L^{in}_{im} + gamma * L^{out}_{im}  (gamma >= 1)
  - Normalization:  D_gamma = mean_{i in train_fold} W_{i3}^{(gamma)}
  - Dispatch rule:  m*(i) = argmax_m [ q_hat_{im} - eta * W_hat_{im}^{(gamma)} / D_gamma ]
"""

from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def fit_hybrid_regressor_pair(
    x_tr: np.ndarray,
    x_tr_s: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    x_te_s: np.ndarray,
    seed: int = 2026,
    learner: str = "hybrid",
    n_jobs: int = 1,
    return_components: bool = False,
):
    """Fit RidgeCV, LightGBM, or 0.5/0.5 hybrid regressor and return ``(preds, n_base_fits)``.

    When ``return_components=True`` and ``learner=='hybrid'``, returns
    ``(pred_hybrid, pred_ridge, pred_lgbm, n_base_fits)``.
    """
    if learner == "ridge":
        lin = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr_s, y_tr)
        p_lin = lin.predict(x_te_s)
        return (p_lin, p_lin, p_lin, 1) if return_components else (p_lin, 1)
    if learner == "lgbm":
        reg = lgb.LGBMRegressor(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=n_jobs,
            verbose=-1,
        ).fit(x_tr, y_tr)
        p_lgb = reg.predict(x_te)
        return (p_lgb, p_lgb, p_lgb, 1) if return_components else (p_lgb, 1)

    lin = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr_s, y_tr)
    reg = lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=10,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=n_jobs,
        verbose=-1,
    ).fit(x_tr, y_tr)
    p_lin = lin.predict(x_te_s)
    p_lgb = reg.predict(x_te)
    p_hyb = 0.5 * p_lgb + 0.5 * p_lin
    if return_components:
        return p_hyb, p_lin, p_lgb, 2
    return p_hyb, 2


def fit_predict_oof_decoupled(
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
    n_jobs: int = 1,
    save_components: bool = False,
) -> Dict:
    """Fit 5-fold OOF decoupled quality, total-token, prefill-token, and decode-token heads.

    When ``fit_split_in_out=True``, prefill (L^{in}) and decode (L^{out}) heads are fitted
    ONCE per outer fold (9 target heads total: 3 quality + 3 prefill + 3 decode), enabling
    exact zero-retraining analytical recombination across arbitrary decode weights gamma >= 1.
    """
    n_eval = f1_frac.shape[0]
    w1_mat = ptok_mat + ctok_mat

    pred_q = np.zeros((n_eval, 3), dtype=np.float64)
    pred_w1 = np.zeros((n_eval, 3), dtype=np.float64)
    pred_in = np.zeros((n_eval, 3), dtype=np.float64)
    pred_out = np.zeros((n_eval, 3), dtype=np.float64)
    pred_w1_static = np.zeros((n_eval, 3), dtype=np.float64)
    pred_q_ridge = np.zeros((n_eval, 3), dtype=np.float64) if save_components else None
    pred_q_lgbm = np.zeros((n_eval, 3), dtype=np.float64) if save_components else None
    pred_w1_ridge = np.zeros((n_eval, 3), dtype=np.float64) if save_components else None
    pred_w1_lgbm = np.zeros((n_eval, 3), dtype=np.float64) if save_components else None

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
                if save_components:
                    pq, pq_r, pq_l, fq = fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, yq, x_te_f, x_te_s,
                        seed=seed, learner=learner, n_jobs=n_jobs, return_components=True,
                    )
                    pw1, pw1_r, pw1_l, fw1 = fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, yw1, x_te_f, x_te_s,
                        seed=seed, learner=learner, n_jobs=n_jobs, return_components=True,
                    )
                    pred_q_ridge[u_te, pid] = pq_r
                    pred_q_lgbm[u_te, pid] = pq_l
                    pred_w1_ridge[u_te, pid] = pw1_r
                    pred_w1_lgbm[u_te, pid] = pw1_l
                else:
                    pq, fq = fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, yq, x_te_f, x_te_s, seed=seed, learner=learner, n_jobs=n_jobs
                    )
                    pw1, fw1 = fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, yw1, x_te_f, x_te_s, seed=seed, learner=learner, n_jobs=n_jobs
                    )
                pred_q[u_te, pid] = pq
                pred_w1[u_te, pid] = pw1
                fit_counts["quality_base_fits"] += fq
                fit_counts["w1_base_fits"] += fw1
                if fit_split_in_out:
                    pin, fin = fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, yin, x_te_f, x_te_s, seed=seed, learner=learner, n_jobs=n_jobs
                    )
                    pout, fout = fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, yout, x_te_f, x_te_s, seed=seed, learner=learner, n_jobs=n_jobs
                    )
                    pred_in[u_te, pid] = pin
                    pred_out[u_te, pid] = pout
                    fit_counts["split_in_out_base_fits"] += fin + fout

            pred_w1_static[u_te, pid] = float(np.mean(yw1))
            model_ids.append(f"fold{f_idx}_p{pid}_{learner}_seed{seed}")

    d1_per_query = np.array([fold_d1[f] for f in fold_ids], dtype=np.float64)
    out = {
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
    if save_components:
        out["ridge_only"] = {
            "pred_q": pred_q_ridge,
            "pred_w1": pred_w1_ridge,
            "pred_w1_norm": pred_w1_ridge / d1_per_query[:, None],
            "fold_ids": fold_ids,
        }
        out["lgbm_only"] = {
            "pred_q": pred_q_lgbm,
            "pred_w1": pred_w1_lgbm,
            "pred_w1_norm": pred_w1_lgbm / d1_per_query[:, None],
            "fold_ids": fold_ids,
        }
    return out


def recombine_asymmetric_cost_frozen(
    pred_in: np.ndarray,
    pred_out: np.ndarray,
    ptok_mat: np.ndarray,
    ctok_mat: np.ndarray,
    fold_ids: np.ndarray,
    gamma: float,
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    """Analytically recombine frozen prefill/decode heads for any decode weight gamma >= 1."""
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


def fit_predict_oof_param_conditioned(
    x_feat: np.ndarray,
    eval_y: np.ndarray,
    f1_frac: np.ndarray,
    w1_mat: np.ndarray,
    eta_grid: Sequence[float],
    seed: int = 2026,
    n_splits: int = 5,
    split_indices: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    n_jobs: int = 1,
) -> Dict[float, np.ndarray]:
    """Fit a 3-head parameter-conditioned shared direct-utility model taking ``[z_i, eta]``."""
    n_eval = f1_frac.shape[0]
    eta_arr = np.asarray(eta_grid, dtype=np.float64)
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
                n_jobs=n_jobs,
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
    n_jobs: int = 1,
) -> Dict:
    """Leakage-free nested inner-CV target-savings calibration for a single target ``tau``."""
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
        inner_res = fit_predict_oof_decoupled(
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
            n_jobs=n_jobs,
        )
        in_q = inner_res["pred_q"]
        if abs(gamma - 1.0) < 1e-9:
            in_w_hat = inner_res["pred_w1_static"] if use_static_cost else inner_res["pred_w1"]
            in_w_norm = (
                inner_res["pred_w1_static_norm"] if use_static_cost else inner_res["pred_w1_norm"]
            )
        else:
            in_w_hat, in_w_norm, _ = recombine_asymmetric_cost_frozen(
                inner_res["pred_in"],
                inner_res["pred_out"],
                ptok_mat[u_tr],
                ctok_mat[u_tr],
                inner_res["fold_ids"],
                gamma=gamma,
            )
            if use_static_cost:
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

        scores_grid = in_q[None, :, :] - eta_grid[:, None, None] * in_w_norm[None, :, :]
        picks_grid = np.argmax(scores_grid, axis=2)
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
            best_i = int(feasible[0])
            fold_reachable.append(True)
        else:
            best_i = int(np.argmax(save_grid))
            fold_reachable.append(False)

        eta_star = float(eta_grid[best_i])
        chosen_eta_per_fold.append(round(eta_star, 4))
        fold_inner_save_pct.append(round(float(save_grid[best_i]), 2))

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
                    pin = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr_f, ptok_mat[u_tr, pid]).predict(x_te_f)
                    pout = RidgeCV(alphas=[1.0, 10.0, 100.0], cv=3).fit(x_tr_f, ctok_mat[u_tr, pid]).predict(x_te_f)
                    out_w[:, pid] = pin + float(gamma) * pout
            else:
                out_q[:, pid], _ = fit_hybrid_regressor_pair(
                    x_tr_f, x_tr_s, yq, x_te_f, x_te_s, seed=seed, learner=learner, n_jobs=n_jobs
                )
                if use_static_cost:
                    out_w[:, pid] = float(np.mean(w_mat[u_tr, pid]))
                elif abs(gamma - 1.0) < 1e-9:
                    out_w[:, pid], _ = fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, w_mat[u_tr, pid], x_te_f, x_te_s, seed=seed, learner=learner, n_jobs=n_jobs
                    )
                else:
                    pin, _ = fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, ptok_mat[u_tr, pid], x_te_f, x_te_s, seed=seed, learner=learner, n_jobs=n_jobs
                    )
                    pout, _ = fit_hybrid_regressor_pair(
                        x_tr_f, x_tr_s, ctok_mat[u_tr, pid], x_te_f, x_te_s, seed=seed, learner=learner, n_jobs=n_jobs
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
    target_savings_pcts: Sequence[float],
    precomputed_outer_oof: Dict,
    is_sparse: bool = False,
    learner: str = "hybrid",
    use_static_cost: bool = False,
    cost_modes: Tuple[str, ...] = ("realized",),
    seed: int = 2026,
    n_inner: int = 3,
    eta_grid: Optional[np.ndarray] = None,
    outer_splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    n_jobs: int = 1,
    inner_cache: Optional[List[Dict]] = None,
) -> Dict[Tuple[str, float], Dict]:
    """Fast mathematically identical nested calibration across multiple ``(cost_mode, tau)`` pairs.

    Optionally accepts/populates ``inner_cache`` (list of per-outer-fold inner OOF dicts) so
    static-cost ablations sharing the same outer feature matrix reuse inner predictions with
    zero redundant refitting.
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
        if inner_cache is not None and f_idx < len(inner_cache):
            inner_res = inner_cache[f_idx]
        else:
            inner_res = fit_predict_oof_decoupled(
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
                n_jobs=n_jobs,
            )
            if inner_cache is not None:
                inner_cache.append(inner_res)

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
