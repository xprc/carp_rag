"""Optional 71-D GPU dense-enhanced track (BGE-M3 +8-D alignment +3-D dense OOF, K=25).

Strictly separate from the primary 60-D zero-GPU track; reproduces the Appendix C &
Table 1 footnote GPU track (`95.86%` Stage-I accuracy, `Dense-MLP 91.72%`, and the
71-D Pareto curve) directly from BGE-M3 embeddings and profiled LLM generation logs.
"""

import json
import os
import re
from typing import Dict, List

import lightgbm as lgb
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from carp_rag.config import DOMAINS, ETA_GRID
from carp_rag.data import (
    ensure_data_downloaded,
    load_all_queries,
    load_raw_generations,
    make_stratified_split,
    resolve_output_file,
)
from carp_rag.evaluation.metrics import clf_summary
from carp_rag.features import (
    build_corpus_probe_index,
    compute_dense_oof_probs,
    compute_lexical_oof_probs,
    extract_probe_at_k,
    extract_surface_features,
    load_or_compute_dense_artifacts,
    precompute_top50_candidates,
)
from carp_rag.routers.stage1 import fit_lgbm_early_stop, train_val_tune_lgbm


def _fit_oof_71d_curve(
    x_feat,
    eval_y: np.ndarray,
    f1_frac: np.ndarray,
    tok_mat: np.ndarray,
    is_sparse: bool = False,
    seed: int = 2026,
) -> tuple:
    """5-fold OOF quality/cost predictor for the archived 71-D Appendix C GPU track."""
    n_eval = f1_frac.shape[0]
    tok_norm = tok_mat / 2000.0
    pred_f1 = np.zeros((n_eval, 3), dtype=np.float64)
    pred_tok = np.zeros((n_eval, 3), dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    for u_tr, u_te in skf.split(np.zeros(n_eval), eval_y):
        x_tr_f, x_te_f = x_feat[u_tr], x_feat[u_te]
        if not is_sparse:
            sc = StandardScaler()
            x_tr_s = sc.fit_transform(x_tr_f)
            x_te_s = sc.transform(x_te_f)
        for pid in range(3):
            for target_mat, pred_out in ((f1_frac, pred_f1), (tok_norm, pred_tok)):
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
                        n_jobs=1,
                        verbose=-1,
                    ).fit(x_tr_f, y_fold)
                    pred_out[u_te, pid] = 0.5 * reg.predict(x_te_f) + 0.5 * lin.predict(x_te_s)
    return pred_f1, pred_tok


def run_dense_71d_track(
    data_dir: str,
    out_dir: str,
    embedder_name: str = "BAAI/bge-m3",
    llm_name: str = "Qwen/Qwen3.5-9B",
    seed: int = 2026,
) -> Dict:
    """Reproduce the separate 71-D BGE-M3 dense-enhanced track and save ``outputs/gpu_71d_<tag>.json``."""
    os.makedirs(out_dir, exist_ok=True)
    ensure_data_downloaded(data_dir)
    queries, _, y_all, domains_all = load_all_queries(data_dir)
    train_idx, val_idx, test_idx = make_stratified_split(y_all, domains_all, seed=seed)

    tr_q = [queries[i] for i in train_idx]
    val_q = [queries[i] for i in val_idx]
    te_q = [queries[i] for i in test_idx]
    y_tr, y_val, y_te = y_all[train_idx], y_all[val_idx], y_all[test_idx]
    d_te = domains_all[test_idx]

    domain_indexes: Dict[str, Dict] = {}
    x_macro_all = np.zeros((len(queries), 9), dtype=np.float64)
    x_sparse_k25 = np.zeros((len(queries), 41), dtype=np.float64)
    sparse_top50_all: List[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(len(queries))]

    for dom in DOMAINS:
        idx_obj = build_corpus_probe_index(data_dir, dom)
        domain_indexes[dom] = idx_obj
        pos = np.where(domains_all == dom)[0]
        x_macro_all[pos] = idx_obj["corpus_macro"]
        c50_i, c50_s, nnz_c = precompute_top50_candidates([queries[i] for i in pos], idx_obj)
        x_sparse_k25[pos] = extract_probe_at_k(
            [queries[i] for i in pos], idx_obj, c50_i, c50_s, nnz_c, top_k=25
        )
        for loc_i, gi in enumerate(pos):
            sparse_top50_all[gi] = c50_i[loc_i]

    _, q_embs_all, x_dense_probe, _, _ = load_or_compute_dense_artifacts(
        queries, domains_all, domain_indexes, sparse_top50_all, embedder_name, out_dir
    )
    x_surface = extract_surface_features(queries)

    # Stage-I 71-D routers
    vec_b = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=3000, min_df=2)
    xb_tr = vec_b.fit_transform(tr_q)
    xb_te = vec_b.transform(te_q)
    svm_b = SVC(kernel="rbf", C=1.0, gamma="scale", random_state=seed).fit(xb_tr, y_tr)

    sc_d = StandardScaler()
    mlp_d = MLPClassifier(
        hidden_layer_sizes=(256, 128), early_stopping=True, max_iter=200, random_state=seed
    ).fit(sc_d.fit_transform(q_embs_all[train_idx]), y_tr)

    oof_lex_tr, lex_val, lex_te = compute_lexical_oof_probs(tr_q, y_tr, val_q, te_q, seed=seed)
    oof_den_tr, den_val, den_te = compute_dense_oof_probs(
        q_embs_all[train_idx], y_tr, q_embs_all[val_idx], q_embs_all[test_idx], seed=seed
    )
    lex_mean_val = 0.5 * (lex_val[:, :3] + lex_val[:, 3:6])
    lex_mean_te = 0.5 * (lex_te[:, :3] + lex_te[:, 3:6])

    q_meta_tr = np.hstack([oof_lex_tr, oof_den_tr, x_surface[train_idx]])
    q_meta_val = np.hstack([lex_val, den_val, x_surface[val_idx]])
    q_meta_te = np.hstack([lex_te, den_te, x_surface[test_idx]])
    probe_tr = np.hstack([x_sparse_k25[train_idx], x_dense_probe[train_idx]])
    probe_val = np.hstack([x_sparse_k25[val_idx], x_dense_probe[val_idx]])
    probe_te = np.hstack([x_sparse_k25[test_idx], x_dense_probe[test_idx]])

    _, pred_macro_te, _, _ = train_val_tune_lgbm(
        np.hstack([q_meta_tr, x_macro_all[train_idx]]), y_tr,
        np.hstack([q_meta_val, x_macro_all[val_idx]]), y_val,
        np.hstack([q_meta_te, x_macro_all[test_idx]]), lex_mean_val, lex_mean_te, seed=seed,
    )
    clf_pure = fit_lgbm_early_stop(
        np.hstack([x_surface[train_idx], probe_tr]), y_tr,
        np.hstack([x_surface[val_idx], probe_val]), y_val, seed=seed,
    )
    xcarp_tr = np.hstack([q_meta_tr, probe_tr, x_macro_all[train_idx]])
    xcarp_val = np.hstack([q_meta_val, probe_val, x_macro_all[val_idx]])
    xcarp_te = np.hstack([q_meta_te, probe_te, x_macro_all[test_idx]])
    _, pred_carp_te, _, alpha_carp = train_val_tune_lgbm(
        xcarp_tr, y_tr, xcarp_val, y_val, xcarp_te, lex_mean_val, lex_mean_te, seed=seed
    )

    router_table = {
        "Bansal (2026) SOTA: TF-IDF+SVM": clf_summary(y_te, svm_b.predict(xb_te), d_te),
        "Dense-MLP (BGE-M3)": clf_summary(y_te, mlp_d.predict(sc_d.transform(q_embs_all[test_idx])), d_te),
        "Corpus-Macro Joint Baseline": clf_summary(y_te, pred_macro_te, d_te),
        "Ablation: Pure Probe (No Lexical)": clf_summary(y_te, clf_pure.predict(np.hstack([x_surface[test_idx], probe_te])), d_te),
        "CARP-RAG (Ours)": clf_summary(y_te, pred_carp_te, d_te),
    }

    # Optional Stage-II 71-D Pareto curve if raw_gens for llm_name is present
    tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", os.path.basename(llm_name.rstrip("/")))
    raw_path = resolve_output_file(out_dir, f"raw_gens_{tag}.json.gz")
    pareto_curve: List[Dict] = []
    try:
        gdata = load_raw_generations(raw_path, test_idx)
        f1_frac = gdata["f1_frac"]
        rec_100 = gdata["rec_100"]
        sim_100 = gdata["sim_100"]
        tok_mat = gdata["ttok"]
        iter_tok = float(np.sum(tok_mat[:, 2]))
        idx_all = np.arange(len(test_idx))

        b_f1, b_tok = _fit_oof_71d_curve(xb_te, y_te, f1_frac, tok_mat, is_sparse=True, seed=seed)
        d_f1, d_tok = _fit_oof_71d_curve(q_embs_all[test_idx], y_te, f1_frac, tok_mat, is_sparse=False, seed=seed)
        c_f1, c_tok = _fit_oof_71d_curve(xcarp_te, y_te, f1_frac, tok_mat, is_sparse=False, seed=seed)

        def _score(name: str, chosen: np.ndarray) -> Dict:
            t_sum = float(np.sum(tok_mat[idx_all, chosen]))
            return {
                "policy": name,
                "avg_token_f1": round(float(np.mean(f1_frac[idx_all, chosen])) * 100.0, 2),
                "avg_ans_recall": round(float(np.mean(rec_100[idx_all, chosen])), 2),
                "avg_semantic_sim": round(float(np.mean(sim_100[idx_all, chosen])), 2),
                "total_tokens": int(t_sum),
                "avg_tokens_per_query": round(t_sum / float(len(test_idx)), 1),
                "real_token_savings_vs_iter_pct": round((iter_tok - t_sum) / max(1.0, iter_tok) * 100.0, 2),
            }

        for lam in ETA_GRID:
            pareto_curve.append({
                "lambda": float(lam),
                "carp_rag": _score(f"CARP-RAG 71-D (lam={lam})", np.argmax(c_f1 - float(lam) * c_tok, axis=1)),
                "dense_utility": _score(f"Dense-Utility (lam={lam})", np.argmax(d_f1 - float(lam) * d_tok, axis=1)),
                "bansal_utility": _score(f"Bansal-Utility (lam={lam})", np.argmax(b_f1 - float(lam) * b_tok, axis=1)),
            })
    except FileNotFoundError:
        print(f"Note: {raw_path} not found yet; saved Stage-I 71-D results only.")

    payload = {
        "mode": "gpu_71d_track",
        "embedder": embedder_name,
        "llm": llm_name,
        "feature_dim": 71,
        "probe_k": 25,
        "tuned_alpha": alpha_carp,
        "n_eval_queries": int(len(test_idx)),
        "lockbox_router_table": router_table,
        "pareto_curve": pareto_curve,
    }
    out_path = os.path.join(out_dir, f"gpu_71d_{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved 71-D GPU dense-enhanced track -> {out_path} (CARP-71D Acc={router_table['CARP-RAG (Ours)']['acc_pct']:.2f}%)")
    return payload
