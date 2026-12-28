"""Zero-LLM sparse retrieval distribution probe and corpus-macro indexing."""

import math
import os
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import skew
from sklearn.feature_extraction.text import TfidfVectorizer

from carp_rag.data.loader import segment_corpus


def _shannon_entropy_norm(vals: np.ndarray) -> float:
    """Compute Shannon entropy normalized to [0, 1] over positive scores."""
    pos = vals[vals > 0.0]
    if pos.size <= 1:
        return 0.0
    total = float(np.sum(pos))
    if total <= 1e-12:
        return 0.0
    probs = pos / total
    ent = -float(np.sum(probs * np.log(probs + 1e-12)))
    return ent / math.log(float(len(vals)))


def _gini(vals: np.ndarray) -> float:
    """Compute the Gini concentration coefficient over non-negative scores."""
    pos = np.maximum(vals, 0.0)
    if pos.size == 0:
        return 0.0
    total = float(np.sum(pos))
    if total <= 1e-12:
        return 0.0
    sorted_v = np.sort(pos)
    n = sorted_v.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * sorted_v)) / (n * total) - (n + 1.0) / n)


def build_corpus_probe_index(data_dir: str, domain: str) -> Dict:
    """Build an unsupervised per-domain TF-IDF index and extract 9 macro corpus features."""
    corpus_path = os.path.join(data_dir, domain, "Corpus.json")
    passages, n_raw_docs, passage_lens = segment_corpus(corpus_path)
    n_passages = len(passages)

    vec = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z0-9]{2,}\b",
        sublinear_tf=True,
        max_features=50000,
    )
    mat_d = vec.fit_transform(passages).astype(np.float32)
    vocab_d = vec.vocabulary_
    idf_d = vec.idf_.astype(np.float64)
    df_counts = np.asarray((mat_d > 0).sum(axis=0)).ravel().astype(np.float64)
    df_ratio_d = df_counts / max(1, n_passages)

    indptr = mat_d.indptr
    indices = mat_d.indices
    passage_token_sets = [
        set(indices[indptr[r] : indptr[r + 1]].tolist()) for r in range(n_passages)
    ]

    # Sample up to 200 uniformly spaced passages to estimate macro density & hubness.
    sample_n = min(200, n_passages)
    sample_idx = np.linspace(0, n_passages - 1, sample_n, dtype=int)
    p_sample = mat_d[sample_idx]
    p_sim = (p_sample @ p_sample.T).toarray().astype(np.float64)
    np.fill_diagonal(p_sim, 0.0)
    off_diag = p_sim[~np.eye(sample_n, dtype=bool)]
    macro_sim_mean = float(np.mean(off_diag)) if off_diag.size > 0 else 0.0
    macro_sim_std = float(np.std(off_diag)) if off_diag.size > 0 else 0.0

    k_nn = min(5, max(1, sample_n - 1))
    knn_top_sims = np.partition(p_sim, -k_nn, axis=1)[:, -k_nn:]
    macro_knn5_mean = float(np.mean(knn_top_sims))
    knn_indeg = np.zeros(sample_n, dtype=np.float64)
    nn_idx = np.argpartition(p_sim, -k_nn, axis=1)[:, -k_nn:]
    for row in nn_idx:
        for col in row:
            knn_indeg[col] += 1.0
    macro_hubness_skew = float(skew(knn_indeg)) if np.std(knn_indeg) > 1e-8 else 0.0

    total_words = max(1, sum(passage_lens))
    corpus_macro = np.array(
        [
            math.log1p(n_passages),
            math.log1p(n_raw_docs),
            float(np.mean(passage_lens)),
            float(np.std(passage_lens)),
            float(len(vocab_d)) / float(total_words),
            macro_sim_mean,
            macro_sim_std,
            macro_knn5_mean,
            macro_hubness_skew,
        ],
        dtype=np.float64,
    )

    return {
        "domain": domain,
        "passages": passages,
        "vectorizer": vec,
        "analyzer": vec.build_analyzer(),
        "M_d": mat_d,
        "n_passages": n_passages,
        "vocab_d": vocab_d,
        "idf_d": idf_d,
        "df_ratio_d": df_ratio_d,
        "passage_token_sets": passage_token_sets,
        "corpus_macro": corpus_macro,
    }


def extract_sparse_probe_for_domain(
    queries: List[str], index: Dict
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Extract 41 mathematical retrieval-probe features, 9 macro descriptors, and top-50 ranks."""
    vec = index["vectorizer"]
    analyzer = index["analyzer"]
    mat_d = index["M_d"]
    n_passages = index["n_passages"]
    vocab_d = index["vocab_d"]
    idf_d = index["idf_d"]
    df_ratio_d = index["df_ratio_d"]
    passage_token_sets = index["passage_token_sets"]
    corpus_macro = index["corpus_macro"]

    n_q = len(queries)
    q_mat = vec.transform(queries).astype(np.float32)

    x_probe = np.zeros((n_q, 41), dtype=np.float64)
    x_macro = np.tile(corpus_macro, (n_q, 1))
    top50_sparse: List[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(n_q)]
    log_denom = math.log(1.0 + float(n_passages))
    top_k_rank = min(50, n_passages)

    batch_size = 256
    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        s_batch = (q_mat[start:end] @ mat_d.T).toarray()
        for local_i in range(end - start):
            qi = start + local_i
            row = s_batch[local_i]
            nnz_pos = int(np.count_nonzero(row > 0.0))

            if nnz_pos > 0:
                if top_k_rank < n_passages:
                    cand50 = np.argpartition(row, -top_k_rank)[-top_k_rank:]
                    cand50 = cand50[np.argsort(row[cand50])[::-1]]
                else:
                    cand50 = np.argsort(row)[::-1]
                top50_sparse[qi] = cand50.astype(np.int64)
                cand_idx = cand50[: min(25, len(cand50))]
                cand_scores = row[cand_idx].astype(np.float64)
            else:
                cand50 = np.arange(min(top_k_rank, n_passages), dtype=np.int64)
                top50_sparse[qi] = cand50
                cand_idx = cand50[: min(25, len(cand50))]
                cand_scores = np.zeros(len(cand_idx), dtype=np.float64)

            top25 = np.zeros(25, dtype=np.float64)
            top25[: len(cand_scores)] = cand_scores

            # 1. Score distribution & rank decay (17 features)
            s1, s2, s3 = top25[0], top25[1], top25[2]
            mean5 = float(np.mean(top25[:5]))
            mean10 = float(np.mean(top25[:10]))
            mean25 = float(np.mean(top25[:25]))
            std10 = float(np.std(top25[:10]))
            margin_1_2 = s1 - s2
            margin_1_5 = s1 - mean5
            ratio_1_2 = s1 / (s2 + 1e-6)
            ratio_1_10 = s1 / (mean10 + 1e-6)
            ent5 = _shannon_entropy_norm(top25[:5])
            ent10 = _shannon_entropy_norm(top25[:10])
            ent25 = _shannon_entropy_norm(top25[:25])
            gini20 = _gini(top25[:20])
            hit_ratio = float(nnz_pos) / float(max(1, n_passages))
            log_nnz = math.log1p(float(nnz_pos))

            # 2. Query specificity & IDF profile (10 features)
            toks = list(dict.fromkeys(analyzer(queries[qi])))
            in_cols: List[int] = []
            for tok in toks:
                col = vocab_d.get(tok)
                if col is not None:
                    in_cols.append(col)
            n_toks = len(toks)
            n_in = len(in_cols)
            oov_ratio = float(n_toks - n_in) / float(max(1, n_toks))

            if n_in > 0:
                col_arr = np.array(in_cols, dtype=np.int64)
                idf_norms = np.clip(
                    (idf_d[col_arr] - 1.0) / max(1e-6, log_denom), 0.0, 1.0
                )
                dfr = df_ratio_d[col_arr]
                idf_max = float(np.max(idf_norms))
                idf_min = float(np.min(idf_norms))
                idf_mean = float(np.mean(idf_norms))
                idf_std = float(np.std(idf_norms))
                idf_range = idf_max - idf_min
                rare_ratio = float(np.mean(dfr < 0.01))
                mid_ratio = float(np.mean((dfr >= 0.01) & (dfr <= 0.10)))
                broad_ratio = float(np.mean(dfr > 0.10))
            else:
                idf_norms = np.zeros(0, dtype=np.float64)
                idf_max = idf_min = idf_mean = idf_std = idf_range = 0.0
                rare_ratio = mid_ratio = broad_ratio = 0.0

            # 3. Multi-chunk term coverage & multi-hop complementary gain (10 features)
            if n_in > 0 and nnz_pos > 0:
                weights = {col: float(w) + 1e-3 for col, w in zip(in_cols, idf_norms)}
                w_total = sum(weights.values())
                top10_idx = cand_idx[: min(10, len(cand_idx))]
                p_sets = [passage_token_sets[idx] for idx in top10_idx]

                def cov_of_set(tok_set: set) -> float:
                    return sum(w for c, w in weights.items() if c in tok_set) / w_total

                top1_cov = cov_of_set(p_sets[0])
                single_covs_5 = [cov_of_set(ps) for ps in p_sets[:5]]
                best_single_5 = max(single_covs_5)

                u2 = set().union(*p_sets[:2])
                u5 = set().union(*p_sets[:5])
                u10 = set().union(*p_sets)
                union2_cov = cov_of_set(u2)
                union5_cov = cov_of_set(u5)
                union10_cov = cov_of_set(u10)

                gain_1_2 = max(0.0, union2_cov - top1_cov)
                gain_5 = max(0.0, union5_cov - best_single_5)
                gain_10 = max(0.0, union10_cov - union2_cov)
                residual_5 = 1.0 - union5_cov

                target = 0.80 * union10_cov
                if target <= 1e-9:
                    set_cover_cnt = 0.0
                else:
                    covered = set()
                    used = set()
                    cur_cov = 0.0
                    set_cover_cnt = float(len(p_sets))
                    for step in range(len(p_sets)):
                        best_j = -1
                        best_gain_w = -1.0
                        for j, ps in enumerate(p_sets):
                            if j in used:
                                continue
                            g_w = sum(
                                w
                                for c, w in weights.items()
                                if (c in ps and c not in covered)
                            )
                            if g_w > best_gain_w:
                                best_gain_w = g_w
                                best_j = j
                        if best_j == -1 or best_gain_w <= 1e-12:
                            break
                        used.add(best_j)
                        covered.update(p_sets[best_j])
                        cur_cov += best_gain_w / w_total
                        if cur_cov >= target - 1e-9:
                            set_cover_cnt = float(step + 1)
                            break
            else:
                top1_cov = best_single_5 = union2_cov = union5_cov = union10_cov = 0.0
                gain_1_2 = gain_5 = gain_10 = 0.0
                residual_5 = 1.0
                set_cover_cnt = 0.0

            # 4. Candidate semantic/positional dispersion (4 features)
            top5_idx = cand_idx[: min(5, len(cand_idx))]
            if len(top5_idx) >= 2 and nnz_pos > 0:
                p5 = mat_d[top5_idx]
                sim5 = (p5 @ p5.T).toarray().astype(np.float64)
                off5 = sim5[~np.eye(len(top5_idx), dtype=bool)]
                disp_mean = float(np.mean(off5))
                disp_min = float(np.min(off5))
                pos_norm = top5_idx.astype(np.float64) / float(max(1, n_passages - 1))
                pos_std = float(np.std(pos_norm))
                pos_range = float(np.max(pos_norm) - np.min(pos_norm))
            else:
                disp_mean = 1.0
                disp_min = 1.0
                pos_std = 0.0
                pos_range = 0.0

            x_probe[qi] = [
                s1,
                s2,
                s3,
                mean5,
                mean10,
                mean25,
                std10,
                margin_1_2,
                margin_1_5,
                ratio_1_2,
                ratio_1_10,
                ent5,
                ent10,
                ent25,
                gini20,
                hit_ratio,
                log_nnz,
                oov_ratio,
                float(n_in),
                idf_max,
                idf_min,
                idf_mean,
                idf_std,
                idf_range,
                rare_ratio,
                mid_ratio,
                broad_ratio,
                top1_cov,
                best_single_5,
                union2_cov,
                union5_cov,
                union10_cov,
                gain_1_2,
                gain_5,
                gain_10,
                residual_5,
                set_cover_cnt,
                disp_mean,
                disp_min,
                pos_std,
                pos_range,
            ]

    return x_probe, x_macro, top50_sparse


def compute_41_probe_row(
    query_str: str,
    cand_k: np.ndarray,
    cand_scores: np.ndarray,
    nnz_pos: int,
    top_k: int,
    index: Dict,
    log_denom: float,
) -> List[float]:
    """Compute canonical 41-D probe features from pre-selected top-K candidate hits."""
    analyzer = index["analyzer"]
    mat_d = index["M_d"]
    n_passages = index["n_passages"]
    vocab_d = index["vocab_d"]
    idf_d = index["idf_d"]
    df_ratio_d = index["df_ratio_d"]
    passage_token_sets = index["passage_token_sets"]

    outer_len = max(25, top_k)
    score_vec = np.zeros(outer_len, dtype=np.float64)
    score_vec[: len(cand_scores)] = cand_scores

    s_short = score_vec[:5] if top_k == 25 else score_vec[: min(5, top_k)]
    s_mid = score_vec[:10] if top_k == 25 else score_vec[: min(10, top_k)]
    s_outer = score_vec[:25] if top_k == 25 else score_vec[:top_k]
    s_gini = score_vec[:20] if top_k == 25 else score_vec[: min(20, top_k)]

    s1, s2, s3 = score_vec[0], score_vec[1], score_vec[2]
    mean5 = float(np.mean(s_short))
    mean10 = float(np.mean(s_mid))
    mean_outer = float(np.mean(s_outer))
    std10 = float(np.std(s_mid))
    margin_1_2 = s1 - s2
    margin_1_5 = s1 - mean5
    ratio_1_2 = s1 / (s2 + 1e-6)
    ratio_1_10 = s1 / (mean10 + 1e-6)
    ent5 = _shannon_entropy_norm(s_short)
    ent10 = _shannon_entropy_norm(s_mid)
    ent_outer = _shannon_entropy_norm(s_outer)
    gini_k = _gini(s_gini)
    hit_ratio = float(nnz_pos) / float(max(1, n_passages))
    log_nnz = math.log1p(float(nnz_pos))

    toks = list(dict.fromkeys(analyzer(query_str)))
    in_cols: List[int] = []
    for tok in toks:
        col = vocab_d.get(tok)
        if col is not None:
            in_cols.append(col)
    n_toks = len(toks)
    n_in = len(in_cols)
    oov_ratio = float(n_toks - n_in) / float(max(1, n_toks))

    if n_in > 0:
        col_arr = np.array(in_cols, dtype=np.int64)
        idf_norms = np.clip((idf_d[col_arr] - 1.0) / max(1e-6, log_denom), 0.0, 1.0)
        dfr = df_ratio_d[col_arr]
        idf_max = float(np.max(idf_norms))
        idf_min = float(np.min(idf_norms))
        idf_mean = float(np.mean(idf_norms))
        idf_std = float(np.std(idf_norms))
        idf_range = idf_max - idf_min
        rare_ratio = float(np.mean(dfr < 0.01))
        mid_ratio = float(np.mean((dfr >= 0.01) & (dfr <= 0.10)))
        broad_ratio = float(np.mean(dfr > 0.10))
    else:
        idf_norms = np.zeros(0, dtype=np.float64)
        idf_max = idf_min = idf_mean = idf_std = idf_range = 0.0
        rare_ratio = mid_ratio = broad_ratio = 0.0

    if n_in > 0 and nnz_pos > 0:
        weights = {col: float(w) + 1e-3 for col, w in zip(in_cols, idf_norms)}
        w_total = sum(weights.values())
        w_cov = min(10, len(cand_k))
        p_sets = [passage_token_sets[idx] for idx in cand_k[:w_cov]]

        def cov_of_set(tok_set: set) -> float:
            return sum(w for c, w in weights.items() if c in tok_set) / w_total

        top1_cov = cov_of_set(p_sets[0])
        single_covs_5 = [cov_of_set(ps) for ps in p_sets[: min(5, len(p_sets))]]
        best_single_5 = max(single_covs_5)

        u2 = set().union(*p_sets[: min(2, len(p_sets))])
        u5 = set().union(*p_sets[: min(5, len(p_sets))])
        u10 = set().union(*p_sets)
        union2_cov = cov_of_set(u2)
        union5_cov = cov_of_set(u5)
        union10_cov = cov_of_set(u10)

        gain_1_2 = max(0.0, union2_cov - top1_cov)
        gain_5 = max(0.0, union5_cov - best_single_5)
        gain_10 = max(0.0, union10_cov - union2_cov)
        residual_5 = 1.0 - union5_cov

        target = 0.80 * union10_cov
        if target <= 1e-9:
            set_cover_cnt = 0.0
        else:
            covered = set()
            used = set()
            cur_cov = 0.0
            set_cover_cnt = float(len(p_sets))
            for step in range(len(p_sets)):
                best_j = -1
                best_gain_w = -1.0
                for j, ps in enumerate(p_sets):
                    if j in used:
                        continue
                    g_w = sum(
                        w for c, w in weights.items() if (c in ps and c not in covered)
                    )
                    if g_w > best_gain_w:
                        best_gain_w = g_w
                        best_j = j
                if best_j == -1 or best_gain_w <= 1e-12:
                    break
                used.add(best_j)
                covered.update(p_sets[best_j])
                cur_cov += best_gain_w / w_total
                if cur_cov >= target - 1e-9:
                    set_cover_cnt = float(step + 1)
                    break
    else:
        top1_cov = best_single_5 = union2_cov = union5_cov = union10_cov = 0.0
        gain_1_2 = gain_5 = gain_10 = 0.0
        residual_5 = 1.0
        set_cover_cnt = 0.0

    top5_idx = cand_k[: min(5, len(cand_k))]
    if len(top5_idx) >= 2 and nnz_pos > 0:
        p5 = mat_d[top5_idx]
        sim5 = (p5 @ p5.T).toarray().astype(np.float64)
        off5 = sim5[~np.eye(len(top5_idx), dtype=bool)]
        disp_mean = float(np.mean(off5))
        disp_min = float(np.min(off5))
        pos_norm = top5_idx.astype(np.float64) / float(max(1, n_passages - 1))
        pos_std = float(np.std(pos_norm))
        pos_range = float(np.max(pos_norm) - np.min(pos_norm))
    else:
        disp_mean = 1.0
        disp_min = 1.0
        pos_std = 0.0
        pos_range = 0.0

    return [
        s1, s2, s3, mean5, mean10, mean_outer, std10,
        margin_1_2, margin_1_5, ratio_1_2, ratio_1_10,
        ent5, ent10, ent_outer, gini_k, hit_ratio, log_nnz,
        oov_ratio, float(n_in), idf_max, idf_min, idf_mean,
        idf_std, idf_range, rare_ratio, mid_ratio, broad_ratio,
        top1_cov, best_single_5, union2_cov, union5_cov, union10_cov,
        gain_1_2, gain_5, gain_10, residual_5, set_cover_cnt,
        disp_mean, disp_min, pos_std, pos_range,
    ]


def precompute_top50_candidates(
    queries: List[str], index: Dict, batch_size: int = 256
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute top-50 sorted sparse candidates, scores, and positive hit counts once per domain."""
    vec = index["vectorizer"]
    mat_d_t = index.get("M_d_T")
    if mat_d_t is None:
        mat_d_t = index["M_d"].T.tocsr()
        index["M_d_T"] = mat_d_t
    n_passages = index["n_passages"]
    n_q = len(queries)
    k_rank = min(50, n_passages)

    cand50_idx = np.zeros((n_q, k_rank), dtype=np.int64)
    cand50_scores = np.zeros((n_q, k_rank), dtype=np.float64)
    nnz_counts = np.zeros(n_q, dtype=np.int64)

    q_mat = vec.transform(queries).astype(np.float32)
    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        s_batch = (q_mat[start:end] @ mat_d_t).toarray()
        for local_i in range(end - start):
            qi = start + local_i
            row = s_batch[local_i]
            nnz_pos = int(np.count_nonzero(row > 0.0))
            nnz_counts[qi] = nnz_pos
            if nnz_pos > 0:
                if k_rank < n_passages:
                    c50 = np.argpartition(row, -k_rank)[-k_rank:]
                    c50 = c50[np.argsort(row[c50])[::-1]]
                else:
                    c50 = np.argsort(row)[::-1]
                cand50_idx[qi] = c50.astype(np.int64)
                cand50_scores[qi] = row[c50].astype(np.float64)
            else:
                cand50_idx[qi] = np.arange(k_rank, dtype=np.int64)
                cand50_scores[qi] = 0.0
    return cand50_idx, cand50_scores, nnz_counts


def features_from_candidates_at_k(
    queries: List[str],
    index: Dict,
    cand50_idx: np.ndarray,
    cand50_scores: np.ndarray,
    nnz_counts: np.ndarray,
    top_k: int,
) -> np.ndarray:
    """Slice precomputed top-50 candidates to top_k and build exact 41-D probe features."""
    n_q = len(queries)
    n_passages = index["n_passages"]
    log_denom = math.log(1.0 + float(n_passages))
    k_eff = min(top_k, cand50_idx.shape[1])
    x_probe = np.zeros((n_q, 41), dtype=np.float64)
    for qi in range(n_q):
        x_probe[qi] = compute_41_probe_row(
            queries[qi],
            cand50_idx[qi, :k_eff],
            cand50_scores[qi, :k_eff],
            int(nnz_counts[qi]),
            top_k,
            index,
            log_denom,
        )
    return x_probe


def run_sparse_inverted_probe_at_k(
    queries: List[str],
    index: Dict,
    top_k: int,
    batch_size: int,
) -> np.ndarray:
    """True sparse inverted-index top-K lookup via CSR posting traversal (zero dense allocation)."""
    vec = index["vectorizer"]
    mat_d_t = index.get("M_d_T")
    if mat_d_t is None:
        mat_d_t = index["M_d"].T.tocsr()
        index["M_d_T"] = mat_d_t
    n_passages = index["n_passages"]
    log_denom = math.log(1.0 + float(n_passages))
    k_eff = min(top_k, n_passages)
    n_q = len(queries)
    x_probe = np.zeros((n_q, 41), dtype=np.float64)

    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        q_sub = vec.transform(queries[start:end]).astype(np.float32)
        s_csr = (q_sub @ mat_d_t).tocsr()
        indptr_s = s_csr.indptr
        indices_s = s_csr.indices
        data_s = s_csr.data
        for local_i in range(end - start):
            qi = start + local_i
            p0, p1 = indptr_s[local_i], indptr_s[local_i + 1]
            row_data = data_s[p0:p1]
            row_idx = indices_s[p0:p1]
            pos_mask = row_data > 0.0
            pos_data = row_data[pos_mask]
            pos_idx = row_idx[pos_mask]
            nnz_pos = int(pos_data.size)
            if nnz_pos > 0:
                if nnz_pos > k_eff:
                    rel = np.argpartition(pos_data, -k_eff)[-k_eff:]
                    rel = rel[np.argsort(pos_data[rel])[::-1]]
                else:
                    rel = np.argsort(pos_data)[::-1]
                cand_k = pos_idx[rel].astype(np.int64)
                cand_scores = pos_data[rel].astype(np.float64)
            else:
                cand_k = np.arange(min(k_eff, n_passages), dtype=np.int64)
                cand_scores = np.zeros(len(cand_k), dtype=np.float64)
            x_probe[qi] = compute_41_probe_row(
                queries[qi], cand_k, cand_scores, nnz_pos, top_k, index, log_denom
            )
    return x_probe

