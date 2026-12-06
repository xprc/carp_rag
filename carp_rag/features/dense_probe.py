"""Dense BGE-M3 retrieval probe extraction and disk-cache compatibility."""

import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from carp_rag.config import DOMAINS
from carp_rag.features.sparse_probe import _gini, _shannon_entropy_norm
from carp_rag.models.embedder import DenseEmbedder


def extract_dense_probe_for_domain(
    q_embs: np.ndarray,
    p_embs: np.ndarray,
    sparse_top50_list: List[np.ndarray],
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Extract 8 dense & sparse-dense alignment probe features plus top-50 dense ranks."""
    n_q = q_embs.shape[0]
    n_p = p_embs.shape[0]
    x_dp = np.zeros((n_q, 8), dtype=np.float64)
    top50_dense: List[np.ndarray] = [np.zeros(0, dtype=np.int64) for _ in range(n_q)]
    top_k = min(50, n_p)

    batch_size = 256
    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        sims = q_embs[start:end] @ p_embs.T
        for li in range(end - start):
            qi = start + li
            row = sims[li]
            if top_k < n_p:
                cand50 = np.argpartition(row, -top_k)[-top_k:]
                cand50 = cand50[np.argsort(row[cand50])[::-1]]
            else:
                cand50 = np.argsort(row)[::-1]
            top50_dense[qi] = cand50.astype(np.int64)
            scores = row[cand50[: min(20, len(cand50))]].astype(np.float64)

            s1 = float(scores[0]) if len(scores) >= 1 else 0.0
            s2 = float(scores[1]) if len(scores) >= 2 else 0.0
            mean5 = float(np.mean(scores[:5])) if len(scores) >= 1 else 0.0
            margin_1_2 = s1 - s2
            ent10 = _shannon_entropy_norm(np.maximum(scores[:10], 0.0))
            gini20 = _gini(scores[:20])

            d5 = cand50[: min(5, len(cand50))]
            if len(d5) >= 2:
                p5 = p_embs[d5]
                sim5 = p5 @ p5.T
                off5 = sim5[~np.eye(len(d5), dtype=bool)]
                inter_sim = float(np.mean(off5))
            else:
                inter_sim = 1.0

            s5 = sparse_top50_list[qi][:5]
            d5_set = set(d5.tolist())
            s5_set = set(s5.tolist())
            union_sz = len(d5_set | s5_set)
            jaccard5 = float(len(d5_set & s5_set)) / float(max(1, union_sz))

            x_dp[qi] = [s1, s2, mean5, margin_1_2, ent10, gini20, inter_sim, jaccard5]

    return x_dp, top50_dense


def load_or_compute_dense_artifacts(
    queries: List[str],
    domains_all: np.ndarray,
    domain_indexes: Dict[str, Dict],
    sparse_top50_all: List[np.ndarray],
    embedder_name: str,
    out_dir: str,
) -> Tuple[
    Optional[DenseEmbedder],
    np.ndarray,
    np.ndarray,
    List[np.ndarray],
    Dict[str, np.ndarray],
]:
    """Load cached BGE-M3 dense embeddings or compute and persist them to `.npz`."""
    n_total = len(queries)
    emb_tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", embedder_name.split("/")[-1])
    cache_path = os.path.join(out_dir, f"cache_dense_{emb_tag}.npz")
    domain_passage_embs: Dict[str, np.ndarray] = {}

    if os.path.exists(cache_path):
        print(f"Loading cached dense embeddings & probe features from {cache_path} ...")
        npz = np.load(cache_path)
        q_embs_all = npz["q_embs_all"].astype(np.float32)
        x_dense_probe = npz["X_dense_probe"].astype(np.float64)
        dense_top50_mat = npz["dense_top50_mat"]
        dense_top50_all = [dense_top50_mat[i].astype(np.int64) for i in range(n_total)]
        for domain in DOMAINS:
            domain_passage_embs[domain] = npz[f"p_embs_{domain}"].astype(np.float32)
        print("Loaded dense cache successfully (skipped 68k passage encoding!).")
        return None, q_embs_all, x_dense_probe, dense_top50_all, domain_passage_embs

    embedder = DenseEmbedder(embedder_name)
    q_embs_all = embedder.encode(queries)
    x_dense_probe = np.zeros((n_total, 8), dtype=np.float64)
    dense_top50_all = [np.zeros(0, dtype=np.int64) for _ in range(n_total)]
    dense_top50_mat = np.zeros((n_total, 50), dtype=np.int32)
    save_dict: Dict[str, np.ndarray] = {
        "q_embs_all": q_embs_all.astype(np.float32),
    }

    for domain in DOMAINS:
        passages_d = domain_indexes[domain]["passages"]
        print(f"Encoding dense passages for [{domain}] ({len(passages_d)} passages)...")
        p_embs = embedder.encode(passages_d)
        domain_passage_embs[domain] = p_embs
        save_dict[f"p_embs_{domain}"] = p_embs.astype(np.float16)

        d_pos = np.where(domains_all == domain)[0]
        x_dp_d, d_top50 = extract_dense_probe_for_domain(
            q_embs_all[d_pos], p_embs, [sparse_top50_all[gi] for gi in d_pos]
        )
        x_dense_probe[d_pos] = x_dp_d
        for local_i, gi in enumerate(d_pos):
            dense_top50_all[gi] = d_top50[local_i]
            k_take = min(50, len(d_top50[local_i]))
            dense_top50_mat[gi, :k_take] = d_top50[local_i][:k_take]

    save_dict["X_dense_probe"] = x_dense_probe.astype(np.float32)
    save_dict["dense_top50_mat"] = dense_top50_mat
    np.savez(cache_path, **save_dict)
    print(f"Saved dense cache to {cache_path}")
    return embedder, q_embs_all, x_dense_probe, dense_top50_all, domain_passage_embs
