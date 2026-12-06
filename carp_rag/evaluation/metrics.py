"""Evaluation metrics for routing accuracy, Token F1, Answer Recall, and token savings."""

import collections
import re
import string
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from carp_rag.config import DOMAINS, ITERATIVE_COST, LABELS, PARADIGM_COSTS


def compute_router_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, domains: np.ndarray
) -> Dict:
    """Compute Lockbox classification accuracy, per-domain Macro-F1, and under-routing rate."""
    acc = float(accuracy_score(y_true, y_pred)) * 100.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    per_domain_f1 = {}
    for domain in DOMAINS:
        mask = domains == domain
        per_domain_f1[domain] = round(
            float(f1_score(y_true[mask], y_pred[mask], labels=[0, 1, 2], average="macro")),
            4,
        )
    pred_cost = float(np.sum(PARADIGM_COSTS[y_pred]))
    always_iter_cost = ITERATIVE_COST * float(len(y_true))
    savings_pct = (always_iter_cost - pred_cost) / always_iter_cost * 100.0

    complex_mask = y_true != 0
    under_routed = np.sum((y_pred == 0) & complex_mask)
    under_routing_pct = float(under_routed) / float(max(1, np.sum(complex_mask))) * 100.0
    return {
        "acc_pct": round(acc, 2),
        "macro_f1": round(macro_f1, 4),
        "domain_macro_f1": per_domain_f1,
        "token_savings_pct": round(savings_pct, 2),
        "under_routing_pct": round(under_routing_pct, 2),
    }


def normalize_text(text: str) -> str:
    """Apply standard SQuAD-style lowercasing, punctuation stripping, and article removal."""
    cleaned = text.lower()
    cleaned = "".join(ch for ch in cleaned if ch not in string.punctuation)
    cleaned = re.sub(r"\b(a|an|the)\b", " ", cleaned)
    return " ".join(cleaned.split())


def token_f1_and_recall(pred: str, gold: str) -> Tuple[float, float]:
    """Compute bag-of-tokens F1 and gold-token recall between prediction and reference."""
    p_toks = normalize_text(pred).split()
    g_toks = normalize_text(gold).split()
    if not p_toks or not g_toks:
        eq = float(p_toks == g_toks)
        return eq, eq
    common = collections.Counter(p_toks) & collections.Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    f1 = 2.0 * prec * rec / (prec + rec)
    return f1, rec


def score_paradigm_generations(
    paradigm_outputs: Dict[int, List[Tuple[str, int, int]]],
    eval_gold: Sequence[str],
    eval_y: np.ndarray,
    embedder,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Score all 3 paradigm outputs on Token F1, Answer Recall, BGE-M3 similarity, and tokens."""
    n_eval = len(eval_gold)
    gold_embs = embedder.encode(list(eval_gold))
    ans_embs = {
        pid: embedder.encode([o[0] for o in outs]) for pid, outs in paradigm_outputs.items()
    }

    f1_mat = np.zeros((n_eval, 3), dtype=np.float64)
    rec_mat = np.zeros((n_eval, 3), dtype=np.float64)
    sim_mat = np.zeros((n_eval, 3), dtype=np.float64)
    tok_mat = np.zeros((n_eval, 3), dtype=np.float64)

    for pid in range(3):
        for i in range(n_eval):
            ans, pt, ct = paradigm_outputs[pid][i]
            f1_v, rec_v = token_f1_and_recall(ans, eval_gold[i])
            f1_mat[i, pid] = f1_v
            rec_mat[i, pid] = rec_v
            sim_mat[i, pid] = float(np.dot(ans_embs[pid][i], gold_embs[i]))
            tok_mat[i, pid] = float(pt + ct)

    paradigm_by_type_f1: Dict[str, Dict] = {}
    for cid, cname in enumerate(LABELS):
        mask = eval_y == cid
        if np.any(mask):
            means = [round(float(np.mean(f1_mat[mask, p])) * 100.0, 2) for p in range(3)]
            paradigm_by_type_f1[cname] = {
                "count": int(np.sum(mask)),
                "naive": means[0],
                "bridge_hybrid": means[1],
                "iterative": means[2],
            }

    return f1_mat, rec_mat, sim_mat, tok_mat, paradigm_by_type_f1


def eval_e2e_policy(
    policy_name: str,
    chosen: np.ndarray,
    f1_mat: np.ndarray,
    rec_mat: np.ndarray,
    sim_mat: np.ndarray,
    tok_mat: np.ndarray,
    iter_total_tok: float,
) -> Dict:
    """Aggregate end-to-end metrics and real token savings for a routing decision vector."""
    n_eval = len(chosen)
    idx_arr = np.arange(n_eval)
    f1s = f1_mat[idx_arr, chosen]
    recs = rec_mat[idx_arr, chosen]
    sims = sim_mat[idx_arr, chosen]
    tot_tok = float(np.sum(tok_mat[idx_arr, chosen]))
    save_pct = (iter_total_tok - tot_tok) / max(1.0, iter_total_tok) * 100.0
    return {
        "policy": policy_name,
        "avg_token_f1": round(float(np.mean(f1s)) * 100.0, 2),
        "avg_ans_recall": round(float(np.mean(recs)) * 100.0, 2),
        "avg_semantic_sim": round(float(np.mean(sims)) * 100.0, 2),
        "total_tokens": int(tot_tok),
        "avg_tokens_per_query": round(tot_tok / n_eval, 1),
        "real_token_savings_vs_iter_pct": round(save_pct, 2),
    }
