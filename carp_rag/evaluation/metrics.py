"""Evaluation metrics for routing accuracy, Token F1, Answer Recall, and token savings."""

import collections
import re
import string
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest, wilcoxon
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from carp_rag.config import DOMAINS, DOMAIN_SHORT, ITERATIVE_COST, LABELS, PARADIGM_COSTS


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


def exact_match(pred: str, gold: str) -> float:
    """Compute SQuAD-style normalized exact string match (0.0 or 1.0)."""
    return float(normalize_text(pred) == normalize_text(gold))


def word_count(text: str) -> int:
    """Count whitespace-separated tokens in a text string."""
    return len(text.split())


def oracle_tie_breakdown(f1_mat: np.ndarray, y_true: np.ndarray) -> Dict:
    """Break down per-query oracle outcomes into strict winners, positive ties, and all-zero rows.

    Expects ``f1_mat`` of shape ``(N, 3)`` (either 0-1 or 0-100 scale) and integer class labels
    ``y_true`` in ``{0, 1, 2}``.
    """
    eps = 1e-12
    f1 = np.asarray(f1_mat, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    scale = 1.0 if float(np.max(f1)) > 1.5 else 100.0

    def _subset_stats(mask: np.ndarray) -> Dict:
        sub = f1[mask]
        n = int(sub.shape[0])
        if n == 0:
            return {"n": 0}
        row_max = np.max(sub, axis=1)
        all_zero = row_max <= eps
        is_max = (sub >= (row_max[:, None] - eps)) & (~all_zero[:, None])
        n_winners = np.sum(is_max, axis=1)
        pos_ties = (~all_zero) & (n_winners > 1)
        strict_m1 = (~all_zero) & (n_winners == 1) & is_max[:, 0]
        strict_m2 = (~all_zero) & (n_winners == 1) & is_max[:, 1]
        strict_m3 = (~all_zero) & (n_winners == 1) & is_max[:, 2]
        argmax_pids = np.argmax(sub, axis=1)
        return {
            "n": n,
            "strict_m1_count": int(np.sum(strict_m1)),
            "strict_m2_count": int(np.sum(strict_m2)),
            "strict_m3_count": int(np.sum(strict_m3)),
            "pos_ties_count": int(np.sum(pos_ties)),
            "all_zero_count": int(np.sum(all_zero)),
            "strict_m1_pct": round(float(np.mean(strict_m1)) * 100.0, 2),
            "strict_m2_pct": round(float(np.mean(strict_m2)) * 100.0, 2),
            "strict_m3_pct": round(float(np.mean(strict_m3)) * 100.0, 2),
            "pos_ties_pct": round(float(np.mean(pos_ties)) * 100.0, 2),
            "all_zero_pct": round(float(np.mean(all_zero)) * 100.0, 2),
            "legacy_argmax_m1_pct": round(float(np.mean(argmax_pids == 0)) * 100.0, 2),
            "legacy_argmax_m2_pct": round(float(np.mean(argmax_pids == 1)) * 100.0, 2),
            "legacy_argmax_m3_pct": round(float(np.mean(argmax_pids == 2)) * 100.0, 2),
        }

    out: Dict = {"overall": _subset_stats(np.ones(len(y), dtype=bool)), "by_class": {}}
    best_class_pid: List[int] = []
    for cid, cname in enumerate(LABELS):
        m = y == cid
        out["by_class"][cname] = _subset_stats(m)
        cls_means = np.mean(f1[m], axis=0)
        best_class_pid.append(int(np.argmax(cls_means)))

    idx = np.arange(len(y))
    gold_fixed_f1 = float(np.mean(f1[idx, y])) * scale
    best_class_mapped = np.array([best_class_pid[c] for c in y], dtype=np.int64)
    best_class_f1 = float(np.mean(f1[idx, best_class_mapped])) * scale
    inst_oracle_f1 = float(np.mean(np.max(f1, axis=1))) * scale

    out["oracle_summary"] = {
        "gold_type_fixed_mapping_f1": round(gold_fixed_f1, 2),
        "best_class_mean_mapping_pids": best_class_pid,
        "best_class_mean_mapping_f1": round(best_class_f1, 2),
        "instance_oracle_f1": round(inst_oracle_f1, 2),
        "gap_vs_gold_fixed": round(inst_oracle_f1 - gold_fixed_f1, 2),
        "gap_vs_best_class": round(inst_oracle_f1 - best_class_f1, 2),
    }
    return out


def beneficial_m3_metrics(
    f1_frac: np.ndarray,
    tok_mat: np.ndarray,
    chosen: np.ndarray,
    eval_lambda: float,
    cost_denom: float,
    delta: float = 0.0,
) -> Dict:
    """Compute E3 beneficial-m3 recall, false escalation, missed gain, and decision regret.

    Evaluates realized utility ``U_{im} = q_{im} - eval_lambda * W_{im} / cost_denom``
    where ``q_{im}`` is on the 0-1 F1 scale. Regret and missed gain are reported in
    F1-equivalent percentage points (multiplied by 100).
    """
    q = np.asarray(f1_frac, dtype=np.float64)
    w = np.asarray(tok_mat, dtype=np.float64)
    picks = np.asarray(chosen, dtype=np.int64)
    n = len(picks)
    idx = np.arange(n)

    u_mat = q - float(eval_lambda) * (w / max(1e-9, float(cost_denom)))
    g_m3 = u_mat[:, 2] - np.maximum(u_mat[:, 0], u_mat[:, 1])

    beneficial = g_m3 > float(delta)
    dispatched_m3 = picks == 2
    n_ben = int(np.sum(beneficial))
    n_disp = int(np.sum(dispatched_m3))

    if n_ben > 0:
        ben_recall = float(np.sum(beneficial & dispatched_m3)) / float(n_ben) * 100.0
        missed_mask = beneficial & (~dispatched_m3)
        missed_gain_all_ben = float(np.mean(np.where(missed_mask, g_m3, 0.0)[beneficial])) * 100.0
        missed_gain_conditional = (
            float(np.mean(g_m3[missed_mask])) * 100.0 if np.any(missed_mask) else 0.0
        )
    else:
        ben_recall = None
        missed_gain_all_ben = 0.0
        missed_gain_conditional = 0.0

    false_esc = (
        float(np.sum(dispatched_m3 & (~beneficial))) / float(n_disp) * 100.0
        if n_disp > 0
        else 0.0
    )
    opt_u = np.max(u_mat, axis=1)
    chosen_u = u_mat[idx, picks]
    overall_regret = float(np.mean(opt_u - chosen_u)) * 100.0
    all_zero_rate = float(np.mean(np.max(q, axis=1) <= 1e-12)) * 100.0

    return {
        "eval_lambda": float(eval_lambda),
        "delta": float(delta),
        "beneficial_m3_count": n_ben,
        "beneficial_m3_share_pct": round(float(n_ben) / float(n) * 100.0, 2),
        "m3_dispatch_count": n_disp,
        "m3_dispatch_pct": round(float(n_disp) / float(n) * 100.0, 2),
        "beneficial_m3_recall_pct": round(ben_recall, 2) if ben_recall is not None else None,
        "false_escalation_pct": round(false_esc, 2),
        "missed_gain_per_beneficial_pts": round(missed_gain_all_ben, 2),
        "missed_gain_when_missed_pts": round(missed_gain_conditional, 2),
        "overall_regret_pts": round(overall_regret, 2),
        "all_zero_f1_share_pct": round(all_zero_rate, 2),
    }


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


def paired_bootstrap_ci_and_p(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_resamples: int = 10000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute paired mean difference, 95% bootstrap CI, two-sided p-value, and Wilcoxon p."""
    diff = np.asarray(scores_a, dtype=np.float64) - np.asarray(scores_b, dtype=np.float64)
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(diff[idx], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    centered = np.abs(boot_means - np.mean(boot_means))
    boot_p = float(np.mean(centered >= abs(obs)))

    nz = diff[diff != 0.0]
    if len(nz) >= 10:
        _, wilcoxon_p = wilcoxon(nz, alternative="two-sided")
        wil_p = float(wilcoxon_p)
    else:
        wil_p = 1.0

    return {
        "n": int(n),
        "mean_a": round(float(np.mean(scores_a)), 2),
        "mean_b": round(float(np.mean(scores_b)), 2),
        "mean_diff": round(obs, 2),
        "ci95_low": round(float(ci_low), 2),
        "ci95_high": round(float(ci_high), 2),
        "bootstrap_p": round(boot_p, 6),
        "wilcoxon_p": round(wil_p, 6),
    }


def mcnemar_exact_p(
    y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray
) -> Tuple[float, int, int]:
    """Compute exact two-sided McNemar binomial test p-value and discordant counts."""
    ca = pred_a == y_true
    cb = pred_b == y_true
    n10 = int(np.sum(ca & (~cb)))
    n01 = int(np.sum((~ca) & cb))
    n_disc = n10 + n01
    if n_disc == 0:
        return 1.0, n10, n01
    res = binomtest(min(n10, n01), n=n_disc, p=0.5, alternative="two-sided")
    return float(res.pvalue), n10, n01


def clf_summary(
    y_true: np.ndarray, y_pred: np.ndarray, domains: np.ndarray
) -> Dict:
    """Summarize accuracy, macro-F1, per-domain F1, under-routing, and multi/sum->single errors."""
    acc = float(accuracy_score(y_true, y_pred)) * 100.0
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    dom_f1 = {}
    for dom in DOMAINS:
        m = domains == dom
        dom_f1[DOMAIN_SHORT[dom]] = round(
            float(f1_score(y_true[m], y_pred[m], labels=[0, 1, 2], average="macro")),
            4,
        )
    complex_mask = y_true != 0
    under_pct = (
        float(np.sum((y_pred == 0) & complex_mask))
        / float(max(1, np.sum(complex_mask)))
        * 100.0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    return {
        "acc_pct": round(acc, 2),
        "macro_f1": round(macro_f1, 4),
        "domain_macro_f1": dom_f1,
        "under_routing_pct": round(under_pct, 2),
        "multi_to_single_errors": int(cm[1, 0]),
        "sum_to_single_errors": int(cm[2, 0]),
    }

