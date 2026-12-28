"""Query loading, sliding-window passage segmentation, stratified splitting, and E0 audit."""

import gzip
import json
import os
from typing import Dict, List, Tuple

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from carp_rag.config import DOMAINS, LABELS, LABEL_TO_ID


def load_all_queries(data_dir: str) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    """Load questions, gold answers, class IDs, and domain tags across all four domains."""
    queries: List[str] = []
    answers: List[str] = []
    y_list: List[int] = []
    domains: List[str] = []

    for domain in DOMAINS:
        q_path = os.path.join(data_dir, domain, "Question.json")
        with open(q_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                queries.append(obj["question"])
                answers.append(obj.get("answer", ""))
                y_list.append(LABEL_TO_ID[obj["type"]])
                domains.append(domain)

    return (
        queries,
        answers,
        np.array(y_list, dtype=np.int64),
        np.array(domains),
    )


def make_stratified_split(
    y_all: np.ndarray, domains_all: np.ndarray, seed: int = 2026
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a 60% Train / 20% Val / 20% Test split stratified by (domain, query_type)."""
    strata = np.array([f"{d}__{LABELS[y]}" for d, y in zip(domains_all, y_all)])
    sss_outer = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    dev_idx, test_idx = next(sss_outer.split(np.zeros(len(y_all)), strata))

    sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr_sub, val_sub = next(sss_inner.split(np.zeros(len(dev_idx)), strata[dev_idx]))
    train_idx = np.sort(dev_idx[tr_sub])
    val_idx = np.sort(dev_idx[val_sub])
    test_idx = np.sort(test_idx)
    return train_idx, val_idx, test_idx


def audit_query_duplicates(
    queries: List[str],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
) -> Tuple[Dict, np.ndarray]:
    """Run E0 duplicate and cross-split overlap audit on SQuAD-normalized query strings.

    Returns ``(audit_summary_dict, dedup_test_mask)`` where ``dedup_test_mask`` is
    a boolean array over ``test_idx`` marking queries that do NOT overlap Train or Val.
    """
    from carp_rag.evaluation.metrics import normalize_text

    norm_all = [normalize_text(q) for q in queries]
    tr_set = {norm_all[i] for i in train_idx}
    va_set = {norm_all[i] for i in val_idx}

    te_in_tr = np.array([norm_all[i] in tr_set for i in test_idx], dtype=bool)
    te_in_va = np.array([norm_all[i] in va_set for i in test_idx], dtype=bool)
    dedup_mask = ~(te_in_tr | te_in_va)

    summary = {
        "total_queries": int(len(queries)),
        "unique_normalized_queries": int(len(set(norm_all))),
        "total_duplicate_entries": int(len(queries) - len(set(norm_all))),
        "train_test_overlap_count": int(np.sum(te_in_tr)),
        "val_test_overlap_count": int(np.sum(te_in_va)),
        "train_val_overlap_unique_strings": int(len(tr_set & va_set)),
        "test_queries_with_any_train_or_val_overlap": int(np.sum(~dedup_mask)),
        "dedup_test_size": int(np.sum(dedup_mask)),
    }
    return summary, dedup_mask


def segment_corpus(corpus_path: str) -> Tuple[List[str], int, List[int]]:
    """Segment Corpus.json documents into overlapping 120-word passages (20-word overlap)."""
    passages: List[str] = []
    passage_lens: List[int] = []
    n_raw_docs = 0

    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_raw_docs += 1
            obj = json.loads(line)
            title = (obj.get("title") or "").strip()
            context = (obj.get("context") or "").strip()
            full_text = f"{title}. {context}" if title else context
            words = full_text.split()
            n_words = len(words)
            if n_words == 0:
                continue
            if n_words <= 160:
                passages.append(" ".join(words))
                passage_lens.append(n_words)
            else:
                start = 0
                while start < n_words:
                    end = min(start + 120, n_words)
                    chunk = words[start:end]
                    if len(chunk) >= 20 or start == 0:
                        passages.append(" ".join(chunk))
                        passage_lens.append(len(chunk))
                    if end >= n_words:
                        break
                    start += 100

    return passages, n_raw_docs, passage_lens


def sample_stratified_subset(
    test_idx: np.ndarray,
    y_all: np.ndarray,
    domains_all: np.ndarray,
    per_domain: int = 50,
    seed: int = 2026,
) -> np.ndarray:
    """Sample a stratified evaluation subset (e.g. 200 queries, 50/domain) from test_idx."""
    rng = np.random.default_rng(seed)
    chosen: List[int] = []
    for domain in DOMAINS:
        d_test = test_idx[domains_all[test_idx] == domain]
        picked: List[int] = []
        for cls_id in range(3):
            c_idx = d_test[y_all[d_test] == cls_id]
            n_take = max(1, round(per_domain * len(c_idx) / len(d_test)))
            n_take = min(n_take, len(c_idx))
            picked.extend(rng.choice(c_idx, size=n_take, replace=False).tolist())
        if len(picked) > per_domain:
            picked = rng.choice(picked, size=per_domain, replace=False).tolist()
        elif len(picked) < per_domain:
            rem = list(set(d_test.tolist()) - set(picked))
            picked.extend(rng.choice(rem, size=per_domain - len(picked), replace=False).tolist())
        chosen.extend(picked)
    return np.array(sorted(chosen), dtype=np.int64)


def resolve_output_file(out_dir: str, expected_name: str) -> str:
    """Resolve an output file transparently across case differences and .json/.json.gz forms.

    Returns the resolved path if found, otherwise returns the original ``os.path.join(out_dir, expected_name)``.
    """
    direct = os.path.join(out_dir, expected_name)
    if os.path.exists(direct):
        return direct

    alt_name = expected_name[:-3] if expected_name.endswith(".gz") else expected_name + ".gz"
    alt_path = os.path.join(out_dir, alt_name)
    if os.path.exists(alt_path):
        return alt_path

    if os.path.isdir(out_dir):
        want_low = {expected_name.lower(), alt_name.lower()}
        for fname in sorted(os.listdir(out_dir)):
            if fname.lower() in want_low:
                return os.path.join(out_dir, fname)

    return direct


def load_raw_generations(raw_path: str, test_idx: np.ndarray) -> Dict:
    """Load per-query workflow logs (.json or .json.gz) aligned strictly to ``test_idx``."""
    from carp_rag.evaluation.metrics import exact_match, word_count

    if not os.path.exists(raw_path):
        resolved = resolve_output_file(os.path.dirname(raw_path) or ".", os.path.basename(raw_path))
        if os.path.exists(resolved):
            raw_path = resolved
        else:
            raise FileNotFoundError(f"Raw generation log not found: {raw_path}")

    if raw_path.endswith(".gz"):
        with gzip.open(raw_path, "rt", encoding="utf-8") as f:
            rows = json.load(f)
    else:
        with open(raw_path, "r", encoding="utf-8") as f:
            rows = json.load(f)

    by_gidx = {int(r["global_idx"]): r for r in rows}
    n = len(test_idx)
    pnames = ("naive", "hybrid", "iterative")

    f1_100 = np.zeros((n, 3), dtype=np.float64)
    em_100 = np.zeros((n, 3), dtype=np.float64)
    rec_100 = np.zeros((n, 3), dtype=np.float64)
    sim_100 = np.zeros((n, 3), dtype=np.float64)
    ptok = np.zeros((n, 3), dtype=np.float64)
    ctok = np.zeros((n, 3), dtype=np.float64)
    pred_words = np.zeros((n, 3), dtype=np.float64)
    gold_words = np.zeros(n, dtype=np.float64)
    ordered_rows: List[Dict] = []

    for i, gidx in enumerate(test_idx):
        rec = by_gidx[int(gidx)]
        ordered_rows.append(rec)
        gold = rec["gold_answer"]
        gold_words[i] = float(word_count(gold))
        for m, pname in enumerate(pnames):
            pm = rec["paradigms"][pname]
            ans = pm["answer"]
            f1_100[i, m] = float(pm["token_f1"])
            em_100[i, m] = exact_match(ans, gold) * 100.0
            rec_100[i, m] = float(pm["ans_recall"])
            sim_100[i, m] = float(pm.get("semantic_sim", 0.0))
            ptok[i, m] = float(pm["prompt_tokens"])
            ctok[i, m] = float(pm["completion_tokens"])
            pred_words[i, m] = float(word_count(ans))

    return {
        "rows": ordered_rows,
        "f1_100": f1_100,
        "f1_frac": f1_100 / 100.0,
        "em_100": em_100,
        "rec_100": rec_100,
        "sim_100": sim_100,
        "ptok": ptok,
        "ctok": ctok,
        "ttok": ptok + ctok,
        "pred_words": pred_words,
        "gold_words": gold_words,
    }
