"""Query loading, sliding-window passage segmentation, and stratified Lockbox splits."""

import json
import os
from typing import List, Tuple

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

from carp_rag.config import DOMAINS, LABELS, LABEL_TO_ID


def load_all_queries(data_dir: str) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    """Load questions, gold answers, class IDs, and domain tags across all domains."""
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


def make_strict_60_20_20_split(
    y_all: np.ndarray, domains_all: np.ndarray, seed: int = 2026
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a strict 60% Train / 20% Val / 20% Lockbox-Test split stratified by (domain, label)."""
    strata = np.array([f"{d}__{LABELS[y]}" for d, y in zip(domains_all, y_all)])
    sss_outer = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    dev_idx, test_idx = next(sss_outer.split(np.zeros(len(y_all)), strata))

    sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr_sub, val_sub = next(sss_inner.split(np.zeros(len(dev_idx)), strata[dev_idx]))
    train_idx = np.sort(dev_idx[tr_sub])
    val_idx = np.sort(dev_idx[val_sub])
    test_idx = np.sort(test_idx)
    return train_idx, val_idx, test_idx


def segment_corpus(corpus_path: str) -> Tuple[List[str], int, List[int]]:
    """Segment raw Corpus.json documents into overlapping 120-word passages."""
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


def sample_pilot_from_lockbox(
    test_idx: np.ndarray,
    y_all: np.ndarray,
    domains_all: np.ndarray,
    per_domain: int = 50,
    seed: int = 2026,
) -> np.ndarray:
    """Sample a stratified 200-query pilot subset strictly from Lockbox-Test."""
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
