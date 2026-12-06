"""Leak-free inner cross-validation meta-probability encoders fitted strictly on Train."""

from typing import List, Tuple

import numpy as np
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC


def compute_lexical_oof_probs(
    train_queries: List[str],
    y_train: np.ndarray,
    val_queries: List[str],
    test_queries: List[str],
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute leak-free 4-fold OOF word+char TF-IDF probabilities fitted only on Train."""

    def make_feats(tr_q: List[str], eval_qs: List[List[str]]):
        vw = TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, max_features=15000, min_df=2
        )
        vc = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=15000, min_df=3
        )
        x_tr = sparse.hstack([vw.fit_transform(tr_q), vc.fit_transform(tr_q)]).tocsr()
        x_outs = [
            sparse.hstack([vw.transform(eq), vc.transform(eq)]).tocsr() for eq in eval_qs
        ]
        return x_tr, x_outs

    skf_inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    oof_train = np.zeros((len(train_queries), 6), dtype=np.float64)

    for itr, iva in skf_inner.split(np.zeros(len(train_queries)), y_train):
        x_itr, [x_iva] = make_feats(
            [train_queries[i] for i in itr], [[train_queries[i] for i in iva]]
        )
        lr = LogisticRegression(C=2.0, max_iter=1000, random_state=seed)
        lr.fit(x_itr, y_train[itr])
        lsvc = CalibratedClassifierCV(
            LinearSVC(C=0.5, random_state=seed), cv=3, method="sigmoid"
        )
        lsvc.fit(x_itr, y_train[itr])
        oof_train[iva] = np.hstack([lr.predict_proba(x_iva), lsvc.predict_proba(x_iva)])

    x_full_tr, [x_val, x_te] = make_feats(train_queries, [val_queries, test_queries])
    lr_full = LogisticRegression(C=2.0, max_iter=1000, random_state=seed)
    lr_full.fit(x_full_tr, y_train)
    lsvc_full = CalibratedClassifierCV(
        LinearSVC(C=0.5, random_state=seed), cv=3, method="sigmoid"
    )
    lsvc_full.fit(x_full_tr, y_train)

    val_probs = np.hstack([lr_full.predict_proba(x_val), lsvc_full.predict_proba(x_val)])
    test_probs = np.hstack([lr_full.predict_proba(x_te), lsvc_full.predict_proba(x_te)])
    return oof_train, val_probs, test_probs


def compute_dense_oof_probs(
    emb_train: np.ndarray,
    y_train: np.ndarray,
    emb_val: np.ndarray,
    emb_test: np.ndarray,
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute 4-fold OOF LogisticRegression probabilities over frozen dense embeddings."""
    skf_inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    oof_train = np.zeros((len(y_train), 3), dtype=np.float64)
    for itr, iva in skf_inner.split(emb_train, y_train):
        lr = LogisticRegression(C=2.0, max_iter=1000, random_state=seed)
        lr.fit(emb_train[itr], y_train[itr])
        oof_train[iva] = lr.predict_proba(emb_train[iva])

    lr_full = LogisticRegression(C=2.0, max_iter=1000, random_state=seed)
    lr_full.fit(emb_train, y_train)
    return oof_train, lr_full.predict_proba(emb_val), lr_full.predict_proba(emb_test)
