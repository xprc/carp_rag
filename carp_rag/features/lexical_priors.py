"""Leak-free 4-fold train-only OOF lexical and dense prior probability encoders."""

from typing import Dict, List, Tuple

import numpy as np
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC


def _fit_word_char_tfidf(
    train_queries: List[str], eval_lists: List[List[str]]
) -> Tuple[sparse.csr_matrix, List[sparse.csr_matrix]]:
    vw = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, max_features=15000, min_df=2
    )
    vc = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=15000, min_df=3
    )
    x_tr = sparse.hstack([vw.fit_transform(train_queries), vc.fit_transform(train_queries)]).tocsr()
    x_outs = [
        sparse.hstack([vw.transform(eq), vc.transform(eq)]).tocsr() for eq in eval_lists
    ]
    return x_tr, x_outs


def fit_lexical_bundle(
    train_queries: List[str], y_train: np.ndarray, seed: int = 2026
) -> Dict:
    """Fit full-train word+char TF-IDF + LogisticRegression + calibrated LinearSVC bundle."""
    vw = TfidfVectorizer(
        ngram_range=(1, 2), sublinear_tf=True, max_features=15000, min_df=2
    )
    vc = TfidfVectorizer(
        analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, max_features=15000, min_df=3
    )
    x_tr = sparse.hstack([vw.fit_transform(train_queries), vc.fit_transform(train_queries)]).tocsr()
    lr = LogisticRegression(C=2.0, max_iter=1000, random_state=seed).fit(x_tr, y_train)
    lsvc = CalibratedClassifierCV(
        LinearSVC(C=0.5, random_state=seed), cv=3, method="sigmoid"
    ).fit(x_tr, y_train)
    return {"vw": vw, "vc": vc, "lr": lr, "lsvc": lsvc}


def predict_lexical_bundle(bundle: Dict, queries: List[str]) -> np.ndarray:
    """Predict 6-D lexical class probabilities for a list of queries."""
    x_q = sparse.hstack([bundle["vw"].transform(queries), bundle["vc"].transform(queries)]).tocsr()
    return np.hstack([bundle["lr"].predict_proba(x_q), bundle["lsvc"].predict_proba(x_q)])


def compute_lexical_oof_probs(
    train_queries: List[str],
    y_train: np.ndarray,
    val_queries: List[str],
    test_queries: List[str],
    seed: int = 2026,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute leak-free 4-fold OOF lexical priors on Train and full-train refits on Val/Test."""
    skf_inner = StratifiedKFold(n_splits=4, shuffle=True, random_state=seed)
    oof_train = np.zeros((len(train_queries), 6), dtype=np.float64)

    for itr, iva in skf_inner.split(np.zeros(len(train_queries)), y_train):
        x_itr, [x_iva] = _fit_word_char_tfidf(
            [train_queries[i] for i in itr], [[train_queries[i] for i in iva]]
        )
        lr = LogisticRegression(C=2.0, max_iter=1000, random_state=seed).fit(x_itr, y_train[itr])
        lsvc = CalibratedClassifierCV(
            LinearSVC(C=0.5, random_state=seed), cv=3, method="sigmoid"
        ).fit(x_itr, y_train[itr])
        oof_train[iva] = np.hstack([lr.predict_proba(x_iva), lsvc.predict_proba(x_iva)])

    bundle = fit_lexical_bundle(train_queries, y_train, seed=seed)
    val_probs = predict_lexical_bundle(bundle, val_queries)
    test_probs = predict_lexical_bundle(bundle, test_queries)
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
        lr = LogisticRegression(C=2.0, max_iter=1000, random_state=seed).fit(
            emb_train[itr], y_train[itr]
        )
        oof_train[iva] = lr.predict_proba(emb_train[iva])

    lr_full = LogisticRegression(C=2.0, max_iter=1000, random_state=seed).fit(emb_train, y_train)
    return oof_train, lr_full.predict_proba(emb_val), lr_full.predict_proba(emb_test)
