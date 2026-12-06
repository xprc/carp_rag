"""Basic surface length and punctuation count descriptors (zero heuristic regexes)."""

from typing import List

import numpy as np


def extract_basic_surface_counts(queries: List[str]) -> np.ndarray:
    """Compute 4 basic query surface statistics without keyword or phrase regexes."""
    rows = []
    for query in queries:
        words = query.split()
        word_count = float(len(words))
        char_count = float(len(query))
        avg_word_len = float(sum(len(w) for w in words)) / max(1.0, word_count)
        punct_clauses = float(
            query.count(",") + query.count(";") + query.count(":") + query.count("?") + 1
        )
        rows.append([word_count, char_count, avg_word_len, punct_clauses])
    return np.array(rows, dtype=np.float64)
