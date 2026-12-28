"""Basic 4-D query surface length and punctuation counts (no keyword regexes)."""

from typing import List

import numpy as np


def extract_surface_features(queries: List[str]) -> np.ndarray:
    """Compute [word_count, char_count, avg_word_len, punct_clauses] per query."""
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
