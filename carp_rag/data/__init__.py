"""Data acquisition, loading, corpus segmentation, and Lockbox splitting utilities."""

from carp_rag.data.downloader import ensure_data_downloaded
from carp_rag.data.loader import (
    load_all_queries,
    make_strict_60_20_20_split,
    sample_pilot_from_lockbox,
    segment_corpus,
)

__all__ = [
    "ensure_data_downloaded",
    "load_all_queries",
    "make_strict_60_20_20_split",
    "sample_pilot_from_lockbox",
    "segment_corpus",
]
