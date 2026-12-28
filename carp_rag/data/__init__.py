"""Dataset downloading, passage segmentation, stratified splitting, and log loading."""

from carp_rag.data.downloader import ensure_data_downloaded
from carp_rag.data.loader import (
    audit_query_duplicates,
    load_all_queries,
    load_raw_generations,
    make_stratified_split,
    resolve_output_file,
    sample_stratified_subset,
    segment_corpus,
)

__all__ = [
    "audit_query_duplicates",
    "ensure_data_downloaded",
    "load_all_queries",
    "load_raw_generations",
    "make_stratified_split",
    "resolve_output_file",
    "sample_stratified_subset",
    "segment_corpus",
]
