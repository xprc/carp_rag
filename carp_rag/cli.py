"""Command-line interface for CARP-RAG router and end-to-end benchmarks."""

import argparse
from typing import Optional, Sequence

from carp_rag.config import ExperimentConfig
from carp_rag.pipeline import run_experiment


def parse_args(argv: Optional[Sequence[str]] = None) -> ExperimentConfig:
    """Parse CLI flags into an ExperimentConfig instance."""
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(
        prog="carp-rag",
        description="CARP-RAG: Corpus-Aware Retrieval-Probing Adaptive Routing Benchmark",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=defaults.mode,
        choices=["router_only", "pilot", "full"],
        help="router_only (CPU), pilot (200 Lockbox E2E), full (all 1,546 Lockbox E2E)",
    )
    parser.add_argument("--embedder", type=str, default=defaults.embedder)
    parser.add_argument("--llm", type=str, default=defaults.llm)
    parser.add_argument("--no_vllm", action="store_true")
    parser.add_argument(
        "--gpu_mem_util",
        type=float,
        default=defaults.gpu_mem_util,
        help="vLLM gpu_memory_utilization fraction (e.g., 0.85 or 0.88 for 12B models)",
    )
    parser.add_argument("--max_model_len", type=int, default=defaults.max_model_len)
    parser.add_argument("--data_dir", type=str, default=defaults.data_dir)
    parser.add_argument("--out_dir", type=str, default=defaults.out_dir)
    parser.add_argument("--seed", type=int, default=defaults.seed)

    ns = parser.parse_args(argv)
    return ExperimentConfig(
        mode=ns.mode,
        embedder=ns.embedder,
        llm=ns.llm,
        no_vllm=ns.no_vllm,
        gpu_mem_util=ns.gpu_mem_util,
        max_model_len=ns.max_model_len,
        data_dir=ns.data_dir,
        out_dir=ns.out_dir,
        seed=ns.seed,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point."""
    cfg = parse_args(argv)
    run_experiment(cfg)
