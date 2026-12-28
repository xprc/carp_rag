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
        choices=[
            "router_only",
            "pilot",
            "full",
            "revision_offline",
            "e4_uniform_format",
            "e5a_probe_cpu",
            "e5a_gpu",
            "e6_live_serving",
        ],
        help=(
            "router_only (CPU Stage I), pilot/full (E2E GPU), revision_offline (CPU E0-E3 + E5-A/B), "
            "e4_uniform_format (GPU E4), e5a_probe_cpu / e5a_gpu (E5-A), e6_live_serving (GPU E6)"
        ),
    )
    parser.add_argument("--embedder", type=str, default=defaults.embedder)
    parser.add_argument("--llm", type=str, default=defaults.llm)
    parser.add_argument("--no_vllm", action="store_true")
    parser.add_argument(
        "--gpu_mem_util",
        type=float,
        default=defaults.gpu_mem_util,
        help="vLLM gpu_memory_utilization fraction (default 0.93; use 0.95 for 12B BF16 on 32GB GPUs)",
    )
    parser.add_argument("--max_model_len", type=int, default=defaults.max_model_len)
    parser.add_argument("--data_dir", type=str, default=defaults.data_dir)
    parser.add_argument("--out_dir", type=str, default=defaults.out_dir)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument(
        "--m1_retrieval",
        type=str,
        default=defaults.m1_retrieval,
        choices=["dense", "rrf"],
        help="Retrieval method for m1 in E4 (dense top-3 default matching archived runs, or rrf)",
    )
    parser.add_argument(
        "--subset_size",
        type=int,
        default=defaults.subset_size,
        help="Optional stratified subset size for E4/E5-A (0 means full 1,546 test set for E4)",
    )
    parser.add_argument(
        "--policy_decisions_json",
        type=str,
        default=defaults.policy_decisions_json,
        help="Path to exported policy decisions JSON for E6 live serving replay",
    )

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
        m1_retrieval=ns.m1_retrieval,
        subset_size=ns.subset_size,
        policy_decisions_json=ns.policy_decisions_json,
    )


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI entry point."""
    cfg = parse_args(argv)
    if cfg.mode == "revision_offline":
        from carp_rag.evaluation.revision_experiments import run_revision_experiments

        run_revision_experiments(data_dir=cfg.data_dir, out_dir=cfg.out_dir, seed=cfg.seed)
    elif cfg.mode == "e4_uniform_format":
        from carp_rag.evaluation.gpu_controlled_experiments import run_e4_uniform_format

        run_e4_uniform_format(
            data_dir=cfg.data_dir,
            out_dir=cfg.out_dir,
            embedder_name=cfg.embedder,
            llm_name=cfg.llm,
            m1_retrieval=cfg.m1_retrieval,
            subset_size=cfg.subset_size if cfg.subset_size > 0 else None,
            gpu_mem_util=cfg.gpu_mem_util,
            max_model_len=cfg.max_model_len,
            seed=cfg.seed,
        )
    elif cfg.mode == "e5a_probe_cpu":
        import json
        import os
        from carp_rag.evaluation.gpu_controlled_experiments import run_e5a_probe_diagnostic_cpu

        res = run_e5a_probe_diagnostic_cpu(
            data_dir=cfg.data_dir,
            max_cases=cfg.subset_size if cfg.subset_size > 0 else 100,
            seed=cfg.seed,
        )
        os.makedirs(cfg.out_dir, exist_ok=True)
        with open(os.path.join(cfg.out_dir, "e5a_probe_cpu.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
    elif cfg.mode == "e5a_gpu":
        from carp_rag.evaluation.gpu_controlled_experiments import run_e5a_gpu_generation

        run_e5a_gpu_generation(
            data_dir=cfg.data_dir,
            out_dir=cfg.out_dir,
            embedder_name=cfg.embedder,
            llm_name=cfg.llm,
            max_cases=cfg.subset_size if cfg.subset_size > 0 else 100,
            gpu_mem_util=cfg.gpu_mem_util,
            max_model_len=cfg.max_model_len,
            seed=cfg.seed,
        )
    elif cfg.mode == "e6_live_serving":
        from carp_rag.evaluation.gpu_controlled_experiments import run_e6_live_serving_benchmark

        run_e6_live_serving_benchmark(
            data_dir=cfg.data_dir,
            out_dir=cfg.out_dir,
            embedder_name=cfg.embedder,
            llm_name=cfg.llm,
            policy_decisions_json=cfg.policy_decisions_json,
            gpu_mem_util=cfg.gpu_mem_util,
            max_model_len=cfg.max_model_len,
            seed=cfg.seed,
        )
    else:
        run_experiment(cfg)
