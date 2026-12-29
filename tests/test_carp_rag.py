"""Unit tests for CARP-RAG core probing, metrics, unified utility routing, and CLI."""

import gzip
import json
import os
import tempfile
import unittest

import numpy as np

from carp_rag.cli import build_parser, run_reproduce
from carp_rag.data.loader import (
    audit_query_duplicates,
    load_raw_generations,
    make_stratified_split,
    resolve_output_file,
)
from carp_rag.routers.stage2 import _load_batch_amortized_gen_ms
from carp_rag.evaluation.metrics import (
    beneficial_m3_metrics,
    clf_summary,
    exact_match,
    mcnemar_exact_p,
    normalize_text,
    oracle_tie_breakdown,
    paired_bootstrap_delta_ci,
    per_pipeline_r2_and_mae,
    token_f1_and_recall,
    word_count,
)
from carp_rag.features.lexical_priors import compute_lexical_oof_probs
from carp_rag.features.sparse_probe import (
    build_index_from_passages,
    extract_probe_at_k,
    precompute_top50_candidates,
    run_sparse_inverted_probe,
)
from carp_rag.features.surface import extract_surface_features
from carp_rag.models.llm import strip_thinking
from carp_rag.paradigms.retrieval import (
    extract_bridge_entities,
    extract_final_answer_field,
    rrf_merge,
)
from carp_rag.routers.utility import (
    calibrate_nested_target_savings,
    calibrate_nested_target_savings_multi,
    fit_predict_oof_decoupled,
    fit_predict_oof_param_conditioned,
    recombine_asymmetric_cost_frozen,
)


class TestTextAndRetrieval(unittest.TestCase):
    def test_normalization_and_f1(self) -> None:
        self.assertEqual(normalize_text("The Quick, Brown Fox!"), "quick brown fox")
        self.assertEqual(exact_match("The Asian Man Records.", "asian man records"), 1.0)
        f1, rec = token_f1_and_recall("Asian Man Records label", "Asian Man Records")
        self.assertAlmostEqual(rec, 1.0, places=6)
        self.assertGreater(f1, 0.8)
        self.assertEqual(word_count("one two three"), 3)

    def test_strip_thinking_and_extraction(self) -> None:
        raw_qwen = "<think>reasoning step</think>Asian Man Records"
        self.assertEqual(strip_thinking(raw_qwen), "Asian Man Records")
        raw_gemma = "<|channel>thought\nhidden<channel|>Paris"
        self.assertEqual(strip_thinking(raw_gemma), "Paris")
        hop_ans = "Hop: Mike Park founded the label.\nAnswer: Asian Man Records"
        self.assertEqual(extract_final_answer_field(hop_ans), "Asian Man Records")

    def test_rrf_and_bridge_entities(self) -> None:
        merged = rrf_merge([3, 1, 2, 0], [2, 3, 4, 1], top_k=3)
        self.assertEqual(len(merged), 3)
        self.assertIn(3, merged)
        self.assertIn(2, merged)
        bridge = extract_bridge_entities(
            "Who directed the film starring Alice?",
            ["Alice starred in Solar Horizon directed by John Smith in 1999."],
        )
        self.assertIn("Solar Horizon", bridge)


class TestSparseProbeParity(unittest.TestCase):
    def test_batch_and_inverted_probe_match(self) -> None:
        passages = [
            "William Clito was the son of Robert Curthose, Duke of Normandy and father lineage.",
            "Robert Curthose succeeded William the Conqueror as Duke of Normandy in history.",
            "Normandy chronicles mention William and Robert across feudal father records.",
            "The Bruce Lee Band was formed by Mike Park who founded Asian Man Records label.",
            "Mike Park started Asian Man Records and played ska music with the band.",
            "Independent record label history covers ska band releases by Mike Park.",
        ]
        idx = build_index_from_passages(passages, n_raw_docs=6, domain="toy")
        self.assertEqual(idx["corpus_macro"].shape, (9,))
        queries = [
            "Who does William father follow?",
            "What record label did Mike Park band start?",
            "nonexistent_token_xyz",
        ]
        c50_i, c50_s, nnz = precompute_top50_candidates(queries, idx)
        for k in (1, 3):
            a = extract_probe_at_k(queries, idx, c50_i, c50_s, nnz, top_k=k)
            b = run_sparse_inverted_probe(queries, idx, top_k=k, batch_size=1)
            self.assertEqual(a.shape, (3, 41))
            np.testing.assert_allclose(a, b, atol=1e-7)

        surf = extract_surface_features(queries)
        self.assertEqual(surf.shape, (3, 4))


class TestMetricsAndAudits(unittest.TestCase):
    def test_oracle_tie_breakdown_sums_to_100(self) -> None:
        f1 = np.array([
            [80.0, 40.0, 10.0],  # strict m1
            [20.0, 75.0, 10.0],  # strict m2
            [10.0, 10.0, 60.0],  # strict m3
            [50.0, 50.0, 10.0],  # positive tie
            [0.0, 0.0, 0.0],     # all zero
            [0.0, 0.0, 0.0],     # all zero
        ])
        y = np.array([0, 1, 2, 0, 1, 2])
        res = oracle_tie_breakdown(f1, y)
        ov = res["overall"]
        total = (
            ov["strict_m1_count"]
            + ov["strict_m2_count"]
            + ov["strict_m3_count"]
            + ov["pos_ties_count"]
            + ov["all_zero_count"]
        )
        self.assertEqual(total, 6)
        self.assertEqual(ov["all_zero_count"], 2)
        self.assertEqual(ov["pos_ties_count"], 1)

    def test_beneficial_m3_zero_regret_on_optimal(self) -> None:
        q = np.array([[0.8, 0.7, 0.1], [0.2, 0.3, 0.9], [0.1, 0.6, 0.2]])
        w = np.array([[500.0, 1000.0, 2000.0]] * 3)
        lam = 0.10
        d1 = 2000.0
        u = q - lam * (w / d1)
        opt = np.argmax(u, axis=1)
        res = beneficial_m3_metrics(q, w, opt, eval_lambda=lam, cost_denom=d1)
        self.assertAlmostEqual(res["overall_regret_pts"], 0.0, places=6)
        self.assertEqual(res["beneficial_m3_recall_pct"], 100.0)
        self.assertEqual(res["false_escalation_pct"], 0.0)

    def test_mcnemar_and_bootstrap_and_r2(self) -> None:
        y = np.array([0, 1, 2, 0, 1, 2, 0, 1])
        pa = np.array([0, 1, 2, 0, 1, 2, 0, 1])
        pb = np.array([0, 0, 2, 0, 0, 2, 0, 0])
        p, n10, n01 = mcnemar_exact_p(y, pa, pb)
        self.assertEqual((n10, n01), (3, 0))
        self.assertGreater(p, 0.0)

        ci = paired_bootstrap_delta_ci(np.ones(20) * 40.0, np.ones(20) * 35.0, n_resamples=500, seed=1)
        self.assertAlmostEqual(ci["delta"], 5.0, places=2)

        r2 = per_pipeline_r2_and_mae(
            np.arange(30, dtype=float).reshape(10, 3),
            np.arange(30, dtype=float).reshape(10, 3),
            np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
        )
        self.assertAlmostEqual(r2["pooled_r2"], 1.0, places=4)

    def test_split_and_duplicate_audit(self) -> None:
        rng = np.random.default_rng(7)
        doms = np.array(["musique", "quality", "ultraDomain_legal", "graphragBench_medical"] * 30)
        y = np.array([0, 1, 2] * 40)
        qs = [f"Unique question number {i}?" for i in range(120)]
        qs[5] = qs[0]  # inject 1 duplicate
        tr, va, te = make_stratified_split(y, doms, seed=2026)
        self.assertEqual(len(set(tr) & set(va)), 0)
        self.assertEqual(len(set(tr) & set(te)), 0)
        self.assertEqual(len(set(va) & set(te)), 0)
        self.assertEqual(len(tr) + len(va) + len(te), 120)
        audit, mask = audit_query_duplicates(qs, tr, va, te)
        self.assertEqual(audit["total_queries"], 120)
        self.assertEqual(audit["total_duplicate_entries"], 1)
        self.assertEqual(len(mask), len(te))
        _ = rng


class TestUtilityCalibrationAndZeroRetrain(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(123)
        self.n = 90
        self.x = rng.normal(size=(self.n, 10))
        self.y = np.tile([0, 1, 2], self.n // 3)
        self.f1_frac = np.clip(0.3 + 0.15 * rng.normal(size=(self.n, 3)), 0.0, 1.0)
        self.ptok = rng.uniform(300.0, 1400.0, size=(self.n, 3))
        self.ptok[:, 1] += 300.0
        self.ptok[:, 2] += 900.0
        self.ctok = rng.uniform(5.0, 30.0, size=(self.n, 3))
        self.ctok[:, 2] += 110.0

    def test_zero_retrain_asymmetric_recombination(self) -> None:
        oof = fit_predict_oof_decoupled(
            self.x, self.y, self.f1_frac, self.ptok, self.ctok,
            is_sparse=False, learner="ridge", seed=42, n_splits=3, fit_split_in_out=True,
        )
        for gamma in (1.0, 4.0, 8.0):
            w_hat, w_norm, fold_dg = recombine_asymmetric_cost_frozen(
                oof["pred_in"], oof["pred_out"], self.ptok, self.ctok, oof["fold_ids"], gamma=gamma
            )
            np.testing.assert_allclose(w_hat, oof["pred_in"] + gamma * oof["pred_out"], atol=1e-10)
            w_true_g = self.ptok + gamma * self.ctok
            for fid in range(3):
                expected_d = float(np.mean(w_true_g[oof["fold_ids"] != fid, 2]))
                self.assertAlmostEqual(fold_dg[fid], expected_d, places=8)
                np.testing.assert_allclose(
                    w_norm[oof["fold_ids"] == fid],
                    w_hat[oof["fold_ids"] == fid] / expected_d,
                    atol=1e-10,
                )

    def test_single_and_multi_nested_calibration_match(self) -> None:
        oof = fit_predict_oof_decoupled(
            self.x, self.y, self.f1_frac, self.ptok, self.ctok,
            is_sparse=False, learner="ridge", seed=42, n_splits=3, fit_split_in_out=False,
        )
        from sklearn.model_selection import StratifiedKFold
        splits = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=42).split(np.zeros(self.n), self.y))

        single = calibrate_nested_target_savings(
            self.x, self.y, self.f1_frac, self.ptok, self.ctok,
            target_savings_pct=50.0, is_sparse=False, learner="ridge",
            seed=42, n_outer=3, n_inner=2, outer_splits=splits,
        )
        multi = calibrate_nested_target_savings_multi(
            self.x, self.y, self.f1_frac, self.ptok, self.ctok,
            target_savings_pcts=(45.0, 50.0), precomputed_outer_oof=oof,
            is_sparse=False, learner="ridge", cost_modes=("realized",),
            seed=42, n_inner=2, outer_splits=splits,
        )[("realized", 50.0)]

        self.assertEqual(single["eta_per_fold"], multi["eta_per_fold"])
        self.assertEqual(single["answer_f1"], multi["answer_f1"])
        self.assertEqual(single["realized_savings_pct"], multi["realized_savings_pct"])
        np.testing.assert_array_equal(single["chosen"], multi["chosen"])

    def test_param_conditioned_shapes(self) -> None:
        preds = fit_predict_oof_param_conditioned(
            self.x, self.y, self.f1_frac, self.ptok + self.ctok,
            eta_grid=(0.0, 0.1, 0.2), seed=42, n_splits=3,
        )
        self.assertEqual(set(preds.keys()), {0.0, 0.1, 0.2})
        self.assertEqual(preds[0.1].shape, (self.n, 3))


class TestIOAndCLI(unittest.TestCase):
    def test_gzipped_raw_generations_loader(self) -> None:
        sample = [
            {
                "global_idx": 10,
                "gold_answer": "Paris",
                "question": "Capital of France?",
                "paradigms": {
                    "naive": {"answer": "Paris", "prompt_tokens": 200, "completion_tokens": 3, "token_f1": 100.0, "ans_recall": 100.0, "semantic_sim": 99.0},
                    "hybrid": {"answer": "Paris", "prompt_tokens": 400, "completion_tokens": 8, "token_f1": 100.0, "ans_recall": 100.0, "semantic_sim": 99.0},
                    "iterative": {"answer": "The capital is Paris.", "prompt_tokens": 900, "completion_tokens": 40, "token_f1": 40.0, "ans_recall": 100.0, "semantic_sim": 85.0},
                },
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            gz_path = os.path.join(td, "raw_gens_toy.json.gz")
            with gzip.open(gz_path, "wt", encoding="utf-8") as f:
                json.dump(sample, f)
            loaded = load_raw_generations(gz_path, np.array([10]))
            self.assertEqual(loaded["f1_100"][0, 0], 100.0)
            self.assertEqual(loaded["em_100"][0, 0], 100.0)
            self.assertEqual(loaded["ttok"][0, 2], 940.0)

    def test_lexical_oof_probs_shapes(self) -> None:
        qs_tr = [f"alpha single fact {i}" for i in range(12)] + [f"beta multi hop bridge {i}" for i in range(12)] + [f"gamma broad synthesis summary {i}" for i in range(12)]
        y_tr = np.array([0] * 12 + [1] * 12 + [2] * 12)
        oof, val, te = compute_lexical_oof_probs(qs_tr, y_tr, qs_tr[:3], qs_tr[:4], seed=2026)
        self.assertEqual(oof.shape, (36, 6))
        self.assertEqual(val.shape, (3, 6))
        self.assertEqual(te.shape, (4, 6))
        np.testing.assert_allclose(np.sum(oof[:, :3], axis=1), 1.0, atol=1e-6)

    def test_case_insensitive_output_resolver_and_profile_meta(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lower_path = os.path.join(td, "raw_gens_gemma-4-12b-it.json.gz")
            with gzip.open(lower_path, "wt", encoding="utf-8") as f:
                json.dump([], f)
            resolved = resolve_output_file(td, "raw_gens_gemma-4-12B-it.json.gz")
            self.assertEqual(os.path.basename(resolved), "raw_gens_gemma-4-12b-it.json.gz")

            meta_path = os.path.join(td, "profile_meta_gemma-4-12b-it.json")
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({"batch_amortized_gen_ms": {"m1": 65.5, "m2": 150.2, "m3": 410.0}}, f)
            timers = _load_batch_amortized_gen_ms(td, "gemma4_12b", resolved)
            self.assertEqual(timers, {"m1": 65.5, "m2": 150.2, "m3": 410.0})

    def test_reproduce_raises_actionable_error_when_gpu_logs_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError) as ctx:
                run_reproduce(data_dir=td, out_dir=td, stage1_only=False)
            self.assertIn("python -m carp_rag profile", str(ctx.exception))
            self.assertIn("--stage1-only", str(ctx.exception))

    def test_colab_mplbackend_env_does_not_break_import(self) -> None:
        import subprocess
        import sys

        env = os.environ.copy()
        env["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
        res = subprocess.run(
            [sys.executable, "-c", "import carp_rag.cli; import carp_rag.evaluation.figures"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_cli_subcommands_parse(self) -> None:
        parser = build_parser()
        args_rep = parser.parse_args(["reproduce", "--stage1-only"])
        self.assertEqual(args_rep.command, "reproduce")
        self.assertTrue(args_rep.stage1_only)
        self.assertEqual(parser.parse_args(["figures"]).command, "figures")
        self.assertEqual(parser.parse_args(["profile"]).command, "profile")
        args_dense = parser.parse_args(["dense-track", "--llm", "google/gemma-4-12b-it"])
        self.assertEqual(args_dense.command, "dense-track")
        self.assertEqual(args_dense.llm, "google/gemma-4-12b-it")
        self.assertEqual(parser.parse_args(["controlled", "--experiment", "e5a_cpu"]).experiment, "e5a_cpu")
        self.assertEqual(parser.parse_args(["controlled", "--experiment", "e6"]).experiment, "e6")


if __name__ == "__main__":
    unittest.main()
