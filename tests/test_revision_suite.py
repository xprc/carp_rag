"""Unit tests verifying revision fixes: shallow-K edge cases, unified scaling, true zero-retrain
9-head recombination, 5-way oracle tie breakdown, E3 regret metrics, and E4/E5-A invariants.
"""

import math
import unittest

import numpy as np

from carp_rag.evaluation.metrics import (
    beneficial_m3_metrics,
    exact_match,
    oracle_tie_breakdown,
    token_f1_and_recall,
)
from carp_rag.features.sparse_probe import _gini, _shannon_entropy_norm
from carp_rag.paradigms.executor import UNIFORM_FINAL_SYSTEM_PROMPT
from carp_rag.routers.utility import (
    calibrate_nested_target_savings,
    calibrate_nested_target_savings_multi,
    fit_predict_oof_param_conditioned_utility,
    fit_predict_oof_unified_decoupled,
    recombine_asymmetric_cost_zero_retrain,
)


class TestCarpRagRevisionSuite(unittest.TestCase):
    """Verify mathematical and engineering invariants audited during paper revision."""

    def test_shallow_k_entropy_and_gini_edge_cases(self) -> None:
        # All zeros -> 0.0
        self.assertEqual(_shannon_entropy_norm(np.zeros(5)), 0.0)
        self.assertEqual(_gini(np.zeros(5)), 0.0)
        # Single positive hit (K=1 or only 1 positive in K=3) -> 0.0
        self.assertEqual(_shannon_entropy_norm(np.array([0.75])), 0.0)
        self.assertEqual(_shannon_entropy_norm(np.array([0.75, 0.0, 0.0])), 0.0)
        # Two equal positive hits in K=3 window -> ln(2) / ln(3)
        ent_2_of_3 = _shannon_entropy_norm(np.array([0.5, 0.5, 0.0]))
        self.assertAlmostEqual(ent_2_of_3, math.log(2.0) / math.log(3.0), places=5)
        # Three equal positive hits in K=3 window -> 1.0
        self.assertAlmostEqual(_shannon_entropy_norm(np.array([0.4, 0.4, 0.4])), 1.0, places=5)

    def test_oracle_5way_tie_breakdown_exact_partition(self) -> None:
        f1 = np.array(
            [
                [0.0, 0.0, 0.0],    # all_zero
                [0.8, 0.8, 0.2],    # pos_tie
                [0.9, 0.3, 0.1],    # strict_m1
                [0.2, 0.7, 0.1],    # strict_m2
                [0.1, 0.2, 0.6],    # strict_m3
                [0.0, 0.0, 0.0],    # all_zero
            ],
            dtype=np.float64,
        )
        y = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
        res = oracle_tie_breakdown(f1, y)
        ov = res["overall"]
        self.assertEqual(
            ov["strict_m1_count"]
            + ov["strict_m2_count"]
            + ov["strict_m3_count"]
            + ov["pos_ties_count"]
            + ov["all_zero_count"],
            6,
        )
        self.assertEqual(ov["all_zero_count"], 2)
        self.assertEqual(ov["pos_ties_count"], 1)
        self.assertEqual(ov["strict_m1_count"], 1)
        self.assertEqual(ov["strict_m2_count"], 1)
        self.assertEqual(ov["strict_m3_count"], 1)

    def test_beneficial_m3_metrics_and_zero_regret_oracle(self) -> None:
        q = np.array([[0.8, 0.5, 0.1], [0.2, 0.7, 0.1], [0.1, 0.1, 0.9]], dtype=np.float64)
        w = np.array([[500, 1000, 2000], [500, 1000, 2000], [500, 1000, 2000]], dtype=np.float64)
        denom = 2000.0
        lam = 0.10
        # Optimal choices under U = q - 0.10 * w/2000 are [0, 1, 2]
        opt_res = beneficial_m3_metrics(q, w, np.array([0, 1, 2]), eval_lambda=lam, cost_denom=denom)
        self.assertEqual(opt_res["beneficial_m3_count"], 1)
        self.assertEqual(opt_res["beneficial_m3_recall_pct"], 100.0)
        self.assertEqual(opt_res["false_escalation_pct"], 0.0)
        self.assertEqual(opt_res["overall_regret_pts"], 0.0)

        # Starved policy [0, 1, 0] misses the 1 beneficial m3 query
        starved_res = beneficial_m3_metrics(q, w, np.array([0, 1, 0]), eval_lambda=lam, cost_denom=denom)
        self.assertEqual(starved_res["beneficial_m3_recall_pct"], 0.0)
        self.assertGreater(starved_res["overall_regret_pts"], 0.0)

    def test_true_zero_retrain_9head_fit_count_and_recombination(self) -> None:
        rng = np.random.default_rng(2026)
        n = 90
        x = rng.normal(size=(n, 12))
        y = np.array([0] * 30 + [1] * 30 + [2] * 30, dtype=np.int64)
        q = rng.uniform(0.0, 1.0, size=(n, 3))
        ptok = rng.uniform(400.0, 1800.0, size=(n, 3))
        ctok = rng.uniform(10.0, 200.0, size=(n, 3))

        oof = fit_predict_oof_unified_decoupled(
            x, y, q, ptok, ctok, is_sparse=False, learner="ridge", seed=2026, n_splits=3
        )
        # 3 folds * 3 pipelines * 2 split cost heads (prefill+decode) = 18 ridge fits ONCE
        self.assertEqual(oof["fit_counts"]["split_in_out_base_fits"], 18)

        # Recombine for gamma=1, 4, 8 with ZERO additional fits
        w1_hat, w1_norm, _ = recombine_asymmetric_cost_zero_retrain(
            oof["pred_in"], oof["pred_out"], ptok, ctok, oof["fold_ids"], gamma=1.0
        )
        w8_hat, w8_norm, _ = recombine_asymmetric_cost_zero_retrain(
            oof["pred_in"], oof["pred_out"], ptok, ctok, oof["fold_ids"], gamma=8.0
        )
        np.testing.assert_allclose(w8_hat - w1_hat, 7.0 * oof["pred_out"], atol=1e-10)
        self.assertEqual(oof["fit_counts"]["split_in_out_base_fits"], 18)
        self.assertTrue(np.all(np.isfinite(w1_norm)) and np.all(np.isfinite(w8_norm)))

    def test_nested_calibration_and_param_conditioned_utility(self) -> None:
        rng = np.random.default_rng(2026)
        n = 90
        x = rng.normal(size=(n, 10))
        y = np.array([0] * 30 + [1] * 30 + [2] * 30, dtype=np.int64)
        q = rng.uniform(0.0, 1.0, size=(n, 3))
        ptok = np.column_stack([np.full(n, 500.0), np.full(n, 1000.0), np.full(n, 1800.0)])
        ctok = np.column_stack([np.full(n, 15.0), np.full(n, 35.0), np.full(n, 150.0)])

        cal = calibrate_nested_target_savings(
            x, y, q, ptok, ctok, target_savings_pct=50.0,
            is_sparse=False, learner="ridge", cost_mode="realized",
            seed=2026, n_outer=3, n_inner=2,
            eta_grid=np.round(np.arange(0.0, 1.01, 0.05), 4),
        )
        self.assertEqual(len(cal["eta_per_fold"]), 3)
        self.assertEqual(len(cal["chosen"]), n)

        oof_ref = fit_predict_oof_unified_decoupled(
            x, y, q, ptok, ctok, is_sparse=False, learner="ridge",
            seed=2026, n_splits=3, fit_split_in_out=False,
        )
        from sklearn.model_selection import StratifiedKFold
        splits3 = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=2026).split(np.zeros(n), y))
        cal_m = calibrate_nested_target_savings_multi(
            x, y, q, ptok, ctok, target_savings_pcts=[50.0],
            precomputed_outer_oof=oof_ref, is_sparse=False, learner="ridge",
            cost_modes=("realized",), seed=2026, n_inner=2,
            eta_grid=np.round(np.arange(0.0, 1.01, 0.05), 4), outer_splits=splits3,
        )[("realized", 50.0)]
        self.assertEqual(cal["eta_per_fold"], cal_m["eta_per_fold"])
        np.testing.assert_array_equal(cal["chosen"], cal_m["chosen"])

        pc = fit_predict_oof_param_conditioned_utility(
            x, y, q, ptok + ctok, eta_grid=[0.0, 0.1, 0.2], seed=2026, n_splits=3
        )
        self.assertEqual(set(pc.keys()), {0.0, 0.1, 0.2})
        self.assertEqual(pc[0.1].shape, (n, 3))

    def test_exact_match_and_uniform_prompt(self) -> None:
        self.assertEqual(exact_match("The Asian Man Records!", "asian man records"), 1.0)
        self.assertEqual(exact_match("More Protein", "Asian Man Records"), 0.0)
        f1, rec = token_f1_and_recall("Asian Man Records", "Asian Man Records")
        self.assertEqual((f1, rec), (1.0, 1.0))
        self.assertIn("concise answer", UNIFORM_FINAL_SYSTEM_PROMPT.lower())
        self.assertIn("synthesis", UNIFORM_FINAL_SYSTEM_PROMPT.lower())


if __name__ == "__main__":
    unittest.main()
