"""Core unit tests for thinking-tag cleanup, entity extraction, splits, and OOF utility."""

import unittest

import numpy as np
from scipy import sparse

from carp_rag.data.loader import make_strict_60_20_20_split
from carp_rag.models.llm import strip_thinking
from carp_rag.paradigms.retrieval import extract_bridge_entities, extract_final_answer_field
from carp_rag.routers.utility import fit_predict_oof_f1_tok


class TestCarpRagCore(unittest.TestCase):
    """Verify core deterministic helpers and leak-free evaluation routines."""

    def test_strip_thinking_qwen_and_gemma4(self) -> None:
        self.assertEqual(strip_thinking("<think>internal trace</think>\nGong"), "Gong")
        self.assertEqual(
            strip_thinking("<|channel>thought\nreasoning trace<channel|>Final"),
            "Final",
        )
        self.assertEqual(
            strip_thinking("<|channel>thought\n<channel|>Final"),
            "Final",
        )
        self.assertEqual(
            strip_thinking("Partial answer<|channel>thought\ntruncated CoT"),
            "Partial answer",
        )
        self.assertEqual(strip_thinking("Answer<think>unclosed trace"), "Answer")

    def test_extract_bridge_entities_filters_boilerplate(self) -> None:
        passage = (
            "THIS CONFIDENTIAL AGREEMENT states Steve Hillage and "
            "Miquette Giraudy worked at BCC and NASA."
        )
        bridge_q = extract_bridge_entities("Who formed Gong?", [passage])
        self.assertIn("Steve Hillage", bridge_q)
        self.assertIn("Miquette Giraudy", bridge_q)
        self.assertIn("BCC", bridge_q)
        self.assertIn("NASA", bridge_q)
        self.assertNotIn("CONFIDENTIAL", bridge_q)
        self.assertNotIn("AGREEMENT", bridge_q)

    def test_extract_final_answer_field(self) -> None:
        self.assertEqual(
            extract_final_answer_field("Hop: Steve played with Gong.\nAnswer: Gong"),
            "Gong",
        )
        self.assertEqual(
            extract_final_answer_field(
                "<|channel>thought\n<channel|>Hop: Linked A to B.\n**Answer:** Miquette Giraudy"
            ),
            "Miquette Giraudy",
        )

    def test_strict_60_20_20_split_disjoint(self) -> None:
        rng = np.random.default_rng(2026)
        n = 300
        y_all = rng.integers(0, 3, size=n, dtype=np.int64)
        domains_all = np.array(
            ["musique"] * 100 + ["quality"] * 75 + ["ultraDomain_legal"] * 65 + ["graphragBench_medical"] * 60
        )
        tr, va, te = make_strict_60_20_20_split(y_all, domains_all, seed=2026)
        self.assertEqual(len(tr) + len(va) + len(te), n)
        self.assertEqual(len(set(tr.tolist()) & set(va.tolist())), 0)
        self.assertEqual(len(set(tr.tolist()) & set(te.tolist())), 0)
        self.assertEqual(len(set(va.tolist()) & set(te.tolist())), 0)

    def test_fit_predict_oof_f1_tok_sparse_and_dense(self) -> None:
        rng = np.random.default_rng(2026)
        n_eval = 120
        eval_y = np.array([0] * 40 + [1] * 50 + [2] * 30, dtype=np.int64)
        f1_mat = rng.uniform(0.0, 1.0, size=(n_eval, 3))
        tok_norm_mat = rng.uniform(0.25, 1.0, size=(n_eval, 3))

        x_sp = sparse.random(n_eval, 400, density=0.05, format="csr", random_state=2026)
        p_f1_sp, p_tok_sp = fit_predict_oof_f1_tok(
            x_sp, eval_y, f1_mat, tok_norm_mat, is_sparse=True, seed=2026
        )
        self.assertEqual(p_f1_sp.shape, (n_eval, 3))
        self.assertTrue(np.all(np.isfinite(p_f1_sp)))
        self.assertTrue(np.all(np.isfinite(p_tok_sp)))

        x_dn = rng.normal(size=(n_eval, 32))
        p_f1_dn, p_tok_dn = fit_predict_oof_f1_tok(
            x_dn, eval_y, f1_mat, tok_norm_mat, is_sparse=False, seed=2026
        )
        self.assertEqual(p_f1_dn.shape, (n_eval, 3))
        self.assertTrue(np.all(np.isfinite(p_f1_dn)))
        self.assertTrue(np.all(np.isfinite(p_tok_dn)))


if __name__ == "__main__":
    unittest.main()
