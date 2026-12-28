"""Decomposed online/batched CPU routing latency and CSR memory footprint benchmarks."""

import resource
import sys
import time
from typing import Dict, List, Sequence

import numpy as np
from scipy import sparse
from sklearn.preprocessing import StandardScaler

from carp_rag.config import DOMAINS
from carp_rag.features.sparse_probe import run_sparse_inverted_probe
from carp_rag.features.surface import extract_surface_features


def measure_csr_memory_mib(domain_indices: Dict[str, Dict]) -> Dict[str, float]:
    """Compute exact resident float32 CSR matrix bytes (M_c and M_c^T) per domain and total."""
    per_domain = {}
    total_bytes = 0
    for dom, idx_obj in domain_indices.items():
        dom_bytes = 0
        for key in ("M_d", "M_d_T"):
            mat = idx_obj[key]
            dom_bytes += int(mat.data.nbytes + mat.indices.nbytes + mat.indptr.nbytes)
        per_domain[dom] = round(dom_bytes / (1024.0 ** 2), 2)
        total_bytes += dom_bytes
    return {
        "total_csr_mib": round(total_bytes / (1024.0 ** 2), 2),
        "by_domain_mib": per_domain,
    }


def measure_process_rss_mib() -> float:
    """Return peak process resident set size (MiB)."""
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB
    if sys.platform == "darwin":
        return round(float(ru) / (1024.0 ** 2), 2)
    return round(float(ru) / 1024.0, 2)


def benchmark_cpu_routing_latency(
    domain_pilot_queries: Dict[str, List[str]],
    n_pilot: int,
    domain_test_queries: Dict[str, List[str]],
    n_test: int,
    domain_indices: Dict[str, Dict],
    lex_bundle: Dict,
    stage1_clf,
    stage2_regressors: List = None,
    stage2_scaler: StandardScaler = None,
    top_k_list: Sequence[int] = (1, 3, 25),
) -> Dict:
    """Measure end-to-end CPU routing latency decomposed into:
      (a) 41-D sparse CSR probe,
      (b) 6-D lexical OOF prior + 4-D surface extraction,
      (c) Stage-I LightGBM classification inference,
      (d) Stage-II 6-head (12-learner) hybrid utility inference (when provided),
      (e) Total end-to-end CPU routing overhead (online batch=1 & batched batch=64),
      plus exact float32 CSR matrix MiB and process peak RSS.
    """
    vw, vc, lr, lsvc = lex_bundle["vw"], lex_bundle["vc"], lex_bundle["lr"], lex_bundle["lsvc"]
    pilot_flat = [q for dom in DOMAINS for q in domain_pilot_queries[dom]]
    test_flat = [q for dom in DOMAINS for q in domain_test_queries[dom]]

    # 1. Lexical + surface timing (3-pass median)
    lex_onl_runs, lex_bat_runs = [], []
    for _ in range(3):
        t0 = time.perf_counter()
        for q in pilot_flat:
            xq = sparse.hstack([vw.transform([q]), vc.transform([q])]).tocsr()
            _ = lr.predict_proba(xq)
            _ = lsvc.predict_proba(xq)
            _ = extract_surface_features([q])
        lex_onl_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_pilot))

        t0 = time.perf_counter()
        for s in range(0, len(test_flat), 64):
            batch_q = test_flat[s : s + 64]
            xb = sparse.hstack([vw.transform(batch_q), vc.transform(batch_q)]).tocsr()
            _ = lr.predict_proba(xb)
            _ = lsvc.predict_proba(xb)
            _ = extract_surface_features(batch_q)
        lex_bat_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_test))

    lex_onl_ms = round(float(np.median(lex_onl_runs)), 3)
    lex_bat_ms = round(float(np.median(lex_bat_runs)), 3)

    # 2. Stage-I classifier & optional Stage-II 6-head regressor inference timing
    x60_pilot = np.zeros((n_pilot, 60), dtype=np.float64)
    x60_test = np.zeros((n_test, 60), dtype=np.float64)
    has_stage2 = bool(stage2_regressors) and stage2_scaler is not None

    s1_onl_runs, s1_bat_runs = [], []
    s2_onl_runs, s2_bat_runs = [], []
    for _ in range(3):
        t0 = time.perf_counter()
        for i in range(n_pilot):
            _ = stage1_clf.predict_proba(x60_pilot[i : i + 1])
        s1_onl_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_pilot))

        t0 = time.perf_counter()
        for s in range(0, n_test, 64):
            _ = stage1_clf.predict_proba(x60_test[s : s + 64])
        s1_bat_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_test))

        if has_stage2:
            t0 = time.perf_counter()
            for i in range(n_pilot):
                row = x60_pilot[i : i + 1]
                row_s = stage2_scaler.transform(row)
                for reg_lgb, reg_lin in stage2_regressors:
                    _ = 0.5 * reg_lgb.predict(row) + 0.5 * reg_lin.predict(row_s)
            s2_onl_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_pilot))

            t0 = time.perf_counter()
            for s in range(0, n_test, 64):
                blk = x60_test[s : s + 64]
                blk_s = stage2_scaler.transform(blk)
                for reg_lgb, reg_lin in stage2_regressors:
                    _ = 0.5 * reg_lgb.predict(blk) + 0.5 * reg_lin.predict(blk_s)
            s2_bat_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_test))

    s1_onl_ms = round(float(np.median(s1_onl_runs)), 3)
    s1_bat_ms = round(float(np.median(s1_bat_runs)), 3)
    s2_onl_ms = round(float(np.median(s2_onl_runs)), 3) if has_stage2 else None
    s2_bat_ms = round(float(np.median(s2_bat_runs)), 3) if has_stage2 else None

    # 3. 41-D sparse CSR probe timing for each K
    probe_by_k = {}
    for top_k in top_k_list:
        onl_runs, bat_runs = [], []
        for _ in range(3):
            t0 = time.perf_counter()
            for dom in DOMAINS:
                run_sparse_inverted_probe(
                    domain_pilot_queries[dom], domain_indices[dom], top_k=top_k, batch_size=1
                )
            onl_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_pilot))

            t0 = time.perf_counter()
            for dom in DOMAINS:
                run_sparse_inverted_probe(
                    domain_test_queries[dom], domain_indices[dom], top_k=top_k, batch_size=64
                )
            bat_runs.append((time.perf_counter() - t0) * 1000.0 / float(n_test))

        p_onl = round(float(np.median(onl_runs)), 3)
        p_bat = round(float(np.median(bat_runs)), 3)
        entry = {
            "probe_41d_online_ms": p_onl,
            "probe_41d_batched_ms": p_bat,
            "full_60d_feature_online_ms": round(p_onl + lex_onl_ms, 3),
            "full_60d_feature_batched_ms": round(p_bat + lex_bat_ms, 3),
            "stage1_e2e_online_ms": round(p_onl + lex_onl_ms + s1_onl_ms, 3),
            "stage1_e2e_batched_ms": round(p_bat + lex_bat_ms + s1_bat_ms, 3),
        }
        if has_stage2:
            entry["stage2_6head_e2e_online_ms"] = round(p_onl + lex_onl_ms + s2_onl_ms, 3)
            entry["stage2_6head_e2e_batched_ms"] = round(p_bat + lex_bat_ms + s2_bat_ms, 3)
        probe_by_k[str(top_k)] = entry

    csr_mem = measure_csr_memory_mib(domain_indices)
    out = {
        "csr_memory": csr_mem,
        "process_peak_rss_mib": measure_process_rss_mib(),
        "lexical_plus_surface_online_ms": lex_onl_ms,
        "lexical_plus_surface_batched_ms": lex_bat_ms,
        "stage1_lgbm_infer_online_ms": s1_onl_ms,
        "stage1_lgbm_infer_batched_ms": s1_bat_ms,
        "by_k": probe_by_k,
    }
    if has_stage2:
        out["stage2_6head_infer_online_ms"] = s2_onl_ms
        out["stage2_6head_infer_batched_ms"] = s2_bat_ms
    return out
