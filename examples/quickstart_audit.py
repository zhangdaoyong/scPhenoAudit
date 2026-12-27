#!/usr/bin/env python3
"""
examples/quickstart_audit.py
============================
Minimal self-contained quickstart demonstrating the 5-step scPhenoAudit
bulk-to-single-cell confounding and calibration audit workflow on synthetic
negative-binomial-like data (no external downloads required).

Run:
    python3 examples/quickstart_audit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scphenoaudit.core import run_linear_corr_chunked, scphenoaudit_map


def make_toy_cohort(n_cells: int = 240, n_bulk: int = 80, n_genes: int = 300, seed: int = 42):
    rng = np.random.default_rng(seed)
    genes = [f"G{i:03d}" for i in range(n_genes)]
    cells = [f"C{i:03d}" for i in range(n_cells)]
    bulks = [f"B{i:03d}" for i in range(n_bulk)]

    # Prior regulon network: 5 TFs x 20 targets each
    rows = []
    for k in range(5):
        for j in range(20):
            rows.append({"source": f"TF{k}", "target": genes[k * 20 + j], "weight": 1.0 if j < 15 else -1.0})
    net_df = pd.DataFrame(rows)

    y_sc = (np.arange(n_cells) >= n_cells // 2).astype(int)
    y_b = (np.arange(n_bulk) >= n_bulk // 2).astype(int)

    # Shared biological signal on TF0 targets + depth nuisance in single-cell
    sig = np.zeros(n_genes)
    sig[:15] = 0.8
    sig[15:20] = -0.8
    depth = 0.5 * (y_sc - 0.5) + rng.normal(0.0, 0.4, size=n_cells)

    X_sc = rng.normal(0.0, 1.0, size=(n_genes, n_cells)) + np.outer(sig, y_sc - 0.5) + depth[None, :]
    X_sc = np.maximum(X_sc + 1.5, 0.0)
    X_b = rng.normal(0.0, 1.0, size=(n_genes, n_bulk)) + np.outer(sig, y_b - 0.5) + 1.5

    sc_df = pd.DataFrame(X_sc, index=genes, columns=cells)
    b_df = pd.DataFrame(X_b, index=genes, columns=bulks)
    return sc_df, b_df, y_sc, y_b, net_df


def main():
    sc_df, b_df, y_sc, y_b, net_df = make_toy_cohort()

    # Step 1: Preprocessing invariant assertions
    assert np.isfinite(sc_df.to_numpy()).all() and sc_df.to_numpy().max() <= 30.0
    print("[Step 1] Preprocessing check passed: finite=True, max=%.2f <= 30.0" % sc_df.to_numpy().max())

    # Step 2: Technical baseline & deterministic beta_raw vs PAS_z vs LinearCorr
    expr_sum = sc_df.sum(axis=0).to_numpy()
    ngenes = (sc_df > 0).sum(axis=0).to_numpy()
    d_raw = roc_auc_score(y_sc, expr_sum)
    g_raw = roc_auc_score(y_sc, ngenes)
    best_tech = max(d_raw, 1 - d_raw, g_raw, 1 - g_raw)

    res_pa = scphenoaudit_map(
        sc_df, b_df, y_b, net_df,
        n_perms=200, eb_shrinkage=0.0, call_method="fwer_maxz",
        return_regulon_df=False, seed=42,
    )
    res_lc = run_linear_corr_chunked(sc_df, b_df, y_b, chunk_size=128)
    beta_raw = res_pa["beta_raw"]
    pas_z = res_pa["pas_score"]
    lc = res_lc["pas_score"]

    # Step 3: Depth residualization (OLS on standardized [log1p(expr_sum), nGenes])
    cov = np.column_stack([np.log1p(np.maximum(expr_sum, 0.0)), ngenes])
    cov = (cov - cov.mean(axis=0)) / (cov.std(axis=0) + 1e-8)
    beta_res = beta_raw - LinearRegression().fit(cov, beta_raw).predict(cov)
    auc_beta = roc_auc_score(y_sc, beta_raw)
    auc_beta_res = roc_auc_score(y_sc, beta_res)
    auc_pas = roc_auc_score(y_sc, pas_z)
    auc_lc = roc_auc_score(y_sc, lc)

    print(f"[Step 2] Best tech AUROC = {best_tech:.3f} | β_raw = {auc_beta:.3f} | PAS_z = {auc_pas:.3f} | LinearCorr = {auc_lc:.3f}")
    print(f"[Step 3] Depth-residualized β_raw AUROC = {auc_beta_res:.3f} (Δ = {auc_beta_res - auc_beta:+.3f})")

    # Step 4-5: Discrete maxT calling & global-null sanity check
    labels = res_pa.get("cell_labels")
    n_called = int(np.sum(labels != 0)) if labels is not None else 0
    print(f"[Step 4-5] Single-step maxT called {n_called}/{len(y_sc)} cells ({100.0 * n_called / len(y_sc):.1f}%) at M={len(y_b)}")

    rng = np.random.default_rng(123)
    y_null = rng.permutation(y_b)
    res_null = scphenoaudit_map(
        sc_df, b_df, y_null, net_df,
        n_perms=200, eb_shrinkage=0.0, call_method="fwer_maxz",
        return_regulon_df=False, seed=123,
    )
    n_null = int(np.sum(res_null["cell_labels"] != 0)) if res_null.get("cell_labels") is not None else 0
    print(f"[Null check] Shuffled-bulk maxT called {n_null}/{len(y_sc)} cells")
    print("Quickstart audit completed successfully.")


if __name__ == "__main__":
    main()
