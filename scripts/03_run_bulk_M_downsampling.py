#!/usr/bin/env python3
"""
03_run_bulk_M_downsampling.py
=============================
Fixed-dataset stratified bulk sample size (M) downsampling experiment testing
whether discrete calling rate (vs precision) scales with bulk cohort size M.

Also provides reusable helper functions `precompute_scphenoaudit_base()` and
`solve_and_call_6rules()` used by `04_run_null_1000_audit.py`.
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scphenoaudit.core import _build_Normalized_Laplacian

DATASETS = [
    "GSE140440_PRAD_Docetaxel",
    "GSE117872_HN120_Cisplatin",
    "GSE108383_451Lu_PLX4720",
]
M_GRID = [25, 50, 75, 150, 380]
B_INNER = 500


def precompute_scphenoaudit_base(sc_df: pd.DataFrame, b_df: pd.DataFrame, yb: np.ndarray, net_df: pd.DataFrame):
    """Exact mirror of scphenoaudit_map() precomputation so multiple calling rules share Z_perm."""
    cg = sc_df.index.intersection(b_df.index)
    X_sc = sc_df.loc[cg].to_numpy(dtype=np.float64)
    X_b = b_df.loc[cg].to_numpy(dtype=np.float64)
    G, N = X_sc.shape
    M = X_b.shape[1]
    step_z = max(N // 500, 1)
    z_frac = float((X_sc[:, ::step_z] == 0.0).mean())
    y = np.asarray(yb, dtype=np.float64).flatten()
    y_z = (y - y.mean()) / (y.std() + 1e-8)

    sc_sum = X_sc.sum(axis=0)
    sc_sq = (X_sc ** 2).sum(axis=0)
    sc_norm = np.sqrt(np.maximum(sc_sq - (sc_sum ** 2) / float(G), 1e-8))
    X_b_c = X_b - X_b.mean(axis=0, keepdims=True)
    X_b_z = X_b_c / (np.linalg.norm(X_b_c, axis=0, keepdims=True) + 1e-8)
    sn = net_df[net_df["target"].isin(cg)]
    W = sn.pivot_table(index="target", columns="source", values="weight", aggfunc="mean").fillna(0.0).reindex(cg).fillna(0.0).values
    W_c = W - W.mean(axis=0, keepdims=True)
    W_cn = W_c / (np.linalg.norm(W_c, axis=0, keepdims=True) + 1e-8)
    Z_sc_reg = (W_cn.T @ X_sc) / sc_norm[None, :]
    Z_b_reg = W_cn.T @ X_b_z
    r_reg = (Z_b_reg @ y_z) / (Z_b_reg.std(axis=1) * float(M) + 1e-8)
    wr = np.abs(r_reg) ** 1.5
    wr /= (wr.sum() + 1e-8)
    dg = 0.8 + 4.5 * (max(z_frac - 0.55, 0.0) / 0.45) ** 1.5
    U_b = X_b_z + 2.0 * dg * (W_cn @ (wr[:, None] * Z_b_reg))
    U_b_c = U_b - U_b.mean(axis=0, keepdims=True)
    U_b_z = U_b_c / (np.linalg.norm(U_b_c, axis=0, keepdims=True) + 1e-8)
    S_corr = (U_b_z.T @ X_sc).T / sc_norm[:, None]
    F_raw = np.hstack([0.35 * (Z_sc_reg.T / (Z_sc_reg.std() + 1e-8)), S_corr / (S_corr.std() + 1e-8)])
    _, eigvecs = np.linalg.eigh((F_raw.T @ F_raw) / float(N))
    F_m = np.ascontiguousarray(F_raw @ eigvecs[:, -min(12, F_raw.shape[1]):])
    G_mat = (S_corr.T @ S_corr) / float(N)
    gram_M = G_mat + (0.25 * float(np.trace(G_mat)) + 1e-8) * np.eye(M)
    _, A_adj, D_inv = _build_Normalized_Laplacian(F_m, n_neighbors=20)
    P_norm = D_inv @ A_adj @ D_inv
    eff_a = min(0.35 + 0.35 * (max(z_frac - 0.55, 0.0) / 0.45) ** 1.2, 0.72)
    return dict(S_corr=S_corr, gram_M=gram_M, P_norm=P_norm, eff_a=eff_a, N=N, M=M, y_z=y_z)


def solve_and_call_6rules(
    base: dict, m_eff: float, B: int, seed: int, include_eb: bool = True, pooled_studentize: bool = True
) -> dict:
    """Compute exact beta_raw, B permutation solves, and call labels for 6 discrete-calling rules."""
    rng = np.random.default_rng(seed)
    S_corr, gram_M, P_norm, eff_a, N, M, y_z = (
        base["S_corr"], base["gram_M"], base["P_norm"], base["eff_a"], base["N"], base["M"], base["y_z"]
    )
    b0 = (S_corr @ np.linalg.solve(gram_M, y_z)) / np.sqrt(float(M))
    beta = b0.copy()
    for _ in range(5):
        beta = (1.0 - eff_a) * b0 + eff_a * (P_norm @ beta)

    Y_perm = np.column_stack([rng.permutation(y_z) for _ in range(B)])
    Bp_init = (S_corr @ np.linalg.solve(gram_M, Y_perm)) / np.sqrt(float(M))
    Bp = Bp_init.copy()
    for _ in range(5):
        Bp = (1.0 - eff_a) * Bp_init + eff_a * (P_norm @ Bp)

    mu = Bp.mean(axis=1)
    var_i = Bp.var(axis=1)
    med_v = float(np.median(var_i))

    sd0 = np.sqrt(var_i + 1e-8)
    z0 = (beta - mu) / sd0
    Z0_abs = np.abs((Bp - mu[:, None]) / sd0[:, None])
    az0 = np.abs(z0)
    p0 = 2.0 * sps.norm.sf(az0)
    _, fdr0, _, _ = multipletests(p0, alpha=0.05, method="fdr_bh")

    l_bh = np.zeros(N, dtype=int)
    l_bh[(fdr0 < 0.05) & (z0 > 0.75)] = 1
    l_bh[(fdr0 < 0.05) & (z0 < -0.75)] = -1

    l_bh25 = np.zeros(N, dtype=int)
    l_bh25[(fdr0 < 0.05) & (z0 > 2.5)] = 1
    l_bh25[(fdr0 < 0.05) & (z0 < -2.5)] = -1

    thr_meff = float(sps.norm.isf(0.025 / max(m_eff, 1.0)))
    l_meff = np.zeros(N, dtype=int)
    l_meff[z0 > thr_meff] = 1
    l_meff[z0 < -thr_meff] = -1

    if pooled_studentize:
        B_all = np.column_stack([beta, Bp])
        mu_p = B_all.mean(axis=1, keepdims=True)
        sd_p = np.sqrt(B_all.var(axis=1, keepdims=True) + 1e-8)
        Z_all_abs = np.abs((B_all - mu_p) / sd_p)
        az_maxt = Z_all_abs[:, 0]
        Zp_maxt_abs = Z_all_abs[:, 1:]
    else:
        az_maxt = az0
        Zp_maxt_abs = Z0_abs

    max_null = np.sort(Zp_maxt_abs.max(axis=0))
    idx_ss = np.searchsorted(max_null, az_maxt, side="left")
    p_ss = (1.0 + (B - idx_ss)) / (B + 1.0)
    l_ss = np.zeros(N, dtype=int)
    l_ss[(p_ss < 0.05) & (z0 > 0)] = 1
    l_ss[(p_ss < 0.05) & (z0 < 0)] = -1

    order = np.argsort(az_maxt)
    Z_ord = Zp_maxt_abs[order, :]
    running_max = np.maximum.accumulate(Z_ord, axis=0)
    raw_ge = np.sum(running_max >= az_maxt[order, None], axis=1)
    p_sd_ord = (1.0 + raw_ge) / (B + 1.0)
    p_sd_ord = np.maximum.accumulate(p_sd_ord[::-1])[::-1]
    p_sd = np.empty(N, dtype=np.float64)
    p_sd[order] = p_sd_ord
    l_sd = np.zeros(N, dtype=int)
    l_sd[(p_sd < 0.05) & (z0 > 0)] = 1
    l_sd[(p_sd < 0.05) & (z0 < 0)] = -1

    out = {
        "z0": z0,
        "Unpooled_BH": l_bh,
        "BH_minZ_2.5": l_bh25,
        "Meff_Bonferroni": l_meff,
        "StepDown_maxT": l_sd,
        "SingleStep_maxT": l_ss,
    }
    if include_eb:
        sd85 = np.sqrt(0.15 * var_i + 0.85 * med_v + 1e-8)
        z85 = (beta - mu) / sd85
        p85 = 2.0 * sps.norm.sf(np.abs(z85))
        _, fdr85, _, _ = multipletests(p85, alpha=0.05, method="fdr_bh")
        l_eb = np.zeros(N, dtype=int)
        l_eb[(fdr85 < 0.05) & (z85 > 0.75)] = 1
        l_eb[(fdr85 < 0.05) & (z85 < -0.75)] = -1
        out["z85"] = z85
        out["EB_085_BH"] = l_eb
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", type=Path, default=Path("data/exported_benchmarks"))
    ap.add_argument("--net-csv", type=Path, default=ROOT / "data" / "human_regulon_network.csv")
    ap.add_argument("--out-dir", type=Path, default=Path("results/bulk_m_downsampling"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0_all = time.time()
    net_df = pd.read_csv(args.net_csv)
    raw_rows = []

    for ds in DATASETS:
        in_dir = args.exp_root / ds
        sc_df = pd.read_csv(in_dir / "sc_expr.csv", index_col=0)
        sc_meta = pd.read_csv(in_dir / "sc_meta.csv", index_col=0)
        b_df = pd.read_csv(in_dir / "bulk_expr.csv", index_col=0)
        b_meta = pd.read_csv(in_dir / "bulk_meta.csv", index_col=0)
        sc_df.columns = sc_df.columns.astype(str)
        sc_meta.index = sc_meta.index.astype(str)
        b_df.columns = b_df.columns.astype(str)
        b_meta.index = b_meta.index.astype(str)
        b_df = b_df[b_meta.index]
        cg = sc_df.index.intersection(b_df.index)
        sc_df = sc_df.loc[cg]
        b_df = b_df.loc[cg]
        ys = sc_meta.loc[sc_df.columns, "ground_truth_resistant"].values.astype(int)
        yb_full = b_meta["phenotype"].values.astype(int)
        m_full = len(yb_full)

        for m_sub in M_GRID:
            if m_sub >= m_full:
                idx_list = [np.arange(m_full)]
            else:
                n_rep = 20 if m_sub == 380 else 50
                sss = StratifiedShuffleSplit(n_splits=n_rep, train_size=m_sub, random_state=202615)
                idx_list = [tr for tr, _ in sss.split(np.zeros((m_full, 1)), yb_full)]

            for draw_i, idx in enumerate(idx_list):
                b_sub = b_df.iloc[:, idx]
                yb_sub = yb_full[idx].astype(float)
                base = precompute_scphenoaudit_base(sc_df, b_sub, yb_sub, net_df)
                res = solve_and_call_6rules(base, m_eff=5.0, B=B_INNER, seed=1000 * m_sub + draw_i, include_eb=False)
                b0 = (base["S_corr"] @ np.linalg.solve(base["gram_M"], base["y_z"])) / np.sqrt(float(base["M"]))
                beta = b0.copy()
                for _ in range(5):
                    beta = (1.0 - base["eff_a"]) * b0 + base["eff_a"] * (base["P_norm"] @ beta)
                auc_beta = float(roc_auc_score(ys, beta))
                auc_z = float(roc_auc_score(ys, res["z0"]))

                for rule in ("SingleStep_maxT", "Unpooled_BH"):
                    lab = res[rule]
                    pm, nm = (lab == 1), (lab == -1)
                    n_pos, n_neg = int(pm.sum()), int(nm.sum())
                    n_tot = n_pos + n_neg
                    raw_rows.append(dict(
                        dataset=ds, N=len(ys), M_full=m_full, M_sub=m_sub, draw=draw_i,
                        rule=rule, n_pos=n_pos, n_neg=n_neg, total_called=n_tot,
                        pct_called=round(100.0 * n_tot / len(ys), 3), any_called=int(n_tot > 0),
                        pos_prec=round(float(ys[pm].mean()), 4) if n_pos > 0 else np.nan,
                        neg_prec=round(float((1 - ys[nm]).mean()), 4) if n_neg > 0 else np.nan,
                        overall_prec=round(float(((ys[pm] == 1).sum() + (ys[nm] == 0).sum()) / n_tot), 4) if n_tot > 0 else np.nan,
                        auroc_beta_raw=round(auc_beta, 4), auroc_pas_z=round(auc_z, 4),
                    ))

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(args.out_dir / "bulk_M_downsampling_raw.csv", index=False)
    sum_rows = []
    for (ds, m_sub, rule), g in df_raw.groupby(["dataset", "M_sub", "rule"], sort=False):
        s_pct = g["pct_called"].dropna()
        sum_rows.append(dict(
            dataset=ds, M_sub=int(m_sub), rule=rule, n_draws=len(g),
            pct_draws_any_call=round(100.0 * float(g["any_called"].mean()), 1),
            mean_pct_called=round(float(s_pct.mean()), 3),
            sd_pct_called=round(float(s_pct.std(ddof=1)), 3) if len(s_pct) > 1 else 0.0,
            med_pct_called=round(float(np.quantile(s_pct, 0.5)), 3),
            mean_pos_prec=round(float(g["pos_prec"].mean()), 4) if g["pos_prec"].notna().any() else np.nan,
            mean_neg_prec=round(float(g["neg_prec"].mean()), 4) if g["neg_prec"].notna().any() else np.nan,
            mean_overall_prec=round(float(g["overall_prec"].mean()), 4) if g["overall_prec"].notna().any() else np.nan,
            mean_auroc_beta_raw=round(float(g["auroc_beta_raw"].mean()), 4),
            mean_auroc_pas_z=round(float(g["auroc_pas_z"].mean()), 4),
        ))
    pd.DataFrame(sum_rows).to_csv(args.out_dir / "bulk_M_downsampling_summary.csv", index=False)
    print(f"Done in {time.time() - t0_all:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
