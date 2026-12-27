#!/usr/bin/env python3
"""
08_run_patient_and_scaling_audits.py
====================================
Patient-level pseudoreplication, compartment-discordance, and sparse scalability audits
reproducing:
  1. Main Fig. 3d, Additional file 1: Fig. S2d, and Table S8 (`--cohortstate-dir`):
     Cell-level vs patient-level differential testing across 45 active prior gene sets
     (`min_targets = 5`, excluding single-target `BATF3`) on `GSE115978_CohortState`
     (10 post-treatment vs 13 treatment-naive patients, adjusting for patient-level
     library depth and batch covariates across >=1, >=20, and >=50 cells/patient).
  2. Additional file 1: Fig. S2a and Table S1d (`--gse120575-dir`):
     48-patient pseudobulk NR - R Welch t-statistic comparison against whole-tumor
     Gide bulk t-statistics with 1,000 single-cell patient-label permutations.
  3. Main Fig. 2e,f and Additional file 1: Table S3 (`--scaling-h5ad` or `--synthetic-scale`):
     Wall-clock runtime and peak RSS memory scaling across N up to 67,140 cells comparing
     sparse `scPhenoAudit`, dense `scPhenoAudit`, and chunked `LinearCorr`.
"""
from __future__ import annotations

import argparse
import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats as sps
from sklearn.linear_model import LinearRegression
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scphenoaudit.core import compute_regulon_activity, run_linear_corr_chunked, scphenoaudit_map

EFFECTOR_GENES = [
    "CD8A", "CD8B", "GZMA", "GZMB", "GZMK", "PRF1", "IFNG",
    "CXCL9", "CXCL10", "STAT1", "HLA-DRA", "CD3D", "CD3E", "NKG7",
]
EXH_MYELOID_GENES = [
    "HAVCR2", "PDCD1", "LAG3", "TIGIT", "CTLA4", "ENTPD1", "TOX",
    "CD68", "CD14", "LYZ", "SPP1", "S100A8", "S100A9",
]


def rank_biserial(x1: np.ndarray, x0: np.ndarray) -> float:
    u = float(sps.mannwhitneyu(x1, x0, alternative="two-sided").statistic)
    return 2.0 * u / (len(x1) * len(x0)) - 1.0


def run_cohortstate_patient_audit(cs_dir: Path, net_df: pd.DataFrame, out_dir: Path) -> None:
    sc_expr = pd.read_csv(cs_dir / "sc_expr.csv", index_col=0).astype(np.float64)
    sc_meta = pd.read_csv(cs_dir / "sc_meta.csv", index_col=0)
    sc_meta = sc_meta.loc[sc_expr.columns].copy()

    pt_col = "samples" if "samples" in sc_meta.columns else "patient"
    y_col = "ground_truth_resistant"
    reg_mat = compute_regulon_activity(sc_expr, net_df, min_targets=5, dropout_aware=True)

    if "no.of.reads" in sc_meta.columns and "no.of.genes" in sc_meta.columns:
        log_reads = np.log1p(sc_meta["no.of.reads"].values.astype(float))
        n_genes = sc_meta["no.of.genes"].values.astype(float)
    else:
        lin_cp10k = np.maximum(np.power(2.0, sc_expr.values) - 1.0, 0.0)
        log_reads = np.log1p(lin_cp10k.sum(axis=0))
        n_genes = (sc_expr.values > 0).sum(axis=0).astype(float)
    is_new_batch = sc_meta[pt_col].map(
        lambda s: 1.0 if int("".join(c for c in str(s) if c.isdigit()) or 0) >= 98 else 0.0
    ).values

    cov_d = np.column_stack([log_reads, n_genes])
    cov_d = (cov_d - cov_d.mean(axis=0)) / (cov_d.std(axis=0) + 1e-8)
    cov_db = np.column_stack([log_reads, n_genes, is_new_batch])
    cov_db = (cov_db - cov_db.mean(axis=0)) / (cov_db.std(axis=0) + 1e-8)

    pt_counts = sc_meta.groupby(pt_col).size()
    mc_rows = []
    for mc in (1, 20, 50):
        keep_pts = pt_counts[pt_counts >= mc].index
        mask = sc_meta[pt_col].isin(keep_pts).values
        sub_m = sc_meta.iloc[mask]
        pr_raw, pr_d, pr_db = [], [], []
        reg_rows = []
        c_pr_d = []
        for rn in reg_mat.index:
            v_raw = reg_mat.loc[rn].values[mask]
            v_d = v_raw - LinearRegression().fit(cov_d[mask], v_raw).predict(cov_d[mask])
            v_db = v_raw - LinearRegression().fit(cov_db[mask], v_raw).predict(cov_db[mask])
            ys = sub_m[y_col].values.astype(int)
            c_pr_d.append(float(sps.ttest_ind(v_d[ys == 1], v_d[ys == 0], equal_var=False).pvalue))

            py = sub_m.groupby(pt_col)[y_col].first()
            pm_r = pd.Series(v_raw, index=sub_m.index).groupby(sub_m[pt_col]).mean()
            pm_d = pd.Series(v_d, index=sub_m.index).groupby(sub_m[pt_col]).mean()
            pm_db = pd.Series(v_db, index=sub_m.index).groupby(sub_m[pt_col]).mean()
            p_r = float(sps.mannwhitneyu(pm_r[py == 1], pm_r[py == 0], alternative="two-sided").pvalue)
            p_d = float(sps.mannwhitneyu(pm_d[py == 1], pm_d[py == 0], alternative="two-sided").pvalue)
            p_db = float(sps.mannwhitneyu(pm_db[py == 1], pm_db[py == 0], alternative="two-sided").pvalue)
            pr_raw.append(p_r); pr_d.append(p_d); pr_db.append(p_db)
            if mc == 1:
                reg_rows.append(dict(
                    regulon=rn,
                    pt_delta_raw=round(float(pm_r[py == 1].mean() - pm_r[py == 0].mean()), 4),
                    pt_p_raw=p_r,
                    pt_delta_depth=round(float(pm_d[py == 1].mean() - pm_d[py == 0].mean()), 4),
                    pt_p_depth=p_d,
                    pt_delta_db_adj=round(float(pm_db[py == 1].mean() - pm_db[py == 0].mean()), 4),
                    pt_rb_db=round(rank_biserial(pm_db[py == 1].values, pm_db[py == 0].values), 3),
                    pt_p_db_adj=p_db,
                ))
        fr_raw = multipletests(pr_raw, alpha=0.05, method="fdr_bh")[1]
        fr_d = multipletests(pr_d, alpha=0.05, method="fdr_bh")[1]
        fr_db = multipletests(pr_db, alpha=0.05, method="fdr_bh")[1]
        if mc == 1:
            cf_d = multipletests(c_pr_d, alpha=0.05, method="fdr_bh")[1]
            for i in range(len(reg_rows)):
                reg_rows[i]["cell_fdr_depth_adj"] = float(cf_d[i])
                reg_rows[i]["pt_fdr_raw"] = float(fr_raw[i])
                reg_rows[i]["pt_fdr_depth"] = float(fr_d[i])
                reg_rows[i]["pt_fdr_db_adj"] = float(fr_db[i])
            pd.DataFrame(reg_rows).to_csv(out_dir / "cohortstate_patient_regulons.csv", index=False)
        mc_rows.append(dict(
            min_cells=mc, n_patients=len(keep_pts), n_gene_sets=len(reg_mat),
            pt_fdr_raw=int((fr_raw < 0.05).sum()),
            pt_fdr_depth=int((fr_d < 0.05).sum()),
            pt_fdr_db=int((fr_db < 0.05).sum()),
        ))
    df_mc = pd.DataFrame(mc_rows)
    df_mc.to_csv(out_dir / "cohortstate_min_cells_sensitivity.csv", index=False)
    print("Saved CohortState patient-level audit:")
    print(df_mc.to_string(index=False))


def run_gse120575_pseudobulk_perm(gse_dir: Path, out_dir: Path, n_perms: int = 1000) -> None:
    sc_df = pd.read_csv(gse_dir / "sc_expr.csv", index_col=0).astype(np.float64)
    sc_meta = pd.read_csv(gse_dir / "sc_meta.csv", index_col=0).loc[sc_df.columns]
    b_df = pd.read_csv(gse_dir / "bulk_expr.csv", index_col=0).astype(np.float64)
    b_meta = pd.read_csv(gse_dir / "bulk_meta.csv", index_col=0)
    cg = sc_df.index.intersection(b_df.index)
    sc_df = sc_df.loc[cg]; b_df = b_df.loc[cg, b_meta.index.astype(str)]

    yb = b_meta["phenotype"].values.astype(int)
    b_t = sps.ttest_ind(b_df.values[:, yb == 1], b_df.values[:, yb == 0], axis=1, equal_var=False).statistic

    pt_col = "patient" if "patient" in sc_meta.columns else "samples"
    pb_expr = sc_df.T.groupby(sc_meta[pt_col]).mean().T  # genes x 48 patients
    pt_y = sc_meta.groupby(pt_col)["ground_truth_resistant"].first().loc[pb_expr.columns].values.astype(int)
    pb_mat = pb_expr.values
    obs_sc_t = sps.ttest_ind(pb_mat[:, pt_y == 1], pb_mat[:, pt_y == 0], axis=1, equal_var=False).statistic
    ok = np.isfinite(b_t) & np.isfinite(obs_sc_t)
    genes_ok = cg[ok]
    b_t_ok = b_t[ok]; obs_t_ok = obs_sc_t[ok]; pb_ok = pb_mat[ok]

    obs_r = float(sps.pearsonr(b_t_ok, obs_t_ok).statistic)
    eff_mask = np.isin(genes_ok, EFFECTOR_GENES)
    exh_mask = np.isin(genes_ok, EXH_MYELOID_GENES)
    obs_eff = float(obs_t_ok[eff_mask].mean())
    obs_exh = float(obs_t_ok[exh_mask].mean())

    rng = np.random.default_rng(42)
    null_r, ge_r, ge_eff, ge_exh = [], 0, 0, 0
    for _ in range(n_perms):
        yp = rng.permutation(pt_y)
        pt_t = sps.ttest_ind(pb_ok[:, yp == 1], pb_ok[:, yp == 0], axis=1, equal_var=False).statistic
        r_p = float(sps.pearsonr(b_t_ok, pt_t).statistic)
        null_r.append(r_p)
        ge_r += int(abs(r_p) >= abs(obs_r))
        ge_eff += int(abs(float(pt_t[eff_mask].mean())) >= abs(obs_eff))
        ge_exh += int(abs(float(pt_t[exh_mask].mean())) >= abs(obs_exh))

    out = pd.DataFrame([dict(
        n_patients=len(pt_y), n_genes=int(ok.sum()), n_perms=n_perms,
        obs_pearson_r=round(obs_r, 4), null_r_sd=round(float(np.std(null_r, ddof=1)), 4),
        perm_p_pearson_r=round((1.0 + ge_r) / (n_perms + 1.0), 4),
        n_effector=int(eff_mask.sum()),
        eff_bulk_mean_t=round(float(b_t_ok[eff_mask].mean()), 3),
        eff_pt_sc_mean_t=round(obs_eff, 3),
        perm_p_effector=round((1.0 + ge_eff) / (n_perms + 1.0), 4),
        n_exh_myeloid=int(exh_mask.sum()),
        exh_bulk_mean_t=round(float(b_t_ok[exh_mask].mean()), 3),
        exh_pt_sc_mean_t=round(obs_exh, 3),
        perm_p_exh_myeloid=round((1.0 + ge_exh) / (n_perms + 1.0), 4),
    )])
    out.to_csv(out_dir / "gse120575_patient_perm_summary.csv", index=False)
    print("Saved GSE120575 patient-level permutation diagnostic:")
    print(out.to_string(index=False))


def run_synthetic_scaling_benchmark(net_df: pd.DataFrame, out_dir: Path, sizes: list[int]) -> None:
    rng = np.random.default_rng(42)
    G, M = 2500, 386
    genes = sorted(set(net_df["target"].astype(str)))[:600]
    genes = genes + [f"G{i:04d}" for i in range(G - len(genes))]
    b_df = pd.DataFrame(rng.normal(2.5, 1.2, size=(G, M)), index=genes, columns=[f"B{j:03d}" for j in range(M)])
    yb = rng.integers(0, 2, size=M).astype(float)

    rows = []
    for n_cells in sizes:
        X_sp = sparse.random(G, n_cells, density=0.12, format="csc", random_state=42, data_rvs=lambda k: rng.uniform(0.2, 5.0, size=k))
        t0 = time.perf_counter()
        _ = run_linear_corr_chunked(X_sp, b_df, yb, sc_genes=genes, chunk_size=4096)
        dt_lc = time.perf_counter() - t0
        rows.append(dict(N=n_cells, method="LinearCorr (chunked sparse)", in_proc_sec=round(dt_lc, 3)))

        t1 = time.perf_counter()
        _ = scphenoaudit_map(X_sp, b_df, yb, net_df, sc_genes=genes, n_perms=1000, call_method="none", return_regulon_df=False, seed=42)
        dt_sp = time.perf_counter() - t1
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024 if sys.platform == "darwin" else 1024)
        rows.append(dict(N=n_cells, method="scPhenoAudit (sparse, B=1000)", in_proc_sec=round(dt_sp, 3), peak_rss_mb_self=round(rss_mb, 1)))

        if n_cells <= 25000:
            sc_dense = pd.DataFrame(X_sp.toarray(), index=genes, columns=[f"C{i}" for i in range(n_cells)])
            t2 = time.perf_counter()
            _ = scphenoaudit_map(sc_dense, b_df, yb, net_df, n_perms=1000, call_method="none", return_regulon_df=False, seed=42)
            dt_dn = time.perf_counter() - t2
            rows.append(dict(N=n_cells, method="scPhenoAudit (dense, B=1000)", in_proc_sec=round(dt_dn, 3)))

    df_s = pd.DataFrame(rows)
    df_s.to_csv(out_dir / "scalability_benchmark.csv", index=False)
    print("Saved scalability benchmark:")
    print(df_s.to_string(index=False))


def main() -> int:
    ap = argparse.ArgumentParser(description="Run patient-level pseudoreplication and sparse scalability audits.")
    ap.add_argument("--cohortstate-dir", type=Path, default=None, help="Path to exported GSE115978_CohortState directory.")
    ap.add_argument("--gse120575-dir", type=Path, default=None, help="Path to exported GSE120575_Melanoma_ICB directory.")
    ap.add_argument("--synthetic-scale", action="store_true", help="Run sparse vs dense scalability benchmark on synthetic sparse matrices.")
    ap.add_argument("--scale-sizes", type=int, nargs="+", default=[1000, 5000, 15000, 30000, 67140], help="Cell counts for --synthetic-scale.")
    ap.add_argument("--out-dir", type=Path, default=Path("results/patient_and_scaling_audits"), help="Output directory.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    net_df = pd.read_csv(ROOT / "data" / "human_regulon_network.csv")
    if args.cohortstate_dir is not None and args.cohortstate_dir.exists():
        run_cohortstate_patient_audit(args.cohortstate_dir, net_df, args.out_dir)
    if args.gse120575_dir is not None and args.gse120575_dir.exists():
        run_gse120575_pseudobulk_perm(args.gse120575_dir, args.out_dir)
    if args.synthetic_scale:
        run_synthetic_scaling_benchmark(net_df, args.out_dir, args.scale_sizes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
