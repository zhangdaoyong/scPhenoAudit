#!/usr/bin/env python3
"""
02_postprocess_native_scpas.py
==============================
Compares log2-passthrough vs native Seurat LogNormalize full-default scPAS
results across the six solid-tumor benchmarks and computes paired Wilcoxon,
Student-t 95% CIs, and TOST equivalence statistics (±0.05, ±0.10 AUROC).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as sps

PRIMARY6 = [
    "GSE149383_NSCLC_Erlotinib",
    "GSE140440_PRAD_Docetaxel",
    "GSE117872_HN120_Cisplatin",
    "GSE117872_HN137_Cisplatin",
    "GSE108383_A375_PLX4720",
    "GSE108383_451Lu_PLX4720",
]
GEO_STUDY = {
    "GSE149383_NSCLC_Erlotinib": "GSE149383",
    "GSE140440_PRAD_Docetaxel": "GSE140440",
    "GSE117872_HN120_Cisplatin": "GSE117872",
    "GSE117872_HN137_Cisplatin": "GSE117872",
    "GSE108383_A375_PLX4720": "GSE108383",
    "GSE108383_451Lu_PLX4720": "GSE108383",
}


def tost_paired(d: np.ndarray, bound: float) -> dict:
    n = len(d)
    m = float(d.mean())
    sd = float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    if se < 1e-12:
        p = 0.0 if abs(m) < bound else 1.0
        return dict(mean=m, se=se, ci_lo=m, ci_hi=m, p_tost=p)
    t_crit = float(sps.t.ppf(0.975, n - 1))
    p_lo = float(sps.t.sf((m + bound) / se, n - 1))
    p_hi = float(sps.t.cdf((m - bound) / se, n - 1))
    return dict(mean=m, se=se, ci_lo=m - t_crit * se, ci_hi=m + t_crit * se, p_tost=max(p_lo, p_hi))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--native-csv", type=Path, required=True)
    ap.add_argument("--log2-csv", type=Path, required=True)
    ap.add_argument("--ref-scores-csv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("results/native_scpas"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    p_nat = pd.read_csv(args.native_csv)
    p_log2 = pd.read_csv(args.log2_csv)
    comp = p_nat[["dataset", "N", "M", "n_features", "auroc_rs", "auroc_nrs", "n_selected", "pct_selected"]].merge(
        p_log2[["dataset", "n_features", "auroc_rs", "auroc_nrs", "n_selected", "pct_selected"]],
        on="dataset", suffixes=("_native_ln", "_log2"),
    )
    comp["delta_rs_nat_minus_log2"] = (comp["auroc_rs_native_ln"] - comp["auroc_rs_log2"]).round(4)
    comp["delta_nrs_nat_minus_log2"] = (comp["auroc_nrs_native_ln"] - comp["auroc_nrs_log2"]).round(4)
    comp.to_csv(args.out_dir / "scpas_log2_vs_native_primary6.csv", index=False)

    n2 = pd.read_csv(args.ref_scores_csv).set_index("dataset")
    nat_idx = p_nat.set_index("dataset")
    wide = pd.DataFrame(index=PRIMARY6)
    wide["PA_beta_raw"] = n2.loc[PRIMARY6, "beta_raw_auroc"]
    wide["PA_PAS_z"] = n2.loc[PRIMARY6, "pas_z_unpooled_auroc"]
    wide["scPAS_def_RS"] = nat_idx.loc[PRIMARY6, "auroc_rs"]
    wide["scPAS_def_NRS"] = nat_idx.loc[PRIMARY6, "auroc_nrs"]
    wide["study"] = [GEO_STUDY[d] for d in PRIMARY6]
    wide4 = wide.groupby("study").mean(numeric_only=True)

    rows = []
    for ref_col, ref_lbl in [("PA_beta_raw", "scPhenoAudit (beta_raw, PRIMARY)"), ("PA_PAS_z", "scPhenoAudit (PAS_z, sens.)")]:
        for comp_col, comp_lbl in [
            ("scPAS_def_RS", "scPAS (native default KNN/alpha=NULL, RS)"),
            ("scPAS_def_NRS", "scPAS (native default KNN/alpha=NULL, NRS)"),
        ]:
            for lvl, df_w in [("6_datasets", wide), ("4_GEO_studies", wide4)]:
                sub = df_w[[ref_col, comp_col]].dropna()
                d_arr = (sub[ref_col] - sub[comp_col]).values
                wp = float(sps.wilcoxon(d_arr).pvalue)
                t05, t10 = tost_paired(d_arr, 0.05), tost_paired(d_arr, 0.10)
                rows.append(dict(
                    ref=ref_lbl, level=lvl, comparator=comp_lbl, n_units=len(sub),
                    mean_ref=round(float(sub[ref_col].mean()), 4),
                    mean_comp=round(float(sub[comp_col].mean()), 4),
                    delta_mean=round(t05["mean"], 4),
                    ci95_lo=round(t05["ci_lo"], 4), ci95_hi=round(t05["ci_hi"], 4),
                    wilcoxon_p=round(wp, 4),
                    tost_p_005=round(t05["p_tost"], 4),
                    tost_p_010=round(t10["p_tost"], 4),
                    equiv_005=bool(t05["p_tost"] < 0.05),
                    equiv_010=bool(t10["p_tost"] < 0.05),
                ))
    out_df = pd.DataFrame(rows)
    out_df.to_csv(args.out_dir / "paired_tost_native_scpas.csv", index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
