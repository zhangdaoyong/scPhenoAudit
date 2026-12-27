#!/usr/bin/env python3
"""
04_run_null_1000_audit.py
=========================
Parallel 1,000-draw paired global-null audit (10 batches x 100 shuffles, B=500
inner permutations, full N cells) across all 6 scPhenoAudit calling rules:
  EB_085_BH, Unpooled_BH, BH_minZ_2.5, Meff_Bonferroni, StepDown_maxT, SingleStep_maxT

Each dataset directory under `--exp-root/<dataset>/` expects:
  - sc_expr.csv    (genes x cells, CP10K + log2(x + 1))
  - bulk_expr.csv  (genes x samples, log2 expression)
  - bulk_meta.csv  (sample index with binary `phenotype` column)

Study `M_eff` values for `Meff_Bonferroni` (Table S7a/S7b):
  - GSE115978_Full_Lineage:    --meff 1.64
  - GSE115978_CohortState:     --meff 4.02
  - GSE149383_NSCLC_Erlotinib: --meff 5.68
"""
from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "bulk_m_mod", Path(__file__).resolve().parent / "03_run_bulk_M_downsampling.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
precompute_scphenoaudit_base = _mod.precompute_scphenoaudit_base
solve_and_call_6rules = _mod.solve_and_call_6rules

REGIMES = ["EB_085_BH", "Unpooled_BH", "BH_minZ_2.5", "Meff_Bonferroni", "StepDown_maxT", "SingleStep_maxT"]


def _run_dataset(args_tuple):
    name, exp_root, net_csv, meff_val = args_tuple
    cur_net = pd.read_csv(net_csv)
    in_dir = Path(exp_root) / name
    sd = pd.read_csv(in_dir / "sc_expr.csv", index_col=0).astype(np.float64)
    bd = pd.read_csv(in_dir / "bulk_expr.csv", index_col=0).astype(np.float64)
    bm = pd.read_csv(in_dir / "bulk_meta.csv", index_col=0)
    sd.columns = sd.columns.astype(str)
    bd.columns = bd.columns.astype(str)
    bm.index = bm.index.astype(str)
    bd = bd[bm.index]
    cg = sd.index.intersection(bd.index)
    sd, bd = sd.loc[cg], bd.loc[cg]
    yb = bm["phenotype"].values.astype(float)

    N = sd.shape[1]
    ind_p95 = 100.0 * float(sps.binom.ppf(0.95, N, 0.05)) / N
    ind_max1k = 100.0 * float(sps.binom.ppf(0.999, N, 0.05)) / N
    agg = {rg: dict(nz=0, pct=[], gt196=[], max_z=[]) for rg in REGIMES}
    for bseed in [101 + 100 * b for b in range(10)]:
        rng = np.random.default_rng(bseed)
        for rep, yp in enumerate([rng.permutation(yb) for _ in range(100)]):
            base = precompute_scphenoaudit_base(sd, bd, yp, cur_net)
            res = solve_and_call_6rules(base, m_eff=meff_val, B=500, seed=bseed * 100 + rep, include_eb=True)
            for rg in REGIMES:
                lab = res[rg]
                pc = float((lab != 0).mean() * 100.0)
                agg[rg]["nz"] += int(pc > 0)
                agg[rg]["pct"].append(pc)
                az = np.abs(res["z85"] if rg == "EB_085_BH" else res["z0"])
                agg[rg]["gt196"].append(float((az > 1.96).mean() * 100.0))
                agg[rg]["max_z"].append(float(az.max()))

    rows = []
    for rg in REGIMES:
        da = agg[rg]
        p_f = da["nz"] / 1000.0
        se_f = 100.0 * np.sqrt(p_f * (1.0 - p_f) / 1000.0)
        rows.append(dict(
            dataset=name, N_cells=N, M_eff=round(meff_val, 2), regime=rg, n_shuffles=1000, B_inner=500,
            n_nonzero=da["nz"], empirical_fwer_pct=round(100.0 * p_f, 2), fwer_mc_se_pct=round(se_f, 2),
            mean_pct_called=round(float(np.mean(da["pct"])), 3),
            max_pct_called=round(float(np.max(da["pct"])), 2),
            marg_mean_gt196_pct=round(float(np.mean(da["gt196"])), 2),
            joint_p95_gt196_pct=round(float(np.quantile(da["gt196"], 0.95)), 2),
            joint_max_gt196_pct=round(float(np.max(da["gt196"])), 2),
            indep_p95_gt196_pct=round(ind_p95, 2),
            indep_max1000_gt196_pct=round(ind_max1k, 2),
            max_abs_z_worst=round(float(np.max(da["max_z"])), 2),
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", type=Path, default=Path("data/exported_benchmarks"))
    ap.add_argument("--net-csv", type=Path, default=ROOT / "data" / "human_regulon_network.csv")
    ap.add_argument("--out-csv", type=Path, default=Path("results/null_1000_audit.csv"))
    ap.add_argument("--datasets", nargs="+", default=["GSE115978_Full_Lineage", "GSE115978_CohortState", "GSE149383_NSCLC_Erlotinib"])
    ap.add_argument("--meff", type=float, default=5.0, help="Effective independent cell count M_eff for Meff_Bonferroni (study values: 1.64 Full Lineage, 4.02 CohortState, 5.68 NSCLC)")
    args = ap.parse_args()
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(ds, str(args.exp_root), str(args.net_csv), args.meff) for ds in args.datasets]
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(3, len(jobs))) as ex:
        for res in ex.map(_run_dataset, jobs):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)
    df.to_csv(args.out_csv, index=False)
    print(df[["dataset", "regime", "n_nonzero", "empirical_fwer_pct", "mean_pct_called", "max_pct_called"]].to_string(index=False))


if __name__ == "__main__":
    main()
