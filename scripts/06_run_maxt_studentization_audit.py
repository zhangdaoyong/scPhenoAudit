#!/usr/bin/env python3
"""
06_run_maxt_studentization_audit.py
===================================
Compares symmetric pooled-(B + 1) permutation studentization (`pooled_studentize=True`,
the scPhenoAudit v1.0.2 default restoring studentization symmetry conditional on fixed
dual-ridge/manifold operators, and strict unconditional finite-B exchangeability under
`use_regulon=False`) against unpooled-B out-of-sample permutation studentization
(`pooled_studentize=False`) across paired global-null draws at finite B (200 or 500)
versus B = 2,000 (Supplementary Table S7i).

Supports both:
  - Self-contained equal-L2 negative-binomial synthetic null (`--synthetic`, no external data needed)
  - Exported single-cell benchmark directories under `--exp-root/<dataset>/` (`sc_expr.csv`,
    `bulk_expr.csv`, `bulk_meta.csv`).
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

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "bulk_m_mod", Path(__file__).resolve().parent / "03_run_bulk_M_downsampling.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
precompute_scphenoaudit_base = _mod.precompute_scphenoaudit_base


def _wilson_ci_pct(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(100.0 * max(0.0, center - half), 1), round(100.0 * min(1.0, center + half), 1))


def _eval_maxt_both(base: dict, B: int, seed: int) -> tuple[float, float]:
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

    mu_out = Bp.mean(axis=1)
    sd_out = np.sqrt(Bp.var(axis=1) + 1e-8)
    az_out = np.abs((beta - mu_out) / sd_out)
    max_null_out = np.sort(np.abs((Bp - mu_out[:, None]) / sd_out[:, None]).max(axis=0))
    p_out = (1.0 + (B - np.searchsorted(max_null_out, az_out, side="left"))) / (B + 1.0)

    B_all = np.column_stack([beta, Bp])
    mu_pool = B_all.mean(axis=1, keepdims=True)
    sd_pool = np.sqrt(B_all.var(axis=1, keepdims=True) + 1e-8)
    Z_all_abs = np.abs((B_all - mu_pool) / sd_pool)
    max_null_pool = np.sort(Z_all_abs[:, 1:].max(axis=0))
    p_pool = (1.0 + (B - np.searchsorted(max_null_pool, Z_all_abs[:, 0], side="left"))) / (B + 1.0)
    return 100.0 * float((p_out < 0.05).mean()), 100.0 * float((p_pool < 0.05).mean())


def _nb_sample(mu: np.ndarray, disp: float, rng: np.random.Generator) -> np.ndarray:
    mu_pos = np.maximum(mu, 1e-6)
    r = 1.0 / disp
    p = r / (r + mu_pos)
    return rng.negative_binomial(r, p).astype(np.float64)


def make_synthetic_null_cohort(cur_net: pd.DataFrame, G: int = 1500, N: int = 800, M: int = 60, seed: int = 8000):
    rng0 = np.random.default_rng(0)
    net_real = cur_net[~cur_net["source"].str.startswith("Custom_TME_")].copy()
    net_real["target"] = net_real["target"].astype(str).str.replace("_", "-", regex=False)
    tf_counts = net_real["source"].value_counts()
    eligible_tfs = tf_counts[tf_counts >= 20].index.tolist()
    chosen_tfs = sorted(eligible_tfs[:6])
    tf_targets = set(net_real[net_real["source"].isin(chosen_tfs)]["target"].astype(str))
    other_targets = sorted(set(net_real["target"].astype(str)) - tf_targets)
    if len(tf_targets) + len(other_targets) > G - 350:
        keep_other = sorted(rng0.choice(other_targets, size=max(0, G - 350 - len(tf_targets)), replace=False).tolist())
        pool = sorted(tf_targets) + keep_other
    else:
        pool = sorted(tf_targets) + other_targets
    genes = pool + [f"BG{i:04d}" for i in range(G - len(pool))]
    g_idx = {g: i for i, g in enumerate(genes)}
    prior_net = net_real[net_real["target"].isin(g_idx)][["source", "target", "weight"]].copy().reset_index(drop=True)

    rng = np.random.default_rng(seed)
    base_log = rng.normal(-0.8, 1.1, size=G)
    plat_shift = rng.normal(0.0, 0.45, size=G)
    w_bio = np.zeros(G, dtype=np.float64)
    w_tis = np.zeros(G, dtype=np.float64)
    t_genes = rng.choice(G, size=250, replace=False)
    w_tis[t_genes] = rng.choice([-1.0, 1.0], size=250) * 1.5
    y_sc = np.array([0] * (N // 2) + [1] * (N - N // 2))
    rng.shuffle(y_sc)
    t_sc = np.zeros(N)
    log_lib_sc = rng.normal(0.0, 0.35, size=N) + 0.0 * (y_sc - 0.5)
    eta_sc = (base_log[:, None] + log_lib_sc[None, :] + np.log(0.75)
              + w_bio[:, None] * (y_sc[None, :] - 0.5)
              + w_tis[:, None] * (t_sc[None, :] - 0.5) + 0.0)
    sc_counts = _nb_sample(np.exp(np.clip(eta_sc, -8, 8)), disp=0.65, rng=rng)
    sc_cp10k = np.log1p(sc_counts / np.maximum(sc_counts.sum(axis=0, keepdims=True), 1.0) * 1e4)
    y_bulk_true = np.array([0] * (M // 2) + [1] * (M - M // 2))
    rng.shuffle(y_bulk_true)
    t_bulk = np.zeros(M)
    log_lib_b = rng.normal(0.0, 0.18, size=M) + np.log(40.0)
    eta_b = (base_log[:, None] + plat_shift[:, None] + log_lib_b[None, :]
             + w_bio[:, None] * (y_bulk_true[None, :] - 0.5)
             + w_tis[:, None] * (t_bulk[None, :] - 0.5))
    b_counts = _nb_sample(np.exp(np.clip(eta_b, -8, 10)), disp=0.22, rng=rng)
    b_tpm = np.log2(b_counts / np.maximum(b_counts.sum(axis=0, keepdims=True), 1.0) * 1e6 + 1.0)
    y_bulk_obs = y_bulk_true.copy()
    flip_y = rng.random(M) < 0.15
    y_bulk_obs[flip_y] = 1 - y_bulk_obs[flip_y]
    sd = pd.DataFrame(sc_cp10k, index=genes, columns=[f"C{i:04d}" for i in range(N)])
    bd = pd.DataFrame(b_tpm, index=genes, columns=[f"B{j:03d}" for j in range(M)])
    return sd, bd, y_bulk_obs.astype(float), prior_net


def _run_real_batch(args_tuple):
    ds_name, exp_root, net_csv, bseed = args_tuple
    cur_net = pd.read_csv(net_csv)
    in_dir = Path(exp_root) / ds_name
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

    rng = np.random.default_rng(bseed)
    out = {("out", 500): [], ("pool", 500): [], ("out", 2000): [], ("pool", 2000): []}
    for rep, yp in enumerate([rng.permutation(yb) for _ in range(100)]):
        base = precompute_scphenoaudit_base(sd, bd, yp, cur_net)
        o5, p5 = _eval_maxt_both(base, B=500, seed=bseed * 100 + rep)
        o2k, p2k = _eval_maxt_both(base, B=2000, seed=bseed * 100 + rep)
        out[("out", 500)].append(o5)
        out[("pool", 500)].append(p5)
        out[("out", 2000)].append(o2k)
        out[("pool", 2000)].append(p2k)
    return ds_name, sd.shape[1], bd.shape[1], out


def _summarize(ds_label: str, n_cells: int, m_bulk: int, n_draws: int, res_dict: dict) -> list[dict]:
    rows = []
    for (st_mode, b_val), pcts in res_dict.items():
        arr = np.asarray(pcts)
        nz = int((arr > 0).sum())
        lo, hi = _wilson_ci_pct(nz, n_draws)
        p_f = nz / float(n_draws)
        rows.append(dict(
            dataset=ds_label, N_cells=n_cells, M_bulk=m_bulk, n_draws=n_draws, B_inner=b_val,
            studentization="OutOfSample_B" if st_mode == "out" else "Pooled_Bplus1",
            n_nonzero=nz, empirical_fwer_pct=round(100.0 * p_f, 2),
            fwer_mc_se_pct=round(100.0 * np.sqrt(p_f * (1.0 - p_f) / n_draws), 2),
            ci95_lo=lo, ci95_hi=hi,
            mean_pct_called=round(float(arr.mean()), 3), max_pct_called=round(float(arr.max()), 2),
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-root", type=Path, default=Path("data/exported_benchmarks"))
    ap.add_argument("--net-csv", type=Path, default=ROOT / "data" / "human_regulon_network.csv")
    ap.add_argument("--out-csv", type=Path, default=Path("results/maxt_calibration_check.csv"))
    ap.add_argument("--datasets", nargs="*", default=["GSE115978_Full_Lineage", "GSE115978_CohortState", "GSE149383_NSCLC_Erlotinib"])
    ap.add_argument("--synthetic-only", action="store_true", help="Run only the self-contained 200-draw synthetic null check")
    args = ap.parse_args()
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    cur_net = pd.read_csv(args.net_csv)
    rows = []

    sd0, bd0, yb0, prior_net = make_synthetic_null_cohort(cur_net)
    rng = np.random.default_rng(202601)
    syn_res = {("out", 200): [], ("pool", 200): [], ("out", 2000): [], ("pool", 2000): []}
    for k in range(200):
        yp = rng.permutation(yb0)
        base = precompute_scphenoaudit_base(sd0, bd0, yp, prior_net)
        o2, p2 = _eval_maxt_both(base, B=200, seed=3000 + k)
        o2k, p2k = _eval_maxt_both(base, B=2000, seed=3000 + k)
        syn_res[("out", 200)].append(o2)
        syn_res[("pool", 200)].append(p2)
        syn_res[("out", 2000)].append(o2k)
        syn_res[("pool", 2000)].append(p2k)
    rows.extend(_summarize("Synthetic_EqualL2_Null", sd0.shape[1], bd0.shape[1], 200, syn_res))

    if not args.synthetic_only and args.datasets:
        tasks = [(ds, str(args.exp_root), str(args.net_csv), 101 + 100 * b) for ds in args.datasets for b in range(10)]
        agg = {ds: {("out", 500): [], ("pool", 500): [], ("out", 2000): [], ("pool", 2000): []} for ds in args.datasets}
        meta_nm = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, len(tasks))) as ex:
            for ds_name, n_c, m_b, out in ex.map(_run_real_batch, tasks):
                meta_nm[ds_name] = (n_c, m_b)
                for k, v in out.items():
                    agg[ds_name][k].extend(v)
        for ds in args.datasets:
            rows.extend(_summarize(ds, meta_nm[ds][0], meta_nm[ds][1], 1000, agg[ds]))

    df = pd.DataFrame(rows)
    df.to_csv(args.out_csv, index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
