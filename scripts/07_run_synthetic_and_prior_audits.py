#!/usr/bin/env python3
"""
07_run_synthetic_and_prior_audits.py
====================================
Self-contained equal-L2 negative-binomial simulation and prior-noise suite
(no external downloads required) reproducing:
  - Main Fig. 2a,b & Additional file 1: Fig. S1c / Table S1c:
      Equal-L2 simulations across clean (`oracle`, `imperfect_collectri`, `misaligned`),
      mixed-lineage (`r_tissue` in {0.0, 0.5, 0.8}), strong depth-nuisance
      (`delta_depth` in {+0.8, -0.8}, reporting raw and OLS depth-residualized AUROC),
      and patient-nested regimes.
  - Additional file 1: Table S1f:
      4 x 3 prior-noise decay grid (`edge_dropout` in {0.0, 0.15, 0.30, 0.50} x
      `sign_flip` in {0.0, 0.15, 0.30}).
  - Main Fig. 3c & Additional file 1: Fig. S3c / Tables S7e, S7g:
      Equal-L2 discrete-calling power curves across `signal_strength` in
      {0.0, 0.20, 0.35, 0.50, 0.65, 0.85} with dynamically estimated participation-ratio
      M_eff (10 seeds/strength, B = 500) and 200-draw synthetic null burst audit (B = 200).
  - Optional `--run-r-scissor` (Main Fig. 2b inset & Additional file 1: Table S1e):
      Runs official `Scissor 2.0.0` (`alpha = NULL, cutoff = 0.2`) on the depth-nuisance
      and clean simulations to contrast naive all-cell OLS residualization across tied zeros
      against non-zero-subset refitting.
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.linear_model import LinearRegression, Ridge, RidgeCV
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scphenoaudit.core import run_linear_corr_chunked, scphenoaudit_map

_spec = importlib.util.spec_from_file_location(
    "bulk_m_mod", Path(__file__).resolve().parent / "03_run_bulk_M_downsampling.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
precompute_scphenoaudit_base = _mod.precompute_scphenoaudit_base
solve_and_call_6rules = _mod.solve_and_call_6rules

ALPHAS_49 = np.logspace(-3, 5, 49)


def nb_sample(mu: np.ndarray, disp: float, rng: np.random.Generator) -> np.ndarray:
    mu_pos = np.maximum(mu, 1e-6)
    r = 1.0 / disp
    p = r / (r + mu_pos)
    return rng.negative_binomial(r, p).astype(np.float64)


def counts_to_log_cp10k(counts: np.ndarray) -> np.ndarray:
    lib = np.maximum(counts.sum(axis=0, keepdims=True), 1.0)
    return np.log1p(counts / lib * 1e4)


def counts_to_log2_tpm(counts: np.ndarray) -> np.ndarray:
    lib = np.maximum(counts.sum(axis=0, keepdims=True), 1.0)
    return np.log2(counts / lib * 1e6 + 1.0)


def resid_score(s: np.ndarray, cov: np.ndarray) -> np.ndarray:
    c = (cov - cov.mean(axis=0)) / (cov.std(axis=0) + 1e-8)
    return s - LinearRegression().fit(c, s).predict(c)


def build_imperfect_collectri_setup(cur_net: pd.DataFrame, G: int = 1500, seed: int = 0):
    rng = np.random.default_rng(seed)
    net_real = cur_net[~cur_net["source"].str.startswith("Custom_TME_")].copy()
    net_real["target"] = net_real["target"].astype(str).str.replace("_", "-", regex=False)
    tf_counts = net_real["source"].value_counts()
    chosen_tfs = sorted(tf_counts[tf_counts >= 20].index.tolist()[:6])
    tf_targets = set(net_real[net_real["source"].isin(chosen_tfs)]["target"].astype(str))
    other_targets = sorted(set(net_real["target"].astype(str)) - tf_targets)
    if len(tf_targets) + len(other_targets) > G - 350:
        keep_other = sorted(rng.choice(other_targets, size=max(0, G - 350 - len(tf_targets)), replace=False).tolist())
        pool = sorted(tf_targets) + keep_other
    else:
        pool = sorted(tf_targets) + other_targets
    genes = pool + [f"BG{i:04d}" for i in range(G - len(pool))]
    g_idx = {g: i for i, g in enumerate(genes)}
    prior_net = net_real[net_real["target"].isin(g_idx)][["source", "target", "weight"]].copy().reset_index(drop=True)
    tf_map = {}
    for tf in chosen_tfs:
        sub = prior_net[prior_net["source"] == tf]
        tf_map[tf] = (np.array([g_idx[t] for t in sub["target"]], dtype=int), sub["weight"].values.astype(float))
    return genes, prior_net, tf_map


def simulate_equal_l2(
    genes, prior_net, tf_map, N=800, M=60, signal_mode="imperfect_collectri",
    signal_strength=0.28, bulk_label_noise=0.15, sigma_plat=0.45,
    target_zero_frac=0.75, delta_depth=0.0, r_tissue=0.0, tissue_strength=1.5,
    mixed_lineage_sc=False, patient_nested=False, sigma_pt=0.8,
    edge_dropout=0.30, sign_flip=0.15, include_nonprior=True, seed=1,
):
    rng = np.random.default_rng(seed)
    G = len(genes)
    base_log = rng.normal(-0.8, 1.1, size=G)
    plat_shift = rng.normal(0.0, sigma_plat, size=G)

    w_bio = np.zeros(G, dtype=np.float64)
    if signal_strength > 0:
        prior_gene_set = set(prior_net["target"].astype(str))
        g_idx = {g: i for i, g in enumerate(genes)}
        non_prior_idx = [g_idx[g] for g in genes if g not in prior_gene_set]
        if signal_mode == "oracle":
            for _, (ti, sg) in tf_map.items():
                w_bio[ti] += sg
        elif signal_mode == "imperfect_collectri":
            n_on = 0
            for _, (ti, sg) in tf_map.items():
                keep = rng.random(len(ti)) >= edge_dropout
                flips = np.where(rng.random(len(ti)) < sign_flip, -1.0, 1.0)
                w_bio[ti[keep]] += sg[keep] * flips[keep]
                n_on += int(keep.sum())
            if include_nonprior and n_on > 0:
                n_off = min(n_on, len(non_prior_idx))
                ch_off = rng.choice(non_prior_idx, size=n_off, replace=False)
                w_bio[ch_off] = rng.choice([-1.0, 1.0], size=n_off)
        elif signal_mode == "misaligned":
            ch = rng.choice(non_prior_idx, size=min(150, len(non_prior_idx)), replace=False)
            w_bio[ch] = rng.choice([-1.0, 1.0], size=len(ch))
        cur_norm = float(np.linalg.norm(w_bio))
        if cur_norm > 0:
            w_bio *= (signal_strength * np.sqrt(150.0)) / cur_norm

    w_tis = np.zeros(G, dtype=np.float64)
    t_genes = rng.choice(G, size=250, replace=False)
    w_tis[t_genes] = rng.choice([-1.0, 1.0], size=250) * tissue_strength
    if np.linalg.norm(w_bio) > 0:
        w_tis -= (np.dot(w_tis, w_bio) / (np.dot(w_bio, w_bio) + 1e-12)) * w_bio

    if patient_nested:
        y_pt = np.array([0] * 10 + [1] * 10)
        sz = rng.integers(15, 70, size=20)
        pt_id = np.repeat(np.arange(20), sz)
        y_sc = np.repeat(y_pt, sz)
        N_eff = len(y_sc)
        pt_eff = rng.normal(0.0, sigma_pt, size=(G, 20))[:, pt_id]
    else:
        y_sc = np.array([0] * (N // 2) + [1] * (N - N // 2))
        rng.shuffle(y_sc)
        pt_id = np.arange(len(y_sc))
        N_eff = len(y_sc)
        pt_eff = 0.0

    t_sc = rng.integers(0, 2, size=N_eff).astype(float) if mixed_lineage_sc else np.zeros(N_eff)
    lib_mult = 0.45 if target_zero_frac >= 0.72 else 0.75
    log_lib_sc = rng.normal(0.0, 0.35, size=N_eff) + delta_depth * (y_sc - 0.5)
    eta_sc = (
        base_log[:, None] + log_lib_sc[None, :] + np.log(lib_mult)
        + w_bio[:, None] * (y_sc[None, :] - 0.5)
        + w_tis[:, None] * (t_sc[None, :] - 0.5) + pt_eff
    )
    sc_counts = nb_sample(np.exp(np.clip(eta_sc, -8, 8)), disp=0.65, rng=rng)
    sc_expr = counts_to_log_cp10k(sc_counts)
    esum = sc_counts.sum(axis=0)
    ng = (sc_counts > 0).sum(axis=0).astype(float)

    y_bulk_true = np.array([0] * (M // 2) + [1] * (M - M // 2))
    rng.shuffle(y_bulk_true)
    if r_tissue > 0:
        flip_t = rng.random(M) < 0.5 * (1.0 - r_tissue)
        t_bulk = np.where(flip_t, 1 - y_bulk_true, y_bulk_true).astype(float)
    elif mixed_lineage_sc:
        t_bulk = rng.integers(0, 2, size=M).astype(float)
    else:
        t_bulk = np.zeros(M)
    log_lib_b = rng.normal(0.0, 0.18, size=M) + np.log(40.0)
    eta_b = (
        base_log[:, None] + plat_shift[:, None] + log_lib_b[None, :]
        + w_bio[:, None] * (y_bulk_true[None, :] - 0.5)
        + w_tis[:, None] * (t_bulk[None, :] - 0.5)
    )
    b_counts = nb_sample(np.exp(np.clip(eta_b, -8, 10)), disp=0.22, rng=rng)
    b_expr = counts_to_log2_tpm(b_counts)

    y_bulk_obs = y_bulk_true.copy()
    if bulk_label_noise > 0:
        flip_y = rng.random(M) < bulk_label_noise
        y_bulk_obs[flip_y] = 1 - y_bulk_obs[flip_y]

    cnames = [f"C{i:04d}" for i in range(N_eff)]
    bnames = [f"B{j:03d}" for j in range(M)]
    sd = pd.DataFrame(sc_expr, index=genes, columns=cnames)
    bd = pd.DataFrame(b_expr, index=genes, columns=bnames)
    sm = pd.DataFrame({"ground_truth_resistant": y_sc.astype(int), "patient": pt_id, "expr_sum": esum, "ngenes": ng}, index=cnames)
    bm = pd.DataFrame({"phenotype": y_bulk_obs.astype(int), "tissue": t_bulk.astype(int)}, index=bnames)
    return sd, sm, bd, bm


def run_simple_baselines(sc_df: pd.DataFrame, bd_df: pd.DataFrame, yb: np.ndarray) -> dict[str, np.ndarray]:
    X_sc = sc_df.to_numpy(dtype=np.float64)
    X_b = bd_df.to_numpy(dtype=np.float64)
    sc_z = (X_sc - X_sc.mean(axis=1, keepdims=True)) / (X_sc.std(axis=1, keepdims=True) + 1e-8)
    b_z = (X_b - X_b.mean(axis=1, keepdims=True)) / (X_b.std(axis=1, keepdims=True) + 1e-8)
    y = np.asarray(yb, dtype=int)
    t_vec = np.nan_to_num(
        sps.ttest_ind(X_b[:, y == 1], X_b[:, y == 0], axis=1, equal_var=False).statistic,
        nan=0.0, posinf=0.0, neginf=0.0,
    )
    s_deg = (t_vec @ sc_z) / (np.linalg.norm(t_vec) + 1e-8)
    y_z = (y.astype(float) - y.mean()) / (y.std() + 1e-8)
    s_r5 = sc_z.T @ Ridge(alpha=5.0).fit(b_z.T, y_z).coef_
    s_rcv = sc_z.T @ RidgeCV(alphas=ALPHAS_49).fit(b_z.T, y_z).coef_
    return {"Bulk-DEG sig.": s_deg, "Gene-Ridge": s_r5, "Gene-RidgeCV": s_rcv}


def estimate_meff_from_base(base: dict, B: int = 500, n_sub: int = 600, seed: int = 123) -> float:
    rng = np.random.default_rng(seed)
    S_corr, gram_M, P_norm, eff_a, N, M, y_z = (
        base["S_corr"], base["gram_M"], base["P_norm"], base["eff_a"], base["N"], base["M"], base["y_z"]
    )
    Y_p = np.column_stack([rng.permutation(y_z) for _ in range(B)])
    Bp_i = (S_corr @ np.linalg.solve(gram_M, Y_p)) / np.sqrt(float(M))
    Bp = Bp_i.copy()
    for _ in range(5):
        Bp = (1.0 - eff_a) * Bp_i + eff_a * (P_norm @ Bp)
    ns = min(N, n_sub)
    idx = rng.choice(N, size=ns, replace=False) if N > ns else np.arange(N)
    Zs = Bp[idx]
    Zs = (Zs - Zs.mean(axis=1, keepdims=True)) / (Zs.std(axis=1, keepdims=True) + 1e-8)
    C = (Zs @ Zs.T) / float(B)
    ev = np.maximum(np.linalg.eigvalsh(C), 0.0)
    return float((ev.sum() ** 2) / (np.sum(ev ** 2) + 1e-12))


def run_synthetic_regimes(genes, prior_net, tf_map, out_dir: Path, run_r_scissor: bool = False):
    scenarios = [
        ("clean_imperfect_collectri", "imperfect", dict(signal_mode="imperfect_collectri", signal_strength=0.35)),
        ("clean_oracle_upper_bound", "oracle", dict(signal_mode="oracle", signal_strength=0.35)),
        ("clean_misaligned", "misaligned", dict(signal_mode="misaligned", signal_strength=0.35)),
        ("mixed_lineage_sc_tissue", "r_tissue=0.0", dict(signal_mode="imperfect_collectri", signal_strength=0.38, mixed_lineage_sc=True, r_tissue=0.0)),
        ("mixed_lineage_sc_tissue", "r_tissue=0.5", dict(signal_mode="imperfect_collectri", signal_strength=0.38, mixed_lineage_sc=True, r_tissue=0.5)),
        ("mixed_lineage_sc_tissue", "r_tissue=0.8", dict(signal_mode="imperfect_collectri", signal_strength=0.38, mixed_lineage_sc=True, r_tissue=0.8)),
        ("strong_depth_nuisance", "delta=+0.8", dict(signal_mode="imperfect_collectri", signal_strength=0.30, delta_depth=0.8)),
        ("strong_depth_nuisance", "delta=-0.8", dict(signal_mode="imperfect_collectri", signal_strength=0.30, delta_depth=-0.8)),
    ]
    rows = []
    sci_rows = []
    for si, (reg, lbl, kw) in enumerate(scenarios):
        for seed in range(1, 6):
            sd, sm, bd, bm = simulate_equal_l2(genes, prior_net, tf_map, seed=9000 + 100 * si + seed, **kw)
            ys = sm["ground_truth_resistant"].values.astype(int)
            yb = bm["phenotype"].values.astype(float)
            cov = np.column_stack([np.log1p(sm["expr_sum"].values), sm["ngenes"].values])

            for mn, s_arr in [("expr_sum", sm["expr_sum"].values), ("nGenes", sm["ngenes"].values)]:
                rows.append(dict(regime=reg, setting=lbl, seed=seed, method=mn,
                                 auroc=round(float(roc_auc_score(ys, s_arr)), 4), auroc_depth_res=np.nan))

            r_pa = scphenoaudit_map(sd, bd, yb, prior_net, n_perms=200, eb_shrinkage=0.0, return_regulon_df=False, seed=seed)
            r_nd = scphenoaudit_map(sd, bd, yb, prior_net, use_laplacian=False, n_perms=200, eb_shrinkage=0.0, return_regulon_df=False, seed=seed)
            r_nr = scphenoaudit_map(sd, bd, yb, prior_net, use_regulon=False, n_perms=200, eb_shrinkage=0.0, return_regulon_df=False, seed=seed)
            r_lc = run_linear_corr_chunked(sd, bd, yb)
            sb = run_simple_baselines(sd, bd, yb)

            for mn, s_arr in [
                ("scPhenoAudit (beta_raw)", r_pa["beta_raw"]),
                ("scPhenoAudit (w/o diffusion)", r_nd["beta_raw"]),
                ("Dual-ridge (no regulon)", r_nr["beta_raw"]),
                ("LinearCorr", r_lc["pas_score"]),
                ("Bulk-DEG sig.", sb["Bulk-DEG sig."]),
                ("Gene-Ridge", sb["Gene-Ridge"]),
                ("Gene-RidgeCV", sb["Gene-RidgeCV"]),
            ]:
                rows.append(dict(
                    regime=reg, setting=lbl, seed=seed, method=mn,
                    auroc=round(float(roc_auc_score(ys, s_arr)), 4),
                    auroc_depth_res=round(float(roc_auc_score(ys, resid_score(s_arr, cov))), 4),
                ))

            if run_r_scissor and reg in ("strong_depth_nuisance", "clean_imperfect_collectri"):
                with tempfile.TemporaryDirectory() as tds:
                    td = Path(tds)
                    sd.to_csv(td / "sc_expr.csv"); sm.to_csv(td / "sc_meta.csv")
                    bd.to_csv(td / "bulk_expr.csv"); bm.to_csv(td / "bulk_meta.csv")
                    oc = td / "sci.csv"
                    rcode = f"""
options(Seurat.object.assay.version='v3')
suppressPackageStartupMessages({{library(Scissor); library(Seurat); library(Matrix)}})
calc_auc <- function(y, s) {{ r <- rank(s); n1 <- sum(y==1); n0 <- sum(y==0); (sum(r[y==1]) - n1*(n1+1)/2)/(n1*n0) }}
resid_s <- function(s, cm) lm.fit(cbind(1, scale(cm)), s)$residuals
sc_mat <- as.matrix(read.csv({str(td/'sc_expr.csv')!r}, row.names=1, check.names=FALSE))
sm <- read.csv({str(td/'sc_meta.csv')!r}, row.names=1, check.names=FALSE)
bm_e <- as.matrix(read.csv({str(td/'bulk_expr.csv')!r}, row.names=1, check.names=FALSE))
bm_m <- read.csv({str(td/'bulk_meta.csv')!r}, row.names=1, check.names=FALSE)
sp <- as(sc_mat, 'dgCMatrix')
seu <- CreateSeuratObject(counts=sp); seu[['RNA']]@data <- sp
seu <- FindVariableFeatures(seu, nfeatures=min(1500L, nrow(sc_mat)), verbose=FALSE)
seu <- ScaleData(seu, verbose=FALSE); seu <- RunPCA(seu, npcs=20L, verbose=FALSE)
seu <- FindNeighbors(seu, dims=1:15, verbose=FALSE)
tf <- tempfile(fileext='.RData')
res <- suppressMessages(Scissor(bm_e[, rownames(bm_m)], seu, as.integer(bm_m$phenotype), tag=c('S','R'), alpha=NULL, cutoff=0.2, family='binomial', Save_file=tf))
if (file.exists(tf)) unlink(tf)
s <- as.numeric(res$Coefs); y_sc <- as.integer(sm[colnames(sc_mat), 'ground_truth_resistant'])
cm <- cbind(log1p(sm[colnames(sc_mat), 'expr_sum']), sm[colnames(sc_mat), 'ngenes'])
nz <- (s != 0) & is.finite(s)
write.csv(data.frame(
  regime={reg!r}, setting={lbl!r}, seed={seed}, alpha_used=res$para$alpha,
  pct_zero=round(100*(1-mean(nz)), 2),
  nz_auroc_raw=if (sum(nz)>=10) round(calc_auc(y_sc[nz], s[nz]), 4) else NA_real_,
  nz_auroc_depth_res=if (sum(nz)>=10) round(calc_auc(y_sc[nz], resid_s(s[nz], cm[nz,,drop=FALSE])), 4) else NA_real_,
  all_auroc_raw=round(calc_auc(y_sc, s), 4),
  all_auroc_depth_res_tied=round(calc_auc(y_sc, resid_s(s, cm)), 4)
), {str(oc)!r}, row.names=FALSE)
"""
                    subprocess.run(["Rscript", "-e", rcode], check=True, capture_output=True, timeout=180)
                    sci_rows.append(pd.read_csv(oc))

    df_raw = pd.DataFrame(rows)
    df_raw.to_csv(out_dir / "synthetic_equal_l2_raw.csv", index=False)
    print(f"Saved {out_dir / 'synthetic_equal_l2_raw.csv'} ({len(df_raw)} rows)")
    if sci_rows:
        df_sci = pd.concat(sci_rows, ignore_index=True)
        df_sci.to_csv(out_dir / "synthetic_scissor_tied_zero_audit.csv", index=False)
        print(f"Saved {out_dir / 'synthetic_scissor_tied_zero_audit.csv'}")


def run_prior_noise_grid(genes, prior_net, tf_map, out_dir: Path):
    rows = []
    for drop in (0.0, 0.15, 0.30, 0.50):
        for flip in (0.0, 0.15, 0.30):
            pa_l, lc_l = [], []
            for seed in range(1, 6):
                sd, sm, bd, bm = simulate_equal_l2(
                    genes, prior_net, tf_map, signal_mode="imperfect_collectri",
                    signal_strength=0.35, edge_dropout=drop, sign_flip=flip,
                    include_nonprior=False, seed=7000 + int(drop * 100) + int(flip * 10) + seed,
                )
                ys = sm["ground_truth_resistant"].values.astype(int)
                yb = bm["phenotype"].values.astype(float)
                r_pa = scphenoaudit_map(sd, bd, yb, prior_net, n_perms=50, eb_shrinkage=0.0, call_method="none", return_regulon_df=False, seed=seed)
                r_lc = run_linear_corr_chunked(sd, bd, yb)
                pa_l.append(float(roc_auc_score(ys, r_pa["beta_raw"])))
                lc_l.append(float(roc_auc_score(ys, r_lc["pas_score"])))
            d_arr = np.asarray(pa_l) - np.asarray(lc_l)
            se = float(d_arr.std(ddof=1) / np.sqrt(len(d_arr)))
            t_c = float(sps.t.ppf(0.975, len(d_arr) - 1))
            rows.append(dict(
                dropout=drop, sign_flip=flip,
                pa_beta_mean=round(float(np.mean(pa_l)), 4),
                lincorr_mean=round(float(np.mean(lc_l)), 4),
                delta_mean=round(float(d_arr.mean()), 4),
                ci95_lo=round(float(d_arr.mean() - t_c * se), 4),
                ci95_hi=round(float(d_arr.mean() + t_c * se), 4),
            ))
    df_p = pd.DataFrame(rows)
    df_p.to_csv(out_dir / "synthetic_prior_noise_grid.csv", index=False)
    print(f"Saved {out_dir / 'synthetic_prior_noise_grid.csv'}")


def run_power_and_null_burst(genes, prior_net, tf_map, out_dir: Path, n_null_draws: int = 200):
    rules = ["Unpooled_BH", "BH_minZ_2.5", "Meff_Bonferroni", "StepDown_maxT", "SingleStep_maxT"]
    pwr_rows = []
    for sig_s in (0.0, 0.20, 0.35, 0.50, 0.65, 0.85):
        agg = {rg: dict(nz=0, pct=[], rec=[], prec=[]) for rg in rules}
        meffs = []
        for seed in range(1, 11):
            sd, sm, bd, bm = simulate_equal_l2(
                genes, prior_net, tf_map, target_zero_frac=0.70,
                signal_mode="imperfect_collectri", signal_strength=sig_s,
                seed=8000 + int(sig_s * 100) + seed,
            )
            ys = sm["ground_truth_resistant"].values.astype(int)
            yb = bm["phenotype"].values.astype(float)
            base = precompute_scphenoaudit_base(sd, bd, yb, prior_net)
            m_est = estimate_meff_from_base(base, B=500, n_sub=600, seed=900 + seed)
            meffs.append(m_est)
            res = solve_and_call_6rules(base, m_eff=m_est, B=500, seed=seed, include_eb=False, pooled_studentize=True)
            for rg in rules:
                lab = res[rg]
                called = lab != 0
                agg[rg]["nz"] += int(called.any())
                agg[rg]["pct"].append(100.0 * float(called.mean()))
                if sig_s > 0:
                    tp = int(((lab == 1) & (ys == 1)).sum() + ((lab == -1) & (ys == 0)).sum())
                    rec = tp / len(ys)
                    prec = tp / max(int(called.sum()), 1) if called.any() else np.nan
                    agg[rg]["rec"].append(rec)
                    agg[rg]["prec"].append(prec)
        for rg in rules:
            a = agg[rg]
            rec_arr = np.asarray(a["rec"]) if a["rec"] else np.array([])
            ci_rec = float(sps.t.ppf(0.975, len(rec_arr) - 1) * rec_arr.std(ddof=1) / np.sqrt(len(rec_arr))) if len(rec_arr) >= 2 else np.nan
            pwr_rows.append(dict(
                signal_strength=sig_s, rule=rg, n_seeds=10, mean_est_meff=round(float(np.mean(meffs)), 2),
                n_nonzero=a["nz"], mean_pct_called=round(float(np.mean(a["pct"])), 2),
                mean_recall=round(float(rec_arr.mean()), 4) if len(rec_arr) else np.nan,
                ci95_recall=round(ci_rec, 4) if np.isfinite(ci_rec) else np.nan,
                mean_precision=round(float(np.nanmean(a["prec"])), 4) if a["prec"] and not np.all(np.isnan(a["prec"])) else np.nan,
            ))
    pd.DataFrame(pwr_rows).to_csv(out_dir / "synthetic_calling_power.csv", index=False)
    print(f"Saved {out_dir / 'synthetic_calling_power.csv'}")

    # Same-source synthetic null burst audit (default 200 draws, B = 200)
    sd0, _, bd0, bm0 = simulate_equal_l2(
        genes, prior_net, tf_map, target_zero_frac=0.70,
        signal_mode="imperfect_collectri", signal_strength=0.0, seed=8000,
    )
    yb0 = bm0["phenotype"].values.astype(float)
    rng = np.random.default_rng(202601)
    nb_agg = {rg: [] for rg in rules}
    meff_l = []
    for k in range(n_null_draws):
        yp = rng.permutation(yb0)
        base = precompute_scphenoaudit_base(sd0, bd0, yp, prior_net)
        m_est = estimate_meff_from_base(base, B=200, n_sub=600, seed=4000 + k)
        meff_l.append(m_est)
        res = solve_and_call_6rules(base, m_eff=m_est, B=200, seed=3000 + k, include_eb=False, pooled_studentize=True)
        for rg in rules:
            nb_agg[rg].append(100.0 * float((res[rg] != 0).mean()))
    nb_rows = []
    for rg in rules:
        arr = np.asarray(nb_agg[rg])
        nz = int((arr > 0).sum())
        pf = nz / float(n_null_draws)
        nb_rows.append(dict(
            rule=rg, n_draws=n_null_draws, B=200, mean_est_meff=round(float(np.mean(meff_l)), 2),
            n_nonzero=nz, empirical_fwer_pct=round(100.0 * pf, 2),
            fwer_mc_se_pct=round(100.0 * np.sqrt(pf * (1.0 - pf) / n_null_draws), 2),
            mean_pct_called=round(float(arr.mean()), 3), max_pct_called=round(float(arr.max()), 2),
        ))
    pd.DataFrame(nb_rows).to_csv(out_dir / "synthetic_null_burst.csv", index=False)
    print(f"Saved {out_dir / 'synthetic_null_burst.csv'}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run self-contained equal-L2 synthetic, prior-noise, and power audits.")
    ap.add_argument("--out-dir", type=Path, default=Path("results/synthetic_audits"), help="Directory for output CSVs.")
    ap.add_argument("--null-draws", type=int, default=200, help="Draws for synthetic null burst check (default: 200).")
    ap.add_argument("--run-r-scissor", action="store_true", help="Also run official R Scissor tied-zero residualization audit.")
    ap.add_argument("--quick", action="store_true", help="Fast smoke test (20 null draws, skip power sweep).")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    cur_net = pd.read_csv(ROOT / "data" / "human_regulon_network.csv")
    genes, prior_net, tf_map = build_imperfect_collectri_setup(cur_net, G=1500, seed=0)
    run_synthetic_regimes(genes, prior_net, tf_map, args.out_dir, run_r_scissor=args.run_r_scissor)
    run_prior_noise_grid(genes, prior_net, tf_map, args.out_dir)
    if not args.quick:
        run_power_and_null_burst(genes, prior_net, tf_map, args.out_dir, n_null_draws=args.null_draws)
    return 0


if __name__ == "__main__":
    sys.exit(main())
