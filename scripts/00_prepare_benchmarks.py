#!/usr/bin/env python3
"""
00_prepare_benchmarks.py
========================
End-to-end preprocessing pipeline converting raw public data files (listed with
full 64-character SHA256 digests in Additional file 1: Table S2) into standardized
single-cell and bulk benchmark directories under `data/exported_benchmarks/<dataset>/`:
  - `sc_expr.csv`: Top-2,500 intersecting HVG matrix (genes x cells, CP10K + log2(x + 1))
  - `sc_meta.csv`: Cell metadata including binary `ground_truth_resistant` (0 / 1)
  - `bulk_expr.csv`: Gene-aligned bulk expression matrix (genes x samples, log2 scale)
  - `bulk_meta.csv`: Bulk sample metadata including binary `phenotype` (0 / 1)

Key preprocessing invariants enforced on every single-cell matrix:
  1. Replace sparse/dense NaNs with 0.0 (`eliminate_zeros()` on sparse matrices).
  2. Apply `CP10K + log2(x + 1)` whenever `max > 30.0` (`log2(TPM + 1)` for GSE120575 TPM).
  3. Assert post-condition: all entries finite and `max <= 30.0`.
  4. Select top 2,500 intersecting highly variable genes (`nnz >= max(5, 1% of cells)`,
     `variance > 1e-6`).
  5. Build pan-solid bulk drug references by pairing DepMap 24Q4 `OmicsExprTPMLogp1.csv`
     with Sanger GDSC1/GDSC2 v8.5 `LN_IC50` lower- vs upper-tertile extremes (<=33rd vs
     >=67th percentile, preferring GDSC2 on overlap).

Note: Third-party GDSC fitted dose-response files (`gdsc1_fitted.csv`, `gdsc2_fitted.csv`)
must be downloaded directly from https://www.cancerrxgene.org/downloads/bulk_download
in accordance with Sanger terms. Pass `--download-open` to download the open GEO and
Figshare assets into `--raw-dir` automatically.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

OPEN_DOWNLOADS = {
    "DepMap_24Q4_Model.csv": "https://ndownloader.figshare.com/files/51065297",
    "DepMap_24Q4_OmicsExprTPMLogp1.csv": "https://ndownloader.figshare.com/files/51065489",
    "GSE115978_counts.csv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE115nnn/GSE115978/suppl/GSE115978_counts.csv.gz",
    "GSE115978_cell.annotations.csv.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE115nnn/GSE115978/suppl/GSE115978_cell.annotations.csv.gz",
    "GSE120575_TPM.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE120nnn/GSE120575/suppl/GSE120575_Sade_Feldman_melanoma_single_cells_TPM_GEO.txt.gz",
    "GSE120575_patient_ID.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE120nnn/GSE120575/suppl/GSE120575_patient_ID_single_cells.txt.gz",
    "GSE120575_series_matrix.txt.gz": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE120nnn/GSE120575/matrix/GSE120575_series_matrix.txt.gz",
    "Raw_GSE117872_HN120.h5ad": "https://ndownloader.figshare.com/files/50903046",
    "Raw_GSE117872_HN137.h5ad": "https://ndownloader.figshare.com/files/50903049",
    "Raw_GSE140440.h5ad": "https://ndownloader.figshare.com/files/50903052",
    "Raw_GSE149383.h5ad": "https://ndownloader.figshare.com/files/50903070",
    "Raw_GSE108383_A375.h5ad": "https://ndownloader.figshare.com/files/50903031",
    "Raw_GSE108383_X451.h5ad": "https://ndownloader.figshare.com/files/50903040",
    "label_GSE117872_HN120.xlsx": "https://ndownloader.figshare.com/files/50908917",
    "label_GSE117872_HN137.xlsx": "https://ndownloader.figshare.com/files/50908920",
    "label_GSE140440.xlsx": "https://ndownloader.figshare.com/files/50908911",
    "label_GSE149383.xlsx": "https://ndownloader.figshare.com/files/50908872",
    "label_GSE108383_A375.xlsx": "https://ndownloader.figshare.com/files/50908887",
    "label_GSE108383_X451.xlsx": "https://ndownloader.figshare.com/files/50908908",
}

DRUG_BENCHMARK_SPECS = [
    ("GSE149383_NSCLC_Erlotinib", "Raw_GSE149383.h5ad", "label_GSE149383.xlsx", ["ERLOTINIB"]),
    ("GSE140440_PRAD_Docetaxel", "Raw_GSE140440.h5ad", "label_GSE140440.xlsx", ["DOCETAXEL"]),
    ("GSE117872_HN120_Cisplatin", "Raw_GSE117872_HN120.h5ad", "label_GSE117872_HN120.xlsx", ["CISPLATIN"]),
    ("GSE117872_HN137_Cisplatin", "Raw_GSE117872_HN137.h5ad", "label_GSE117872_HN137.xlsx", ["CISPLATIN"]),
    ("GSE108383_A375_PLX4720", "Raw_GSE108383_A375.h5ad", "label_GSE108383_A375.xlsx", ["PLX-4720", "PLX4720", "VEMURAFENIB"]),
    ("GSE108383_451Lu_PLX4720", "Raw_GSE108383_X451.h5ad", "label_GSE108383_X451.xlsx", ["PLX-4720", "PLX4720", "VEMURAFENIB"]),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_open_assets(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, url in OPEN_DOWNLOADS.items():
        dst = raw_dir / name
        if dst.exists() and dst.stat().st_size > 1024:
            print(f"  [cached] {name} ({dst.stat().st_size / 1e6:.2f} MB, sha256={sha256_file(dst)[:12]}...)")
            continue
        tmp = raw_dir / f".{name}.part"
        print(f"  [downloading] {name} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "scPhenoAudit-reproducibility/1.0.2"})
        with urllib.request.urlopen(req, timeout=240) as resp, open(tmp, "wb") as out:
            while True:
                buf = resp.read(1 << 20)
                if not buf:
                    break
                out.write(buf)
        tmp.replace(dst)
        print(f"  [saved] {name} ({dst.stat().st_size / 1e6:.2f} MB, sha256={sha256_file(dst)[:12]}...)")


def select_hvgs(
    X_csr: sparse.csr_matrix,
    sc_genes: list[str],
    b_expr: pd.DataFrame,
    max_genes: int = 2500,
) -> tuple[sparse.csr_matrix, list[str], pd.DataFrame]:
    common = [g for g in sc_genes if g in b_expr.index]
    g2i = {g: i for i, g in enumerate(sc_genes)}
    sub = X_csr[[g2i[g] for g in common], :]
    n_cells = float(sub.shape[1])
    mu = np.asarray(sub.mean(axis=1)).ravel()
    sq = np.asarray(sub.power(2).mean(axis=1)).ravel()
    var = np.maximum(sq - mu ** 2, 0.0)
    nnz = np.diff(sub.indptr)
    ok = (nnz >= max(5, int(0.01 * n_cells))) & (var > 1e-6)
    ok_i = np.where(ok)[0]
    top = ok_i[np.argsort(var[ok_i])[::-1][:max_genes]] if len(ok_i) > max_genes else ok_i
    sel_g = [common[i] for i in top]
    return sub[top, :], sel_g, b_expr.loc[sel_g]


def export_benchmark_csvs(
    out_root: Path,
    bname: str,
    X_csr: sparse.csr_matrix,
    sc_genes: list[str],
    sc_meta: pd.DataFrame,
    b_expr: pd.DataFrame,
    b_meta: pd.DataFrame,
    max_genes: int = 2500,
) -> None:
    sel_csr, sel_g, b_sel = select_hvgs(X_csr, sc_genes, b_expr, max_genes=max_genes)
    arr = sel_csr.toarray().astype(np.float64)
    assert np.isfinite(arr).all() and float(arr.max()) <= 30.0, (
        f"Post-condition failed for {bname}: finite={np.isfinite(arr).all()}, max={arr.max():.3f}"
    )
    odir = out_root / bname
    odir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(arr, index=sel_g, columns=sc_meta.index.astype(str)).to_csv(odir / "sc_expr.csv")
    sc_meta.to_csv(odir / "sc_meta.csv")
    b_sel.loc[:, b_meta.index.astype(str)].to_csv(odir / "bulk_expr.csv")
    b_meta.to_csv(odir / "bulk_meta.csv")
    y_sc = sc_meta["ground_truth_resistant"].values.astype(int)
    y_b = b_meta["phenotype"].values.astype(int)
    print(
        f"  [exported] {bname:28s} | G={len(sel_g):4d}, N={arr.shape[1]:5d} "
        f"({int((y_sc==1).sum())} pos / {int((y_sc==0).sum())} neg) | "
        f"M={b_meta.shape[0]:3d} ({int((y_b==1).sum())} pos / {int((y_b==0).sum())} neg)"
    )


def load_depmap_and_gdsc(raw_dir: Path):
    model = pd.read_csv(raw_dir / "DepMap_24Q4_Model.csv")
    expr = pd.read_csv(raw_dir / "DepMap_24Q4_OmicsExprTPMLogp1.csv", index_col=0)
    expr.columns = [c.split(" ")[0].strip().upper() for c in expr.columns]
    expr = expr.loc[:, ~expr.columns.duplicated()]

    def norm_cl(x: str) -> str:
        return re.sub(r"[^A-Z0-9]", "", str(x).upper())

    name_to_mid: dict[str, str] = {}
    for _, row in model.iterrows():
        mid = str(row["ModelID"])
        if mid not in expr.index:
            continue
        for col in ("StrippedCellLineName", "CellLineName", "CCLEName"):
            if col in model.columns and pd.notna(row[col]):
                k = norm_cl(row[col])
                if k and k not in name_to_mid:
                    name_to_mid[k] = mid
                if col == "CCLEName":
                    k2 = norm_cl(str(row[col]).split("_")[0])
                    if k2 and k2 not in name_to_mid:
                        name_to_mid[k2] = mid

    gdsc2 = pd.read_csv(raw_dir / "gdsc2_fitted.csv")
    gdsc1 = pd.read_csv(raw_dir / "gdsc1_fitted.csv")
    gdsc = pd.concat([gdsc2.assign(_src="GDSC2"), gdsc1.assign(_src="GDSC1")], ignore_index=True)
    drug_col = "DRUG_NAME" if "DRUG_NAME" in gdsc.columns else [c for c in gdsc.columns if "drug" in c.lower() and "name" in c.lower()][0]
    cl_col = "CELL_LINE_NAME" if "CELL_LINE_NAME" in gdsc.columns else [c for c in gdsc.columns if "cell" in c.lower() and "name" in c.lower()][0]
    ic_col = "LN_IC50" if "LN_IC50" in gdsc.columns else [c for c in gdsc.columns if "ic50" in c.lower()][0]
    gdsc["_drug_u"] = gdsc[drug_col].astype(str).str.strip().str.upper()
    gdsc["_cl_k"] = gdsc[cl_col].map(norm_cl)
    gdsc["ModelID"] = gdsc["_cl_k"].map(name_to_mid)
    gdsc = gdsc[gdsc["ModelID"].notna() & gdsc[ic_col].notna()].copy()
    lin_map = model.set_index("ModelID")["OncotreeLineage"].fillna("Unknown").astype(str).to_dict()
    return expr, lin_map, gdsc, ic_col


def make_bulk_drug_cohort(
    expr_dp: pd.DataFrame,
    lin_map: dict[str, str],
    gdsc: pd.DataFrame,
    ic_col: str,
    drug_aliases: list[str],
    quant_low: float = 0.33,
    quant_high: float = 0.67,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sub = gdsc[gdsc["_drug_u"].isin([d.upper() for d in drug_aliases])].copy()
    sub["_prio"] = (sub["_src"] == "GDSC2").astype(int)
    sub = sub.sort_values("_prio", ascending=False).drop_duplicates(subset=["ModelID"], keep="first")
    lo = float(sub[ic_col].quantile(quant_low))
    hi = float(sub[ic_col].quantile(quant_high))
    sub_ext = sub[(sub[ic_col] <= lo) | (sub[ic_col] >= hi)].copy()
    sub_ext["phenotype"] = (sub_ext[ic_col] >= hi).astype(int)
    sub_ext = sub_ext.set_index("ModelID")
    keep = [m for m in sub_ext.index if m in expr_dp.index]
    sub_ext = sub_ext.loc[keep]
    b_expr = expr_dp.loc[keep].T
    b_meta = pd.DataFrame(
        {
            "phenotype": sub_ext["phenotype"].astype(int),
            "LN_IC50": sub_ext[ic_col].astype(float),
            "drug_src": sub_ext["_src"].astype(str),
            "lineage": [lin_map.get(m, "Unknown") for m in keep],
        },
        index=keep,
    )
    return b_expr, b_meta


def prepare_primary6_drug_benchmarks(raw_dir: Path, out_root: Path, max_genes: int = 2500) -> None:
    import anndata as ad

    req = ["DepMap_24Q4_Model.csv", "DepMap_24Q4_OmicsExprTPMLogp1.csv", "gdsc1_fitted.csv", "gdsc2_fitted.csv"]
    missing = [f for f in req if not (raw_dir / f).exists()]
    if missing:
        print(f"  [skip Primary-6] Missing files in {raw_dir}: {missing}")
        return
    expr_dp, lin_map, gdsc, ic_col = load_depmap_and_gdsc(raw_dir)
    for bname, h5_name, lbl_name, aliases in DRUG_BENCHMARK_SPECS:
        if not ((raw_dir / h5_name).exists() and (raw_dir / lbl_name).exists()):
            print(f"  [skip {bname}] Missing {h5_name} or {lbl_name}")
            continue
        b_expr, b_meta = make_bulk_drug_cohort(expr_dp, lin_map, gdsc, ic_col, aliases)
        adata = ad.read_h5ad(raw_dir / h5_name)
        lbl = pd.read_excel(raw_dir / lbl_name)
        y_col = next(
            (c for c in lbl.columns if any(k in str(c).lower() for k in ("label", "resist", "sens", "resp", "status", "class"))),
            lbl.columns[-1],
        )
        if len(lbl) == adata.n_obs:
            y_raw = lbl[y_col].values
            cell_names = adata.obs_names.astype(str).tolist()
        else:
            lbl_idx = lbl.set_index(lbl.columns[0])
            common = [c for c in adata.obs_names.astype(str) if c in set(lbl_idx.index.astype(str))]
            adata = adata[common].copy()
            y_raw = lbl_idx.loc[common, y_col].values
            cell_names = common

        y_s = pd.Series(y_raw, index=cell_names)
        if pd.api.types.is_numeric_dtype(y_s):
            y_bin = y_s.astype(int)
        else:
            y_low = y_s.astype(str).str.strip().str.lower()
            y_bin = pd.Series(np.nan, index=cell_names)
            y_bin[y_low.isin(["1", "resistant", "r", "non-responder", "nr", "persister", "tolerant"])] = 1
            y_bin[y_low.isin(["0", "sensitive", "s", "responder", "parental", "naive", "untreated"])] = 0
        valid = y_bin.notna().values
        adata = adata[valid].copy()
        y_bin = y_bin.iloc[valid].astype(int)

        X = adata.X
        X_gc = X.T.tocsr().astype(np.float32) if sparse.issparse(X) else sparse.csr_matrix(np.asarray(X, dtype=np.float32).T)
        if X_gc.data.size > 0:
            X_gc.data = np.nan_to_num(X_gc.data, nan=0.0).astype(np.float32)
            X_gc.eliminate_zeros()
        if X_gc.data.size > 0 and float(np.nanmax(X_gc.data)) > 30.0:
            col_sums = np.maximum(np.asarray(X_gc.sum(axis=0)).ravel(), 1.0)
            X_gc = X_gc @ sparse.diags((1e4 / col_sums).astype(np.float32))
            X_gc.data = np.log2(X_gc.data + 1.0).astype(np.float32)
        assert X_gc.data.size == 0 or (np.isfinite(X_gc.data).all() and float(X_gc.data.max()) <= 30.0)

        g_upper = [str(g).upper() for g in adata.var_names]
        nnz_per_gene = np.diff(X_gc.indptr)
        seen_g: set[str] = set()
        keep_g = []
        for i, g in enumerate(g_upper):
            if g not in seen_g and nnz_per_gene[i] >= 5:
                seen_g.add(g)
                keep_g.append(i)
        X_gc = X_gc[keep_g, :]
        genes = [g_upper[i] for i in keep_g]
        sc_meta = pd.DataFrame({"ground_truth_resistant": y_bin.values}, index=adata.obs_names.astype(str))
        export_benchmark_csvs(out_root, bname, X_gc, genes, sc_meta, b_expr, b_meta, max_genes=max_genes)


def prepare_gide_paired_cohorts(raw_dir: Path, out_root: Path, max_genes: int = 2500) -> None:
    gide_e_p = raw_dir / "PRJEB23709_Gide_Melanoma_expr.csv"
    gide_c_p = raw_dir / "PRJEB23709_Gide_Melanoma_clinical.csv"
    if not (gide_e_p.exists() and gide_c_p.exists()):
        print(f"  [skip Gide-paired cohorts] Missing PRJEB23709_Gide_Melanoma_{{expr,clinical}}.csv in {raw_dir}")
        return
    b_expr = pd.read_csv(gide_e_p, index_col=0)
    b_clin = pd.read_csv(gide_c_p, index_col=0)
    b_clin = b_clin[b_clin["ICB_non_responder"].notna()].copy()
    b_expr.columns = b_expr.columns.astype(str)
    b_clin.index = b_clin.index.astype(str)
    b_expr = b_expr[b_clin.index]
    b_meta = pd.DataFrame({"phenotype": b_clin["ICB_non_responder"].astype(int)}, index=b_clin.index)

    # GSE115978 CohortState (malignant cells: post-treatment vs treatment-naive)
    ann_p = raw_dir / "GSE115978_cell.annotations.csv.gz"
    cnt_p = raw_dir / "GSE115978_counts.csv.gz"
    if ann_p.exists() and cnt_p.exists():
        annot = pd.read_csv(ann_p)
        counts = pd.read_csv(cnt_p, index_col=0)
        mal = annot[(annot["cell.types"] == "Mal") & (annot["treatment.group"].isin(["post.treatment", "treatment.naive"]))].copy()
        mal = mal.set_index("cells")
        mal["ground_truth_resistant"] = (mal["treatment.group"] == "post.treatment").astype(int)
        common = [c for c in mal.index if c in counts.columns]
        mal = mal.loc[common].copy()
        X = np.nan_to_num(counts[common].values.astype(np.float32), nan=0.0)
        if X.size > 0 and float(np.nanmax(X)) > 30.0:
            lib = np.maximum(X.sum(axis=0, keepdims=True), 1.0)
            X = np.log2(X / lib * 1e4 + 1.0).astype(np.float32)
        assert np.isfinite(X).all() and float(X.max()) <= 30.0
        g_upper = [str(g).upper() for g in counts.index]
        seen: set[str] = set()
        keep_i = [i for i, g in enumerate(g_upper) if not (g in seen or seen.add(g)) and X[i].sum() > 0]
        export_benchmark_csvs(
            out_root, "GSE115978_CohortState",
            sparse.csr_matrix(X[keep_i]), [g_upper[i] for i in keep_i], mal, b_expr, b_meta, max_genes=max_genes,
        )

    # GSE120575 Sade-Feldman CD45+ melanoma ICB cohort
    tpm_p = raw_dir / "GSE120575_TPM.txt.gz"
    sm_p = raw_dir / "GSE120575_series_matrix.txt.gz"
    if tpm_p.exists() and sm_p.exists():
        titles, resps = [], []
        with gzip.open(sm_p, "rt", errors="ignore") as f:
            for line in f:
                if line.startswith("!Sample_title\t"):
                    titles = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                elif line.startswith("!Sample_characteristics_ch1\t"):
                    vals = [x.strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                    if vals and vals[0].startswith("response:"):
                        resps = [v.replace("response:", "").strip() for v in vals]
        sample_resp = dict(zip(titles, resps))
        with gzip.open(tpm_p, "rt", errors="ignore") as f:
            l0 = f.readline().rstrip("\n").split("\t")
            l1 = f.readline().rstrip("\n").split("\t")
        cids = l0[1:] if l0[0] == "" else l0
        pids = l1[1:] if (l1[0] == "" or "patient" in l1[0].lower() or l1[0].startswith("P")) else l1
        cmeta = pd.DataFrame({"patient": pids, "response": [sample_resp.get(p, "") for p in pids]}, index=cids)
        cmeta["response_norm"] = cmeta["response"].astype(str).str.strip().str.lower()
        keep_pos = np.where(cmeta["response_norm"].isin(["responder", "non-responder"]).values)[0]
        rows_l, cols_l, vals_l, genes, seen_g = [], [], [], [], set()
        with gzip.open(tpm_p, "rt", errors="ignore") as f:
            _ = f.readline(); _ = f.readline()
            for line in f:
                parts = line.rstrip("\n").split("\t")
                g = parts[0].strip().strip('"').upper()
                if not g or g in seen_g:
                    continue
                arr = np.array([float(x) if x else 0.0 for x in parts[1:]], dtype=np.float32)[keep_pos]
                nz = np.nonzero(arr > 0)[0]
                if len(nz) < 10:
                    continue
                g_idx = len(genes); genes.append(g); seen_g.add(g)
                rows_l.append(np.full(len(nz), g_idx, dtype=np.int32))
                cols_l.append(nz.astype(np.int32))
                vals_l.append(arr[nz])
        csr = sparse.csr_matrix(
            (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
            shape=(len(genes), len(keep_pos)), dtype=np.float32,
        )
        csr.data = np.nan_to_num(csr.data, nan=0.0).astype(np.float32)
        csr.eliminate_zeros()
        if csr.data.size > 0 and float(np.nanmax(csr.data)) > 30.0:
            csr.data = np.log2(csr.data + 1.0).astype(np.float32)
        assert np.isfinite(csr.data).all() and float(csr.data.max()) <= 30.0
        sc_m = cmeta.iloc[keep_pos].copy()
        sc_m["ground_truth_resistant"] = (sc_m["response_norm"] == "non-responder").astype(int)
        export_benchmark_csvs(out_root, "GSE120575_Melanoma_ICB", csr, genes, sc_m, b_expr, b_meta, max_genes=max_genes)


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare standardized bulk-to-scRNA-seq benchmark directories.")
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw_downloads"), help="Directory holding raw Table S2 files.")
    ap.add_argument("--out-dir", type=Path, default=Path("data/exported_benchmarks"), help="Output directory for exported CSVs.")
    ap.add_argument("--max-genes", type=int, default=2500, help="Maximum intersecting HVGs to retain (default: 2500).")
    ap.add_argument("--download-open", action="store_true", help="Download open GEO/Figshare files into --raw-dir.")
    args = ap.parse_args()

    if args.download_open:
        download_open_assets(args.raw_dir)
    prepare_primary6_drug_benchmarks(args.raw_dir, args.out_dir, max_genes=args.max_genes)
    prepare_gide_paired_cohorts(args.raw_dir, args.out_dir, max_genes=args.max_genes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
