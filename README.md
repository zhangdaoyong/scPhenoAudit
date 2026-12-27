# scPhenoAudit

Confounding-audit and statistical-calibration toolkit for bulk-to-single-cell phenotype mapping.

`scPhenoAudit` accompanies the *BMC Genomics* manuscript *"Confounding and Statistical Calibration Audit of Bulk-to-Single-Cell Phenotype Mapping"*. It provides a sparse-matrix Python package (`scphenoaudit_map()`, `compute_regulon_activity()`, and `run_linear_corr_chunked()`) alongside nine end-to-end reproducibility scripts (`00`–`08`) spanning raw-data-to-HVG benchmark preparation, native Seurat `LogNormalize` `scPAS 0.2.0` benchmarking and global-null calibration, fixed-dataset bulk sample size (*M*) downsampling, 1,000-draw paired null audits, uncontended `Scissor 2.0.0` per-alpha tracing, finite-*B* `maxT` studentization calibration, self-contained equal-L2 simulations and power curves, and patient-level pseudoreplication plus 67,140-cell sparse scalability benchmarks.

## Installation

```bash
git clone https://github.com/zhangdaoyong/scPhenoAudit.git
cd scPhenoAudit
pip install -e .
```

Python >= 3.9 is required (see `environment_requirements.txt` for the exact Python and R package versions used in the study).

## Quickstart (no external downloads required)

```bash
python3 examples/quickstart_audit.py
```

This runs the 5-step audit workflow on a synthetic cohort:
1. Finite and log-scale preprocessing assertions (`all finite`, `max <= 30.0`).
2. Technical-baseline AUROC alongside deterministic `beta_raw`, `PAS_z`, and `run_linear_corr_chunked()`.
3. OLS depth residualization of continuous scores.
4. Discrete Westfall-Young single-step maxT calling (`call_method="fwer_maxz"`).
5. Global-null sanity check under shuffled bulk labels.

By default, `scphenoaudit_map()` returns continuous scores only (`call_method="none"`). Discrete cell calling requires explicitly passing `call_method="fwer_maxz"` (which defaults to symmetric pooled-`[B + 1]` studentization, `pooled_studentize=True`, restoring studentization symmetry conditional on fixed dual-ridge/manifold operators and strict unconditional finite-`B` exchangeability when `use_regulon=False`) or `call_method="bh_fdr"` (`BH-FDR < fdr_threshold` and `|PAS_z| > 0.75`).

## Repository Layout (`v1.0.2`)

- `scphenoaudit/core.py`: Core sparse-matrix mapping (`scphenoaudit_map()`, `min_targets=1` default), analytical ULM projection (`compute_regulon_activity()`, `min_targets=5` default), pooled-`(B + 1)` maxT FWER calibration (`pooled_studentize=True`), and chunked linear correlation transfer (`run_linear_corr_chunked()`).
- `examples/quickstart_audit.py`: Self-contained synthetic 5-step audit demo (no external downloads required).
- `scripts/00_prepare_benchmarks.py`: End-to-end preprocessing script converting raw public files (listed with full 64-character SHA256 digests in **Additional file 1: Table S2**) into `data/exported_benchmarks/<dataset>/{sc_expr.csv, sc_meta.csv, bulk_expr.csv, bulk_meta.csv}` (`NaN -> 0.0`, conditional `CP10K + log2(x + 1)`, post-condition `all finite & max <= 30.0`, top-2,500 intersecting HVGs, and Sanger GDSC1/GDSC2 `LN_IC50` 0.33/0.67 tertile split; pass `--download-open` to download open GEO/Figshare files automatically).
- `scripts/01_run_native_scpas_audit.R`: Native Seurat `LogNormalize` full-default `scPAS 0.2.0` benchmark (**Table 1, Fig. 2c**), 2x2 global-null audit (60 paired shuffles), and 3-configuration `B = 2,000` verification (**Table S7c, Fig. 3a,b, Supp. Fig. S3a,b**).
- `scripts/02_postprocess_native_scpas.py`: Compares `log2(CP10K+1)` pass-through vs native Seurat `LogNormalize` `scPAS` outputs and computes paired Wilcoxon/TOST statistics (**Table S4c, Table S4e**).
- `scripts/03_run_bulk_M_downsampling.py`: Fixed-dataset stratified bulk *M* downsampling (`M in {25, 50, 75, 150, 380}`; **Table S7h, Supp. Fig. S3d**).
- `scripts/04_run_null_1000_audit.py`: 1,000-draw paired global-null audit across six discrete-calling rules (**Table S7b, Fig. 3a,b**).
- `scripts/05_run_scissor_alpha_trace.R`: Uncontended per-alpha `Scissor 2.0.0` runtime and sparsity trace (**Table S4e**). Usage: `Rscript scripts/05_run_scissor_alpha_trace.R <input_dir> <out_csv> <dataset_label>`.
- `scripts/06_run_maxt_studentization_audit.py`: Paired comparison of symmetric pooled-`(B + 1)` studentization (`pooled_studentize=True`) versus unpooled-`B` out-of-sample studentization (`pooled_studentize=False`) at finite `B` (`200`/`500`) and `B = 2,000` (**Table S7i**; pass `--synthetic-only` for a self-contained run without external data).
- `scripts/07_run_synthetic_and_prior_audits.py`: Self-contained equal-L2 negative-binomial simulation suite (no external downloads required) covering clean, mixed-lineage, and depth-nuisance regimes (**Fig. 2a,b, Supp. Fig. S1a, Table S1c**), optional `--run-r-scissor` tied-zero residualization audit (**Fig. 2b inset, Table S1e**), the 4x3 prior-noise decay grid (**Table S1f**), and discrete-calling power curves plus 200-draw synthetic null burst checks (**Fig. 3c, Supp. Fig. S3c, Tables S7e, S7g**).
- `scripts/08_run_patient_and_scaling_audits.py`: `GSE115978_CohortState` cell-level vs patient-level pseudoreplication audit (**Fig. 3d, Supp. Fig. S2d, Table S8**), `GSE120575` 48-patient pseudobulk permutation diagnostic (**Supp. Fig. S2c, Table S1d**), and sparse vs dense scalability benchmark up to 67,140 cells (**Fig. 2e,f, Table S3**; pass `--synthetic-scale` for a self-contained run).
- `data/human_regulon_network.csv`: Signed prior network (46 gene sets, 2,727 edges, column `curation_prior_group`; byte-identical to **Additional file 3**).
- `environment_requirements.txt` & `REPRODUCIBILITY_SCRIPT_MAP.txt`: Exact Python/R environment lockfile and script mapping.

## Preparing Standardized Benchmark Directories (`data/exported_benchmarks/<dataset>/`)

Third-party GDSC dose-response files (`gdsc1_fitted.csv`, `gdsc2_fitted.csv`) are subject to Sanger terms and are not redistributed in this repository; download them from https://www.cancerrxgene.org/downloads/bulk_download into `data/raw_downloads/`, place ENA `PRJEB23709` expression/clinical tables if running the melanoma ICB cohorts, and run:

```bash
python3 scripts/00_prepare_benchmarks.py --raw-dir data/raw_downloads --out-dir data/exported_benchmarks --download-open
```

To reproduce the `Meff_Bonferroni` rows of **Table S7b** with `04_run_null_1000_audit.py`, pass each dataset's participation-ratio `M_eff` value (from **Table S7a**):

```bash
python3 scripts/04_run_null_1000_audit.py --datasets GSE115978_Full_Lineage    --meff 1.64 --out-csv results/null_fl.csv
python3 scripts/04_run_null_1000_audit.py --datasets GSE115978_CohortState     --meff 4.02 --out-csv results/null_cs.csv
python3 scripts/04_run_null_1000_audit.py --datasets GSE149383_NSCLC_Erlotinib --meff 5.68 --out-csv results/null_nsclc.csv
```

## Public Data Accessions

- GEO: `GSE149383`, `GSE140440`, `GSE117872`, `GSE108383`, `GSE115978`, `GSE169246`, `GSE120575`
- ENA: `PRJEB23709`
- Reference cell-line resources: DepMap 24Q4 (`OmicsExprTPMLogp1.csv`) and Sanger GDSC1/GDSC2 v8.5

## License

MIT License (see `LICENSE`).
