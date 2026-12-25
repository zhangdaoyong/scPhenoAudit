# scPhenoAudit

Confounding-audit and statistical-calibration toolkit for bulk-to-single-cell phenotype mapping.

`scPhenoAudit` accompanies the *BMC Genomics* manuscript *"Confounding and Statistical Calibration Audit of Bulk-to-Single-Cell Phenotype Mapping"*. It provides a lightweight, sparse-matrix Python implementation (`scphenoaudit_map()` and `run_linear_corr_chunked()`) alongside standalone single-cell audit scripts covering native Seurat `LogNormalize` `scPAS 0.2.0` benchmarking, paired permutation-null audits, fixed-dataset bulk sample size (*M*) downsampling, and uncontended `Scissor 2.0.0` per-alpha tracing.

## Installation

```bash
git clone https://github.com/zhangdaoyong/scPhenoAudit.git
cd scPhenoAudit
pip install -e .
```

Python >= 3.9 is required (see `environment_requirements.txt` for the exact Python and R versions used in the study).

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

By default, `scphenoaudit_map()` returns continuous scores only (`call_method="none"`). Discrete cell calling requires explicitly passing `call_method="fwer_maxz"` (which uses symmetric pooled-`[B + 1]` studentization by default, `pooled_studentize=True`, for finite-`B` column exchangeability) or `call_method="bh_fdr"`.

## Repository Layout & Scope

This release (`v1.0.1`) provides the core `scPhenoAudit` package, a synthetic quickstart demo, the signed prior network, environment lockfile, and **six standalone single-cell audit scripts** covering the primary calibration and sensitivity analyses (it does not redistribute third-party data or bundle scripts for every exploratory simulation/table):

- `scphenoaudit/core.py`: Core sparse-matrix mapping, analytical ULM projection, pooled-`(B + 1)` maxT FWER calibration (`pooled_studentize=True`), and chunked linear correlation transfer (`run_linear_corr_chunked()`).
- `examples/quickstart_audit.py`: Self-contained synthetic demo (no external downloads required).
- `scripts/01_run_native_scpas_audit.R`: Native Seurat `LogNormalize` full-default `scPAS 0.2.0` benchmark (**Table 1, Fig. 2c**), 2x2 global-null audit (60 paired shuffles), and 3-configuration `B = 2,000` verification (**Table S7c, Supp. Fig. S3a,b**).
- `scripts/02_postprocess_native_scpas.py`: Compares `log2(CP10K+1)` pass-through vs native Seurat `LogNormalize` `scPAS` outputs and computes paired Wilcoxon/TOST statistics (**Table S4c, Table S4e**). Requires `--native-csv`, `--log2-csv`, and `--ref-scores-csv` (per-dataset `beta_raw_auroc` and `pas_z_unpooled_auroc`).
- `scripts/03_run_bulk_M_downsampling.py`: Fixed-dataset stratified bulk *M* downsampling (`M in {25, 50, 75, 150, 380}`; **Table S7h, Supp. Fig. S3d**).
- `scripts/04_run_null_1000_audit.py`: 1,000-draw paired global-null audit across six discrete-calling rules (**Table S7b, Fig. 3a,b**).
- `scripts/05_run_scissor_alpha_trace.R`: Uncontended per-alpha `Scissor 2.0.0` runtime and sparsity trace (**Table S4e**). Usage: `Rscript scripts/05_run_scissor_alpha_trace.R <input_dir> <out_csv> <dataset_label>`.
- `scripts/06_run_maxt_studentization_audit.py`: Paired comparison of symmetric pooled-`(B + 1)` studentization (`pooled_studentize=True`) versus unpooled-`B` out-of-sample studentization (`pooled_studentize=False`) at finite `B` (`200`/`500`) and `B = 2,000` (**Table S7i**; pass `--synthetic-only` for a self-contained run without external data).
- `data/human_regulon_network.csv`: Signed prior network (46 gene sets, 2,727 edges; **Additional file 3**).
- `environment_requirements.txt` & `REPRODUCIBILITY_SCRIPT_MAP.txt`: Exact environment lockfile and script mapping.

## Expected Input Directory Layout (`data/exported_benchmarks/<dataset>/`)

Scripts `01`, `03`, `04`, and `05` expect externally prepared benchmark directories containing the following CSV files (not redistributed in this repository because third-party GDSC/DepMap data remain subject to Sanger/DepMap terms):

- `sc_expr.csv`: Genes × cells expression matrix (`CP10K + log2(x + 1)`, all finite, max ≤ 30.0).
- `sc_meta.csv`: Cell-indexed metadata containing binary `ground_truth_resistant` (`0`/`1`; used by `01`, `03`, `05`).
- `bulk_expr.csv`: Genes × samples log2 expression matrix.
- `bulk_meta.csv`: Sample-indexed metadata containing binary `phenotype` (`0`/`1`).

To reproduce the `Meff_Bonferroni` rows of **Table S7b** with `04_run_null_1000_audit.py`, run each dataset with its study `M_eff` value (from **Table S7a**):

```bash
python3 scripts/04_run_null_1000_audit.py --datasets GSE115978_Full_Lineage    --meff 1.64 --out-csv results/null_fl.csv
python3 scripts/04_run_null_1000_audit.py --datasets GSE115978_CohortState     --meff 4.02 --out-csv results/null_cs.csv
python3 scripts/04_run_null_1000_audit.py --datasets GSE149383_NSCLC_Erlotinib --meff 5.68 --out-csv results/null_nsclc.csv
```

## Public Data Accessions

- GEO: `GSE149383`, `GSE140440`, `GSE117872`, `GSE108383`, `GSE115978`, `GSE169246`, `GSE120575`
- ENA: `PRJEB23709`
- Reference cell-line resources: DepMap 24Q4 (`OmicsExprTPMLogp1.csv`) and Sanger GDSC1/GDSC2 v8.5

Third-party GDSC datasets are not redistributed in this repository.

## License

MIT License (see `LICENSE`).
