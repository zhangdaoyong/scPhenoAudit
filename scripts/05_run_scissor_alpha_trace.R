#!/usr/bin/env Rscript
# 05_run_scissor_alpha_trace.R
# ============================
# Uncontended per-alpha official Scissor 2.0.0 runtime and sparsity trace
# (reusing quantile-normalized correlation matrix and SNN graph per dataset).
#
# Usage:
#   Rscript scripts/05_run_scissor_alpha_trace.R <input_dir> <out_csv> <dataset_label>

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("Usage: Rscript 05_run_scissor_alpha_trace.R <input_dir> <out_csv> <dataset_label>")
in_dir <- args[1]; out_csv <- args[2]; ds <- args[3]
options(Seurat.object.assay.version = "v3")
suppressPackageStartupMessages({
  library(Scissor); library(Seurat); library(Matrix); library(preprocessCore)
})

calc_auc <- function(y, s) {
  ok <- is.finite(y) & is.finite(s); y <- y[ok]; s <- s[ok]
  if (length(unique(y)) < 2 || length(unique(s)) < 2) return(NA_real_)
  r <- rank(s); n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}

sc_df <- read.csv(file.path(in_dir, "sc_expr.csv"), row.names = 1, check.names = FALSE)
sc_meta <- read.csv(file.path(in_dir, "sc_meta.csv"), row.names = 1, check.names = FALSE)
b_df <- read.csv(file.path(in_dir, "bulk_expr.csv"), row.names = 1, check.names = FALSE)
b_meta <- read.csv(file.path(in_dir, "bulk_meta.csv"), row.names = 1, check.names = FALSE)
cg <- intersect(rownames(sc_df), rownames(b_df))
sc_mat <- as.matrix(sc_df[cg, , drop = FALSE])
b_mat <- as.matrix(b_df[cg, rownames(b_meta), drop = FALSE])
y_b <- as.integer(b_meta$phenotype)
y_sc <- as.integer(sc_meta[colnames(sc_mat), "ground_truth_resistant"])

sp <- as(sc_mat, "dgCMatrix")
seu <- CreateSeuratObject(counts = sp); seu[["RNA"]]@data <- sp
seu <- FindVariableFeatures(seu, nfeatures = min(2000L, length(cg)), verbose = FALSE)
seu <- ScaleData(seu, verbose = FALSE)
npcs <- min(20L, ncol(sc_mat) - 1L, length(VariableFeatures(seu)) - 1L)
seu <- RunPCA(seu, npcs = npcs, verbose = FALSE)
seu <- FindNeighbors(seu, dims = seq_len(min(15L, npcs)), verbose = FALSE)

network <- as.matrix(seu@graphs$RNA_snn); diag(network) <- 0; network[network != 0] <- 1
ds0 <- cbind(b_mat, sc_mat)
ds1 <- normalize.quantiles(ds0)
X <- cor(ds1[, 1:ncol(b_mat)], ds1[, (ncol(b_mat) + 1):ncol(ds1)])
colnames(X) <- colnames(sc_mat)
Y <- as.numeric(y_b)

alphas <- c(0.005, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9)
rows <- list()
for (a in alphas) {
  t0 <- proc.time()[["elapsed"]]
  setTimeLimit(elapsed = 45.0, transient = TRUE)
  res <- tryCatch({
    set.seed(123)
    fit0 <- APML1(X, Y, family = "binomial", penalty = "Net", alpha = a, Omega = network, nlambda = 100, nfolds = min(10, nrow(X)))
    fit1 <- APML1(X, Y, family = "binomial", penalty = "Net", alpha = a, Omega = network, lambda = fit0$lambda.min)
    coefs <- as.numeric(fit1$Beta[2:(ncol(X) + 1)])
    nsel <- sum(coefs != 0)
    list(ok = TRUE, coefs = coefs, npos = sum(coefs > 0), nneg = sum(coefs < 0), nsel = nsel)
  }, error = function(e) list(ok = FALSE, err = conditionMessage(e)))
  setTimeLimit(elapsed = Inf, transient = TRUE)
  dt <- proc.time()[["elapsed"]] - t0
  if (res$ok) {
    nz <- which(res$coefs != 0)
    rows[[length(rows) + 1L]] <- data.frame(
      dataset = ds, N = ncol(sc_mat), M = ncol(b_mat), alpha = a,
      n_pos = res$npos, n_neg = res$nneg, n_selected = res$nsel,
      pct_selected = round(100 * res$nsel / ncol(sc_mat), 2),
      auroc_all = round(calc_auc(y_sc, res$coefs), 4),
      auroc_nz = if (length(nz) >= 4) round(calc_auc(y_sc[nz], res$coefs[nz]), 4) else NA_real_,
      runtime_sec = round(dt, 2), status = "OK", stringsAsFactors = FALSE
    )
  } else {
    st <- if (grepl("time limit", res$err, ignore.case = TRUE)) "TIMEOUT>45s" else paste0("ERR:", substr(res$err, 1, 40))
    rows[[length(rows) + 1L]] <- data.frame(
      dataset = ds, N = ncol(sc_mat), M = ncol(b_mat), alpha = a,
      n_pos = NA_integer_, n_neg = NA_integer_, n_selected = NA_integer_,
      pct_selected = NA_real_, auroc_all = NA_real_, auroc_nz = NA_real_,
      runtime_sec = round(dt, 2), status = st, stringsAsFactors = FALSE
    )
  }
}
write.csv(do.call(rbind, rows), out_csv, row.names = FALSE)
