#!/usr/bin/env Rscript
# 01_run_native_scpas_audit.R
# ===========================
# Runs native Seurat NormalizeData(LogNormalize, 10000) scPAS analyses:
#   1. Full-default scPAS (KNN=TRUE, alpha=NULL, B=2000) across ALL 6 Primary-6 datasets
#      -> results/native_scpas/scpas_native_default_primary6.csv
#   2. Native-input 2x2 scPAS null audit (60 paired shuffles, B=500 inside scPAS,
#      B_cal=2000 independent) on GSE115978_CohortState and GSE149383_NSCLC_Erlotinib
#      -> results/native_scpas/scpas_r1_r2_native.csv
#      -> results/native_scpas/scpas_r1_r2_native_raw.csv
#   3. Complete 3-config targeted B=2000 verification (20 draws, native input):
#      imp_FALSE+alpha_NULL, imp_FALSE+alpha_0.05, KNN_imp_TRUE+alpha_NULL
#      -> results/native_scpas/scpas_b2000_native.csv

options(Seurat.object.assay.version = "v3")
suppressPackageStartupMessages({
  library(scPAS)
  library(Seurat)
  library(Matrix)
  library(parallel)
})

exp_root <- "data/exported_benchmarks"
out_dir <- "results/native_scpas"
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

calc_auc <- function(y, s) {
  ok <- is.finite(y) & is.finite(s); y <- y[ok]; s <- s[ok]
  if (length(unique(y)) < 2 || length(unique(s)) < 2) return(NA_real_)
  r <- rank(s); n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
calc_auprc <- function(y, s) {
  ok <- is.finite(y) & is.finite(s); y <- y[ok]; s <- s[ok]
  if (length(unique(y)) < 2 || length(unique(s)) < 2) return(NA_real_)
  ord <- order(s, decreasing = TRUE); yo <- y[ord]
  tp <- cumsum(yo == 1); fp <- cumsum(yo == 0)
  rec <- tp / sum(yo == 1); prec <- tp / (tp + fp)
  sum(diff(c(0, rec)) * prec)
}
calc_f1_youden <- function(y, s) {
  ok <- is.finite(y) & is.finite(s); y <- y[ok]; s <- s[ok]
  if (length(unique(y)) < 2 || length(unique(s)) < 2) return(NA_real_)
  qs <- unique(quantile(s, probs = seq(0.01, 0.99, length.out = 99)))
  best_j <- -Inf; best_f1 <- 0
  for (th in qs) {
    pr <- as.integer(s >= th)
    tp <- sum(pr == 1 & y == 1); fp <- sum(pr == 1 & y == 0)
    fn <- sum(pr == 0 & y == 1); tn <- sum(pr == 0 & y == 0)
    j <- tp / max(tp + fn, 1) + tn / max(tn + fp, 1) - 1
    if (j > best_j) {
      best_j <- j
      best_f1 <- if (2 * tp + fp + fn > 0) 2 * tp / (2 * tp + fp + fn) else 0
    }
  }
  best_f1
}
mcnemar_exact <- function(x, y) {
  b <- sum(x == 1L & y == 0L); c_ <- sum(x == 0L & y == 1L)
  if (b + c_ == 0L) return(1.0)
  binom.test(b, b + c_, 0.5)$p.value
}
wilson_ci_pct <- function(k, n, z = 1.959964) {
  if (n <= 0L) return(c(NA_real_, NA_real_))
  p <- k / n
  denom <- 1 + z^2 / n
  center <- (p + z^2 / (2 * n)) / denom
  half <- z * sqrt((p * (1 - p) + z^2 / (4 * n)) / n) / denom
  c(round(100 * max(0, center - half), 1), round(100 * min(1, center + half), 1))
}

build_native_seu <- function(sc_log2, nfeat) {
  # Reconstruct linear CP10K expression from log2(CP10K + 1) and run native Seurat LogNormalize (ln(CP10K+1))
  sc_lin <- pmax(2^sc_log2 - 1, 0)
  sp_lin <- as(sc_lin, "dgCMatrix")
  seu <- CreateSeuratObject(counts = sp_lin)
  seu <- NormalizeData(seu, normalization.method = "LogNormalize", scale.factor = 10000, verbose = FALSE)
  seu <- FindVariableFeatures(seu, nfeatures = nfeat, verbose = FALSE)
  seu <- ScaleData(seu, verbose = FALSE)
  seu <- RunPCA(seu, npcs = 20L, verbose = FALSE)
  seu <- FindNeighbors(seu, dims = 1:15, verbose = FALSE)
  seu
}

# ==============================================================================
# PART 1: Native Seurat LogNormalize FULL-DEFAULT scPAS on ALL 6 Primary-6
# ==============================================================================
cat("=== [Part 1] Native Seurat LogNormalize full-default scPAS (KNN, alpha=NULL, B=2000) on Primary-6 ===\n", flush = TRUE)
primary6 <- c(
  "GSE149383_NSCLC_Erlotinib", "GSE140440_PRAD_Docetaxel",
  "GSE117872_HN120_Cisplatin", "GSE117872_HN137_Cisplatin",
  "GSE108383_A375_PLX4720", "GSE108383_451Lu_PLX4720"
)
p1_rows <- list()
for (ds in primary6) {
  in_dir <- file.path(exp_root, ds)
  t_e2e0 <- proc.time()[["elapsed"]]
  sc_df <- read.csv(file.path(in_dir, "sc_expr.csv"), row.names = 1, check.names = FALSE)
  sc_meta <- read.csv(file.path(in_dir, "sc_meta.csv"), row.names = 1, check.names = FALSE)
  b_df <- read.csv(file.path(in_dir, "bulk_expr.csv"), row.names = 1, check.names = FALSE)
  b_meta <- read.csv(file.path(in_dir, "bulk_meta.csv"), row.names = 1, check.names = FALSE)
  cg <- intersect(rownames(sc_df), rownames(b_df))
  sc_log2 <- as.matrix(sc_df[cg, , drop = FALSE])
  if (!all(is.finite(sc_log2)) || max(sc_log2) > 30) {
    stop(sprintf("Pre-normalized sc_log2 assertion failed in %s: all_finite=%s, max=%.2f",
                 in_dir, all(is.finite(sc_log2)), max(sc_log2, na.rm = TRUE)))
  }
  b_mat <- as.matrix(b_df[cg, rownames(b_meta), drop = FALSE])
  y_b <- as.integer(b_meta$phenotype)
  y_sc <- as.integer(sc_meta[colnames(sc_log2), "ground_truth_resistant"])
  nfeat <- min(2000L, length(cg))

  t_p0 <- proc.time()[["elapsed"]]
  seu <- build_native_seu(sc_log2, nfeat)
  prep_sec <- proc.time()[["elapsed"]] - t_p0

  t_a0 <- proc.time()[["elapsed"]]
  suppressMessages(capture.output(
    obj <- scPAS(b_mat, seu, y_b, tag = c("S", "R"), nfeature = nfeat,
                 imputation = TRUE, imputation_method = "KNN",
                 alpha = NULL, family = "binomial",
                 permutation_times = 2000L, independent = TRUE)
  ))
  pure_sec <- proc.time()[["elapsed"]] - t_a0
  e2e_sec <- proc.time()[["elapsed"]] - t_e2e0

  md <- obj@meta.data
  rs <- as.numeric(md$scPAS_RS)
  nrs <- as.numeric(md$scPAS_NRS)
  nf <- sum(obj@misc$scPAS_para$Coefs != 0)
  n_sel <- sum(md$scPAS %in% c("scPAS+", "scPAS-"), na.rm = TRUE)
  pct_sel <- 100.0 * mean(md$scPAS %in% c("scPAS+", "scPAS-"), na.rm = TRUE)
  p1_rows[[length(p1_rows) + 1L]] <- data.frame(
    dataset = ds, N = ncol(sc_log2), M = ncol(b_mat), n_features = nf,
    auroc_rs = round(calc_auc(y_sc, rs), 4),
    auroc_nrs = round(calc_auc(y_sc, nrs), 4),
    auprc_rs = round(calc_auprc(y_sc, rs), 4),
    auprc_nrs = round(calc_auprc(y_sc, nrs), 4),
    f1_youden_nrs = round(calc_f1_youden(y_sc, nrs), 4),
    n_selected = n_sel, pct_selected = round(pct_sel, 2),
    seurat_prep_sec = round(prep_sec, 2), pure_scpas_sec = round(pure_sec, 2), e2e_sec = round(e2e_sec, 2),
    status = if (nf > 0L) "OK" else "ZERO_FEAT",
    stringsAsFactors = FALSE
  )
  cat(sprintf("  %-28s | nf=%3d | RS=%.4f | NRS=%.4f | AUPRC_NRS=%.4f | F1y=%.4f | sel=%d (%.1f%%) | pure=%.1fs\n",
              ds, nf, tail(p1_rows, 1)[[1]]$auroc_rs, tail(p1_rows, 1)[[1]]$auroc_nrs,
              tail(p1_rows, 1)[[1]]$auprc_nrs, tail(p1_rows, 1)[[1]]$f1_youden_nrs, n_sel, pct_sel, pure_sec), flush = TRUE)
}
df_p1 <- do.call(rbind, p1_rows)
write.csv(df_p1, file.path(out_dir, "scpas_native_default_primary6.csv"), row.names = FALSE)
cat(sprintf("  NATIVE MEAN (6/6): RS=%.4f | NRS=%.4f | AUPRC_NRS=%.4f | F1y=%.4f | pure=%.2fs | e2e=%.2fs\n",
            mean(df_p1$auroc_rs), mean(df_p1$auroc_nrs), mean(df_p1$auprc_nrs),
            mean(df_p1$f1_youden_nrs), mean(df_p1$pure_scpas_sec), mean(df_p1$e2e_sec)), flush = TRUE)

# ==============================================================================
# PART 2: Native-input 2x2 scPAS Null Audit (60 shuffles, B=500, B_cal=2000)
# ==============================================================================
cat("\n=== [Part 2] Native-input 2x2 scPAS null audit (60 paired shuffles, B=500, B_cal=2000) ===\n", flush = TRUE)
n_shuf <- 60L
B_scpas <- 500L
B_cal <- 2000L
n_cores <- max(1L, min(6L, detectCores(logical = FALSE) - 2L))
if (is.na(n_cores)) n_cores <- 4L

eval_r2 <- function(obj, scaled_exp, B_cal, seed_base) {
  md <- obj@meta.data
  coefs <- as.numeric(obj@misc$scPAS_para$Coefs)
  n_cells <- ncol(scaled_exp)
  n_feat <- sum(coefs != 0)
  called_1s <- md$scPAS %in% c("scPAS+", "scPAS-")
  if (n_feat == 0L) {
    return(list(zero_feat = 1L, n_feat = 0L, fwer_1s = 0L, pct_1s = 0.0,
                med_kurt = NA_real_, tail_ratio_329 = NA_real_, emp_p001_ratio = NA_real_,
                rs_var_ratio_pop = NA_real_))
  }
  pct_1s <- 100.0 * mean(called_1s, na.rm = TRUE)
  obs_rs <- as.numeric(md$scPAS_RS)
  obs_z <- as.numeric(md$scPAS_NRS)
  ok_z <- is.finite(obs_z)
  p2s <- 2.0 * pnorm(abs(obs_z[ok_z]), lower.tail = FALSE)
  emp_p001_ratio <- mean(p2s <= 0.001) / 0.001

  set.seed(seed_base)
  idx_nz <- which(coefs != 0); val_nz <- coefs[idx_nz]; G <- length(coefs)
  c_idx <- if (n_cells > 400L) sample.int(n_cells, 400L) else seq_len(n_cells)
  se_sub <- scaled_exp[, c_idx, drop = FALSE]
  perm_i <- integer(B_cal * n_feat)
  perm_j <- rep(seq_len(B_cal), each = n_feat)
  perm_x <- rep(val_nz, times = B_cal)
  for (b in seq_len(B_cal)) {
    off <- (b - 1L) * n_feat
    perm_i[(off + 1L):(off + n_feat)] <- sample.int(G, n_feat, replace = FALSE)
  }
  Pmat <- sparseMatrix(i = perm_i, j = perm_j, x = perm_x, dims = c(G, B_cal))
  bg_mat <- as.matrix(crossprod(se_sub, Pmat))

  obs_var <- var(obs_rs[c_idx], na.rm = TRUE)
  bg_vars <- apply(bg_mat, 2, var)
  rs_var_ratio <- obs_var / max(median(bg_vars, na.rm = TRUE), 1e-12)

  bg_mu <- rowMeans(bg_mat); bg_sd <- apply(bg_mat, 1, sd)
  ok <- is.finite(bg_sd) & (bg_sd > 0)
  if (sum(ok) < 10L) {
    return(list(zero_feat = 0L, n_feat = n_feat, fwer_1s = as.integer(pct_1s > 0), pct_1s = pct_1s,
                med_kurt = NA_real_, tail_ratio_329 = NA_real_, emp_p001_ratio = emp_p001_ratio,
                rs_var_ratio_pop = rs_var_ratio))
  }
  Zbg <- (bg_mat[ok, , drop = FALSE] - bg_mu[ok]) / bg_sd[ok]
  kurts <- rowMeans(Zbg^4) - 3.0
  tail_r <- mean(abs(Zbg) > 3.2905) / 0.001
  list(zero_feat = 0L, n_feat = n_feat, fwer_1s = as.integer(pct_1s > 0), pct_1s = pct_1s,
       med_kurt = as.numeric(median(kurts, na.rm = TRUE)),
       tail_ratio_329 = as.numeric(tail_r),
       emp_p001_ratio = as.numeric(emp_p001_ratio),
       rs_var_ratio_pop = as.numeric(rs_var_ratio))
}

raw_all <- list(); sum_all <- list(); b2k_all <- list()
for (ds in c("GSE115978_CohortState", "GSE149383_NSCLC_Erlotinib")) {
  in_dir <- file.path(exp_root, ds)
  sc_df <- read.csv(file.path(in_dir, "sc_expr.csv"), row.names = 1, check.names = FALSE)
  b_df <- read.csv(file.path(in_dir, "bulk_expr.csv"), row.names = 1, check.names = FALSE)
  b_meta <- read.csv(file.path(in_dir, "bulk_meta.csv"), row.names = 1, check.names = FALSE)
  cg <- intersect(rownames(sc_df), rownames(b_df))
  sc_log2 <- as.matrix(sc_df[cg, , drop = FALSE])
  if (!all(is.finite(sc_log2)) || max(sc_log2) > 30) {
    stop(sprintf("Pre-normalized sc_log2 assertion failed in %s", in_dir))
  }
  b_mat <- as.matrix(b_df[cg, rownames(b_meta), drop = FALSE])
  y_b <- as.integer(b_meta$phenotype)
  nfeat <- min(2000L, length(cg))

  seu <- build_native_seu(sc_log2, nfeat)

  common <- intersect(rownames(b_mat), VariableFeatures(seu))
  common <- common[!grepl("^RP[LS]", common) & !grepl("^MT-", common)]
  sc_sub_raw <- GetAssayData(seu, assay = "RNA", layer = "data")[common, , drop = FALSE]
  scaled_raw <- Seurat:::FastSparseRowScale(sc_sub_raw, display_progress = FALSE)
  scaled_raw[is.na(scaled_raw)] <- 0; scaled_raw <- as(scaled_raw, "sparseMatrix")
  seu_imp <- scPAS:::imputation(seu, assay = "RNA", method = "KNN")
  sc_sub_imp <- GetAssayData(seu_imp, assay = "imputation", layer = "data")[common, , drop = FALSE]
  scaled_imp <- Seurat:::FastSparseRowScale(sc_sub_imp, display_progress = FALSE)
  scaled_imp[is.na(scaled_imp)] <- 0; scaled_imp <- as(scaled_imp, "sparseMatrix")

  set.seed(202610)
  perms <- lapply(seq_len(n_shuf), function(k) sample(y_b))

  cat(sprintf("Running native 2x2 null audit for %s (4 configs x 60 shuffles, %d cores)...\n", ds, n_cores), flush = TRUE)
  t0_ds <- proc.time()[["elapsed"]]
  run_one_all4 <- function(idx) {
    yp <- perms[[idx]]
    out_l <- list()
    for (imp_flag in c(FALSE, TRUE)) {
      se_use <- if (imp_flag) scaled_imp else scaled_raw
      imp_lbl <- if (imp_flag) "KNN_imp_TRUE" else "imp_FALSE"
      for (atag in c("alpha_0.05", "alpha_NULL_eq_0.9")) {
        av <- if (atag == "alpha_0.05") 0.05 else 0.9
        ok <- tryCatch({
          suppressMessages(capture.output(
            obj <- scPAS(b_mat, seu, yp, tag = c("S", "R"), nfeature = nfeat,
                         imputation = imp_flag, imputation_method = "KNN",
                         alpha = av, family = "binomial",
                         permutation_times = B_scpas, independent = TRUE)
          ))
          TRUE
        }, error = function(e) FALSE)
        if (!ok || !exists("obj") || is.null(obj)) next
        ev <- eval_r2(obj, se_use, B_cal = B_cal,
                      seed_base = 900000L + idx * 100L + ifelse(atag == "alpha_0.05", 1L, 2L) + ifelse(imp_flag, 100000L, 0L))
        out_l[[length(out_l) + 1L]] <- data.frame(
          dataset = ds, imputation = imp_lbl, alpha_setting = atag, shuffle = idx,
          zero_feat = ev$zero_feat, n_feat = ev$n_feat, fwer_1s = ev$fwer_1s, pct_1s = ev$pct_1s,
          med_kurt = ev$med_kurt, tail_ratio_329 = ev$tail_ratio_329,
          emp_p001_ratio = ev$emp_p001_ratio, rs_var_ratio_pop = ev$rs_var_ratio_pop,
          stringsAsFactors = FALSE
        )
        rm(obj)
      }
    }
    do.call(rbind, out_l)
  }
  df_ds <- do.call(rbind, mclapply(seq_len(n_shuf), run_one_all4, mc.cores = n_cores))
  raw_all[[ds]] <- df_ds
  cat(sprintf("  Done %s 60-shuffle 2x2 in %.1fs\n", ds, proc.time()[["elapsed"]] - t0_ds), flush = TRUE)

  mcn_alpha <- list(); mcn_knn <- list()
  for (im in c("imp_FALSE", "KNN_imp_TRUE")) {
    a1 <- df_ds[df_ds$imputation == im & df_ds$alpha_setting == "alpha_0.05", ]
    a2 <- df_ds[df_ds$imputation == im & df_ds$alpha_setting == "alpha_NULL_eq_0.9", ]
    sh <- intersect(a1$shuffle, a2$shuffle)
    mcn_alpha[[im]] <- mcnemar_exact(a1$fwer_1s[match(sh, a1$shuffle)], a2$fwer_1s[match(sh, a2$shuffle)])
  }
  for (al in c("alpha_0.05", "alpha_NULL_eq_0.9")) {
    k1 <- df_ds[df_ds$imputation == "imp_FALSE" & df_ds$alpha_setting == al, ]
    k2 <- df_ds[df_ds$imputation == "KNN_imp_TRUE" & df_ds$alpha_setting == al, ]
    sh <- intersect(k1$shuffle, k2$shuffle)
    mcn_knn[[al]] <- mcnemar_exact(k1$fwer_1s[match(sh, k1$shuffle)], k2$fwer_1s[match(sh, k2$shuffle)])
  }

  for (im in c("imp_FALSE", "KNN_imp_TRUE")) {
    for (al in c("alpha_0.05", "alpha_NULL_eq_0.9")) {
      sub <- df_ds[df_ds$imputation == im & df_ds$alpha_setting == al, ]
      nz <- sub[sub$zero_feat == 0L, ]
      le10 <- nz[nz$n_feat <= 10L, ]
      k_all <- sum(sub$fwer_1s); n_all <- nrow(sub)
      k_nz <- sum(nz$fwer_1s); n_nz <- nrow(nz)
      ci_all <- wilson_ci_pct(k_all, n_all)
      ci_nz <- wilson_ci_pct(k_nz, n_nz)
      f1 <- k_all / n_all
      sr <- data.frame(
        dataset = ds, preproc = "native_Seurat_LogNormalize", imputation = im, alpha_setting = al,
        B_scpas = B_scpas, B_cal = B_cal,
        n_shuffles = n_all, n_zero_feat = sum(sub$zero_feat == 1L), n_nonzero_feat = n_nz,
        n_fwer_calls = k_all,
        fwer_1s_pct = round(100 * f1, 1), fwer_1s_se = round(100 * sqrt(f1 * (1 - f1) / n_all), 1),
        fwer_ci95_lo = ci_all[1], fwer_ci95_hi = ci_all[2],
        cond_fwer_1s_pct = if (n_nz > 0L) round(100 * k_nz / n_nz, 1) else NA_real_,
        cond_fwer_ci95_lo = ci_nz[1], cond_fwer_ci95_hi = ci_nz[2],
        mean_pct_called = round(mean(sub$pct_1s), 3),
        mcnemar_p_alpha = round(mcn_alpha[[im]], 4),
        mcnemar_p_knn = round(mcn_knn[[al]], 4),
        mean_emp_p001_ratio = round(mean(nz$emp_p001_ratio, na.rm = TRUE), 2),
        mean_tail_ratio_329_all = round(mean(nz$tail_ratio_329, na.rm = TRUE), 2),
        mean_tail_ratio_329_le10 = if (nrow(le10) > 0L) round(mean(le10$tail_ratio_329, na.rm = TRUE), 2) else NA_real_,
        med_excess_kurt_all = round(median(nz$med_kurt, na.rm = TRUE), 2),
        med_excess_kurt_le10 = if (nrow(le10) > 0L) round(median(le10$med_kurt, na.rm = TRUE), 2) else NA_real_,
        med_rs_var_ratio_pop = round(median(nz$rs_var_ratio_pop, na.rm = TRUE), 2),
        mean_rs_var_ratio_pop = round(mean(nz$rs_var_ratio_pop, na.rm = TRUE), 2),
        stringsAsFactors = FALSE
      )
      sum_all[[length(sum_all) + 1L]] <- sr
      cat(sprintf("  %s | %-12s | %-17s | 0f=%d/60 | FWER=%.1f%% [%.1f,%.1f] | cond=%.1f%% | mean%%=%.3f%% | McN_α=%.4f | McN_K=%.4f | obsZ=%.2f× | bgT=%.2f× | VR=%.2f× | kurt_le10=%s\n",
                  ds, im, al, sr$n_zero_feat, sr$fwer_1s_pct, sr$fwer_ci95_lo, sr$fwer_ci95_hi,
                  sr$cond_fwer_1s_pct, sr$mean_pct_called, sr$mcnemar_p_alpha, sr$mcnemar_p_knn,
                  sr$mean_emp_p001_ratio, sr$mean_tail_ratio_329_all, sr$med_rs_var_ratio_pop,
                  as.character(sr$med_excess_kurt_le10)), flush = TRUE)
    }
  }

  # ==============================================================================
  # PART 3: Complete 3-config targeted B=2000 verification (20 draws, native input)
  # ==============================================================================
  cat(sprintf("\nRunning native 3-config B=2000 verification for %s (20 draws, %d cores)...\n", ds, n_cores), flush = TRUE)
  t0_b2k <- proc.time()[["elapsed"]]
  set.seed(202613)
  n_b2k <- 20L
  perms_b2k <- lapply(seq_len(n_b2k), function(i) sample(y_b))
  cfgs <- list(
    list(imp = FALSE, alp = NULL, lbl_imp = "imp_FALSE",    lbl_alp = "alpha_NULL"),
    list(imp = FALSE, alp = 0.05, lbl_imp = "imp_FALSE",    lbl_alp = "alpha_0.05"),
    list(imp = TRUE,  alp = NULL, lbl_imp = "KNN_imp_TRUE", lbl_alp = "alpha_NULL")
  )
  run_one_b2k <- function(idx) {
    yp <- perms_b2k[[idx]]
    out_b <- list()
    for (cfg in cfgs) {
      res <- NULL
      suppressMessages(capture.output({
        res <- tryCatch(
          scPAS(b_mat, seu, yp, tag = c("S", "R"), nfeature = nfeat,
                imputation = cfg$imp, imputation_method = "KNN",
                alpha = cfg$alp, family = "binomial",
                permutation_times = 2000L, independent = TRUE),
          error = function(e) NULL
        )
      }))
      if (is.null(res)) {
        out_b[[length(out_b) + 1L]] <- data.frame(
          shuffle = idx, imputation = cfg$lbl_imp, alpha_setting = cfg$lbl_alp,
          zero_feat = 1L, fwer_1s = 0L, pct_1s = 0.0, stringsAsFactors = FALSE
        )
      } else {
        nf <- sum(res@misc$scPAS_para$Coefs != 0)
        nc <- sum(res@meta.data$scPAS %in% c("scPAS+", "scPAS-"), na.rm = TRUE)
        out_b[[length(out_b) + 1L]] <- data.frame(
          shuffle = idx, imputation = cfg$lbl_imp, alpha_setting = cfg$lbl_alp,
          zero_feat = as.integer(nf == 0L), fwer_1s = as.integer(nc > 0L),
          pct_1s = 100.0 * nc / ncol(sc_log2), stringsAsFactors = FALSE
        )
      }
      rm(res)
    }
    do.call(rbind, out_b)
  }
  df_b2k_raw <- do.call(rbind, mclapply(seq_len(n_b2k), run_one_b2k, mc.cores = n_cores))
  for (cfg in cfgs) {
    sb <- df_b2k_raw[df_b2k_raw$imputation == cfg$lbl_imp & df_b2k_raw$alpha_setting == cfg$lbl_alp, ]
    nzb <- sb[sb$zero_feat == 0L, ]
    k_all <- sum(sb$fwer_1s); k_nz <- sum(nzb$fwer_1s)
    ci_all <- wilson_ci_pct(k_all, nrow(sb))
    ci_nz <- wilson_ci_pct(k_nz, nrow(nzb))
    rb <- data.frame(
      dataset = ds, preproc = "native_Seurat_LogNormalize", B_scpas = 2000L, n_shuffles = n_b2k,
      imputation = cfg$lbl_imp, alpha_setting = cfg$lbl_alp,
      n_zero_feat = sum(sb$zero_feat == 1L), n_nonzero_feat = nrow(nzb),
      n_fwer_calls = k_all,
      fwer_1s_pct = round(100.0 * k_all / nrow(sb), 1),
      fwer_ci95_lo = ci_all[1], fwer_ci95_hi = ci_all[2],
      cond_fwer_1s_pct = if (nrow(nzb) > 0L) round(100.0 * k_nz / nrow(nzb), 1) else NA_real_,
      cond_fwer_ci95_lo = ci_nz[1], cond_fwer_ci95_hi = ci_nz[2],
      mean_pct_called = round(mean(sb$pct_1s), 3),
      stringsAsFactors = FALSE
    )
    b2k_all[[length(b2k_all) + 1L]] <- rb
    cat(sprintf("  B2000 %s | %-12s | %-10s | 0f=%d/20 | FWER=%.1f%% [%.1f,%.1f] | cond=%.1f%% [%.1f,%.1f] | mean%%=%.3f%%\n",
                ds, rb$imputation, rb$alpha_setting, rb$n_zero_feat,
                rb$fwer_1s_pct, rb$fwer_ci95_lo, rb$fwer_ci95_hi,
                rb$cond_fwer_1s_pct, rb$cond_fwer_ci95_lo, rb$cond_fwer_ci95_hi,
                rb$mean_pct_called), flush = TRUE)
  }
  cat(sprintf("  Done %s B=2000 3-config in %.1fs\n", ds, proc.time()[["elapsed"]] - t0_b2k), flush = TRUE)
}

write.csv(do.call(rbind, raw_all), file.path(out_dir, "scpas_r1_r2_native_raw.csv"), row.names = FALSE)
write.csv(do.call(rbind, sum_all), file.path(out_dir, "scpas_r1_r2_native.csv"), row.names = FALSE)
write.csv(do.call(rbind, b2k_all), file.path(out_dir, "scpas_b2000_native.csv"), row.names = FALSE)
cat("\n=== Native scPAS benchmark and null audits complete ===\n", flush = TRUE)
