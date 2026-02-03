# ============================================================
# NUMERIC SHAP dependence plots — using ONLY objects you already have
# (final_model, dtest, X_test, test, numeric_vars, FIG_DIR)
# ============================================================

library(xgboost)
library(ggplot2)
library(scales)
library(data.table)

# ---- sanity checks ----
stopifnot(exists("final_model"))
stopifnot(exists("dtest"))
stopifnot(exists("X_test"))
stopifnot(exists("test"))
stopifnot(exists("numeric_vars"))
stopifnot(exists("FIG_DIR"))

if (!dir.exists(FIG_DIR)) dir.create(FIG_DIR, recursive = TRUE)

pretty_name <- function(x) gsub("_", " ", tools::toTitleCase(x))

# ------------------------------------------------------------
# 1) Compute SHAP contributions on TEST (log scale)
#    This returns a matrix: [n_obs x (n_features + bias)]
# ------------------------------------------------------------
S_test_raw <- predict(final_model, dtest, predcontrib = TRUE)

# Split into bias + per-feature SHAP
bias_test <- S_test_raw[, ncol(S_test_raw)]
shap_test <- S_test_raw[, -ncol(S_test_raw), drop = FALSE]

# Give SHAP columns the SAME names as your X_test columns
feature_names <- colnames(X_test)
colnames(shap_test) <- feature_names

# ------------------------------------------------------------
# 2) Build a merged dataset for plotting numeric SHAP
#    We want:
#      x-axis  = raw numeric values from test (human-readable scale)
#      y-axis  = exp(SHAP) where SHAP is from shap_test[, feature]
# ------------------------------------------------------------
# Check that your numeric vars exist in the test dataframe
missing_in_test <- setdiff(numeric_vars, names(test))
if (length(missing_in_test) > 0) {
  stop("These numeric_vars are missing in `test`: ", paste(missing_in_test, collapse = ", "))
}

# Check that your numeric vars exist as columns in the model matrix (X_test)
# (They should, since you kept them numeric, but this catches naming surprises.)
missing_in_xgb <- setdiff(numeric_vars, feature_names)
if (length(missing_in_xgb) > 0) {
  stop(
    "These numeric_vars are not feature names in X_test (so SHAP can't be found): ",
    paste(missing_in_xgb, collapse = ", "),
    "\nRun: head(feature_names) and check naming."
  )
}

# Create merged table: numeric values + matching SHAP columns (with _shap suffix)
merged <- as.data.table(test[, numeric_vars, drop = FALSE])

for (v in numeric_vars) {
  merged[[paste0(v, "_shap")]] <- shap_test[, v]
}

# ------------------------------------------------------------
# 3) Plot function
# ------------------------------------------------------------
plot_shap_dependence <- function(feature_name, merged_df) {
  
  feat_col <- feature_name
  shap_col <- paste0(feature_name, "_shap")
  
  if (!(feat_col %in% names(merged_df))) {
    cat("Skipping missing feature column:", feat_col, "\n")
    return(NULL)
  }
  if (!(shap_col %in% names(merged_df))) {
    cat("Skipping missing SHAP column:", shap_col, "\n")
    return(NULL)
  }
  
  plot_df <- merged_df[, .(x = get(feat_col), shap = get(shap_col))]
  plot_df[, mult_shap := exp(shap)]
  
  ggplot(plot_df, aes(x = x, y = mult_shap)) +
    geom_point(alpha = 0.15, size = 1) +
    geom_smooth(method = "loess", se = FALSE, colour = "red", linewidth = 1) +
    scale_x_continuous(labels = comma) +
    scale_y_continuous(labels = comma) +
    labs(
      title = paste("Multiplicative SHAP Effect —", pretty_name(feature_name)),
      x = pretty_name(feature_name),
      y = "Multiplicative SHAP Value (exp(SHAP))"
    ) +
    theme_minimal(base_size = 14) +
    theme(
      plot.title = element_text(face = "bold"),
      panel.grid.minor = element_blank()
    )
}

# ------------------------------------------------------------
# 4) Generate + save PDFs
# ------------------------------------------------------------
cat("\nProducing SHAP dependence plots for numeric variables...\n")

for (v in numeric_vars) {
  
  p <- plot_shap_dependence(v, merged_df = merged)
  if (is.null(p)) next
  
  print(p)
  
  out_file <- file.path(FIG_DIR, paste0("shap_", v, ".pdf"))
  ggsave(
    filename = out_file,
    plot = p,
    device = cairo_pdf,
    width = 8,
    height = 5,
    units = "in"
  )
  
  cat("Saved:", out_file, "\n")
}



# --------------------------------------------
# Duan's smearing estimator (training set)
# --------------------------------------------

# Log-scale predictions on training data
log_pred_train <- predict(final_model, dtrain_full)

# Log residuals
log_residuals_train <- y_train - log_pred_train

# Duan smearing factor
smearing_factor <- mean(exp(log_residuals_train), na.rm = TRUE)

smearing_factor








