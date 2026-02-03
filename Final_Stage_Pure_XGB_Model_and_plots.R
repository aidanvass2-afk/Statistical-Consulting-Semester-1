#the final model

library(xgboost)
library(Matrix)
library(data.table)
library(parallel)
library(ggplot2)
library(scales)

set.seed(67)  # fixes randomness so the same split + tuning results can be reproduced

# Folder used for saving all PDF figures (keeps outputs organised and repeatable)
FIG_DIR <- "C:/Users/alang/OneDrive - University College Cork/figures"
if (!dir.exists(FIG_DIR)) dir.create(FIG_DIR, recursive = TRUE)

# Small helper to save plots in a consistent format/size
save_pdf <- function(p, filename, w = 9, h = 5) {
  ggsave(
    filename = file.path(FIG_DIR, filename),
    plot = p,
    device = cairo_pdf,
    width = w,
    height = h,
    units = "in"
  )
  cat("Saved:", file.path(FIG_DIR, filename), "\n")
}

# ------------------------------------------------------------
# Evaluation metrics (kept in one place so every model is scored the same way)
# ------------------------------------------------------------

rmse_fn <- function(y, yhat) {
  idx <- is.finite(y) & is.finite(yhat)
  sqrt(mean((y[idx] - yhat[idx])^2))
}

mae_fn <- function(y, yhat) {
  idx <- is.finite(y) & is.finite(yhat)
  mean(abs(y[idx] - yhat[idx]))
}

# Ranking-style measure: checks whether higher predicted severities tend to be larger actual severities
gini_fn <- function(actual, pred) {
  idx <- is.finite(actual) & is.finite(pred)
  actual <- actual[idx]
  pred <- pred[idx]
  if (length(actual) == 0) return(NA_real_)
  
  ord <- order(pred)
  actual <- actual[ord]
  n <- length(actual)
  
  gini_num <- sum((2 * (1:n) - n - 1) * actual)
  gini_den <- n * sum(actual)
  if (gini_den == 0) return(NA_real_)
  
  gini_num / gini_den
}

normalized_gini_fn <- function(actual, pred) {
  # compares model ranking to the best possible ranking
  g_pred <- gini_fn(actual, pred)
  g_perf <- gini_fn(actual, actual)
  if (!is.finite(g_pred) || !is.finite(g_perf) || g_perf == 0) return(NA_real_)
  g_pred / g_perf
}

r2_fn <- function(y, yhat) {
  idx <- is.finite(y) & is.finite(yhat)
  y <- y[idx]; yhat <- yhat[idx]
  if (length(y) < 2) return(NA_real_)
  
  ss_res <- sum((y - yhat)^2)
  ss_tot <- sum((y - mean(y))^2)
  if (ss_tot == 0) return(NA_real_)
  
  1 - ss_res / ss_tot
}

corr_fn <- function(y, yhat) {
  idx <- is.finite(y) & is.finite(yhat)
  if (sum(idx) < 2) return(NA_real_)
  cor(y[idx], yhat[idx])
}

# Prints all metrics together in the same layout each time
evaluate_model <- function(actual_train, pred_train,
                           actual_test,  pred_test,
                           label = "MODEL") {
  
  cat("\n", label, "\n")
  
  cat("Train RMSE:", rmse_fn(actual_train, pred_train), "\n")
  cat("Test  RMSE:", rmse_fn(actual_test,  pred_test),  "\n")
  
  cat("Train MAE :", mae_fn(actual_train, pred_train), "\n")
  cat("Test  MAE :", mae_fn(actual_test,  pred_test),  "\n")
  
  cat("Train Gini:", gini_fn(actual_train, pred_train), "\n")
  cat("Test  Gini:", gini_fn(actual_test,  pred_test),  "\n")
  
  cat("Train Normalised Gini:", normalized_gini_fn(actual_train, pred_train), "\n")
  cat("Test  Normalised Gini:", normalized_gini_fn(actual_test,  pred_test),  "\n")
  
  cat("Train R²:", r2_fn(actual_train, pred_train), "\n")
  cat("Test  R²:", r2_fn(actual_test,  pred_test),  "\n")
  
  cat("Train Correlation:", corr_fn(actual_train, pred_train), "\n")
  cat("Test  Correlation :", corr_fn(actual_test,  pred_test),  "\n")
}

# ------------------------------------------------------------
# Data preparation: filter response, split train/test, define log response
# ------------------------------------------------------------

response <- "gross_amount_2025"

# Log model needs strictly positive severities; also remove NA/Inf
dat <- claims_enriched[
  is.finite(claims_enriched[[response]]) &
    claims_enriched[[response]] > 0,
]

# 70/30 split (repeatable because of set.seed)
n <- nrow(dat)
ix <- sample(seq_len(n), size = 0.7 * n)

train <- dat[ix, ]
test  <- dat[-ix, ]

# Fit is on log scale; everything else (plots/metrics) is eventually on euro scale again
train$log_gross <- log(train[[response]])
test$log_gross  <- log(test[[response]])

# ------------------------------------------------------------
# Feature setup: keep chosen variables numeric, one-hot encode the rest
# ------------------------------------------------------------

numeric_vars <- c(
  "vehicle_value",
  "ncd_level",
  "num_drivers",
  "reported_mileage",
  "vehicle_age",
  "years_licensed"
)

# Force these to numeric so model.matrix doesn't treat them as factors by accident
train[, numeric_vars] <- lapply(train[, numeric_vars, drop = FALSE], as.numeric)
test[,  numeric_vars] <- lapply(test[,  numeric_vars, drop = FALSE], as.numeric)

# Build sparse design matrices:
# - numeric_vars included explicitly
# - "+ . " brings in all remaining columns
# - remove original response and intercept
formula_xgb <- as.formula(
  paste(
    "log_gross ~",
    paste(numeric_vars, collapse = " + "),
    "+ . - gross_amount_2025 - 1"
  )
)

# build training matrix
X_train <- sparse.model.matrix(formula_xgb, data = train)

# build test matrix using TRAIN factor levels - FIXED
train_terms <- terms(formula_xgb, data = train)
X_test <- sparse.model.matrix(
  formula_xgb,
  data = test,
  xlev = .getXlevels(train_terms, train)
)

# force identical columns + order (required by xgboost)
X_test <- X_test[, colnames(X_train), drop = FALSE]

y_train <- train$log_gross
y_test  <- test$log_gross

dtrain_full <- xgb.DMatrix(X_train, label = y_train)
dtest       <- xgb.DMatrix(X_test,  label = y_test)


# ------------------------------------------------------------
# Hyperparameter tuning: random search + CV + early stopping
# ------------------------------------------------------------

kfold       <- 3
n_trials    <- 20
nrounds_max <- 3000
early_stop  <- 30
tune_n      <- 10000

nthread <- max(1, detectCores() - 1)

# Subsample used for tuning to keep runtime reasonable
ix_tune <- sample(seq_len(nrow(X_train)), size = min(tune_n, nrow(X_train)))
dtrain_tune <- xgb.DMatrix(X_train[ix_tune, ], label = y_train[ix_tune])

# One parameter set per trial; per-trial seed makes the search reproducible
make_params <- function(seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  
  list(
    booster = "gbtree",
    objective = "reg:squarederror",
    eval_metric = "rmse",
    tree_method = "hist",
    nthread = nthread,
    
    eta = runif(1, 0.03, 0.12),
    max_depth = sample(3:8, 1),
    min_child_weight = runif(1, 2, 20),
    
    subsample = runif(1, 0.7, 1.0),
    colsample_bytree = runif(1, 0.7, 1.0),
    
    gamma = runif(1, 0, 5),
    lambda = 10^runif(1, -2, 1),
    alpha  = 10^runif(1, -3, 0)
  )
}

results <- data.table(trial = integer(), cv_rmse = numeric(), best_iteration = integer())
params_list <- vector("list", n_trials)

# For each trial:
# - run CV
# - record best CV RMSE and the boosting round where it occurred
for (i in seq_len(n_trials)) {
  params <- make_params(seed = 67 + i)
  params_list[[i]] <- params
  
  cv <- xgb.cv(
    params = params,
    data = dtrain_tune,
    nrounds = nrounds_max,
    nfold = kfold,
    early_stopping_rounds = early_stop,
    verbose = 0
  )
  
  results <- rbind(
    results,
    data.table(
      trial = i,
      cv_rmse = min(cv$evaluation_log$test_rmse_mean),
      best_iteration = cv$best_iteration
    )
  )
}

# Best trial = lowest CV RMSE
setorder(results, cv_rmse)
best_params  <- params_list[[results$trial[1]]]
best_nrounds <- results$best_iteration[1]

# Refit final model on all training rows using chosen params + chosen number of trees
final_model <- xgb.train(
  params = best_params,
  data = dtrain_full,
  nrounds = best_nrounds
)

# ------------------------------------------------------------
# Prediction on log scale, then back to euro scale using smearing
# ------------------------------------------------------------

log_pred_train <- predict(final_model, dtrain_full)
log_pred_test  <- predict(final_model, dtest)

# Smearing factor corrects retransformation bias when moving from log scale to euro scale
res_log_train <- y_train - log_pred_train
smear_factor  <- mean(exp(res_log_train))

pred_train <- exp(log_pred_train) * smear_factor
pred_test  <- exp(log_pred_test)  * smear_factor

actual_train <- train[[response]]
actual_test  <- test[[response]]

evaluate_model(
  actual_train = actual_train,
  pred_train   = pred_train,
  actual_test  = actual_test,
  pred_test    = pred_test,
  label = "Pure XGBoost (Fast Tuned)"
)

# ------------------------------------------------------------
# Diagnostics on test set: calibration, scatter, residual patterns
# ------------------------------------------------------------

test_diag <- data.table(
  pred   = pred_test,
  actual = actual_test
)

# Calibration by predicted decile:
# each decile groups policies by predicted severity level, then compares mean actual vs mean predicted
q_breaks <- unique(quantile(test_diag$pred, probs = seq(0, 1, 0.1), na.rm = TRUE))
if (length(q_breaks) < 3) stop("Not enough unique predicted values to form deciles (too many ties).")

test_diag[, decile := cut(pred, breaks = q_breaks, include.lowest = TRUE)]

calib_deciles <- test_diag[, .(
  n              = .N,
  mean_pred      = mean(pred, na.rm = TRUE),
  mean_actual    = mean(actual, na.rm = TRUE),
  ratio_act_pred = mean(actual, na.rm = TRUE) / mean(pred, na.rm = TRUE)
), by = decile][order(decile)]

cat("\n===== CALIBRATION BY DECILE (TEST) — PURE XGB =====\n")
print(calib_deciles)

p_ratio <- ggplot(calib_deciles, aes(x = decile, y = ratio_act_pred, group = 1)) +
  geom_hline(yintercept = 1, linetype = "dashed", colour = "red") +
  geom_point(size = 2) +
  geom_line() +
  labs(
    title = "Calibration by decile (test): mean(actual) / mean(predicted)",
    x = "Predicted severity decile",
    y = "Ratio"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    axis.text.x = element_text(angle = 45, hjust = 1),
    panel.grid.minor = element_blank()
  )

print(p_ratio)
save_pdf(p_ratio, "xgb_calibration_ratio_deciles.pdf", w = 10, h = 5)

# Actual vs predicted (zoomed): avoid a handful of extreme claims flattening the plot
x_lim <- quantile(test_diag$pred,   probs = c(0.01, 0.99), na.rm = TRUE)
y_lim <- quantile(test_diag$actual, probs = c(0.01, 0.99), na.rm = TRUE)

p_actpred_zoom <- ggplot(test_diag, aes(x = pred, y = actual)) +
  geom_point(aes(colour = "Policies"), alpha = 0.25, size = 1) +
  geom_abline(aes(linetype = "45° line (perfect)"), intercept = 0, slope = 1,
              colour = "red", linewidth = 1) +
  geom_smooth(aes(colour = "Linear fit"), method = "lm", se = FALSE, linewidth = 1) +
  coord_cartesian(xlim = x_lim, ylim = y_lim) +
  scale_x_continuous(labels = comma) +
  scale_y_continuous(labels = comma) +
  labs(
    title = "Actual vs predicted severity (test) — zoomed (1%–99%)",
    x = "Predicted severity (€)",
    y = "Actual severity (€)",
    colour = "",
    linetype = ""
  ) +
  theme_minimal(base_size = 14) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank()
  )

print(p_actpred_zoom)
save_pdf(p_actpred_zoom, "xgb_actual_vs_pred_test_zoom.pdf", w = 8, h = 5)

# Residual plot on log scale: shows whether errors depend on predicted level
log_diag <- data.table(
  log_pred   = log_pred_test,
  log_actual = y_test
)
log_diag[, log_resid := log_actual - log_pred]

p_log_resid <- ggplot(log_diag, aes(x = log_pred, y = log_resid)) +
  geom_point(alpha = 0.25, size = 1) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "red") +
  geom_smooth(method = "loess", se = FALSE, colour = "blue", linewidth = 1) +
  labs(
    title = "Log residuals vs log predicted (test)",
    x = "Predicted log(severity)",
    y = "Residual = log(actual) − log(predicted)"
  ) +
  theme_minimal(base_size = 14) +
  theme(panel.grid.minor = element_blank())

print(p_log_resid)
save_pdf(p_log_resid, "xgb_log_residuals_vs_logpred_test.pdf", w = 8, h = 5)

# ------------------------------------------------------------
# SHAP contributions on test set (categorical dummy variables only)
# ------------------------------------------------------------

# predcontrib returns one column per feature + a final "bias" column
S_test_raw <- predict(final_model, dtest, predcontrib = TRUE)

bias_test <- S_test_raw[, ncol(S_test_raw)]
shap_test <- S_test_raw[, -ncol(S_test_raw), drop = FALSE]
feature_names <- colnames(X_test)

# Identify dummy columns as those that only take values 0/1 in the design matrix
is_dummy <- function(x) {
  u <- unique(x[is.finite(x)])
  length(u) <= 2 && all(u %in% c(0, 1))
}

dummy_idx <- vapply(
  seq_len(ncol(X_test)),
  function(j) is_dummy(as.numeric(X_test[, j])),
  logical(1)
)

dummy_features <- feature_names[dummy_idx]

# For each dummy column:
# - look only at policies where that level is active (x = 1)
# - summarise SHAP on the log scale using a median (robust to outliers)
# - exp(median_shap) gives a multiplicative factor interpretation
shap_cat <- data.table(
  Feature = dummy_features,
  Active_Policies = integer(length(dummy_features)),
  Median_SHAP_Log = numeric(length(dummy_features)),
  Multiplicative_Effect = numeric(length(dummy_features))
)

for (i in seq_along(dummy_features)) {
  
  j <- match(dummy_features[i], feature_names)
  xj <- X_test[, j]
  idx_active <- which(xj != 0)
  
  shap_cat$Active_Policies[i] <- length(idx_active)
  
  if (length(idx_active) > 0) {
    med_log <- median(shap_test[idx_active, j])
    shap_cat$Median_SHAP_Log[i] <- med_log
    shap_cat$Multiplicative_Effect[i] <- exp(med_log)
  } else {
    shap_cat$Median_SHAP_Log[i] <- NA_real_
    shap_cat$Multiplicative_Effect[i] <- NA_real_
  }
}

# Remove very low support levels so the table doesn't include unstable estimates
min_support <- 50
shap_cat <- shap_cat[Active_Policies >= min_support]

# Make names more readable for printing
shap_cat[, Feature := gsub("_", " ", Feature)]

# Order by effect size so biggest decreases/increases are easy to see
setorder(shap_cat, Multiplicative_Effect)

cat("\n=========== Multiplicative SHAP Effects (Categorical Variables) ===========\n")
print(
  shap_cat[, .(
    Feature,
    Active_Policies,
    Multiplicative_Effect = round(Multiplicative_Effect, 3)
  )],
  row.names = FALSE
)

# Baseline term from SHAP output: exp(bias) is the baseline multiplier on the original scale
baseline_mult <- exp(bias_test[1])
cat("\nBaseline multiplicative factor (exp(bias)):", round(baseline_mult, 3), "\n")

# ------------------------------------------------------------
# Feature importance + final tuning output (useful for appendix/audit trail)
# ------------------------------------------------------------

# Uses the fitted model object (final_model)
importance <- xgb.importance(
  model = final_model,
  feature_names = colnames(X_train)
)
print(importance)

# Save the final chosen parameters and number of boosting rounds
best_trial <- results$trial[1]
final_params <- params_list[[best_trial]]
final_nrounds <- best_nrounds

final_param_table <- data.frame(
  Parameter = c(names(final_params), "nrounds"),
  Value     = c(unlist(final_params), final_nrounds),
  row.names = NULL
)
print(final_param_table)

# ============================================================
# NUMERIC SHAP dependence plots
# ============================================================

pretty_name <- function(x) gsub("_", " ", tools::toTitleCase(x))

# Compute SHAP contributions on TEST (log scale)
S_test_raw <- predict(final_model, dtest, predcontrib = TRUE)

# Split into bias + per-feature SHAP
bias_test <- S_test_raw[, ncol(S_test_raw)]
shap_test <- S_test_raw[, -ncol(S_test_raw), drop = FALSE]

# Give SHAP columns the SAME names as your X_test columns
feature_names <- colnames(X_test)
colnames(shap_test) <- feature_names

# Check that your numeric vars exist in the test dataframe
missing_in_test <- setdiff(numeric_vars, names(test))
if (length(missing_in_test) > 0) {
  stop("These numeric_vars are missing in `test`: ", paste(missing_in_test, collapse = ", "))
}

# Check that your numeric vars exist as columns in the model matrix (X_test)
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

# Plot function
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

# Generate + save PDFs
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

cat("\nDuan's smearing factor:", smearing_factor, "\n")