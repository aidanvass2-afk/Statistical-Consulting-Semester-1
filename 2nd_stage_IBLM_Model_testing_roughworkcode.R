#implemented after the first model comparison between the hybrid model and gamma glm



# ==================================================================================
# INTERPRETABLE BOOSTED LINEAR MODEL (IBLM) FOR INSURANCE SEVERITY
# Combining GLM interpretability with XGBoost performance
# ==================================================================================

# ==================================================================================
# PACKAGE INSTALLATION (run once if you don't have these packages)
# ==================================================================================

# List of required packages
required_packages <- c(
  "xgboost",      # Gradient boosting
  "tidyverse",    # Data manipulation (includes dplyr, ggplot2, tidyr, etc.)
  "MASS",         # Statistical functions (usually pre-installed)
  "Matrix",       # Sparse matrices (usually pre-installed)
  "data.table",   # Fast data manipulation
  "patchwork",    # Combining ggplot2 plots
  "evir"          # Extreme value analysis
)

# Check which packages are not installed
missing_packages <- required_packages[!(required_packages %in% installed.packages()[,"Package"])]

# Install missing packages
if(length(missing_packages) > 0) {
  cat("Installing missing packages:", paste(missing_packages, collapse = ", "), "\n")
  install.packages(missing_packages, dependencies = TRUE)
} else {
  cat("All required packages are already installed!\n")
}

# Load libraries
library(xgboost)
library(tidyverse)
library(MASS)
library(Matrix)
library(data.table)
library(patchwork)
library(evir)
set.seed(67)

# Ensure dplyr::select is used (avoid conflicts)
select <- dplyr::select

# ==================================================================================
# HELPER FUNCTIONS
# ==================================================================================

# Train XGBoost model with validation
train_XGB <- function(x, y, vdt = NULL, params = list(), nrounds = 3000) {
  dtrain <- xgb.DMatrix(data = as.matrix(x), label = y)
  
  watchlist <- list(train = dtrain)
  if (!is.null(vdt)) {
    dval <- xgb.DMatrix(data = as.matrix(vdt$x), label = vdt$y)
    watchlist <- list(train = dtrain, val = dval)
  }
  
  default_params <- list(
    eta = 0.05,
    max_depth = 6,
    subsample = 0.8,
    colsample_bytree = 0.8
  )
  
  params <- modifyList(default_params, params)
  
  model <- xgb.train(
    params = params,
    data = dtrain,
    nrounds = nrounds,
    watchlist = watchlist,
    early_stopping_rounds = 50,
    verbose = 1,
    print_every_n = 100
  )
  
  return(model)
}

# Train multiplicative GLM-XGB ensemble
train_multipl_GLM_XGB <- function(glm_model, params, x, y, vdt) {
  
  # Get GLM predictions
  glm_pred_train <- predict(glm_model, newdata = x, type = "response")
  glm_pred_val <- predict(glm_model, newdata = vdt$x_val, type = "response")
  
  # Calculate residuals on log scale (multiplicative corrections)
  log_ratio_train <- log(y / glm_pred_train)
  log_ratio_val <- log(vdt$y_val / glm_pred_val)
  
  # Calculate smearing factor from training residuals
  smear_factor <- mean(exp(log_ratio_train))
  cat("Training smearing factor:", smear_factor, "\n")
  
  # Convert data to matrix format (handle factors)
  x_matrix <- model.matrix(~ . - 1, data = x)
  x_val_matrix <- model.matrix(~ . - 1, data = vdt$x_val)
  
  # Train XGBoost on log ratios
  dtrain <- xgb.DMatrix(data = x_matrix, label = log_ratio_train)
  dval <- xgb.DMatrix(data = x_val_matrix, label = log_ratio_val)
  
  default_params <- list(
    objective = "reg:squarederror",
    eval_metric = "rmse",
    eta = 0.05,
    max_depth = 3,
    subsample = 0.7,
    colsample_bytree = 0.7,
    base_score = 0  # Start from 0 since we're modeling log corrections
  )
  
  params <- modifyList(default_params, params)
  
  xgb_model <- xgb.train(
    params = params,
    data = dtrain,
    nrounds = 3000,
    watchlist = list(train = dtrain, val = dval),
    early_stopping_rounds = 50,
    verbose = 1,
    print_every_n = 100
  )
  
  # Return ensemble object with smearing factor
  ensemble <- list(
    glm_model = glm_model,
    xgb_model = xgb_model,
    glm_pred_train = glm_pred_train,
    smear_factor = smear_factor,
    type = "multiplicative"
  )
  
  class(ensemble) <- "IBLM"
  return(ensemble)
}

# Predict with IBLM
predict.IBLM <- function(model, dt) {
  glm_pred <- predict(model$glm_model, newdata = dt, type = "response")
  
  # Convert to matrix format (handle factors)
  dt_matrix <- model.matrix(~ . - 1, data = dt)
  xgb_correction <- predict(model$xgb_model, xgb.DMatrix(dt_matrix))
  
  # Multiplicative: GLM * exp(XGB_correction) * smearing_factor
  final_pred <- glm_pred * exp(xgb_correction) * model$smear_factor
  return(final_pred)
}

# SHAP-based explainer for IBLM
explain_IBLM <- function(model, data, sample_frac = 0.2) {
  
  # Sample data for efficiency
  if (sample_frac < 1) {
    data <- data %>% sample_frac(sample_frac)
  }
  
  # Convert to matrix format (handle factors)
  data_matrix <- model.matrix(~ . - 1, data = data)
  
  # Get SHAP values from XGBoost component
  dmat <- xgb.DMatrix(data_matrix)
  shap_values <- predict(model$xgb_model, dmat, predcontrib = TRUE)
  
  # Extract bias and contributions
  bias <- shap_values[, ncol(shap_values)]
  shap_contribs <- shap_values[, -ncol(shap_values), drop = FALSE]
  
  # Map back to original column names
  colnames(shap_contribs) <- colnames(data_matrix)
  
  # Get GLM coefficients
  glm_betas <- coef(model$glm_model)
  
  explainer <- list(
    shap_values = shap_contribs,
    bias = bias,
    glm_betas = glm_betas,
    data = data,
    data_matrix = data_matrix,
    model = model
  )
  
  class(explainer) <- "IBLM_explainer"
  return(explainer)
}

# Extract top beta corrections
extract_beta_corrections <- function(explainer, n = 10) {
  # Calculate median absolute SHAP value for each feature
  median_abs_shap <- apply(abs(explainer$shap_values), 2, median)
  top_features <- names(sort(median_abs_shap, decreasing = TRUE)[1:n])
  
  corrections <- data.frame(
    feature = top_features,
    median_abs_correction = median_abs_shap[top_features],
    mean_correction = apply(explainer$shap_values[, top_features], 2, mean)
  )
  
  return(corrections)
}

# Overall correction density
plot_overall_correction <- function(explainer) {
  total_correction <- rowSums(explainer$shap_values)
  
  ggplot(data.frame(correction = total_correction), aes(x = correction)) +
    geom_density(fill = "steelblue", alpha = 0.6) +
    geom_vline(xintercept = 0, linetype = "dashed", color = "red") +
    labs(title = "Overall XGBoost Correction Distribution",
         x = "Log Correction (additive to GLM)",
         y = "Density") +
    theme_minimal()
}

# SHAP density for specific variable
plot_shap_density <- function(explainer, varname) {
  if (!(varname %in% colnames(explainer$shap_values))) {
    stop(paste("Variable", varname, "not found"))
  }
  
  shap_var <- explainer$shap_values[, varname]
  
  ggplot(data.frame(shap = shap_var), aes(x = shap)) +
    geom_density(fill = "coral", alpha = 0.6) +
    geom_vline(xintercept = 0, linetype = "dashed", color = "red") +
    labs(title = paste("SHAP Correction:", varname),
         x = "Log Correction",
         y = "Density") +
    theme_minimal()
}

# SHAP scatter plot
plot_shap_scatter <- function(explainer, varname, color_var = NULL) {
  if (!(varname %in% colnames(explainer$data))) {
    stop(paste("Variable", varname, "not found"))
  }
  
  plot_data <- data.frame(
    x = explainer$data[[varname]],
    shap = explainer$shap_values[, varname]
  )
  
  p <- ggplot(plot_data, aes(x = x, y = shap))
  
  if (!is.null(color_var) && color_var %in% colnames(explainer$data)) {
    plot_data$color <- explainer$data[[color_var]]
    p <- ggplot(plot_data, aes(x = x, y = shap, color = color))
  }
  
  p + geom_point(alpha = 0.5) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
    labs(title = paste("SHAP Dependence:", varname),
         x = varname,
         y = "SHAP Value (Log Correction)") +
    theme_minimal()
}

# Performance metrics
calculate_metrics <- function(actual, predicted) {
  idx <- is.finite(actual) & is.finite(predicted)
  actual <- actual[idx]
  predicted <- predicted[idx]
  
  rmse <- sqrt(mean((actual - predicted)^2))
  mae <- mean(abs(actual - predicted))
  
  # Gini coefficient
  ord <- order(predicted)
  actual_sorted <- actual[ord]
  n <- length(actual_sorted)
  gini <- sum((2 * (1:n) - n - 1) * actual_sorted) / (n * sum(actual_sorted))
  
  # Normalized Gini
  perfect_gini <- sum((2 * (1:n) - n - 1) * sort(actual)) / (n * sum(actual))
  norm_gini <- gini / perfect_gini
  
  # R-squared
  ss_res <- sum((actual - predicted)^2)
  ss_tot <- sum((actual - mean(actual))^2)
  r2 <- 1 - ss_res / ss_tot
  
  list(
    RMSE = rmse,
    MAE = mae,
    Gini = gini,
    Normalized_Gini = norm_gini,
    R2 = r2,
    Correlation = cor(actual, predicted)
  )
}

# ==================================================================================
# LOAD AND PREPARE DATA (assuming your existing preprocessing)
# ==================================================================================

# Load your preprocessed claims_enriched data
# This assumes you've already run your preprocessing steps

# Recreate splits to ensure validation set
set.seed(67)
n <- nrow(claims_enriched)
split_idx <- sample(c("train", "validate", "test"), 
                    size = n, 
                    replace = TRUE, 
                    prob = c(0.7, 0.15, 0.15))

splits <- list(
  train = claims_enriched[split_idx == "train", ],
  validate = claims_enriched[split_idx == "validate", ],
  test = claims_enriched[split_idx == "test", ]
)

# Define predictors and response
response <- "gross_amount_2025"
predictors <- setdiff(names(claims_enriched), c(response, "cpi_year"))  # Exclude cpi_year

# ==================================================================================
# BASELINE GLM
# ==================================================================================

cat("\n=== Training Baseline Gamma GLM ===\n")

formula <- as.formula(paste(response, "~", paste(predictors, collapse = " + ")))

base_glm <- glm(
  formula,
  data = splits$train,
  family = Gamma(link = "log")
)

# Backward selection
base_glm <- stepAIC(base_glm, direction = "backward", trace = FALSE)

cat("\nGLM Summary:\n")
print(summary(base_glm))

# ==================================================================================
# PURE XGBOOST MODEL
# ==================================================================================

cat("\n=== Training Pure XGBoost Model ===\n")

# Prepare data matrices for XGBoost
train_x <- splits$train[, predictors, drop = FALSE]
validate_x <- splits$validate[, predictors, drop = FALSE]

# Convert factor columns to numeric for XGBoost
train_x_matrix <- model.matrix(~ . - 1, data = train_x)
validate_x_matrix <- model.matrix(~ . - 1, data = validate_x)

XGB_model <- train_XGB(
  x = as.data.frame(train_x_matrix),
  y = log(splits$train[[response]]),  # Log scale for severity
  vdt = list(
    x = as.data.frame(validate_x_matrix),
    y = log(splits$validate[[response]])
  ),
  params = list(
    objective = "reg:squarederror",
    eval_metric = "rmse"
  )
)

# ==================================================================================
# IBLM (INTERPRETABLE BOOSTED LINEAR MODEL)
# ==================================================================================

cat("\n=== Training IBLM (GLM + XGBoost Ensemble) ===\n")

# Prepare predictor matrices
train_pred <- splits$train[, predictors, drop = FALSE]
validate_pred <- splits$validate[, predictors, drop = FALSE]

IBLM <- train_multipl_GLM_XGB(
  glm_model = base_glm,
  params = list(
    objective = "reg:squarederror",
    eval_metric = "rmse"
  ),
  x = train_pred,
  y = splits$train[[response]],
  vdt = list(
    x_val = validate_pred,
    y_val = splits$validate[[response]]
  )
)

# ==================================================================================
# CREATE EXPLAINER
# ==================================================================================

cat("\n=== Creating IBLM Explainer ===\n")

explainer <- explain_IBLM(
  model = IBLM,
  data = splits$test[, predictors, drop = FALSE],
  sample_frac = 0.3  # Use 30% of test for SHAP analysis
)

# ==================================================================================
# PREDICTIONS AND EVALUATION
# ==================================================================================

cat("\n=== Generating Predictions ===\n")

# Calculate smearing factors for GLM and XGB
cat("\n--- Calculating Smearing Factors ---\n")

# GLM smearing factor
glm_train_pred <- predict(base_glm, splits$train, type = "response")
glm_train_resid <- log(splits$train[[response]] / glm_train_pred)
glm_smear <- mean(exp(glm_train_resid))
cat("GLM smearing factor:", glm_smear, "\n")

# XGB smearing factor
xgb_train_pred_log <- predict(XGB_model, xgb.DMatrix(train_x_matrix))
xgb_train_pred <- exp(xgb_train_pred_log)
xgb_train_resid <- log(splits$train[[response]] / xgb_train_pred)
xgb_smear <- mean(exp(xgb_train_resid))
cat("XGB smearing factor:", xgb_smear, "\n")
cat("IBLM smearing factor:", IBLM$smear_factor, "\n")

# Prepare test data matrix for XGBoost
test_pred <- splits$test[, predictors, drop = FALSE]
test_x_matrix <- model.matrix(~ . - 1, data = test_pred)

test_results <- splits$test %>%
  mutate(
    homog = mean(splits$train[[response]]),
    GLM = predict(base_glm, splits$test, type = "response") * glm_smear,
    XGB = exp(predict(XGB_model, xgb.DMatrix(test_x_matrix))) * xgb_smear,
    IBLM = predict.IBLM(IBLM, test_pred)
  )

# Calculate metrics for all models
models <- c("homog", "GLM", "XGB", "IBLM")
metrics_list <- lapply(models, function(m) {
  calculate_metrics(test_results[[response]], test_results[[m]])
})
names(metrics_list) <- models

# Print comparison table
cat("\n=== MODEL PERFORMANCE COMPARISON (TEST SET) ===\n")
metrics_df <- do.call(rbind, lapply(names(metrics_list), function(m) {
  data.frame(
    Model = m,
    RMSE = metrics_list[[m]]$RMSE,
    MAE = metrics_list[[m]]$MAE,
    Gini = metrics_list[[m]]$Gini,
    Norm_Gini = metrics_list[[m]]$Normalized_Gini,
    R2 = metrics_list[[m]]$R2,
    Correlation = metrics_list[[m]]$Correlation
  )
}))
print(metrics_df)

# ==================================================================================
# INTERPRETABILITY ANALYSIS
# ==================================================================================

cat("\n=== TOP BETA CORRECTIONS ===\n")
top_corrections <- extract_beta_corrections(explainer, n = 10)
print(top_corrections)

# Overall correction distribution
cat("\n=== Overall Correction Distribution ===\n")
p_overall <- plot_overall_correction(explainer)
print(p_overall)

# SHAP densities for top continuous variables
cat("\n=== SHAP Correction Densities (Continuous Variables) ===\n")

# Identify numeric predictors
numeric_preds <- names(splits$test[, predictors, drop = FALSE] %>% select(where(is.numeric)))
top_numeric <- head(numeric_preds, 5)

shap_density_plots <- lapply(top_numeric, function(var) {
  if (var %in% colnames(explainer$data)) {
    plot_shap_density(explainer, var)
  }
})
shap_density_plots <- shap_density_plots[!sapply(shap_density_plots, is.null)]

if (length(shap_density_plots) > 0) {
  combined_plot <- wrap_plots(shap_density_plots, ncol = 2)
  print(combined_plot)
}

# SHAP scatter plots
cat("\n=== SHAP Dependence Plots ===\n")

if (length(numeric_preds) >= 2) {
  p_scatter1 <- plot_shap_scatter(explainer, numeric_preds[1], 
                                  color_var = if(length(numeric_preds) >= 2) numeric_preds[2] else NULL)
  print(p_scatter1)
  
  if (length(numeric_preds) >= 3) {
    p_scatter2 <- plot_shap_scatter(explainer, numeric_preds[2], 
                                    color_var = numeric_preds[3])
    print(p_scatter2)
  }
}

# ==================================================================================
# CALIBRATION ANALYSIS
# ==================================================================================

cat("\n=== CALIBRATION BY DECILE (IBLM) ===\n")

test_dt <- data.table(test_results)
test_dt[, decile := cut(
  IBLM,
  breaks = quantile(IBLM, probs = seq(0, 1, 0.1)),
  include.lowest = TRUE
)]

calib_table <- test_dt[, .(
  n = .N,
  mean_pred = mean(IBLM),
  mean_actual = mean(get(response)),
  ratio = mean(get(response)) / mean(IBLM)
), by = decile][order(decile)]

print(calib_table)

# ==================================================================================
# ACTUAL VS EXPECTED ANALYSIS
# ==================================================================================

# If you have a continuous variable like DrivAge equivalent, create A vs E chart
if ("years_licensed" %in% predictors) {
  cat("\n=== Actual vs Expected by Years Licensed ===\n")
  
  test_dt[, years_lic_tiles := cut(
    years_licensed,
    breaks = quantile(years_licensed, probs = seq(0, 1, 0.1)),
    include.lowest = TRUE
  )]
  
  ave_data <- test_dt[, .(
    actual = mean(get(response)),
    GLM = mean(GLM),
    XGB = mean(XGB),
    IBLM = mean(IBLM)
  ), by = years_lic_tiles]
  
  ave_long <- pivot_longer(ave_data, cols = c("actual", "GLM", "XGB", "IBLM"),
                           names_to = "model", values_to = "value")
  
  p_ave <- ggplot(ave_long, aes(x = years_lic_tiles, y = value, color = model, group = model)) +
    geom_line() +
    geom_point() +
    theme_minimal() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
    labs(title = "Actual vs Expected by Years Licensed",
         x = "Years Licensed (Deciles)",
         y = "Average Severity") +
    scale_color_manual(values = c("actual" = "black", "GLM" = "blue", 
                                  "XGB" = "red", "IBLM" = "green"))
  print(p_ave)
}

cat("\n=== IBLM Analysis Complete ===\n")
cat("\nThe IBLM combines GLM interpretability with XGBoost performance.\n")
cat("XGBoost corrections are applied multiplicatively to GLM predictions.\n")
cat("SHAP values show how XGBoost adjusts GLM predictions for each observation.\n")