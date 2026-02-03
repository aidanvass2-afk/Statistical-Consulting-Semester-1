# ============================================================================
# COPULA MODELING: Frequency-Severity Dependence (FIXED VERSION)
# ============================================================================
# PURPOSE: This script fits copulas to model the dependence between:
#          - Frequency: Negative Binomial GLM predictions (number of claims)
#          - Severity: XGBoost predictions (average claim amount per policy)
#
# METHODOLOGY: Uses copula theory to model the joint distribution while
#              preserving individual marginal distributions
#
# AUTHOR: [Add your name]
# DATE: [Add date]
# ============================================================================

# Load required libraries for copula modeling and data manipulation
library(copula)         # Core copula functions
library(VineCopula)     # Advanced copula models
library(ggplot2)        # Visualization
library(dplyr)          # Data manipulation
library(gridExtra)      # Arranging multiple plots
library(xgboost)        # Gradient boosting for severity predictions
library(Matrix)         # Sparse matrix operations
library(data.table)     # Efficient data handling

# ============================================================================
# PREREQUISITE: Variables from severity model
# ============================================================================
# AUDIT NOTE: These variables should already be defined from running the
#             severity model script. They are essential for consistency
#             between the severity model and copula fitting.
#
# Required objects:
# - final_model: the fitted XGBoost model for claim severity
# - smear_factor: Duan's smearing correction factor (for back-transforming log predictions)
# - numeric_vars: vector of numeric variable names used in modeling
# - formula_xgb: the model formula used in XGBoost
# - response: name of the response variable ("gross_amount_2025")
# - X_train: the training feature matrix (for ensuring column consistency)

# Default variable definitions (in case not already loaded)
if (!exists("numeric_vars")) {
  numeric_vars <- c(
    "vehicle_value", "ncd_level", "num_drivers",
    "reported_mileage", "vehicle_age", "years_licensed"
  )
}

if (!exists("response")) {
  response <- "gross_amount_2025"
}

# Construct the XGBoost formula if not already defined
# AUDIT NOTE: Formula excludes the response variable and ID variables,
#             while including all other predictors
if (!exists("formula_xgb")) {
  id_vars <- c("policy_id")
  formula_xgb <- as.formula(
    paste(
      "log_gross ~",
      paste(numeric_vars, collapse = " + "),
      "+ .",
      paste(paste0("- ", c(response, id_vars)), collapse = " "),
      "- 1"  # No intercept (handled by XGBoost internally)
    )
  )
}

# ============================================================================
# STEP 1: PREPARE DATA AT POLICY LEVEL
# ============================================================================
# AUDIT NOTE: Copula modeling requires data at the policy level, aggregating
#             claim-level information. This step verifies all required models
#             exist and prepares the foundation for copula fitting.

# Verify that the required frequency model exists
if (!exists("nb_combined")) {
  stop("nb_combined model not found. Please run your frequency model first.")
}

# Verify that the required severity model exists
if (!exists("final_model")) {
  stop("final_model (XGBoost) not found. Please run your severity model first.")
}

# Verify that the smearing factor exists
if (!exists("smear_factor")) {
  stop("smear_factor not found. Please run your severity model first.")
}

# Verify that the training feature matrix exists (needed for column alignment)
if (!exists("X_train")) {
  stop("X_train not found. Please ensure it's saved from your severity model script.")
}

cat("\n=== COPULA FITTING: STARTING ===\n\n")

# Generate frequency predictions for all policies using the NB model
# AUDIT NOTE: pred_frequency represents the expected number of claims per policy
policies_clean$pred_frequency <- predict(nb_combined, 
                                         newdata = policies_clean, 
                                         type = "response")

# Calculate observed frequency and severity at the policy level
# AUDIT NOTE: This aggregation is necessary because:
#             1) Policies may have multiple claims
#             2) We need one observation per policy for copula fitting
policy_claim_counts <- claims_enriched %>%
  group_by(policy_id) %>%
  summarise(
    n_claims_actual = n(),  # Actual number of claims for this policy
    mean_severity_actual = mean(gross_amount_2025, na.rm = TRUE),  # Average claim amount
    total_severity_actual = sum(gross_amount_2025, na.rm = TRUE)   # Total claim amount
  )

# ============================================================================
# STEP 2: GET SEVERITY PREDICTIONS FOR ALL CLAIMS
# ============================================================================
# AUDIT NOTE: We need to predict severity for every claim in order to
#             aggregate these predictions to the policy level. This ensures
#             consistency with the trained XGBoost model.

cat("Generating severity predictions for all claims...\n")

# Filter claims to only those with valid, positive gross amounts
# AUDIT NOTE: Claims with missing or non-positive amounts cannot be predicted
#             by a model trained on log-transformed severity
claims_for_prediction <- claims_enriched[
  is.finite(claims_enriched$gross_amount_2025) &
    claims_enriched$gross_amount_2025 > 0,
]

cat("  - Claims to predict:", nrow(claims_for_prediction), "\n")

# Convert numeric variables to numeric type explicitly
# AUDIT NOTE: This ensures data types match the training data
claims_for_prediction[, numeric_vars] <- lapply(
  claims_for_prediction[, numeric_vars, drop = FALSE], 
  as.numeric
)

# CRITICAL: Add log_gross column (needed for formula even though not used)
# AUDIT NOTE: The formula expects this column, even though the actual values
#             won't be used in prediction. This maintains consistency with
#             the training process.
claims_for_prediction$log_gross <- log(claims_for_prediction$gross_amount_2025)

# Convert to data.table for consistency with training
claims_for_prediction <- data.table::as.data.table(claims_for_prediction)

# Create model matrix for all claims using the same formula as training
cat("  - Creating feature matrix...\n")

# Attempt to create the feature matrix, with error handling
X_all_claims <- tryCatch({
  sparse.model.matrix(formula_xgb, data = claims_for_prediction)
}, error = function(e) {
  # AUDIT NOTE: If the primary approach fails, we try an alternative method
  #             by explicitly ensuring factor variables are properly formatted
  cat("  - Error creating matrix with formula:", e$message, "\n")
  cat("  - Attempting alternative approach...\n")
  
  # Get column names from training data to know what we need
  training_cols <- colnames(X_train)
  
  # Define which columns should be factors
  factor_cols <- c("transmission", "fuel", "body_type", "vehicle_power", 
                   "gender", "marital", "employment", "area", 
                   "primary_usage", "occupation")
  
  # Ensure factor columns exist and are factors
  for (col in factor_cols) {
    if (col %in% names(claims_for_prediction)) {
      claims_for_prediction[[col]] <- as.factor(claims_for_prediction[[col]])
    }
  }
  
  # Try again with cleaned data
  sparse.model.matrix(formula_xgb, data = claims_for_prediction)
})

cat("  - Initial feature matrix dimensions:", nrow(X_all_claims), "x", ncol(X_all_claims), "\n")
cat("  - Model expects:", ncol(X_train), "features\n")

# ============================================================================
# STEP 3: ALIGN FEATURE MATRIX WITH TRAINING DATA
# ============================================================================
# CRITICAL FIX: Ensure prediction matrix has same columns as training matrix
# AUDIT NOTE: XGBoost requires that the prediction matrix has exactly the same
#             columns (in the same order) as the training matrix. This section
#             handles any discrepancies that may arise from factor level differences.

training_cols <- colnames(X_train)
prediction_cols <- colnames(X_all_claims)

# Check for column mismatch
missing_cols <- setdiff(training_cols, prediction_cols)
extra_cols <- setdiff(prediction_cols, training_cols)

# If columns are missing from the prediction matrix, add them as zeros
# AUDIT NOTE: Missing columns typically represent factor levels that appeared
#             in training data but not in the current prediction dataset
if (length(missing_cols) > 0) {
  cat("  - Adding", length(missing_cols), "missing columns with zeros\n")
  # Add missing columns as zeros
  zero_matrix <- Matrix(0, nrow = nrow(X_all_claims), ncol = length(missing_cols), sparse = TRUE)
  colnames(zero_matrix) <- missing_cols
  X_all_claims <- cbind(X_all_claims, zero_matrix)
}

# If there are extra columns in the prediction matrix, remove them
# AUDIT NOTE: Extra columns represent factor levels in the prediction data
#             that didn't appear in training. These must be removed.
if (length(extra_cols) > 0) {
  cat("  - Removing", length(extra_cols), "extra columns not in training data\n")
  cat("    Extra columns:", paste(head(extra_cols, 3), collapse = ", "), 
      ifelse(length(extra_cols) > 3, "...", ""), "\n")
}

# Reorder columns to match training data exactly
# AUDIT NOTE: Column order must match for XGBoost to interpret features correctly
X_all_claims <- X_all_claims[, training_cols]

cat("  - Aligned feature matrix:", nrow(X_all_claims), "x", ncol(X_all_claims), "\n")

# Verify dimensions match exactly
if (ncol(X_all_claims) != ncol(X_train)) {
  stop("Column mismatch: X_all_claims has ", ncol(X_all_claims), 
       " columns but X_train has ", ncol(X_train))
}

# Verify column names match exactly
if (!identical(colnames(X_all_claims), colnames(X_train))) {
  stop("Column names don't match between training and prediction matrices")
}

# ============================================================================
# STEP 4: GENERATE PREDICTIONS
# ============================================================================
# AUDIT NOTE: Now that the feature matrix is properly aligned, we can generate
#             severity predictions using the trained XGBoost model

cat("  - Generating predictions...\n")

# Create XGBoost DMatrix (efficient data structure for prediction)
dmatrix_all_claims <- xgb.DMatrix(X_all_claims)

# Generate predictions on the log scale
log_pred_all_claims <- predict(final_model, dmatrix_all_claims)

# Back-transform from log scale to original scale using smearing factor
# AUDIT NOTE: Duan's smearing factor corrects for bias when back-transforming
#             from log scale: E[Y] ≠ exp(E[log(Y)]) in general
pred_all_claims <- exp(log_pred_all_claims) * smear_factor

cat("  - Predictions generated successfully\n")
cat("  - Mean predicted severity:", round(mean(pred_all_claims), 2), "€\n\n")

# Add predictions back to claims_enriched, matching by row position
# AUDIT NOTE: We only populate predictions for rows with valid gross amounts
claims_enriched$pred_severity <- NA_real_
valid_idx <- is.finite(claims_enriched$gross_amount_2025) & 
  claims_enriched$gross_amount_2025 > 0
claims_enriched$pred_severity[valid_idx] <- pred_all_claims

# Aggregate severity predictions to policy level
# AUDIT NOTE: Each policy may have multiple claims; we need the average
#             predicted severity per policy for copula fitting
policy_severity_preds <- claims_enriched %>%
  filter(!is.na(pred_severity)) %>%
  group_by(policy_id) %>%
  summarise(
    pred_mean_severity = mean(pred_severity, na.rm = TRUE),    # Average predicted severity
    pred_total_severity = sum(pred_severity, na.rm = TRUE),    # Total predicted severity
    n_claims = n()  # Number of claims for this policy
  )

# Combine frequency and severity at policy level
# AUDIT NOTE: This creates the dataset for copula fitting, with one row per policy
#             containing both frequency and severity information
copula_data <- policies_clean %>%
  dplyr::select(policy_id, pred_frequency) %>%
  left_join(policy_claim_counts, by = "policy_id") %>%
  left_join(policy_severity_preds, by = "policy_id") %>%
  mutate(
    # For policies with no claims, set actual count to 0
    n_claims_actual = ifelse(is.na(n_claims_actual), 0, n_claims_actual),
    has_claims = n_claims_actual > 0  # Flag for policies with at least one claim
  )

# ============================================================================
# STEP 5: FOCUS ON POLICIES WITH CLAIMS (for severity analysis)
# ============================================================================
# AUDIT NOTE: Copula modeling typically requires both variables to be observed.
#             We focus on policies with at least one claim because:
#             1) Severity is only observable when claims occur
#             2) The copula models the joint behavior of frequency and severity
#             3) Zero-claim policies don't provide information about severity

copula_data_claims <- copula_data %>%
  filter(has_claims) %>%
  dplyr::select(policy_id, pred_frequency, pred_mean_severity, 
                n_claims_actual, mean_severity_actual) %>%
  filter(!is.na(pred_mean_severity) & is.finite(pred_mean_severity))

cat("\n=== COPULA DATA SUMMARY ===\n")
cat("Total policies:", nrow(copula_data), "\n")
cat("Policies with claims:", nrow(copula_data_claims), "\n")
cat("Sample size for copula fitting:", nrow(copula_data_claims), "\n\n")

# ============================================================================
# STEP 6: TRANSFORM TO UNIFORM MARGINS
# ============================================================================
# AUDIT NOTE: Copulas work with uniform [0,1] marginal distributions.
#             Sklar's theorem states any multivariate distribution can be
#             decomposed into marginals and a copula linking them.
#             We use empirical CDF (rank-based) transformation to achieve this.

# Transform PREDICTED values to uniform margins (model-based approach)
# AUDIT NOTE: Using rank/(n+1) ensures values strictly between 0 and 1
u_freq <- rank(copula_data_claims$pred_frequency) / (nrow(copula_data_claims) + 1)
u_sev <- rank(copula_data_claims$pred_mean_severity) / (nrow(copula_data_claims) + 1)

# Alternative: Transform ACTUAL values to uniform margins (observation-based approach)
# AUDIT NOTE: This provides a comparison between model-predicted and actual dependence
u_freq_actual <- rank(copula_data_claims$n_claims_actual) / (nrow(copula_data_claims) + 1)
u_sev_actual <- rank(copula_data_claims$mean_severity_actual) / (nrow(copula_data_claims) + 1)

# Create uniform margin matrices for copula fitting
U_predicted <- cbind(u_freq, u_sev)
U_actual <- cbind(u_freq_actual, u_sev_actual)

# Calculate and report correlation on uniform scale
# AUDIT NOTE: Spearman correlation is a rank-based measure of dependence,
#             which is directly related to the copula dependence structure
cat("Correlation between predicted frequency and severity (Spearman):", 
    round(cor(u_freq, u_sev, method = "spearman"), 4), "\n")
cat("Correlation between actual frequency and severity (Spearman):", 
    round(cor(u_freq_actual, u_sev_actual, method = "spearman"), 4), "\n\n")

# ============================================================================
# STEP 7: FIT MULTIPLE COPULA FAMILIES
# ============================================================================
# AUDIT NOTE: Different copula families capture different types of dependence:
#             - Gaussian: symmetric dependence
#             - t: symmetric with heavier tails
#             - Clayton: lower tail dependence
#             - Gumbel: upper tail dependence
#             - Frank: symmetric without tail dependence
#             - Joe: upper tail dependence
#             We fit all families and select the best based on AIC/BIC.

# Define copula families to test
copula_families <- list(
  "Gaussian" = normalCopula(dim = 2),
  "t" = tCopula(dim = 2),
  "Clayton" = claytonCopula(dim = 2),
  "Gumbel" = gumbelCopula(dim = 2),
  "Frank" = frankCopula(dim = 2),
  "Joe" = joeCopula(dim = 2)
)

# Fit copulas and store results
copula_results <- list()

cat("=== FITTING COPULAS (on predicted values) ===\n\n")

# Loop through each copula family
for (fam_name in names(copula_families)) {
  cat("Fitting", fam_name, "copula...\n")
  
  tryCatch({
    # Fit copula using maximum likelihood estimation
    # AUDIT NOTE: method="ml" uses maximum likelihood, which is standard
    #             for parametric copula estimation
    fit <- fitCopula(copula_families[[fam_name]], U_predicted, method = "ml")
    
    # Calculate information criteria for model selection
    # AUDIT NOTE: AIC and BIC balance model fit against complexity
    #             Lower values indicate better models
    loglik <- fit@loglik
    n_params <- length(fit@estimate)
    n_obs <- nrow(U_predicted)
    aic <- -2 * loglik + 2 * n_params
    bic <- -2 * loglik + log(n_obs) * n_params
    
    # Store results for later comparison
    copula_results[[fam_name]] <- list(
      fit = fit,
      copula = copula_families[[fam_name]],
      loglik = loglik,
      aic = aic,
      bic = bic,
      params = fit@estimate,
      convergence = fit@fitting.stats$convergence
    )
    
    # Report fitting results
    cat("  Log-likelihood:", round(loglik, 2), "\n")
    cat("  AIC:", round(aic, 2), "\n")
    cat("  BIC:", round(bic, 2), "\n")
    cat("  Parameters:", paste(names(fit@estimate), "=", 
                               round(fit@estimate, 4), collapse = ", "), "\n\n")
    
  }, error = function(e) {
    # AUDIT NOTE: Some copulas may fail to fit due to data characteristics
    #             or numerical issues. We catch and report these errors.
    cat("  ERROR:", e$message, "\n\n")
  })
}

# ============================================================================
# STEP 8: SELECT BEST COPULA
# ============================================================================
# AUDIT NOTE: Model selection is based on AIC (Akaike Information Criterion),
#             which balances goodness-of-fit with model complexity

# Create comparison table of all fitted copulas
comparison_table <- data.frame(
  Family = names(copula_results),
  LogLik = sapply(copula_results, function(x) x$loglik),
  AIC = sapply(copula_results, function(x) x$aic),
  BIC = sapply(copula_results, function(x) x$bic),
  N_Params = sapply(copula_results, function(x) length(x$params))
) %>%
  arrange(AIC)  # Sort by AIC (lowest = best)

cat("\n=== COPULA COMPARISON TABLE ===\n")
print(comparison_table)

# Select the best model (lowest AIC)
best_model_name <- comparison_table$Family[1]
best_model <- copula_results[[best_model_name]]

cat("\n=== BEST MODEL ===\n")
cat("Family:", best_model_name, "\n")
cat("AIC:", round(best_model$aic, 2), "\n")
cat("Parameters:", paste(names(best_model$params), "=", 
                         round(best_model$params, 4), collapse = ", "), "\n\n")

# ============================================================================
# STEP 9: GOODNESS-OF-FIT TESTS
# ============================================================================
# AUDIT NOTE: After selecting the best model, we test whether it adequately
#             describes the data using the Cramér-von Mises test

cat("=== GOODNESS-OF-FIT TESTS ===\n\n")

# Cramér-von Mises test for copula goodness-of-fit
# AUDIT NOTE: N=100 bootstrap samples is used for computational efficiency.
#             Higher N values provide more accurate p-values but take longer.
cat("Cramér-von Mises test (best model):\n")
gof_cvm <- tryCatch({
  gofCopula(best_model$copula, U_predicted, N = 100, 
            method = "Sn", estim.method = "ml")
}, error = function(e) {
  cat("Error in GoF test:", e$message, "\n")
  return(NULL)
})

if (!is.null(gof_cvm)) {
  print(gof_cvm)
}

# ============================================================================
# STEP 10: VISUALIZATION
# ============================================================================
# AUDIT NOTE: Visual diagnostics help assess the quality of the copula fit
#             and understand the nature of the dependence structure

# Define output directory for figures
FIG_DIR <- "C:\\Users\\aidan\\OneDrive - University College Cork\\Documents\\STATS CONSULTING ST4050"

# 10.1: Scatter plot of uniform margins
# AUDIT NOTE: Shows the transformed data on [0,1] x [0,1] scale with density contours
p1 <- ggplot(data.frame(U_predicted), aes(x = u_freq, y = u_sev)) +
  geom_point(alpha = 0.3, size = 1) +
  geom_density_2d(color = "blue", alpha = 0.5) +
  labs(title = "Uniform Margins: Predicted Frequency vs Severity",
       x = "U (Predicted Frequency)",
       y = "U (Predicted Mean Severity)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))

# 10.2: Original scale
# AUDIT NOTE: Shows the relationship on the original (untransformed) scale
#             with a loess smoother to highlight the trend
p2 <- ggplot(copula_data_claims, 
             aes(x = pred_frequency, y = pred_mean_severity)) +
  geom_point(alpha = 0.3, size = 1) +
  geom_smooth(method = "loess", color = "red", se = FALSE) +
  labs(title = "Original Scale: Predicted Frequency vs Severity",
       x = "Predicted Frequency (claims/policy)",
       y = "Predicted Mean Severity (€)") +
  scale_y_continuous(labels = scales::comma) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))

# 10.3: Contour plot of best copula
# AUDIT NOTE: Shows the density of the fitted copula, which represents
#             the dependence structure independent of the marginals
n_grid <- 50
u_grid <- seq(0.01, 0.99, length.out = n_grid)
grid <- expand.grid(u1 = u_grid, u2 = u_grid)

# Calculate copula density on grid using fitted parameters
best_copula_fitted <- best_model$copula
best_copula_fitted@parameters <- best_model$params

grid$density <- dCopula(as.matrix(grid[, c("u1", "u2")]), best_copula_fitted)

p3 <- ggplot(grid, aes(x = u1, y = u2, z = density)) +
  geom_contour_filled(bins = 15) +
  labs(title = paste("Fitted", best_model_name, "Copula Density"),
       x = "U (Frequency)",
       y = "U (Severity)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5),
        legend.position = "right")

# 10.4: Comparison of empirical vs fitted copula
# AUDIT NOTE: Simulates data from the fitted copula and compares visually
#             with the empirical data to assess fit quality
set.seed(123)
n_sim <- nrow(U_predicted)
U_sim <- rCopula(n_sim, best_copula_fitted)

sim_data <- data.frame(u_freq = U_sim[, 1], u_sev = U_sim[, 2], type = "Simulated")
emp_data <- data.frame(u_freq = U_predicted[, 1], u_sev = U_predicted[, 2], type = "Empirical")
plot_data <- rbind(emp_data, sim_data)

p4 <- ggplot(plot_data, aes(x = u_freq, y = u_sev, color = type)) +
  geom_point(alpha = 0.2, size = 0.5) +
  facet_wrap(~ type) +
  labs(title = "Empirical vs Simulated Data",
       x = "U (Frequency)",
       y = "U (Severity)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5),
        legend.position = "none")

# Save plots to PDF files
# AUDIT NOTE: All diagnostic plots are saved for documentation purposes
if (dir.exists(FIG_DIR)) {
  pdf(file.path(FIG_DIR, "copula_uniform_margins.pdf"), width = 8, height = 6)
  print(p1)
  dev.off()
  
  pdf(file.path(FIG_DIR, "copula_original_scale.pdf"), width = 8, height = 6)
  print(p2)
  dev.off()
  
  pdf(file.path(FIG_DIR, "copula_density_contour.pdf"), width = 8, height = 6)
  print(p3)
  dev.off()
  
  pdf(file.path(FIG_DIR, "copula_empirical_vs_simulated.pdf"), width = 10, height = 5)
  print(p4)
  dev.off()
  
  cat("\nPlots saved to:", FIG_DIR, "\n")
}

# Display plots in current graphics device
print(p1)
print(p2)
print(p3)
print(p4)

# ============================================================================
# STEP 11: SAVE RESULTS
# ============================================================================
# AUDIT NOTE: All results are saved to an RDS file for reproducibility
#             and future reference

# Compile summary of copula fitting results
copula_summary <- list(
  best_model_name = best_model_name,
  best_model_params = best_model$params,
  comparison_table = comparison_table,
  fitted_copula = best_copula_fitted,
  sample_size = nrow(U_predicted),
  correlation_spearman = cor(u_freq, u_sev, method = "spearman"),
  correlation_kendall = cor(u_freq, u_sev, method = "kendall")
)

# Save results to file
saveRDS(copula_summary, file.path(FIG_DIR, "copula_results.rds"))
cat("\nCopula results saved to:", file.path(FIG_DIR, "copula_results.rds"), "\n")

# ============================================================================
# STEP 12: SIMULATION AND PRACTICAL USE
# ============================================================================
# AUDIT NOTE: Demonstrates how to use the fitted copula for simulation
#             and aggregate loss estimation, which is valuable for:
#             - Risk assessment
#             - Capital requirement calculation
#             - Pricing decisions

cat("\n=== SIMULATION EXAMPLE ===\n")
cat("Simulating aggregate loss for a portfolio using the fitted copula...\n\n")

# Simulate from the fitted copula
# AUDIT NOTE: Generates correlated uniform random variables with the
#             dependence structure captured by the fitted copula
set.seed(456)
n_sims <- 1000
U_new <- rCopula(n_sims, best_copula_fitted)

# Transform back to original scales using quantile functions
# AUDIT NOTE: This step inverts the rank transformation to get back to
#             the original scale (frequency in claims, severity in €)

# For frequency: use quantiles of predicted frequencies
freq_quantile <- quantile(copula_data_claims$pred_frequency, probs = U_new[, 1])

# For severity: use quantiles of predicted severities
sev_quantile <- quantile(copula_data_claims$pred_mean_severity, probs = U_new[, 2])

# Create data frame of simulated values
simulated_data <- data.frame(
  sim_frequency = freq_quantile,
  sim_severity = sev_quantile,
  sim_aggregate_loss = freq_quantile * sev_quantile  # Aggregate loss = frequency × severity
)

# Report summary statistics from simulation
cat("Simulated portfolio statistics:\n")
cat("Mean frequency:", round(mean(simulated_data$sim_frequency), 4), "\n")
cat("Mean severity:", round(mean(simulated_data$sim_severity), 2), "€\n")
cat("Mean aggregate loss:", round(mean(simulated_data$sim_aggregate_loss), 2), "€\n")
cat("95th percentile aggregate loss:", round(quantile(simulated_data$sim_aggregate_loss, 0.95), 2), "€\n")
cat("99th percentile aggregate loss:", round(quantile(simulated_data$sim_aggregate_loss, 0.99), 2), "€\n")

# Plot simulated aggregate loss distribution
# AUDIT NOTE: Shows the distribution of total loss per policy, with VaR lines
#             at 95% and 99% confidence levels
p5 <- ggplot(simulated_data, aes(x = sim_aggregate_loss)) +
  geom_histogram(bins = 50, fill = "steelblue", alpha = 0.7) +
  geom_vline(xintercept = quantile(simulated_data$sim_aggregate_loss, c(0.95, 0.99)),
             color = "red", linetype = "dashed", linewidth = 1) +
  labs(title = "Simulated Aggregate Loss Distribution",
       x = "Aggregate Loss per Policy (€)",
       y = "Frequency") +
  scale_x_continuous(labels = scales::comma) +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))

print(p5)

if (dir.exists(FIG_DIR)) {
  pdf(file.path(FIG_DIR, "copula_aggregate_loss_simulation.pdf"), width = 8, height = 5)
  print(p5)
  dev.off()
}

cat("\n=== COPULA FITTING COMPLETE ===\n")
cat("Best copula:", best_model_name, "\n")
cat("Dependence parameter(s):", paste(round(best_model$params, 4), collapse = ", "), "\n")

#===================chat gpt=======================
# AUDIT NOTE: The following section contains additional diagnostics and validation

# Calculate Kendall's tau and Spearman's rho for the empirical data
# AUDIT NOTE: These are rank-based measures of association that are
#             invariant to monotonic transformations of the variables
cor(u_freq, u_sev, method="kendall")
cor(u_freq, u_sev, method="spearman")

# =========================
# Uniform margins plot (U scale)
# =========================
# AUDIT NOTE: This recreates the uniform margins plot with explicit
#             documentation of the transformation process

library(ggplot2)

# If u_freq / u_sev aren't in memory, rebuild them:
if (!exists("u_freq") || !exists("u_sev")) {
  u_freq <- rank(copula_data_claims$pred_frequency) / (nrow(copula_data_claims) + 1)
  u_sev  <- rank(copula_data_claims$pred_mean_severity) / (nrow(copula_data_claims) + 1)
}

p_uniform <- ggplot(data.frame(u_freq = u_freq, u_sev = u_sev),
                    aes(x = u_freq, y = u_sev)) +
  geom_point(alpha = 0.3, size = 1) +
  geom_density_2d(color = "blue", alpha = 0.5) +
  labs(title = "Uniform Margins: Predicted Frequency vs Severity",
       x = "U (Predicted Frequency)",
       y = "U (Predicted Mean Severity)") +
  theme_minimal() +
  theme(plot.title = element_text(hjust = 0.5))

print(p_uniform)

# Save to your FIG_DIR (make sure FIG_DIR exists)
pdf(file.path(FIG_DIR, "copula_uniform_margins.pdf"), width = 8, height = 6)
print(p_uniform)
dev.off()

# Report the sample size used for copula fitting
n_fit <- nrow(U_predicted)
cat("Copula fitting sample size (n) =", n_fit, "\n")

# Extract and report theoretical dependence measures from the fitted copula
# AUDIT NOTE: These theoretical values should be close to the empirical
#             correlations if the copula fits well
tau_fit <- tau(best_copula_fitted)
rho_fit <- rho(best_copula_fitted)
cat("Implied Kendall tau =", tau_fit, "\n")
cat("Implied Spearman rho =", rho_fit, "\n")

# Statistical test for Kendall's tau
# AUDIT NOTE: Tests whether the observed correlation is significantly
#             different from zero. exact=FALSE uses normal approximation.
cor.test(U_predicted[,1], U_predicted[,2], method="kendall", exact=FALSE)


# =========================
# Section 10: "perfect" stats block
# =========================
# AUDIT NOTE: This section performs a comprehensive simulation study to
#             quantify the impact of dependence on aggregate loss
#             by comparing dependent vs. independent scenarios

stopifnot(exists("best_copula_fitted"), exists("copula_data_claims"))

set.seed(456)
n_sims <- 100000   # Large sample for stable tail estimates
                   # AUDIT NOTE: 100,000 simulations provide accurate 99th percentile estimates

# Define empirical quantile back-transform functions
# AUDIT NOTE: These functions convert uniform [0,1] values back to the
#             original scale using the empirical distribution of predictions
Q_freq <- function(p) as.numeric(quantile(copula_data_claims$pred_frequency, probs = p, type = 8, na.rm = TRUE))
Q_sev  <- function(p) as.numeric(quantile(copula_data_claims$pred_mean_severity, probs = p, type = 8, na.rm = TRUE))

# --- Dependent simulation (fitted copula) ---
# AUDIT NOTE: Simulates frequency and severity with the dependence structure
#             captured by the fitted copula
U_dep <- rCopula(n_sims, best_copula_fitted)
freq_dep <- Q_freq(U_dep[,1])
sev_dep  <- Q_sev(U_dep[,2])
L_dep <- freq_dep * sev_dep  # Aggregate loss = frequency × severity

# --- Independence baseline (same marginals) ---
# AUDIT NOTE: Simulates frequency and severity as independent variables
#             This provides a baseline to quantify the impact of dependence
U_ind <- cbind(runif(n_sims), runif(n_sims))
freq_ind <- Q_freq(U_ind[,1])
sev_ind  <- Q_sev(U_ind[,2])
L_ind <- freq_ind * sev_ind

# --- Headline summaries ---
# AUDIT NOTE: Calculate mean and tail quantiles for comparison
summ <- function(x) c(mean = mean(x),
                      q95 = as.numeric(quantile(x, 0.95, type=8)),
                      q99 = as.numeric(quantile(x, 0.99, type=8)))

s_dep <- summ(L_dep)
s_ind <- summ(L_ind)

# Calculate percentage uplift in tail risk due to dependence
# AUDIT NOTE: Positive uplift indicates that ignoring dependence would
#             underestimate tail risk (important for capital requirements)
uplift95 <- 100 * (s_dep["q95"]/s_ind["q95"] - 1)
uplift99 <- 100 * (s_dep["q99"]/s_ind["q99"] - 1)

# Report simulation setup
cat("\n=== Copula simulation setup ===\n")
cat("n_sims =", n_sims, "\n")
cat("Copula family =", class(best_copula_fitted)[1], "\n")

# Report marginal distribution means
cat("\n=== Marginal prediction means (copula sample) ===\n")
cat("Mean predicted frequency =", round(mean(copula_data_claims$pred_frequency, na.rm=TRUE), 6), "\n")
cat("Mean predicted mean severity =", round(mean(copula_data_claims$pred_mean_severity, na.rm=TRUE), 2), "€\n")

# Report aggregate loss statistics for dependent and independent scenarios
cat("\n=== Aggregate loss proxy L = freq * sev ===\n")
cat("Dependent (copula):  mean =", round(s_dep["mean"], 2),
    " q95 =", round(s_dep["q95"], 2),
    " q99 =", round(s_dep["q99"], 2), "\n")
cat("Independent:         mean =", round(s_ind["mean"], 2),
    " q95 =", round(s_ind["q95"], 2),
    " q99 =", round(s_ind["q99"], 2), "\n")

# Report the impact of dependence on tail risk
cat("\n=== Tail uplift from dependence ===\n")
cat("Uplift at 95% =", round(uplift95, 2), "%\n")
cat("Uplift at 99% =", round(uplift99, 2), "%\n")

# ============================================================================
# END OF SCRIPT
# ============================================================================
# AUDIT NOTE: This script has completed the full copula modeling workflow:
#             1. Data preparation and aggregation to policy level
#             2. Generation of frequency and severity predictions
#             3. Transformation to uniform margins
#             4. Fitting multiple copula families
#             5. Model selection and goodness-of-fit testing
#             6. Visualization of results
#             7. Simulation for risk assessment
#             8. Quantification of dependence impact on tail risk
#
# The fitted copula can now be used for:
#             - Risk modeling and capital calculation
#             - Pricing decisions
#             - Portfolio management
#             - Stress testing scenarios
# ============================================================================
