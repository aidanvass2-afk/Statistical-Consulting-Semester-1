library(MASS)

candidates <- c(
  "gender:marital",
  "gender:employment",
  "primary_usage:area",
  "primary_usage:gender",
  "primary_usage:marital",
  "body_type:vehicle_power",
  "fuel:vehicle_power",
  "body_type:fuel",
  "ncd_level:gender"
)

# NOTE (important): because age is in the model as ns(age,4),
# do NOT test "age:gender" here. If you want that later, use: ns(age,4):gender

get_by_pattern <- function(row_df, pattern, default = NA_real_) {
  nm <- names(row_df)
  hit <- grep(pattern, nm, value = TRUE)
  if (length(hit) == 0) return(default)
  val <- row_df[[hit[1]]]
  if (is.null(val) || length(val) == 0) return(default)
  as.numeric(val)
}

screen_one <- function(int_term) {
  tryCatch({
    m1 <- nb_step2
    m2 <- update(m1, as.formula(paste(". ~ . +", int_term)))
    
    lr <- anova(m1, m2, test = "Chisq")
    lr2 <- lr[nrow(lr), , drop = FALSE]
    
    data.frame(
      interaction = int_term,
      AIC_base    = AIC(m1),
      AIC_int     = AIC(m2),
      dAIC        = AIC(m2) - AIC(m1),
      LR_stat     = get_by_pattern(lr2, "LR", NA_real_),          # grabs LR stat column
      df          = get_by_pattern(lr2, "^df$", NA_real_),        # grabs df column
      p_value     = get_by_pattern(lr2, "Pr\\(", NA_real_)        # grabs p-value column
    )
  }, error = function(e) {
    data.frame(
      interaction = int_term,
      AIC_base    = AIC(nb_step2),
      AIC_int     = NA_real_,
      dAIC        = NA_real_,
      LR_stat     = NA_real_,
      df          = NA_real_,
      p_value     = NA_real_
    )
  })
}

results <- do.call(rbind, lapply(candidates, screen_one))
results <- results[order(results$dAIC, results$p_value, na.last = TRUE), ]
results

m_gm <- update(nb_step2, . ~ . + gender:marital)

AIC(nb_step2, m_gm)
anova(nb_step2, m_gm, test="Chisq")

# Step 2: add age:gender
m_final <- update(m_gm, . ~ . + age:gender)
AIC(m_gm, m_final)
anova(m_gm, m_final, test="Chisq")
#==============================================================================
#M_final diagnostics
## =========================================================
## 7.1 Residual diagnostics (graphical) for m_final
## =========================================================

# Assumes:
# - m_final exists (glm.nb)
# - freq_full is the training data used to fit it

# 1) Headline checks (optional but handy)
cat("\n--- Model summary (headlines) ---\n")
print(summary(m_final))

cat("\n--- LR tests for terms (Type I) ---\n")
print(anova(m_final, test = "Chisq"))

# 2) Dispersion-ish check (Pearson)
pearson_res <- residuals(m_final, type = "pearson")
dispersion  <- sum(pearson_res^2) / m_final$df.residual
cat("\nPearson dispersion statistic:", round(dispersion, 3), "\n")

# 3) Core residual plots
par(mfrow = c(2, 2))

# (i) Pearson residuals vs fitted
plot(fitted(m_final),
     residuals(m_final, type = "pearson"),
     xlab = "Fitted values",
     ylab = "Pearson residuals",
     main = "Pearson Residuals vs Fitted")
abline(h = 0, lty = 2, col = "red")

# (ii) Deviance residuals vs fitted
plot(fitted(m_final),
     residuals(m_final, type = "deviance"),
     xlab = "Fitted values",
     ylab = "Deviance residuals",
     main = "Deviance Residuals vs Fitted")
abline(h = 0, lty = 2, col = "red")

# (iii) Q-Q plot of deviance residuals
qqnorm(residuals(m_final, type = "deviance"),
       main = "Q-Q Plot (Deviance Residuals)")
qqline(residuals(m_final, type = "deviance"), col = "red", lty = 2)

# (iv) Scale-location plot: sqrt(|Pearson|) vs fitted
plot(fitted(m_final),
     sqrt(abs(residuals(m_final, type = "pearson"))),
     xlab = "Fitted values",
     ylab = "sqrt(|Pearson residual|)",
     main = "Scale-Location")
par(mfrow = c(1, 1))
#===============================================================================

library(DHARMa)

sim_res <- simulateResiduals(m_final)
plot(sim_res)

testDispersion(sim_res)
testZeroInflation(sim_res)
testOutliers(sim_res)
#==================================================================================
## 7.3 Influence & leverage for m_final

lev <- hatvalues(m_final)
p <- length(coef(m_final))
n <- nrow(freq_full)
lev_cut <- 2 * p / n

cd <- cooks.distance(m_final)
cd_cut <- 4 / n

dfb <- dfbetas(m_final)
max_dfb <- apply(abs(dfb), 1, max)
dfb_cut <- 2 / sqrt(n)

cat("n =", n, "  p =", p, "\n")
cat("Leverage cutoff:", lev_cut, " Max leverage:", max(lev), "\n")
cat("Cook's cutoff:", cd_cut, " Max Cook's:", max(cd), "\n")
cat("DFBETA cutoff:", dfb_cut, " Max |DFBETA|:", max(max_dfb), "\n")

# how many exceed each threshold?
cat("High leverage:", sum(lev > lev_cut), "\n")
cat("High Cook's:", sum(cd > cd_cut), "\n")
cat("High DFBETA:", sum(max_dfb > dfb_cut), "\n")

# combined flagged
idx_flagged <- which(lev > lev_cut | cd > cd_cut | max_dfb > dfb_cut)
cat("Total flagged (any rule):", length(idx_flagged),
    " (", round(100*length(idx_flagged)/n, 3), "%)\n")



# Summaries of influence magnitudes
summary(lev)
summary(cd)
summary(max_dfb)

# 99.9th percentiles (shows whether only extreme tail is large)
quantile(lev, probs = c(0.95, 0.99, 0.999))
quantile(cd,  probs = c(0.95, 0.99, 0.999))
quantile(max_dfb, probs = c(0.95, 0.99, 0.999))

# How many are REALLY influential (stricter cutoffs)
sum(cd > 0.01)        # usually near 0 in GLM frequency
sum(max_dfb > 0.1)    # notable coefficient impact
sum(lev > 0.01)       # very high leverage

# Optional: inspect top 20 Cook’s distance cases
top_cd <- order(cd, decreasing = TRUE)[1:20]
freq_full[top_cd, c("n_claims","exposure","gender","marital","age","reported_mileage",
                    "area","primary_usage","ncd_level","vehicle_power")]


#===============================================================================

formula(m_final)
## =========================================================
## ALIASING AND COLLINEARITY DIAGNOSIS FOR m_final
## =========================================================

cat("\n==========================================\n")
cat("1. ALIASING DIAGNOSIS\n")
cat("==========================================\n")

# Check for aliased coefficients
aliased_coefs <- summary(m_final)$aliased

# Print aliased coefficients
if (any(aliased_coefs)) {
  cat("\nAliased coefficients detected:\n")
  print(names(aliased_coefs)[aliased_coefs])
  
  # Full alias structure (if not too large)
  cat("\nFull alias structure:\n")
  print(alias(m_final))
} else {
  cat("\nNo aliased coefficients detected.\n")
}

# Interpretation
cat("\n** Interpretation: **")
cat("\nThe NA coefficients (if any) are expected from R's treatment contrasts,")
cat("\nwhere one level of each factor serves as the reference category.")
cat("\nThis is harmless and standard behavior, not a modeling problem.\n")

cat("\n==========================================\n")
cat("2. COLLINEARITY ASSESSMENT\n")
cat("==========================================\n")

# Method: performance::check_collinearity()
cat("\nUsing performance::check_collinearity() for VIF-based assessment:\n\n")

library(performance)
collin_check <- check_collinearity(m_final)
print(collin_check)

cat("\n** Interpretation: **")
cat("\nVIF > 10 indicates problematic collinearity.")
cat("\nVIF 5-10 suggests moderate collinearity worth monitoring.\n")

cat("\n==========================================\n")
cat("3. CONDITION NUMBER (Matrix Stability)\n")
cat("==========================================\n")

# Condition number of design matrix
cond_num <- kappa(model.matrix(m_final))
cat("\nCondition number:", round(cond_num, 2), "\n")

cat("\n** Interpretation: **")
cat("\nkappa < 30: excellent")
cat("\nkappa 30-100: acceptable")
cat("\nkappa > 100: problematic collinearity\n")

cat("\n==========================================\n")
cat("4. COEFFICIENT STABILITY TEST\n")
cat("==========================================\n")

# 80% subsample stability test
set.seed(123)
idx <- sample(seq_len(nrow(freq_full)), size = 0.8 * nrow(freq_full))
m_sub <- update(m_final, data = freq_full[idx, ])

# Calculate percentage change in coefficients
pc <- 100 * (coef(m_sub) - coef(m_final)) / coef(m_final)

cat("\nCoefficient stability (80% subsample):\n")
cat("Median absolute % change:", round(median(abs(pc), na.rm = TRUE), 2), "%\n")
cat("Max absolute % change:", round(max(abs(pc), na.rm = TRUE), 2), "%\n")

cat("\n** Interpretation: **")
cat("\nMedian < 10%: stable coefficients")
cat("\nMedian 10-20%: moderate stability")
cat("\nMedian > 20%: unstable, consider simplifying model\n")

cat("\n==========================================\n")
cat("SUMMARY\n")
cat("==========================================\n")
cat("✓ Aliasing check complete\n")
cat("✓ VIF-based collinearity assessed\n")
cat("✓ Condition number calculated\n")
cat("✓ Coefficient stability tested\n")
cat("\nOverall: Model is suitable for inference if VIF < 10,")
cat("\nkappa < 100, and median stability < 20%.\n")


## ============================================================================
## MODEL EVALUATION ON TEST SET - COMPREHENSIVE METRICS
## ============================================================================

library(dplyr)
library(pROC)
library(caret)

## --------------------------------------------------
## STEP 1: PREPARE TEST DATA
## --------------------------------------------------

# Create test dataset with same structure as training
freq_test <- policies_test %>%
  mutate(across(all_of(fac_vars), factor)) %>%
  dplyr::select(n_claims, exposure, all_of(preds)) %>%
  na.omit()

cat("Test set size:", nrow(freq_test), "observations\n\n")

## --------------------------------------------------
## STEP 2: GENERATE PREDICTIONS
## --------------------------------------------------

# Predicted claim counts (lambda * exposure)
freq_test$pred_claims <- predict(nb_step, newdata = freq_test, type = "response")

# Predicted claim rate (lambda)
freq_test$pred_rate <- freq_test$pred_claims / freq_test$exposure

# Binary actual: did claim occur?
freq_test$actual_binary <- ifelse(freq_test$n_claims > 0, 1, 0)

# Binary predicted probabilities (1 - P(0 claims))
# For NegBin: P(Y=0) = (1 + mu/theta)^(-theta)
theta <- nb_step$theta
freq_test$pred_prob <- 1 - (1 + freq_test$pred_claims / theta)^(-theta)

## --------------------------------------------------
## 1️⃣ AUC (AREA UNDER ROC CURVE)
## --------------------------------------------------

roc_obj <- roc(freq_test$actual_binary, freq_test$pred_prob, quiet = TRUE)
auc_value <- auc(roc_obj)

cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("1. AUC (Area Under ROC Curve)\n")
cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("AUC:", round(auc_value, 4), "\n\n")

## --------------------------------------------------
## 2️⃣ CONFUSION MATRIX + METRICS
## --------------------------------------------------

# Find optimal threshold using Youden's Index
coords_obj <- coords(roc_obj, "best", ret = c("threshold", "specificity", "sensitivity"))
optimal_threshold <- coords_obj$threshold

# Predict binary using optimal threshold
freq_test$pred_binary <- ifelse(freq_test$pred_prob >= optimal_threshold, 1, 0)

# Confusion matrix
cm <- confusionMatrix(
  factor(freq_test$pred_binary, levels = c(0, 1)),
  factor(freq_test$actual_binary, levels = c(0, 1)),
  positive = "1"
)

cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("2. CONFUSION MATRIX & CLASSIFICATION METRICS\n")
cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("Optimal Threshold:", round(optimal_threshold, 4), "\n\n")
print(cm$table)
cat("\n")
cat("Accuracy: ", round(cm$overall['Accuracy'], 4), "\n")
cat("Precision:", round(cm$byClass['Pos Pred Value'], 4), "\n")
cat("Recall:   ", round(cm$byClass['Sensitivity'], 4), "\n")
cat("F1 Score: ", round(cm$byClass['F1'], 4), "\n\n")

## --------------------------------------------------
## 3️⃣ OVERALL CALIBRATION RATIO
## --------------------------------------------------

total_observed <- sum(freq_test$n_claims)
total_expected <- sum(freq_test$pred_claims)
calib_overall <- total_observed / total_expected

cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("3. OVERALL CALIBRATION RATIO\n")
cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("Total Observed Claims:", total_observed, "\n")
cat("Total Expected Claims:", round(total_expected, 2), "\n")
cat("Calibration Ratio (Obs/Exp):", round(calib_overall, 4), "\n")
cat("\nInterpretation:\n")
cat("  - Ratio = 1.0: Perfect calibration\n")
cat("  - Ratio > 1.0: Model under-predicts\n")
cat("  - Ratio < 1.0: Model over-predicts\n\n")

## --------------------------------------------------
## 4️⃣ DECILE CALIBRATION TABLE
## --------------------------------------------------

# Create deciles based on predicted probabilities
freq_test$decile <- ntile(freq_test$pred_prob, 10)

calib_deciles <- freq_test %>%
  group_by(decile) %>%
  summarise(
    n_policies = n(),
    total_exposure = sum(exposure),
    observed_claims = sum(n_claims),
    expected_claims = sum(pred_claims),
    avg_pred_prob = mean(pred_prob),
    actual_rate = observed_claims / total_exposure,
    predicted_rate = expected_claims / total_exposure,
    obs_exp_ratio = observed_claims / expected_claims
  ) %>%
  arrange(decile)

cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("4. DECILE CALIBRATION TABLE\n")
cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
print(calib_deciles, n = 10)
cat("\n")

## --------------------------------------------------
## 5️⃣ LIFT TABLE
## --------------------------------------------------

# Sort by predicted probability descending
freq_test_sorted <- freq_test %>%
  arrange(desc(pred_prob)) %>%
  mutate(cumulative_pct = row_number() / n() * 100)

# Create lift deciles
lift_deciles <- seq(10, 100, 10)
lift_table <- data.frame()

for (pct in lift_deciles) {
  top_n_rows <- ceiling(nrow(freq_test_sorted) * pct / 100)
  subset_data <- freq_test_sorted[1:top_n_rows, ]
  
  obs_rate_subset <- sum(subset_data$n_claims) / sum(subset_data$exposure)
  obs_rate_overall <- total_observed / sum(freq_test$exposure)
  lift <- obs_rate_subset / obs_rate_overall
  
  lift_table <- rbind(lift_table, data.frame(
    decile = pct / 10,
    top_pct = pct,
    n_policies = nrow(subset_data),
    observed_claims = sum(subset_data$n_claims),
    expected_claims = sum(subset_data$pred_claims),
    observed_rate = obs_rate_subset,
    lift = lift
  ))
}

cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("5. LIFT TABLE\n")
cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
print(lift_table, row.names = FALSE)
cat("\nInterpretation: Lift shows how much better the model performs\n")
cat("compared to random selection. Lift > 1 means better than random.\n\n")

## --------------------------------------------------
## 6️⃣ GINI COEFFICIENT
## --------------------------------------------------

# Gini = 2*AUC - 1
gini_score <- 2 * auc_value - 1

cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("6. GINI COEFFICIENT\n")
cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("Gini Coefficient:", round(gini_score, 4), "\n")
cat("\nInterpretation:\n")
cat("  - Gini = 0: No discriminatory power (random)\n")
cat("  - Gini = 1: Perfect discrimination\n")
cat("  - Gini > 0.3: Generally acceptable for insurance\n\n")

## --------------------------------------------------
## 7️⃣ PREDICTIVE DEVIANCE
## --------------------------------------------------

# Calculate log-likelihood for test set
# For Negative Binomial: log P(Y=y) = log(Γ(y+θ)) - log(Γ(θ)) - log(y!) + 
#                                      θ*log(θ/(θ+μ)) + y*log(μ/(θ+μ))

log_lik <- sum(dnbinom(freq_test$n_claims, 
                       size = theta, 
                       mu = freq_test$pred_claims, 
                       log = TRUE))

# Deviance = -2 * log-likelihood
predictive_deviance <- -2 * log_lik

# Average deviance per observation
avg_deviance <- predictive_deviance / nrow(freq_test)

cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("7. PREDICTIVE DEVIANCE\n")
cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("Total Deviance:", round(predictive_deviance, 2), "\n")
cat("Average Deviance per Observation:", round(avg_deviance, 4), "\n")
cat("\nInterpretation: Lower deviance indicates better fit.\n")
cat("Compare this to training deviance to check for overfitting.\n\n")

## --------------------------------------------------
## SUMMARY OUTPUT
## --------------------------------------------------

cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("SUMMARY OF ALL METRICS\n")
cat("=" %>% rep(60) %>% paste(collapse = ""), "\n")
cat("AUC:                    ", round(auc_value, 4), "\n")
cat("Gini:                   ", round(gini_score, 4), "\n")
cat("Accuracy:               ", round(cm$overall['Accuracy'], 4), "\n")
cat("F1 Score:               ", round(cm$byClass['F1'], 4), "\n")
cat("Calibration Ratio:      ", round(calib_overall, 4), "\n")
cat("Average Deviance:       ", round(avg_deviance, 4), "\n")
cat("=" %>% rep(60) %>% paste(collapse = ""), "\n\n")

## --------------------------------------------------
## OPTIONAL: SAVE RESULTS TO LIST
## --------------------------------------------------

test_results <- list(
  auc = auc_value,
  gini = gini_score,
  optimal_threshold = optimal_threshold,
  confusion_matrix = cm,
  accuracy = cm$overall['Accuracy'],
  precision = cm$byClass['Pos Pred Value'],
  recall = cm$byClass['Sensitivity'],
  f1 = cm$byClass['F1'],
  calibration_overall = calib_overall,
  calibration_deciles = calib_deciles,
  lift_table = lift_table,
  predictive_deviance = predictive_deviance,
  avg_deviance = avg_deviance,
  freq_test_with_predictions = freq_test
)

# Print confirmation
cat("All results saved to 'test_results' list.\n")
cat("Access individual results using test_results$auc, test_results$lift_table, etc.\n")