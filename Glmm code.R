

#================================================================================
library(dplyr)
library(MASS) 
library(splines)
nb_combined <- glm.nb(
  n_claims ~ 
    ns(age, 4) +
    ns(reported_mileage, 4) +
    gender + marital + employment + area +
    primary_usage + ncd_level + fuel +
    body_type + vehicle_power +
    age:gender +
    gender:marital +
    offset(log(exposure)),
  data = policies_clean
)

AIC(nb_combined)
summary(nb_combined)
pearson_resid <- residuals(nb_combined, type = "pearson")
dispersion <- sum(pearson_resid^2) / nb_combined$df.residual
cat("Final model dispersion =", round(dispersion, 3), "\n")

#===============================================================================
#claude model 1
#===============================================================================























#================================================================================
# ADDITIONAL MODELS FOR CLAIMS FREQUENCY ANALYSIS
#================================================================================
# This script fits:
# 1. Poisson GLM
# 2. Zero-Inflated Poisson
# 3. Four different GLMMs:
#    - GLMM 1: Random intercept by Area
#    - GLMM 2: Random intercept by Occupation
#    - GLMM 3: Random intercept by Body Type
#    - GLMM 4: Random slope (Age effect varies by Area)
#================================================================================

library(dplyr)
library(MASS)
library(splines)
library(pscl)      # For zero-inflated models
library(lme4)      # For GLMMs

#================================================================================
# 1. POISSON GLM
#================================================================================
# Standard Poisson regression (likely overdispersed but useful as baseline)

cat("\n========== FITTING POISSON GLM ==========\n")

poisson_model <- glm(
  n_claims ~ 
    ns(age, 4) +
    ns(reported_mileage, 4) +
    gender + marital + employment + area +
    primary_usage + ncd_level + fuel +
    body_type + vehicle_power +
    age:gender +
    gender:marital +
    offset(log(exposure)),
  data = policies_clean,
  family = poisson(link = "log")
)

# Model summary
cat("\n--- Poisson GLM Summary ---\n")
print(summary(poisson_model))

# Check for overdispersion
pearson_resid_pois <- residuals(poisson_model, type = "pearson")
dispersion_pois <- sum(pearson_resid_pois^2) / poisson_model$df.residual
cat("\nPoisson model dispersion =", round(dispersion_pois, 3), "\n")
cat("(Values >> 1 indicate overdispersion)\n")

# AIC
cat("Poisson AIC:", AIC(poisson_model), "\n")

#================================================================================
# 3. GENERALIZED LINEAR MIXED MODELS (GLMMs)
#================================================================================
# GLMMs allow for random effects to account for clustering/hierarchy
# Using Poisson family with random effects
#
# NOTE: We use grouping variables like area, occupation, and body_type
# Policy_id is NOT used as a random effect because:
#   - 350,000+ unique policies makes it computationally infeasible
#   - Random effects need multiple observations per group
#   - Each policy is essentially a unique individual, not a cluster
#================================================================================

#--------------------------------------------------------------------------------
# GLMM 1: Random Intercept by Area
#--------------------------------------------------------------------------------
# Accounts for unobserved area-level heterogeneity

cat("\n\n========== FITTING GLMM 1: RANDOM INTERCEPT BY AREA ==========\n")

glmm1_area <- glmer(
  n_claims ~ 
    ns(age, 4) +
    ns(reported_mileage, 4) +
    gender + marital + employment +
    primary_usage + ncd_level + fuel +
    body_type + vehicle_power +
    age:gender +
    gender:marital +
    offset(log(exposure)) +
    (1 | area),  # Random intercept for area
  data = policies_clean,
  family = poisson(link = "log"),
  control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 100000))
)

cat("\n--- GLMM 1 Summary ---\n")
print(summary(glmm1_area))
cat("\nGLMM 1 AIC:", AIC(glmm1_area), "\n")

# Check random effects variance
cat("\nRandom effects variance (area):\n")
print(VarCorr(glmm1_area))


#--------------------------------------------------------------------------------
# GLMM 2: Random Intercept by Occupation
#--------------------------------------------------------------------------------
# Accounts for unobserved occupation-level heterogeneity

cat("\n\n========== FITTING GLMM 2: RANDOM INTERCEPT BY OCCUPATION ==========\n")

# Check if occupation variable exists
if("occupation" %in% names(policies_clean)) {
  glmm2_occupation <- glmer(
    n_claims ~ 
      ns(age, 4) +
      ns(reported_mileage, 4) +
      gender + marital + employment + area +
      primary_usage + ncd_level + fuel +
      body_type + vehicle_power +
      age:gender +
      gender:marital +
      offset(log(exposure)) +
      (1 | occupation),  # Random intercept for occupation
    data = policies_clean,
    family = poisson(link = "log"),
    control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 100000))
  )
  
  cat("\n--- GLMM 2 Summary ---\n")
  print(summary(glmm2_occupation))
  cat("\nGLMM 2 AIC:", AIC(glmm2_occupation), "\n")
  
  cat("\nRandom effects variance (occupation):\n")
  print(VarCorr(glmm2_occupation))
} else {
  cat("\nOccupation variable not available - skipping this model\n")
  glmm2_occupation <- NULL
}


#--------------------------------------------------------------------------------
# GLMM 3: Random Intercept by Body Type
#--------------------------------------------------------------------------------
# Accounts for unobserved vehicle body type heterogeneity

cat("\n\n========== FITTING GLMM 3: RANDOM INTERCEPT BY BODY TYPE ==========\n")

glmm3_bodytype <- glmer(
  n_claims ~ 
    ns(age, 4) +
    ns(reported_mileage, 4) +
    gender + marital + employment + area +
    primary_usage + ncd_level + fuel +
    vehicle_power +
    age:gender +
    gender:marital +
    offset(log(exposure)) +
    (1 | body_type),  # Random intercept for body_type
  data = policies_clean,
  family = poisson(link = "log"),
  control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 100000))
)

cat("\n--- GLMM 3 Summary ---\n")
print(summary(glmm3_bodytype))
cat("\nGLMM 3 AIC:", AIC(glmm3_bodytype), "\n")

cat("\nRandom effects variance (body_type):\n")
print(VarCorr(glmm3_bodytype))


#--------------------------------------------------------------------------------
# GLMM 4: Random Slope Model (Age effect varies by Area)
#--------------------------------------------------------------------------------
# Allows the effect of age to vary across areas

cat("\n\n========== FITTING GLMM 4: RANDOM SLOPE BY AREA ==========\n")

glmm4_slope <- glmer(
  n_claims ~ 
    ns(age, 4) +
    ns(reported_mileage, 4) +
    gender + marital + employment +
    primary_usage + ncd_level + fuel +
    body_type + vehicle_power +
    age:gender +
    gender:marital +
    offset(log(exposure)) +
    (1 + age | area),  # Random intercept AND slope for age by area
  data = policies_clean,
  family = poisson(link = "log"),
  control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 100000))
)

cat("\n--- GLMM 4 Summary ---\n")
print(summary(glmm4_slope))
cat("\nGLMM 4 AIC:", AIC(glmm4_slope), "\n")

cat("\nRandom effects variance-covariance (area):\n")
print(VarCorr(glmm4_slope))


#================================================================================
# MODEL COMPARISON SUMMARY
#================================================================================

cat("\n\n========== MODEL COMPARISON ==========\n")

# Collect AICs
#===============================================================================
# MODEL COMPARISON SUMMARY (NO ZIP)
#===============================================================================
model_comparison <- data.frame(
  Model = c("Negative Binomial (original)",
            "Poisson GLM",
            "GLMM 1: Random Intercept (Area)",
            "GLMM 2: Random Intercept (Occupation)",
            "GLMM 3: Random Intercept (Body Type)",
            "GLMM 4: Random Slope (Age by Area)"),
  AIC = c(
    AIC(nb_combined),
    AIC(poisson_model),
    AIC(glmm1_area),
    ifelse(is.null(glmm2_occupation), NA, AIC(glmm2_occupation)),
    AIC(glmm3_bodytype),
    AIC(glmm4_slope)
  ),
  Dispersion = c(
    dispersion,
    dispersion_pois,
    NA, NA, NA, NA
  )
) %>%
  arrange(AIC) %>%
  mutate(Delta_AIC = AIC - min(AIC, na.rm = TRUE))

print(model_comparison)


model_comparison <- model_comparison %>%
  arrange(AIC) %>%
  mutate(Delta_AIC = AIC - min(AIC, na.rm = TRUE))

print(model_comparison)

cat("\n\nNotes:")
cat("\n- Lower AIC indicates better model fit")
cat("\n- Delta_AIC > 10 suggests substantial difference")
cat("\n- Dispersion >> 1 indicates overdispersion in Poisson/GLM")
cat("\n- GLMMs handle overdispersion through random effects")


#================================================================================
# SAVE MODEL OBJECTS
#================================================================================

cat("\n\n========== SAVING MODEL OBJECTS ==========\n")

# Save all models for later use
save(
  nb_combined,
  poisson_model,
  glmm1_area,
  glmm2_occupation,
  glmm3_bodytype,
  glmm4_slope,
  model_comparison,
  file = "claims_frequency_models.RData"
)

cat("All models saved to 'claims_frequency_models.RData'\n")


#================================================================================
# ADDITIONAL DIAGNOSTICS (Optional)
#================================================================================

cat("\n\n========== ADDITIONAL DIAGNOSTICS ==========\n")

# Function to plot residuals
plot_residuals <- function(model, model_name) {
  par(mfrow = c(2, 2))
  plot(model, main = model_name)
  par(mfrow = c(1, 1))
}

# Uncomment to generate diagnostic plots:
# plot_residuals(poisson_model, "Poisson GLM")
# plot_residuals(glmm1_area, "GLMM 1: Area Random Intercept")

cat("\nScript complete!\n")


## ================================
## Random-effects variance summary
## ================================
library(lme4)
library(dplyr)

# Put your fitted GLMMs in a named list (omit any that don't exist)
glmm_list <- list(
  "GLMM 1: (1|area)"        = glmm1_area,
  "GLMM 2: (1|occupation)"  = glmm2_occupation,
  "GLMM 3: (1|body_type)"   = glmm3_bodytype,
  "GLMM 4: (1 + age|area)"  = glmm4_slope
)

# Helper: extract VarCorr neatly (variance + sd) and add an ICC-style measure
# For Poisson GLMM with log link, level-1 variance is often approximated by pi^2/3 on latent scale.
latent_var <- (pi^2) / 3

extract_re <- function(mod, name){
  if (is.null(mod)) return(NULL)
  vc <- as.data.frame(VarCorr(mod))  # columns: grp, var1, var2, vcov, sdcor
  vc <- vc %>%
    mutate(
      Model = name,
      RE_term = ifelse(is.na(var2), var1, paste0(var1, ":", var2)),
      Variance = vcov,
      SD = sdcor
    ) %>%
    dplyr::select(Model, grp, RE_term, Variance, SD)
  
  # Add ICC for random-intercept component if present
  # (only meaningful for intercept variance; for slope models it’s still useful to report Var/SD)
  int_row <- vc %>% filter(RE_term == "(Intercept)")
  if (nrow(int_row) == 1) {
    icc <- int_row$Variance / (int_row$Variance + latent_var)
    vc <- vc %>% mutate(ICC_intercept = ifelse(RE_term == "(Intercept)", icc, NA_real_))
  } else {
    vc <- vc %>% mutate(ICC_intercept = NA_real_)
  }
  vc
}

re_table <- bind_rows(mapply(extract_re, glmm_list, names(glmm_list), SIMPLIFY = FALSE))

# Print clean table
re_table




#===============================================================================
# RANDOM EFFECTS VARIANCE SUMMARY (GLMMs)
#===============================================================================
#===============================================================================
# RANDOM EFFECTS VARIANCE SUMMARY (SAFE PRINT)
#===============================================================================
library(lme4)

# Put GLMMs in a list (remove NULLs safely)
glmm_list <- list(
  "GLMM 1: Random Intercept (Area)"       = glmm1_area,
  "GLMM 2: Random Intercept (Occupation)" = glmm2_occupation,
  "GLMM 3: Random Intercept (Body Type)"  = glmm3_bodytype,
  "GLMM 4: Random Slope (Age by Area)"    = glmm4_slope
)
glmm_list <- glmm_list[!sapply(glmm_list, is.null)]

# Extract VarCorr into a plain base data.frame
re_var_table <- do.call(rbind, lapply(names(glmm_list), function(nm) {
  vc <- as.data.frame(VarCorr(glmm_list[[nm]]))  # base data.frame
  
  vc$Model <- nm
  vc$Term  <- ifelse(is.na(vc$var2), vc$var1, paste0(vc$var1, ":", vc$var2))
  
  out <- vc[, c("Model", "grp", "Term", "vcov", "sdcor")]
  names(out) <- c("Model", "Group", "Term", "Variance", "SD")
  out
}))

# Safe print (base)
print(re_var_table, row.names = FALSE)
