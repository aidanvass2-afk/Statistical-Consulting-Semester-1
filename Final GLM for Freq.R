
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

