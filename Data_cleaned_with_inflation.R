library(dplyr)
library(zoo)
setwd("C:\\Users\\aidan\\OneDrive - University College Cork\\Documents\\Stats Consulting Sem 1 Final\\Data Cleaning Code")
data_large=read.csv("motor_policy_year_100k_2025-10-22.csv",header = T)
claims_data=read.csv("motor_claims_100k_2025-10-22.csv",header=T)



# 0) START from your current data_large

# Count NAs BEFORE for both fields

before_na_emp <- sum(is.na(data_large$employment))

before_na_cc  <- sum(is.na(data_large$engine_cc))

# 1) Build imputed engine_cc from the CURRENT data_large

data_cc_imputed <- data_large %>%
  
  mutate(row_id = row_number(),
         
         birth_year = cal_year - vehicle_age) %>%
  
  arrange(policy_id, transmission, fuel, body_type, vehicle_power, birth_year, cal_year) %>%
  
  group_by(policy_id, transmission, fuel, body_type, vehicle_power, birth_year) %>%
  
  mutate(
    
    ok_linear_age  = ifelse(n() >= 2, all(diff(cal_year) == diff(vehicle_age)), TRUE),
    
    engine_cc_work = ifelse(ok_linear_age, engine_cc, NA_real_),
    
    engine_cc_work = zoo::na.locf(engine_cc_work, na.rm = FALSE),
    
    engine_cc_work = zoo::na.locf(engine_cc_work, fromLast = TRUE, na.rm = FALSE),
    
    engine_cc_final = ifelse(is.na(engine_cc) & ok_linear_age, engine_cc_work, engine_cc)
    
  ) %>%
  
  ungroup() %>%
  
  arrange(row_id)

# 2) WRITE BACK engine_cc and drop helpers

data_large <- data_cc_imputed %>%
  
  mutate(engine_cc = engine_cc_final) %>%
  
  dplyr::select(-engine_cc_final, -engine_cc_work, -birth_year, -ok_linear_age, -row_id)

# 3) Now update EMPLOYMENT using OCCUPATION

data_large <- data_large %>%
  
  mutate(
    
    employment = case_when(
      
      is.na(employment) & !is.na(occupation) & occupation != "Unemployed" ~ "Employed",
      
      is.na(employment) & occupation == "Unemployed" ~ "Unemployed",
      
      TRUE ~ employment
      
    )
    
  )

# 4) Count NAs AFTER

after_na_cc  <- sum(is.na(data_large$engine_cc))

after_na_emp <- sum(is.na(data_large$employment))

cat("engine_cc NAs  | before:", before_na_cc,  " after:", after_na_cc,  "\n")

cat("employment NAs | before:", before_na_emp, " after:", after_na_emp, "\n")
#5)
policies_with_3 <- data_large %>%
  group_by(policy_id) %>%
  summarise(n_mileage_obs = sum(!is.na(reported_mileage)), .groups = "drop") %>%
  filter(n_mileage_obs == 3)

# How many such policies?
nrow(policies_with_3)

# Peek
head(policies_with_3)


# Compute policy means for those policies
means_3 <- data_large %>%
  semi_join(policies_with_3, by = "policy_id") %>%
  group_by(policy_id) %>%
  summarise(mean_mileage = mean(reported_mileage, na.rm = TRUE), .groups = "drop")

# Impute only for policies-with-3 and only on NA rows
data_large <- data_large %>%
  left_join(means_3, by = "policy_id") %>%
  mutate(
    reported_mileage_imp = ifelse(
      is.na(reported_mileage) & !is.na(mean_mileage), mean_mileage, reported_mileage
    )
  ) %>%
  dplyr::select(-mean_mileage)

data_large <- data_large %>%
  left_join(means_3, by = "policy_id") %>%
  mutate(
    reported_mileage = ifelse(
      is.na(reported_mileage) & !is.na(mean_mileage),
      mean_mileage,
      reported_mileage
    )
  ) %>%
  dplyr::select(-mean_mileage)
data_large <- data_large %>% dplyr::select(-reported_mileage_imp)
# 6) Full missingness table (sanity)

missing_summary <- data_large %>%
  
  summarise(across(everything(), ~ sum(is.na(.)))) %>%
  
  tidyr::pivot_longer(everything(), names_to = "variable", values_to = "n_missing") %>%
  
  mutate(total_rows = nrow(data_large),
         
         pct_missing = round(100 * n_missing / total_rows, 2)) %>%
  
  arrange(desc(pct_missing))

print(missing_summary, n = 30)
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
na_rows <- data_large %>%
  dplyr::filter(dplyr::if_any(c(reported_mileage, engine_cc), is.na))
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# (Optional but recommended) Reduce policy to one row per key, preferring non-NA vehicle_power
# Change 'policy_id' to your real key(s).
policy_keyed <- data_large %>%
  arrange(is.na(vehicle_power)) %>%        # non-NA first
  distinct(policy_id, .keep_all = TRUE) %>%# 1 row per policy_id
  dplyr::select(policy_id, vehicle_power)         # keep only what we need


# Join policy → claims and fill NAs in claims$vehicle_power
claims_fixed <- claims_data %>%
  left_join(policy_keyed, by = "policy_id", suffix = c("", "_from_policy")) %>%
  mutate(
    vehicle_power = coalesce(vehicle_power, vehicle_power_from_policy)
  ) %>%
  dplyr::select(-vehicle_power_from_policy)


# Check results
before <- sum(is.na(claims_data$vehicle_power))
after  <- sum(is.na(claims_fixed$vehicle_power))
cat("NAs before:", before, " | NAs after:", after, "\n")
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
# If you already have `na_rows`, use this:
na_ids <- na_rows %>% distinct(policy_id)

# Otherwise, derive them directly from data_large:
# na_ids <- data_large %>%
#   filter(if_any(c(reported_mileage, engine_cc), is.na)) %>%
#   distinct(policy_id)

# Drop those policy_ids from both datasets
policies_clean <- data_large %>% anti_join(na_ids, by = "policy_id")
claims_clean   <- claims_fixed %>% anti_join(na_ids, by = "policy_id")
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~#
#sanity check
library(dplyr)
library(tidyr)

# Helper: NA summary per column
na_summary <- function(df) {
  df %>%
    summarise(across(everything(), ~sum(is.na(.)))) %>%
    pivot_longer(everything(), names_to = "column", values_to = "n_na") %>%
    mutate(n_total = nrow(df), pct_na = round(100 * n_na / n_total, 2)) %>%
    arrange(desc(n_na))
}

# Run for each dataset
(policies_na_summary <- na_summary(policies_clean))   # for data_large
(claims_na_summary   <- na_summary(claims_clean) ) # for claims_data
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~###

## --- Setup ---------------------------------------------------------------
suppressPackageStartupMessages({
  library(dplyr)
})

# Fields we want to bring from policies into claims
add_fields <- c(
  "employment", "marital", "num_drivers", "occupation",
  "primary_usage", "reported_mileage", "vehicle_age", "years_licensed"
)

## --- Harmonise join keys (type mismatches can break joins) --------------
policies_clean <- policies_clean %>%
  mutate(policy_id = as.character(policy_id),
         cal_year  = as.integer(cal_year))

claims_clean <- claims_clean %>%
  mutate(policy_id = as.character(policy_id),
         cal_year  = as.integer(cal_year))

## --- Work out exactly which columns to add ------------------------------
have_in_policies <- intersect(add_fields, names(policies_clean))
need_to_add <- setdiff(have_in_policies, names(claims_clean))

if (length(need_to_add) == 0) {
  message("Nothing to add: none of the requested fields are available (or they're already in claims_clean).")
  claims_enriched <- claims_clean
} else {
  ## --- Deduplicate policies on (policy_id, cal_year) --------------------
  # If duplicates exist, we keep the first occurrence per key
  policies_for_join <- policies_clean %>%
    dplyr::select(policy_id, cal_year, all_of(need_to_add)) %>%
    arrange(policy_id, cal_year) %>%
    distinct(policy_id, cal_year, .keep_all = TRUE)
  
  dup_n <- policies_clean %>%
    count(policy_id, cal_year, name = "n") %>%
    filter(n > 1) %>% nrow()
  if (dup_n > 0) {
    message("Note: found ", dup_n, " duplicated (policy_id, cal_year) keys in policies_clean; using the first per key.")
  }
  
  ## --- Join onto claims --------------------------------------------------
  claims_enriched <- claims_clean %>%
    left_join(policies_for_join, by = c("policy_id", "cal_year"))
  
  ## --- Quick diagnostics -------------------------------------------------
  match_diag <- claims_clean %>%
    distinct(policy_id, cal_year) %>%
    left_join(policies_for_join %>% mutate(.has_match = TRUE) %>%
                dplyr::select(policy_id, cal_year, .has_match),
              by = c("policy_id","cal_year")) %>%
    summarise(
      n_claim_keys = n(),
      n_matched    = sum(!is.na(.has_match)),
      match_rate   = n_matched / n_claim_keys
    )
  print(match_diag)
}

# Use `claims_enriched` downstream.


## claims_enriched and policies_cleaned are the correct data sets


##Looking at inflation
# Load necessary library
library(dplyr)
library(ggplot2)
names(claims_enriched)
# Step 1: Group by year and calculate mean gross_amount
mean_gross_by_year <- claims_enriched %>%
  group_by(cal_year) %>%
  summarise(mean_gross_amount = mean(gross_amount, na.rm = TRUE))

# Step 2: Plot the results
ggplot(mean_gross_by_year, aes(x = cal_year, y = mean_gross_amount)) +
  geom_line(color = "steelblue", size = 1.2) +
  geom_point(color = "darkred", size = 2) +
  labs(title = "Mean gross Amount by Year",
       x = "Calendar Year",
       y = "Mean gross Amount") +
  theme_minimal()

# Add percentage increase column
mean_gross_by_year <- mean_gross_by_year %>%
  arrange(cal_year) %>%
  mutate(pct_increase = (mean_gross_amount - lag(mean_gross_amount)) / lag(mean_gross_amount) * 100)
mean_gross_by_year


##Inflation rates from december to december
#Load data that was downloaded from CPI website with base 2023 
#and form the sub indice Maintenance and repair of personal transport equipment
getwd()
library(readxl)
Inflation_data_CPI <- read_excel("CPI_Maint_transport 1.xlsx", sheet = "Unpivoted")
summary(Inflation_data_CPI)

#remove unwanted columns
Inflation_data_CPI <- Inflation_data_CPI %>%
  select(-`Statistic Label`,
         -`Detailed Sub Indices`,
         -UNIT)
summary(Inflation_data_CPI)
head(Inflation_data_CPI)

# Extract year from Month column
Inflation_data_CPI <- Inflation_data_CPI %>%
  mutate(Year = as.integer(substr(Month, 1, 4)))

#Average CPI per year
annual_cpi <- Inflation_data_CPI %>%
  mutate(Year = as.integer(substr(Month, 1, 4))) %>%
  group_by(Year) %>%
  summarise(cpi_index = mean(VALUE, na.rm = TRUE))

#Comparing CPI with Gross
#adding column to annual_cpi for percent increase
annual_cpi <- annual_cpi %>%
  arrange(Year) %>%   # make sure years are in order
  mutate(pct_increase = (cpi_index - lag(cpi_index)) / lag(cpi_index) * 100)
annual_cpi <- annual_cpi %>%
  rename(cpi_pct_increase = pct_increase)
annual_cpi
comparison_data <- mean_gross_by_year %>%
  left_join(annual_cpi, by = c("cal_year" = "Year"))
comparison_data

#Graph CPI next to mean_gross_amount
combined_data <- mean_gross_by_year %>%
  left_join(annual_cpi, by = c("cal_year" = "Year"))

library(tidyr)
library(ggplot2)

# Reshape data to long format
plot_data <- combined_data %>%
  select(cal_year, mean_gross_amount, cpi_index) %>%
  pivot_longer(cols = c(mean_gross_amount, cpi_index),
               names_to = "variable", values_to = "value")

# Faceted plot
ggplot(plot_data, aes(x = cal_year, y = value, color = variable)) +
  geom_line(size = 1.2) +
  geom_point(size = 2) +
  facet_wrap(~ variable, scales = "free_y", ncol = 1) +
  labs(title = "CPI Index and Mean Gross Amount Over Time",
       x = "Calendar Year",
       y = NULL) +
  theme_minimal()


#Inflate Mean gross amounts
# Get CPI for 2025 (new base year)
cpi_2025 <- annual_cpi %>%
  filter(Year == 2025) %>%
  pull(cpi_index) %>%
  unique() %>%
  .[1]  # ensures it's a single numeric value

# Inflate all gross amounts to 2025 prices
combined_data <- combined_data %>%
  mutate(mean_gross_inflated_2025 = mean_gross_amount * (cpi_2025 / cpi_index))
combined_data

#plot inflated gross amounts
ggplot(combined_data, aes(x = cal_year, y = mean_gross_inflated_2025)) +
  geom_line(color = "steelblue", size = 1.2) +
  geom_point(color = "darkred", size = 2) +
  labs(title = "Inflated Mean gross Amount by Year to 2025 prices",
       x = "Calendar Year",
       y = "Mean gross Amount") +
  theme_minimal()

#now to add a column called gross_amount_2025 to claims_enriched 
#This will have all the gross amounts in 2025 prices
# Create a named vector: names = years, values = CPI
cpi_lookup <- setNames(annual_cpi$cpi_index, annual_cpi$Year)

# Get CPI for 2025
cpi_2025 <- cpi_lookup["2025"]

claims_enriched <- claims_enriched %>%
  mutate(
    cpi_year = cpi_lookup[as.character(cal_year)],
    gross_amount_2025 = gross_amount * (cpi_2025 / cpi_year)
  )
avg_claims_by_year <- claims_enriched %>%
  group_by(cal_year) %>%
  summarise(
    avg_inflated_claim = mean(gross_amount_2025, na.rm = TRUE),
    n_claims = n()   # optional: count of claims per year
  ) %>%
  arrange(cal_year)
avg_claims_by_year
#Now claims_enriched has a new column gross_amount_2025 that is the inflated 
#to 2025 prices

## claims_enriched and policies_cleaned are the correct data sets