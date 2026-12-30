


#*********************************************************************
#               SIMULATION STUDY 
#   FOUR MODELS: GLM, GLMM, LightGBM, GMELightGBM
# Data generating process (DGP):
#   - Child-level: linear age, gender, english, preschool (from real GLM)
#   - Household-level non-linearities:
#       * Lacking electricity after age 11 leads to penalty 0.08*(age-11)^2
#       * Having electricity leads to constant protection -0.4
#       * Lacking motorbike after age 12 leads to penalty 0.06*(age-11)^2
#       * Having motorbike → constant protection -0.3
#       * No assets at all (W1=0 & W2=0) leads to additional penalty 1.8
#   - Household random intercept N(0, sigma_u_synth)
# Models evaluated:
#   1. GLM (standard logistic regression, ignores clustering)
#   2. GLMM (random intercept only, using centered covariates)
#   3. LightGBM (gradient boosting, non-multilevel)
#   4. GMELightGBM (LightGBM + random intercept)
#*********************************************************************

rm(list = ls())
set.seed(123)

# Load packages
library(rio)
library(dplyr)
library(tidyr)
library(lightgbm)
library(pROC)
library(lme4)
library(PRROC)

#========================================================================
# STEP 1: LOAD REAL DATA TO OBTAIN LINEAR COEFFICIENTS
#========================================================================
cat("Loading real data ...\n")
data_Total <- rio::import("C:/Users/USER/OneDrive - Linköpings universitet/Frank Miller's files - StudentDropoutModelling/totaldropoutset1.csv")
combined_data <- rbind(
  data_Total[data_Total$id_database == "TZ12", ],
  data_Total[data_Total$id_database == "TZ13", ]
)

real_data <- combined_data %>%
  mutate(
    Y_ij = dropout,
    W1_j = asset_elec,
    W2_j = asset_motorbike,
    X1_ij = age,
    X2_ij = factor(gender),
    Z1_ij = english1_imputed,
    Z2_ij = wentToPreschool,
    householdID = id_hh
  ) %>%
  filter(!is.na(Y_ij), !is.na(householdID))

glm_real <- glm(Y_ij ~ W1_j + W2_j + X1_ij + X2_ij + Z1_ij + Z2_ij,
                data = real_data, family = binomial)
coef_real <- coef(glm_real)
cat("Real-data GLM coefficients (linear part):\n")
print(coef_real)

splittype <- "Ind"   # "HH" for household split, "Ind" for individual split
testresultsL <- NULL

# High-resolution tau from 0 to 3 in steps of 0.1
tau0vector <- seq(0, 3, by = 0.1)

#========================================================================
# STEP 2: GENERATE SYNTHETIC DATA WITH HOUSEHOLD-LEVEL NON-LINEAR EFFECTS
#========================================================================
generate_household_jcurve_data <- function(sigma_u_synth, target_dropout_rate = 0.074) {
  
  household_vector <- real_data$householdID[order(real_data$householdID)]
  n <- length(household_vector)
  hh_unique <- unique(household_vector)
  N_hh <- length(hh_unique)
  
  # Generate covariates
  age <- runif(n, min = 6.5, max = 16.5)
  gender0 <- rbinom(n, size = 1, prob = 0.5)
  gender <- ifelse(gender0 == 1, "Male", "Female")
  english <- rbinom(n, size = 1, prob = plogis(-5.55 + 0.375 * age))
  preschool <- rbinom(n, size = 1, prob = 0.5)
  
  # Household assets
  both_idx <- sample(1:N_hh, size = round(N_hh * 0.05))
  remaining_hh <- setdiff(1:N_hh, both_idx)
  elec_only_idx <- sample(remaining_hh, size = round(N_hh * 0.15))
  remaining_hh <- setdiff(remaining_hh, elec_only_idx)
  motor_only_idx <- sample(remaining_hh, size = round(N_hh * 0.05))
  # The rest (about 75%) have no assets (W1=0, W2=0)
  
  hh_properties <- data.frame(
    householdID = hh_unique,
    W1_j = 0,
    W2_j = 0,
    b0 = rnorm(N_hh, mean = 0, sd = sigma_u_synth)
  )
  hh_properties$W1_j[both_idx] <- 1
  hh_properties$W1_j[elec_only_idx] <- 1
  hh_properties$W2_j[both_idx] <- 1
  hh_properties$W2_j[motor_only_idx] <- 1
  
  base_synth <- data.frame(householdID = household_vector) %>%
    left_join(hh_properties, by = "householdID") %>%
    mutate(
      X1_ij = age,
      X2_ij = factor(gender),
      Z1_ij = english,
      Z2_ij = preschool
    )
  
  # --------------------------------------------------------------------
  # NON-LINEAR IMPACTS ON CLUSTERING COVARIATES (W1_j, W2_j)
  # --------------------------------------------------------------------
  base_synth <- base_synth %>%
    mutate(
      # Child metrics remain pure linear structures
      child_linear = coef_real["X1_ij"] * X1_ij + 
        coef_real["X2_ijMale"] * (X2_ij == "Male") + 
        coef_real["Z1_ij"] * Z1_ij + 
        coef_real["Z2_ij"] * Z2_ij,
      
      # Household assets: exponential penalty past age 11 (using exponent 2)
      household_nonlinear_W1 = ifelse(X1_ij > 11 & W1_j == 0, 
                                      0.08 * (X1_ij - 11)^2, 
                                      -0.4 * W1_j),
      household_nonlinear_W2 = ifelse(X1_ij > 11 & W2_j == 0, 
                                      0.06 * (X1_ij - 11)^2, 
                                      -0.3 * W2_j),
      
      # Additional penalty when both assets missing
      asset_penalty = ifelse(W1_j == 0 & W2_j == 0, 1.80, 0)
    )
  
  eta_no_intercept <- with(base_synth, 
                           child_linear + household_nonlinear_W1 + 
                             household_nonlinear_W2 + asset_penalty + b0)
  
  # Find intercept that achieves target dropout rate (≈7.4%)
  overall_prob <- function(beta0) mean(plogis(beta0 + eta_no_intercept))
  beta0_target <- uniroot(function(b) overall_prob(b) - target_dropout_rate,
                          interval = c(-10, 10), extendInt = "yes")$root
  
  # Generate binary outcomes
  synth_data <- base_synth %>%
    mutate(
      eta = beta0_target + eta_no_intercept,
      prob = plogis(eta),
      Y_ij = rbinom(n(), 1, prob)
    ) %>%
    select(householdID, X1_ij, X2_ij, Z1_ij, Z2_ij, W1_j, W2_j, Y_ij) %>%
    mutate(
      X2_ij = factor(X2_ij),
      Z1_ij = as.numeric(Z1_ij),
      Z2_ij = as.numeric(Z2_ij),
      W1_j = as.numeric(W1_j),
      W2_j = as.numeric(W2_j)
    )
  
  return(synth_data)
}

#========================================================================
# STEP 3: SIMULATION LOOP
#========================================================================
for (itau in seq_along(tau0vector)) {
  sigma_u_synth <- tau0vector[itau]
  cat(rep("=", 60), "\n")
  cat(sprintf("tau0 = %.2f (%d/%d)\n", sigma_u_synth, itau, length(tau0vector)))
  cat(rep("=", 60), "\n")
  
  set.seed(789 + itau * 10)
  synth_data <- generate_household_jcurve_data(sigma_u_synth, target_dropout_rate = 0.074)
  
  cat("Synthetic data: ", nrow(synth_data), " children, ",
      n_distinct(synth_data$householdID), " households\n")
  cat("Observed dropout rate: ", round(mean(synth_data$Y_ij), 4), "\n")
  
  # --- Preprocessing and centering
  overall_means <- synth_data %>%
    summarise(
      mean_X1_ij = mean(X1_ij), mean_Z1_ij = mean(Z1_ij),
      mean_W1_j = mean(W1_j), mean_W2_j = mean(W2_j)
    )
  model_data <- synth_data %>%
    mutate(
      X1_ij_c = X1_ij - overall_means$mean_X1_ij,
      Z1_ij_c = Z1_ij - overall_means$mean_Z1_ij,
      W1_j_c = W1_j - overall_means$mean_W1_j,
      W2_j_c = W2_j - overall_means$mean_W2_j
    ) %>%
    group_by(householdID) %>% filter(n() >= 1) %>% ungroup()
  
  # --- Train/test split (by individual by default, can switch to HH)
  if (splittype == "HH") {
    household_stats <- model_data %>%
      group_by(householdID) %>%
      summarise(has_dropout = any(Y_ij == 1), .groups = 'drop')
    set.seed(123)
    dropout_hh <- household_stats$householdID[household_stats$has_dropout]
    non_dropout_hh <- household_stats$householdID[!household_stats$has_dropout]
    train_dropout <- sample(dropout_hh, floor(0.7 * length(dropout_hh)))
    train_non <- sample(non_dropout_hh, floor(0.7 * length(non_dropout_hh)))
    train_hh <- c(train_dropout, train_non)
    test_hh <- setdiff(household_stats$householdID, train_hh)
    train_data <- model_data %>% filter(householdID %in% train_hh)
    test_data <- model_data %>% filter(householdID %in% test_hh)
  } else {
    ntot <- nrow(model_data)
    train_idx <- sample(1:ntot, floor(0.7 * ntot))
    train_data <- model_data[train_idx, ]
    test_data <- model_data[-train_idx, ]
  }
  
  cat("Training set: ", nrow(train_data), " children, dropout rate = ",
      round(mean(train_data$Y_ij), 4), "\n")
  cat("Test set: ", nrow(test_data), " children, dropout rate = ",
      round(mean(test_data$Y_ij), 4), "\n")
  
  # --- Robust scaling and factor encoding for tree-based models
  robust_scale <- function(x) {
    x_med <- median(x, na.rm = TRUE)
    x_iqr <- IQR(x, na.rm = TRUE)
    if (x_iqr == 0) x_iqr <- 1
    (x - x_med) / x_iqr
  }
  train_processed <- train_data %>%
    mutate(
      X1_ij_scaled = robust_scale(X1_ij),
      Z1_ij_scaled = robust_scale(Z1_ij),
      W1_j_scaled = robust_scale(W1_j),
      W2_j_scaled = robust_scale(W2_j),
      X2_ij = factor(X2_ij),
      Z2_ij = factor(Z2_ij)
    )
  scale_params <- train_data %>%
    summarise(
      X1_med = median(X1_ij), X1_iqr = IQR(X1_ij),
      Z1_med = median(Z1_ij), Z1_iqr = IQR(Z1_ij),
      W1_med = median(W1_j), W1_iqr = IQR(W1_j),
      W2_med = median(W2_j), W2_iqr = IQR(W2_j)
    )
  test_processed <- test_data %>%
    mutate(
      X1_ij_scaled = (X1_ij - scale_params$X1_med) / (scale_params$X1_iqr + 1e-8),
      Z1_ij_scaled = (Z1_ij - scale_params$Z1_med) / (scale_params$Z1_iqr + 1e-8),
      W1_j_scaled = (W1_j - scale_params$W1_med) / (scale_params$W1_iqr + 1e-8),
      W2_j_scaled = (W2_j - scale_params$W2_med) / (scale_params$W2_iqr + 1e-8),
      X2_ij = factor(X2_ij),
      Z2_ij = factor(Z2_ij)
    )
  
  handle_missing_levels <- function(data, train_data) {
    for (var in c("X2_ij", "Z2_ij")) {
      train_levels <- levels(train_data[[var]])
      data_levels <- levels(data[[var]])
      missing <- setdiff(data_levels, train_levels)
      if (length(missing) > 0) {
        most_common <- names(sort(table(train_data[[var]]), decreasing = TRUE))[1]
        levels(data[[var]]) <- c(levels(data[[var]]), most_common)
        data[[var]][data[[var]] %in% missing] <- most_common
        data[[var]] <- factor(data[[var]], levels = train_levels)
      }
    }
    return(data)
  }
  test_processed <- handle_missing_levels(test_processed, train_processed)
  
  # --- Helper functions (MCC, threshold, performance) ---
  calculate_mcc_robust <- function(TP, TN, FP, FN) {
    TP <- as.double(TP); TN <- as.double(TN); FP <- as.double(FP); FN <- as.double(FN)
    numerator <- (TP * TN) - (FP * FN)
    term1 <- TP + FP; term2 <- TP + FN; term3 <- TN + FP; term4 <- TN + FN
    if (any(c(term1, term2, term3, term4) == 0)) return(0)
    log_denom <- 0.5 * (log(term1) + log(term2) + log(term3) + log(term4))
    denominator <- exp(log_denom)
    if (is.na(denominator) || denominator == 0) return(0)
    return(numerator / denominator)
  }
  find_optimal_threshold <- function(probs, actual) {
    if (length(unique(actual)) < 2) return(0.5)
    roc_obj <- roc(actual, probs, quiet = TRUE)
    coords_obj <- coords(roc_obj, "best", best.method = "youden", ret = "threshold", quiet = TRUE)
    optimal_thresh <- as.numeric(coords_obj["threshold"])
    return(max(0.05, min(0.95, optimal_thresh)))
  }
  calculate_performance <- function(actual, predicted, probs, model_name, dataset_name) {
    cm <- table(Actual = factor(actual, levels = c(0,1)),
                Predicted = factor(predicted, levels = c(0,1)))
    cat(sprintf("\n%s - %s Confusion Matrix:\n", model_name, dataset_name))
    print(cm)
    metrics <- list(cm = cm, accuracy = mean(predicted == actual))
    if (nrow(cm) == 2 && ncol(cm) == 2) {
      TP <- cm[2,2]; TN <- cm[1,1]; FP <- cm[1,2]; FN <- cm[2,1]
      metrics$sensitivity <- TP / (TP + FN + 1e-8)
      metrics$specificity <- TN / (TN + FP + 1e-8)
      metrics$precision <- TP / (TP + FP + 1e-8)
      metrics$f1 <- 2 * metrics$precision * metrics$sensitivity / (metrics$precision + metrics$sensitivity + 1e-8)
      metrics$balanced_accuracy <- (metrics$sensitivity + metrics$specificity) / 2
      metrics$mcc <- calculate_mcc_robust(TP, TN, FP, FN)
    } else {
      metrics$sensitivity <- metrics$specificity <- metrics$precision <- metrics$f1 <- metrics$balanced_accuracy <- metrics$mcc <- NA
    }
    if (length(unique(actual)) == 2 && length(unique(probs)) > 1) {
      roc_obj <- roc(actual, probs, quiet = TRUE)
      metrics$roc_auc <- auc(roc_obj)
      tryCatch({
        pr_obj <- pr.curve(scores.class0 = probs[actual == 1],
                           scores.class1 = probs[actual == 0],
                           curve = TRUE)
        metrics$pr_auc <- pr_obj$auc.integral
      }, error = function(e) metrics$pr_auc <- NA)
    } else {
      metrics$roc_auc <- metrics$pr_auc <- NA
    }
    return(metrics)
  }
  display_metrics <- function(metrics, model_name, dataset_name) {
    cat(sprintf("\n%s - %s Performance:\n", model_name, dataset_name))
    if (!is.na(metrics$roc_auc)) cat("- ROC AUC:", round(metrics$roc_auc, 4), "\n")
    if (!is.na(metrics$pr_auc)) cat("- PR AUC:", round(metrics$pr_auc, 4), "\n")
    cat("- Accuracy:", round(metrics$accuracy, 4), "\n")
    if (!is.na(metrics$sensitivity)) cat("- Sensitivity:", round(metrics$sensitivity, 4), "\n")
    if (!is.na(metrics$specificity)) cat("- Specificity:", round(metrics$specificity, 4), "\n")
    if (!is.na(metrics$precision)) cat("- Precision:", round(metrics$precision, 4), "\n")
    if (!is.na(metrics$f1)) cat("- F1-Score:", round(metrics$f1, 4), "\n")
    if (!is.na(metrics$balanced_accuracy)) cat("- Balanced Accuracy:", round(metrics$balanced_accuracy, 4), "\n")
    if (!is.na(metrics$mcc)) cat("- MCC:", round(metrics$mcc, 4), "\n")
  }
  
  #%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  # MODEL 1: STANDARD LOGISTIC REGRESSION (GLM)
  #%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  cat("\n")
  cat(rep("=", 60), "\n", sep="")
  cat("MODEL 1: STANDARD LOGISTIC REGRESSION (GLM)\n")
  cat(rep("=", 60), "\n\n", sep="")
  
  glm_model <- glm(
    Y_ij ~ W1_j + W2_j + X1_ij + X2_ij + Z1_ij + Z2_ij,
    data = train_data,
    family = binomial(link = "logit")
  )
  
  cat("=== GLM SUMMARY ===\n")
  print(summary(glm_model))
  
  # Predictions on test data
  glm_test_probs <- predict(glm_model, newdata = test_data, type = "response")
  opt_thresh_glm <- find_optimal_threshold(glm_test_probs, test_data$Y_ij)
  glm_test_pred <- ifelse(glm_test_probs > opt_thresh_glm, 1, 0)
  glm_test_metrics <- calculate_performance(test_data$Y_ij, glm_test_pred,
                                            glm_test_probs, "GLM", "Test")
  display_metrics(glm_test_metrics, "GLM", "Test")
  
  #%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  # MODEL 2: TWO-LEVEL RANDOM INTERCEPT MODEL (GLMM)
  #%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  cat("\n")
  cat(rep("=", 60), "\n", sep="")
  cat("MODEL 2: TWO-LEVEL RANDOM INTERCEPT MODEL (GLMM)\n")
  cat(rep("=", 60), "\n\n", sep="")
  
  glmm_model <- tryCatch({
    glmer(
      Y_ij ~ W1_j_c + W2_j_c + X1_ij_c + X2_ij + Z1_ij_c + Z2_ij + (1 | householdID),
      data = train_data,
      family = binomial(link = "logit"),
      nAGQ = 0,
      control = glmerControl(optimizer = "nloptwrap")
    )
  }, error = function(e) NULL)
  
  if (!is.null(glmm_model)) {
    cat("=== GLMM SUMMARY ===\n")
    print(summary(glmm_model))
    cat("AIC:", round(AIC(glmm_model), 2), "\n")
    cat("BIC:", round(BIC(glmm_model), 2), "\n")
    cat("Log-Likelihood:", round(logLik(glmm_model), 2), "\n")
    
    if (splittype == "HH") {
      glmm_test_probs <- predict(glmm_model, newdata = test_data,
                                 type = "response", re.form = NA)
    } else {
      glmm_test_probs <- predict(glmm_model, newdata = test_data,
                                 type = "response", allow.new.levels = TRUE)
    }
    # Calibrate if needed (optional)
    if (mean(glmm_test_probs) < 0.01) {
      glmm_test_probs <- calibrate(glmm_test_probs, 
                                   predict(glmm_model, type = "response"), 
                                   train_data$Y_ij)
    }
    opt_thresh_glmm <- find_optimal_threshold(glmm_test_probs, test_data$Y_ij)
    glmm_test_pred <- ifelse(glmm_test_probs > opt_thresh_glmm, 1, 0)
    glmm_test_metrics <- calculate_performance(test_data$Y_ij, glmm_test_pred,
                                               glmm_test_probs, "GLMM", "Test")
    display_metrics(glmm_test_metrics, "GLMM", "Test")
  } else {
    cat("GLMM failed to converge. Using fallback (GLM predictions).\n")
    glmm_test_probs <- glm_test_probs
    glmm_test_metrics <- glm_test_metrics
  }
  
  #%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  # MODEL 3: LightGBM (non-multilevel)
  #%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  cat("\n=== TRAINING LightGBM MODEL ===\n")
  train_lgb <- train_processed %>%
    mutate(X2_code = as.integer(X2_ij) - 1, Z2_code = as.integer(Z2_ij) - 1) %>%
    dplyr::select(W1_j_scaled, W2_j_scaled, X1_ij_scaled, X2_code, Z1_ij_scaled, Z2_code)
  test_lgb <- test_processed %>%
    mutate(X2_code = as.integer(X2_ij) - 1, Z2_code = as.integer(Z2_ij) - 1) %>%
    dplyr::select(W1_j_scaled, W2_j_scaled, X1_ij_scaled, X2_code, Z1_ij_scaled, Z2_code)
  
  train_matrix <- as.matrix(train_lgb)
  test_matrix <- as.matrix(test_lgb)
  train_labels <- train_processed$Y_ij
  test_labels <- test_processed$Y_ij
  
  params_lgb <- list(
    objective = "binary", metric = "auc", boosting = "gbdt",
    num_leaves = 31, learning_rate = 0.05, feature_fraction = 0.8,
    bagging_fraction = 0.8, bagging_freq = 5, lambda_l2 = 5,
    min_child_samples = 20, verbose = -1
  )
  dtrain <- lgb.Dataset(data = train_matrix, label = train_labels)
  set.seed(123)
  cv_result <- lgb.cv(params = params_lgb, data = dtrain, nrounds = 500,
                      nfold = 5, early_stopping_rounds = 20, verbose = -1)
  best_iter <- cv_result$best_iter
  lgb_model <- lgb.train(params = params_lgb, data = dtrain, nrounds = best_iter, verbose = -1)
  
  train_lgb_probs <- predict(lgb_model, train_matrix)
  test_lgb_probs <- predict(lgb_model, test_matrix)
  train_f_xij <- qlogis(pmin(pmax(train_lgb_probs, 0.001), 0.999))
  test_f_xij <- qlogis(pmin(pmax(test_lgb_probs, 0.001), 0.999))
  train_f_mean <- mean(train_f_xij); train_f_sd <- sd(train_f_xij)
  train_f_scaled <- (train_f_xij - train_f_mean) / (train_f_sd + 1e-8)
  test_f_scaled <- (test_f_xij - train_f_mean) / (train_f_sd + 1e-8)
  
  opt_thresh_lgb <- find_optimal_threshold(train_lgb_probs, train_labels)
  train_lgb_pred <- ifelse(train_lgb_probs > opt_thresh_lgb, 1, 0)
  test_lgb_pred <- ifelse(test_lgb_probs > opt_thresh_lgb, 1, 0)
  
  train_processed$f_xij_scaled <- train_f_scaled
  test_processed$f_xij_scaled <- test_f_scaled
  
  lgb_test_metrics <- calculate_performance(test_labels, test_lgb_pred,
                                            test_lgb_probs, "LightGBM", "Test")
  display_metrics(lgb_test_metrics, "LightGBM", "Test")
  
  #%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  # MODEL 4: HYBRID (LightGBM + Random Intercept) = GMELightGBM
  #%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
  cat("\n=== TRAINING HYBRID MODEL (GMELightGBM) ===\n")
  hybrid_model <- tryCatch({
    glmer(Y_ij ~ f_xij_scaled + (1 | householdID),
          data = train_processed, family = binomial,
          nAGQ = 0, control = glmerControl(optimizer = "nloptwrap"))
  }, error = function(e) NULL)
  
  if (!is.null(hybrid_model)) {
    
    train_hybrid_probs <- predict(hybrid_model, type = "response")
    
    if (splittype == "HH") {
      test_hybrid_probs <- predict(hybrid_model, newdata = test_processed,
                                   type = "response", re.form = NA)
    } else {
      test_hybrid_probs <- predict(hybrid_model, newdata = test_processed,
                                   type = "response", allow.new.levels = TRUE)
    }
    
    calibrate <- function(test_probs, train_probs, train_labels) {
      mean_train <- mean(train_labels)
      mean_test <- mean(test_probs)
      if (mean_test > 0) {
        scale <- min(3, max(0.3, mean_train / mean_test))
        return(pmin(pmax(test_probs * scale, 0.001), 0.999))
      }
      return(test_probs)
    }
    test_hybrid_probs <- calibrate(test_hybrid_probs, train_hybrid_probs, train_labels)
    opt_thresh_hybrid <- find_optimal_threshold(train_hybrid_probs, train_labels)
    train_hybrid_pred <- ifelse(train_hybrid_probs > opt_thresh_hybrid, 1, 0)
    test_hybrid_pred <- ifelse(test_hybrid_probs > opt_thresh_hybrid, 1, 0)
    hybrid_test_metrics <- calculate_performance(test_labels, test_hybrid_pred,
                                                 test_hybrid_probs, "GMELightGBM", "Test")
  } else {
    # Fallback weighted average
    hh_rate_train <- train_processed %>%
      group_by(householdID) %>% summarise(hh_rate = mean(Y_ij), .groups = 'drop')
    train_hybrid <- train_processed %>%
      left_join(hh_rate_train, by = "householdID") %>%
      mutate(hybrid_prob = 0.8 * lgb_prob + 0.2 * hh_rate) %>% pull(hybrid_prob)
    test_hybrid <- test_processed %>%
      left_join(hh_rate_train, by = "householdID") %>%
      mutate(hh_rate = ifelse(is.na(hh_rate), mean(train_labels), hh_rate),
             hybrid_prob = 0.8 * lgb_prob + 0.2 * hh_rate) %>% pull(hybrid_prob)
    opt_thresh_hybrid <- find_optimal_threshold(train_hybrid, train_labels)
    test_hybrid_pred <- ifelse(test_hybrid > opt_thresh_hybrid, 1, 0)
    hybrid_test_metrics <- calculate_performance(test_labels, test_hybrid_pred,
                                                 test_hybrid, "GMELightGBM (fallback)", "Test")
  }
  display_metrics(hybrid_test_metrics, "GMELightGBM", "Test")
  
  # Store test MCC for all four models
  testresultsL <- cbind(testresultsL,
                        c(sigma_u_synth,
                          glm_test_metrics$mcc,
                          glmm_test_metrics$mcc,
                          lgb_test_metrics$mcc,
                          hybrid_test_metrics$mcc))
  
  #testresultsL <- cbind(testresultsL,
  #                     c(sigma_u_synth,
  #                      glm_test_metrics$pr_auc,
  #                     glmm_test_metrics$pr_auc,
  #                    lgb_test_metrics$pr_auc,
  #                   hybrid_test_metrics$pr_auc))
  
  #testresultsL <- cbind(testresultsL,
  #                      c(sigma_u_synth,
  #                       glm_test_metrics$balanced_accuracy,
  #                      glmm_test_metrics$balanced_accuracy,
  #                     lgb_test_metrics$balanced_accuracy,
  #                    hybrid_test_metrics$balanced_accuracy))
  
}

#========================================================================
# PLOT ALL FOUR TEST MCC CURVES
#========================================================================
real_tau <- 1.5          # Realistic value based on earlier fit
estimated_tau <- 1.97   # Estimated from model (e.g., GLMM fit to real data)

# Extract rows: row1 = tau, row2 = GLM_test_MCC, row3 = GLMM_test_MCC,
# row4 = LightGBM_test_MCC, row5 = Hybrid_test_MCC
tau_vals <- testresultsL[1,]
glm_mcc <- testresultsL[2,]
glmm_mcc <- testresultsL[3,]
lgb_mcc <- testresultsL[4,]
hybrid_mcc <- testresultsL[5,]

plot(tau_vals, glm_mcc, type = "l", lwd = 2, lty = 4, col = "black",
     xlab = expression(tau ~ "(SD)"),
     ylab = "Matthews Correlation Coefficient (MCC)",
     main = "      ",
     ylim = c(0, 1), xlim = c(0, 3))
lines(tau_vals, glmm_mcc, lwd = 2, lty = 3, col = "darkgreen")
lines(tau_vals, lgb_mcc, lwd = 2, lty = 2, col = "blue")
lines(tau_vals, hybrid_mcc, lwd = 2, lty = 1, col = "red")

# Vertical lines for reference tau values
abline(v = real_tau, col = "gray40", lty = 3, lwd = 2)
abline(v = estimated_tau, col = "gray60", lty = 4, lwd = 2)

# Annotations
text(real_tau - 0.02, 0.1, paste0("Real τ ≈ ", real_tau), col = "gray40", cex = 0.9)
text(estimated_tau + 0.5, 0.05, paste0("Estimated τ ≈ ", estimated_tau), col = "gray60", cex = 0.9)

legend("topleft", lwd = 2, lty = c(4,3,2,1), 
       col = c("black", "darkgreen", "blue", "red"),
       legend = c("GLM", "GLMM", "LightGBM", "GMELightGBM"))

cat("\nSimulation finished.\n")
cat("Results stored in testresultsL (rows: tau, GLM_test_MCC, GLMM_test_MCC, LGB_test_MCC, Hybrid_test_MCC)\n")

