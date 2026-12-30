#*********************************************************************
#             REAL DATA ANALYSIS
#         FOUR MODELS: GLM, GLMM, LightGBM, GMELightGBM
# 
#  Models evaluated:
#   1. GLM (standard logistic regression, ignores clustering)
#   2. GLMM (random intercept only, using centered covariates)
#   3. LightGBM (gradient boosting, non-multilevel)
#   4. GMELightGBM (LightGBM + random intercept)
# Test performances are reported, with run‑times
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
# STEP 1: LOAD REAL DATA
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

cat("Data loaded: ", nrow(real_data), " children, ",
    n_distinct(real_data$householdID), " households\n")
cat("Overall dropout rate: ", round(mean(real_data$Y_ij), 4), "\n")

# Choose splitting scheme: "HH" for household-level split, "Ind" for individual-level split
splittype <- "HH"   # Change to "HH" as needed

#========================================================================
# STEP 2: PREPROCESSING (centering for GLMM, scaling for tree-based models)
#========================================================================

# Overall means for centering (for GLMM)
overall_means <- real_data %>%
  summarise(
    mean_X1_ij = mean(X1_ij),
    mean_Z1_ij = mean(Z1_ij),
    mean_W1_j = mean(W1_j),
    mean_W2_j = mean(W2_j)
  )

model_data <- real_data %>%
  mutate(
    X1_ij_c = X1_ij - overall_means$mean_X1_ij,
    Z1_ij_c = Z1_ij - overall_means$mean_Z1_ij,
    W1_j_c = W1_j - overall_means$mean_W1_j,
    W2_j_c = W2_j - overall_means$mean_W2_j
  ) %>%
  group_by(householdID) %>% filter(n() >= 1) %>% ungroup()

# Train/test split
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

# Robust scaling for tree‑based models (LightGBM and GMELightGBM)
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

#========================================================================
# HELPER FUNCTIONS FOR EVALUATION
#========================================================================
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
    metrics$sensitivity <- metrics$specificity <- metrics$precision <- metrics$f1 <-
      metrics$balanced_accuracy <- metrics$mcc <- NA
  }
  if (length(unique(actual)) == 2 && length(unique(probs)) > 1) {
    roc_obj <- roc(actual, probs, quiet = TRUE)
    metrics$roc_auc <- as.numeric(auc(roc_obj))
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

#========================================================================
# MODEL 1: STANDARD LOGISTIC REGRESSION (GLM)
#========================================================================
cat("\n")
cat(rep("=", 60), "\n", sep="")
cat("MODEL 1: STANDARD LOGISTIC REGRESSION (GLM)\n")
cat(rep("=", 60), "\n\n", sep="")

time_glm <- system.time({
  glm_model <- glm(
    Y_ij ~ W1_j + W2_j + X1_ij + X2_ij + Z1_ij + Z2_ij,
    data = train_data,
    family = binomial(link = "logit")
  )
})[["elapsed"]]

cat("=== GLM SUMMARY ===\n")
print(summary(glm_model))
cat("AIC:", round(AIC(glm_model), 2), "\n")
cat("BIC:", round(BIC(glm_model), 2), "\n")
cat("Log-Likelihood:", round(logLik(glm_model), 2), "\n")

glm_test_probs <- predict(glm_model, newdata = test_data, type = "response")
opt_thresh_glm <- find_optimal_threshold(glm_test_probs, test_data$Y_ij)
glm_test_pred <- ifelse(glm_test_probs > opt_thresh_glm, 1, 0)
glm_test_metrics <- calculate_performance(test_data$Y_ij, glm_test_pred,
                                          glm_test_probs, "GLM", "Test")

#========================================================================
# MODEL 2: TWO-LEVEL RANDOM INTERCEPT MODEL (GLMM)
#========================================================================
cat("\n")
cat(rep("=", 60), "\n", sep="")
cat("MODEL 2: TWO-LEVEL RANDOM INTERCEPT MODEL (GLMM)\n")
cat(rep("=", 60), "\n\n", sep="")

time_glmm <- system.time({
  glmm_model <- tryCatch({
    glmer(
      Y_ij ~ W1_j_c + W2_j_c + X1_ij_c + X2_ij + Z1_ij_c + Z2_ij + (1 | householdID),
      data = train_data,
      family = binomial(link = "logit"),
      nAGQ = 0,
      control = glmerControl(optimizer = "nloptwrap")
    )
  }, error = function(e) NULL)
})[["elapsed"]]

if (!is.null(glmm_model)) {
  cat("=== GLMM SUMMARY ===\n")
  print(summary(glmm_model))
  cat("AIC:", round(AIC(glmm_model), 2), "\n")
  cat("BIC:", round(BIC(glmm_model), 2), "\n")
  cat("Log-Likelihood:", round(logLik(glmm_model), 2), "\n")
  # Calculate ICC if performance package is available
  if (requireNamespace("performance", quietly = TRUE)) {
    ICC <- performance::icc(glmm_model)
    cat("\nIntraclass Correlation Coefficient (ICC):", round(ICC$ICC_adjusted, 4), "\n")
  }
  if (splittype == "HH") {
    glmm_test_probs <- predict(glmm_model, newdata = test_data,
                               type = "response", re.form = NA)
  } else {
    glmm_test_probs <- predict(glmm_model, newdata = test_data,
                               type = "response", allow.new.levels = TRUE)
  }
  if (mean(glmm_test_probs) < 0.01) {
    glmm_test_probs <- pmin(pmax(glmm_test_probs *
                                   (mean(train_data$Y_ij) / mean(glmm_test_probs)), 0.001), 0.999)
  }
  opt_thresh_glmm <- find_optimal_threshold(glmm_test_probs, test_data$Y_ij)
  glmm_test_pred <- ifelse(glmm_test_probs > opt_thresh_glmm, 1, 0)
  glmm_test_metrics <- calculate_performance(test_data$Y_ij, glmm_test_pred,
                                             glmm_test_probs, "GLMM", "Test")
} else {
  cat("GLMM failed to converge. Using GLM results as fallback.\n")
  glmm_test_metrics <- glm_test_metrics
}

#========================================================================
# MODEL 3: LightGBM (non-multilevel)
#========================================================================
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

time_lgb <- system.time({
  cv_result <- lgb.cv(params = params_lgb, data = dtrain, nrounds = 500,
                      nfold = 5, early_stopping_rounds = 20, verbose = -1)
  best_iter <- cv_result$best_iter
  lgb_model <- lgb.train(params = params_lgb, data = dtrain, nrounds = best_iter, verbose = -1)
})[["elapsed"]]

train_lgb_probs <- predict(lgb_model, train_matrix)
test_lgb_probs <- predict(lgb_model, test_matrix)

# For hybrid model we also need scaled f_xij
train_f_xij <- qlogis(pmin(pmax(train_lgb_probs, 0.001), 0.999))
test_f_xij <- qlogis(pmin(pmax(test_lgb_probs, 0.001), 0.999))
train_f_mean <- mean(train_f_xij); train_f_sd <- sd(train_f_xij)
train_f_scaled <- (train_f_xij - train_f_mean) / (train_f_sd + 1e-8)
test_f_scaled <- (test_f_xij - train_f_mean) / (train_f_sd + 1e-8)

opt_thresh_lgb <- find_optimal_threshold(train_lgb_probs, train_labels)
test_lgb_pred <- ifelse(test_lgb_probs > opt_thresh_lgb, 1, 0)
lgb_test_metrics <- calculate_performance(test_labels, test_lgb_pred,
                                          test_lgb_probs, "LightGBM", "Test")

# Prepare data for hybrid model
train_processed$f_xij_scaled <- train_f_scaled
test_processed$f_xij_scaled <- test_f_scaled

#========================================================================
# MODEL 4: HYBRID (LightGBM + Random Intercept) = GMELightGBM
#========================================================================
cat("\n=== TRAINING HYBRID MODEL (GMELightGBM) ===\n")
time_hybrid <- system.time({
  hybrid_model <- tryCatch({
    glmer(Y_ij ~ f_xij_scaled + (1 | householdID),
          data = train_processed, family = binomial,
          nAGQ = 0, control = glmerControl(optimizer = "nloptwrap"))
  }, error = function(e) NULL)
})[["elapsed"]]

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
  test_hybrid_pred <- ifelse(test_hybrid_probs > opt_thresh_hybrid, 1, 0)
  hybrid_test_metrics <- calculate_performance(test_labels, test_hybrid_pred,
                                               test_hybrid_probs, "GMELightGBM", "Test")
} else {
  # Fallback: weighted average of LightGBM and household‑level rates
  cat("GMELightGBM glmer failed; using weighted average fallback.\n")
  hh_rate_train <- train_processed %>%
    group_by(householdID) %>% summarise(hh_rate = mean(Y_ij), .groups = 'drop')
  train_hybrid_prob <- train_processed %>%
    left_join(hh_rate_train, by = "householdID") %>%
    mutate(hybrid_prob = 0.8 * train_lgb_probs + 0.2 * hh_rate) %>%
    pull(hybrid_prob)
  test_hybrid_prob <- test_processed %>%
    left_join(hh_rate_train, by = "householdID") %>%
    mutate(hh_rate = ifelse(is.na(hh_rate), mean(train_labels), hh_rate),
           hybrid_prob = 0.8 * test_lgb_probs + 0.2 * hh_rate) %>%
    pull(hybrid_prob)
  opt_thresh_hybrid <- find_optimal_threshold(train_hybrid_prob, train_labels)
  test_hybrid_pred <- ifelse(test_hybrid_prob > opt_thresh_hybrid, 1, 0)
  hybrid_test_metrics <- calculate_performance(test_labels, test_hybrid_pred,
                                               test_hybrid_prob, "GMELightGBM (fallback)", "Test")
}

#========================================================================
# FINAL DISPLAY OF ALL TEST METRICS AND RUN‑TIMES
#========================================================================
cat("\n\n")
cat(rep("=", 80), "\n")
cat("FINAL TEST PERFORMANCE SUMMARY\n")
cat(rep("=", 80), "\n")

# Performance matrix
perf_matrix <- do.call(cbind, lapply(list(GLM=glm_test_metrics, GLMM=glmm_test_metrics, 
                                          LightGBM=lgb_test_metrics, GMELightGBM=hybrid_test_metrics), 
                                     function(m) c(ROC_AUC=round(m$roc_auc,4), PR_AUC=round(m$pr_auc,4),
                                                   Accuracy=round(m$accuracy,4), Sensitivity=round(m$sensitivity,4),
                                                   Specificity=round(m$specificity,4), Precision=round(m$precision,4),
                                                   F1=round(m$f1,4), Bal_Acc=round(m$balanced_accuracy,4),
                                                   MCC=round(m$mcc,4))))
print(perf_matrix)

# Run‑time summary
cat("\n")
cat(rep("=", 40), "\n")
cat("RUN‑TIME (seconds) FOR MODEL FITTING\n")
cat(rep("=", 40), "\n")
run_times <- data.frame(
  Model = c("GLM", "GLMM", "LightGBM", "GMELightGBM"),
  Time_sec = c(time_glm, time_glmm, time_lgb, time_hybrid)
)
print(run_times)

cat("\nAnalysis completed.\n")