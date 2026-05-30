suppressPackageStartupMessages({
  library(dplyr)
  library(readr)
  library(janitor)
  library(caret)
  library(recipes)
  library(pROC)
  library(themis)     
  library(kernlab)    
  library(gbm)        
  library(randomForest)
  library(klaR)
})


unregister_dopar <- function() {
  env <- foreach:::.foreachGlobals
  rm(list = ls(name = env), pos = env)
}
unregister_dopar()

set.seed(42)

drop_cols_base <- function(df, cols) df[, !(names(df) %in% cols), drop = FALSE]


# Metrics Table for calculation, to be done after models are run
metrics_table <- function(y_true, y_pred, probs = NULL) {
  y_true <- factor(y_true)
  y_pred <- factor(y_pred, levels = levels(y_true))
  classes <- levels(y_true)
  .safe_div <- function(num, den) ifelse(den == 0, NA_real_, num / den)
  
  out <- lapply(classes, function(cls) {
    TP <- sum(y_pred == cls & y_true == cls)
    FP <- sum(y_pred == cls & y_true != cls)
    FN <- sum(y_pred != cls & y_true == cls)
    TN <- sum(y_pred != cls & y_true != cls)
    
    TPR  <- .safe_div(TP, TP + FN)
    FPR  <- .safe_div(FP, FP + TN)
    PREC <- .safe_div(TP, TP + FP)
    REC  <- TPR
    F1   <- ifelse(is.na(PREC) | is.na(REC) | (PREC + REC) == 0,
                   NA_real_, 2 * PREC * REC / (PREC + REC))
    
    # MCC & Kappa Calculation
    a <- as.numeric(TP + FP); b <- as.numeric(TP + FN)
    c <- as.numeric(TN + FP); d <- as.numeric(TN + FN)
    denom <- sqrt(a * b * c * d)
    MCC <- ifelse(denom == 0, NA_real_,
                  ((as.numeric(TP) * as.numeric(TN)) - (as.numeric(FP) * as.numeric(FN))) / denom)
    
    N   <- as.numeric(TP + FP + FN + TN)
    po  <- as.numeric(TP + TN) / N
    pe  <- ((as.numeric(TP + FP) * as.numeric(TP + FN)) +
              (as.numeric(FN + TN) * as.numeric(FP + TN))) / (N * N)
    KAP <- ifelse((1 - pe) == 0, NA_real_, (po - pe) / (1 - pe))
    
    AUC <- NA_real_
    if (!is.null(probs) && cls %in% colnames(probs)) {
      resp <- as.integer(y_true == cls)
      pred <- probs[[cls]]
      if (length(unique(resp)) == 2 && length(unique(pred)) > 1) {
        AUC <- tryCatch(as.numeric(pROC::roc(resp, pred, quiet = TRUE)$auc),
                        error = function(e) NA_real_)
      }
    }
    
    data.frame(
      Class = cls, Support = as.integer(sum(y_true == cls)),
      TP = TP, FP = FP, TN = TN, FN = FN,
      `TP rate` = TPR, `FP rate` = FPR,
      Precision = PREC, Recall = REC, `F-measure` = F1,
      `ROC area` = AUC, MCC = MCC, Kappa = KAP,
      check.names = FALSE
    )
  })
  
  per_class <- dplyr::bind_rows(out)
  w <- per_class$Support
  wavg <- function(x) {
    wk <- w[!is.na(x)]
    .safe_div(sum(w[!is.na(x)] * x[!is.na(x)]), sum(wk))
  }
  
  weighted_row <- data.frame(
    Class = "Weighted Avg", Support = sum(w),
    TP = sum(per_class$TP), FP = sum(per_class$FP),
    TN = sum(per_class$TN), FN = sum(per_class$FN),
    `TP rate` = wavg(per_class$`TP rate`),
    `FP rate` = wavg(per_class$`FP rate`),
    Precision = wavg(per_class$Precision),
    Recall = wavg(per_class$Recall),
    `F-measure` = wavg(per_class$`F-measure`),
    `ROC area` = wavg(per_class$`ROC area`),
    MCC = wavg(per_class$MCC),
    Kappa = wavg(per_class$Kappa),
    check.names = FALSE
  )
  
  dplyr::bind_rows(per_class, weighted_row)
}

evaluate_model <- function(fit, test_df, positive = "Yes") {
  preds <- predict(fit, newdata = test_df)
  probs <- tryCatch(predict(fit, newdata = test_df, type = "prob"), error = function(e) NULL)
  cm <- caret::confusionMatrix(preds, reference = test_df$class, positive = positive)
  print(cm$table)
  print(metrics_table(test_df$class, preds, probs))
}


# For training each model 
ctrl <- trainControl(method = "cv", number = 5,
                     classProbs = TRUE,
                     summaryFunction = twoClassSummary,
                     savePredictions = "final", allowParallel = FALSE
)

# For models that take a while to run, this was used instead. It adds fold to the 
# code and shows how far the model is along. 
ctrl_verbose <- trainControl(method = "cv", number = 5,
                             classProbs = TRUE,
                             summaryFunction = twoClassSummary,
                             savePredictions = "final",
                             verboseIter = TRUE, 
                             allowParallel = FALSE)

# Preprocessing Code
df <- read.csv(
  "project_data.csv",
  na.strings = c("", "NA", "N/A")
)

df <- df %>%
  janitor::clean_names() %>%
  distinct()

# Keep list (if you truly need to protect some from NA-drop rule)
keep_cols <- c("wtfa_c","pstrat","ppsu","hispallp_c","bmicat_c","weightlbtc_c",
               "astill_c","asat12m_c","aser12m_c","dxresp_c","dxfood_c","dxskin_c",
               "adhdnw_c","ldev_c","ldnw_c","ddev_c","ddnw_c","asdnw_c","idnw1_c",
               "adhdev_c","hhx")

# Drop columns >30% NA (but never those in keep_cols)
threshold <- 0.30
na_rate <- sapply(df, function(x) mean(is.na(x)))
drops_cols <- names(na_rate[na_rate > threshold])
drops_cols <- setdiff(drops_cols, keep_cols)
message("Dropping ", length(drops_cols), " columns (> ", threshold*100, "% NA)")

df <- drop_cols_base(df, drops_cols)

# Drop more columns 
drop_these <- c("intv_mon","hhstat_c","pstrat","afnow","citznstp_c",
                "hhrespsc_flg","hhx","srvy_yr","intv_qrt","cstatnew","hisdetp_c")
df <- drop_cols_base(df, drop_these)

# Zero variance 
zero_variance <- names(df)[sapply(df, function(x) dplyr::n_distinct(x, na.rm = TRUE) <= 1)]
unique_values <- names(df)[sapply(df, function(x) {
  v <- x[!is.na(x)]
  if (length(v) == 0) return(FALSE)
  dplyr::n_distinct(v) / length(v) > 0.95
})]

# Example outlier filter for weightlbtc_c using 6*IQR
if ("weightlbtc_c" %in% names(df)) {
  Q1 <- quantile(df$weightlbtc_c, 0.25, na.rm = TRUE)
  Q3 <- quantile(df$weightlbtc_c, 0.75, na.rm = TRUE)
  IQRv <- Q3 - Q1
  lower <- Q1 - 6 * IQRv
  upper <- Q3 + 6 * IQRv
  df <- df %>% filter(is.na(weightlbtc_c) | between(weightlbtc_c, lower, upper))
}

# Drop zero-variance & almost-unique columns
drops <- unique(c(zero_variance, unique_values))
drops <- intersect(names(df), drops)

df <- dplyr::select(df, -tidyselect::any_of(drops))
#df <- df %>% select(-any_of(unique(c(zero_variance, unique_values))))

# File for Preprocessed code 
write.csv(df, "project_data_child_health.csv", row.names = FALSE)

# Code for Training
df_pre <- read.csv("project_data_child_health.csv", na.strings = c("", "NA", "N/A"))

if (!("class" %in% names(df_pre))) stop("Column 'class' not found in project_data_child_health.csv")


df_pre <- df_pre %>%
  mutate(class = factor(class, levels = c("Yes","No")))

set.seed(42)
idx <- caret::createDataPartition(df_pre$class, p = 0.70, list = FALSE)
train0 <- df_pre[idx, ]
test0  <- df_pre[-idx, ]

# Train and test files 
write_csv(train0, "initial_train.csv")
write_csv(test0,  "initial_test.csv")



# Manual Undersample
set.seed(42)
idx_yes <- which(train0$class == "Yes")
idx_no  <- which(train0$class == "No")
n_yes <- length(idx_yes); n_no <- length(idx_no)
if (min(n_yes, n_no) < 2) stop("Need ≥2 rows in each class before undersampling.")

n_min <- min(n_yes, n_no)
idx_yes_s <- sample(idx_yes, n_min, replace = FALSE)
idx_no_s  <- sample(idx_no,  n_min, replace = FALSE)
b_under <- train0[c(idx_yes_s, idx_no_s), , drop = FALSE] %>%
  dplyr::slice_sample(prop = 1)
write_csv(b_under, "balanced_under.csv")

##  Manual Oversample
set.seed(42)
if (n_yes < n_no) {
  idx_yes_new <- sample(idx_yes, size = n_no, replace = TRUE)
  b_over <- rbind(train0[idx_no, , drop = FALSE], train0[idx_yes_new, , drop = FALSE])
} else if (n_no < n_yes) {
  idx_no_new <- sample(idx_no, size = n_yes, replace = TRUE)
  b_over <- rbind(train0[idx_yes, , drop = FALSE], train0[idx_no_new, , drop = FALSE])
} else b_over <- train0
b_over <- b_over[sample.int(nrow(b_over)), , drop = FALSE]
write_csv(b_over, "balanced_over.csv")

## SMOTE & ADASYN are handled INSIDE CV via recipes


# 4) Recipes for Feature Engineering 

## Undersample for Trees
rec_under_tree <- recipe(class ~ ., data = b_under) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_indicate_na(all_predictors(), prefix = "na_") %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_lincomb(all_numeric_predictors()) %>%
  step_corr(all_numeric_predictors(), threshold = 0.95)


## Undersample code for numeric 
rec_under_num <- recipe(class ~ ., data = b_under) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_indicate_na(all_predictors(), prefix = "na_") %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE) %>%
  step_zv(all_predictors()) %>%
  step_corr(all_numeric_predictors(), threshold = 0.95) %>%
  step_center(all_numeric_predictors()) %>%
  step_scale(all_numeric_predictors())

#  Oversample code for trees
rec_over_tree <- recipe(class ~ ., data = b_over) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_indicate_na(all_predictors(), prefix = "na_") %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_lincomb(all_numeric_predictors()) %>%
  step_corr(all_numeric_predictors(), threshold = 0.95)

# Oversample code for numeric 
rec_over_num <- recipe(class ~ ., data = b_over) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_indicate_na(all_predictors(), prefix = "na_") %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE) %>%
  step_zv(all_predictors()) %>%
  step_corr(all_numeric_predictors(), threshold = 0.95) %>%
  step_center(all_numeric_predictors()) %>%
  step_scale(all_numeric_predictors())


## SMOTE
rec_smote_num <- recipe(class ~ ., data = train0) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors(), new_level = ".nov") %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_zv(all_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE) %>%
  step_smote(class, over_ratio = 1, neighbors = 5) %>%
  step_lincomb(all_numeric_predictors()) %>%
  step_corr(all_numeric_predictors(), threshold = 0.95)

## Scaled version of SMOTE
rec_smote_num_scaled <- rec_smote_num %>%
  step_center(all_numeric_predictors()) %>%
  step_scale(all_numeric_predictors())

## ADASYN
rec_adasyn_num <- recipe(class ~ ., data = train0) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_unknown(all_nominal_predictors(), new_level = ".na_missing") %>%
  step_novel(all_nominal_predictors(), new_level = ".novel") %>%
  step_other(all_nominal_predictors(), threshold = 0.005, other = ".other") %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_impute_mode(all_nominal_predictors()) %>%
  step_indicate_na(all_predictors(), prefix = "na_") %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE) %>%
  step_adasyn(class, over_ratio = 2, neighbors = 5) %>%
  step_zv(all_predictors()) %>%
  step_lincomb(all_numeric_predictors()) %>%
  step_corr(all_numeric_predictors(), threshold = 0.95)

## Scaled version for ADASYN
rec_adasyn_num_scaled <- rec_adasyn_num %>%
  step_center(all_numeric_predictors()) %>%
  step_scale(all_numeric_predictors())



# 5) MODELS — UNDERSAMPLE

## GLM
fit_glm_under <- train(rec_under_tree, data = b_under,
                       method = "glm", family = binomial(),
                       metric = "ROC", trControl = ctrl)
evaluate_model(fit_glm_under, test0)

## Decision Tree
fit_dtree_under <- train(rec_under_tree, data = b_under,
                         method = "rpart", tuneLength = 10,
                         metric = "ROC", trControl = ctrl)
evaluate_model(fit_dtree_under, test0)

## Naive Bayes
nb_grid <- expand.grid(fL = c(1,2), usekernel = TRUE, adjust = c(1,1.5))
fit_nb_under <- train(rec_under_tree, data = b_under,
                      method = "nb", tuneGrid = nb_grid,
                      metric = "ROC", trControl = ctrl)
evaluate_model(fit_nb_under, test0)

## Random Forest
fit_rf_under <- train(rec_under_tree, data = b_under,
                      method = "rf", tuneLength = 5,
                      metric = "ROC", trControl = ctrl,
                      ntree = 500)
evaluate_model(fit_rf_under, test0)

## XGBoost 
xgb_grid <- expand.grid(
  nrounds = c(100, 300),
  max_depth = c(3, 6),
  eta = c(0.05, 0.1),
  gamma = c(0, 1),
  colsample_bytree = c(0.7, 1.0),
  min_child_weight = c(1, 3),
  subsample = c(0.8, 1.0)
)
fit_xgb_under <- train(rec_under_num, data = b_under,
                       method = "xgbTree", tuneGrid = xgb_grid,
                       metric = "ROC", trControl = ctrl, verbose = FALSE)
evaluate_model(fit_xgb_under, test0)

## KNN 
fit_knn_under <- train(rec_under_num, data = b_under,
                       method = "knn", tuneLength = 10,
                       metric = "ROC", trControl = ctrl)
evaluate_model(fit_knn_under, test0)

## SVM Radial
fit_svm_under <- train(rec_under_num, data = b_under,
                       method = "svmRadial", tuneLength = 10,
                       metric = "ROC", trControl = ctrl)
evaluate_model(fit_svm_under, test0)

## Neural Net
fit_nnet_under <- train(rec_under_num, data = b_under,
                        method = "nnet", tuneLength = 10,
                        metric = "ROC", trControl = ctrl, trace = FALSE)
evaluate_model(fit_nnet_under, test0)

## GBM
fit_gbm_under <- train(rec_under_num, data = b_under,
                       method = "gbm", tuneLength = 10,
                       metric = "ROC", trControl = ctrl, verbose = FALSE)
evaluate_model(fit_gbm_under, test0)


# 6) MODELS — OVERSAMPLE

## GLM
fit_glm_over <- train(rec_over_tree, data = b_over,
                      method = "glm", family = binomial(),
                      metric = "ROC", trControl = ctrl)
evaluate_model(fit_glm_over, test0)

## Decision Tree
fit_dtree_over <- train(rec_over_tree, data = b_over,
                        method = "rpart", tuneLength = 10,
                        metric = "ROC", trControl = ctrl)
evaluate_model(fit_dtree_over, test0)

## Naive Bayes
fit_nb_over <- train(rec_over_tree, data = b_over,
                     method = "nb", tuneGrid = nb_grid,
                     metric = "ROC", trControl = ctrl)
evaluate_model(fit_nb_over, test0)

## Random Forest
fit_rf_over <- train(rec_over_tree, data = b_over,
                     method = "rf", tuneLength = 5,
                     metric = "ROC", trControl = ctrl,
                     ntree = 500)
evaluate_model(fit_rf_over, test0)

## XG Boost
fit_xgb_over <- train(rec_over_num, data = b_over,
                      method = "xgbTree", tuneGrid = xgb_grid,
                      metric = "ROC", trControl = ctrl, verbose = FALSE)
evaluate_model(fit_xgb_over, test0)

## KNN
fit_knn_over <- train(rec_over_num, data = b_over,
                      method = "knn", tuneLength = 10,
                      metric = "ROC", trControl = ctrl)
evaluate_model(fit_knn_over, test0)

## SVM Radial 
fit_svm_over <- train(rec_over_num, data = b_over,
                      method = "svmRadial", tuneLength = 10,
                      metric = "ROC", trControl = ctrl)
evaluate_model(fit_svm_over, test0)

## Neural Net 
fit_nnet_over <- train(rec_over_num, data = b_over,
                       method = "nnet", tuneLength = 10,
                       metric = "ROC", trControl = ctrl, trace = FALSE)
evaluate_model(fit_nnet_over, test0)

## GBM 
fit_gbm_over <- train(rec_over_num, data = b_over,
                      method = "gbm", tuneLength = 10,
                      metric = "ROC", trControl = ctrl, verbose = FALSE)
evaluate_model(fit_gbm_over, test0)


# 7) SMOTE Models 

## GLM
fit_glm_smote <- train(rec_smote_num, data = train0,
                       method = "glm", family = binomial(),
                       metric = "ROC", trControl = ctrl)
evaluate_model(fit_glm_smote, test0)

## Decision Tree
fit_dtree_smote <- train(rec_smote_num, data = train0,
                         method = "rpart", tuneLength = 10,
                         metric = "ROC", trControl = ctrl)
evaluate_model(fit_dtree_smote, test0)

## Naive Bayes
fit_nb_smote <- train(rec_smote_num, data = train0,
                      method = "nb", tuneGrid = nb_grid,
                      metric = "ROC", trControl = ctrl)
evaluate_model(fit_nb_smote, test0)

## SMOTE
fit_rf_smote <- train(rec_smote_num, data = train0,
                      method = "rf", tuneLength = 5,
                      metric = "ROC", trControl = ctrl, ntree = 500)
evaluate_model(fit_rf_smote, test0)

## XG Boost
fit_xgb_smote <- train(rec_smote_num, data = train0,
                       method = "xgbTree", tuneGrid = xgb_grid,
                       metric = "ROC", trControl = ctrl, verbose = FALSE)
evaluate_model(fit_xgb_smote, test0)

## KNN
fit_knn_smote <- train(rec_smote_num_scaled, data = train0,
                       method = "knn", tuneLength = 10,
                       metric = "ROC", trControl = ctrl)
evaluate_model(fit_knn_smote, test0)

## SVM Radial
fit_svm_smote <- train(rec_smote_num_scaled, data = train0,
                       method = "svmRadial", tuneLength = 10,
                       metric = "ROC", trControl = ctrl)
evaluate_model(fit_svm_smote, test0)

## Neural Net
fit_nnet_smote <- train(rec_smote_num_scaled, data = train0,
                        method = "nnet", tuneLength = 10,
                        metric = "ROC", trControl = ctrl, trace = FALSE)
evaluate_model(fit_nnet_smote, test0)

## GBM
fit_gbm_smote <- train(rec_smote_num, data = train0,
                       method = "gbm", tuneLength = 10,
                       metric = "ROC", trControl = ctrl, verbose = FALSE)
evaluate_model(fit_gbm_smote, test0)

# ADASYN Models 

## GLM
fit_glm_ads <- train(rec_adasyn_num, data = train0,
                      method = "glm", family = binomial(),
                      metric = "ROC", trControl = ctrl)
evaluate_model(fit_glm_ads, test0)
  
## Decision Tree
fit_dtree_ads <- train(rec_adasyn_num, data = train0,
                        method = "rpart", tuneLength = 10,
                        metric = "ROC", trControl = ctrl)
evaluate_model(fit_dtree_ads, test0)
  
## Naive Bayes
fit_nb_ads <- train(rec_adasyn_num, data = train0,
                    method = "nb", tuneGrid = nb_grid,
                    metric = "ROC", trControl = ctrl)
evaluate_model(fit_nb_ads, test0)
  
## Random Forest
fit_rf_ads <- train(rec_adasyn_num, data = train0,
                    method = "rf", tuneLength = 5,
                    metric = "ROC", trControl = ctrl, ntree = 500)
evaluate_model(fit_rf_ads, test0)
  
## XG Boost
fit_xgb_ads <- train(rec_adasyn_num, data = train0,
                      method = "xgbTree", tuneGrid = xgb_grid,
                      metric = "ROC", trControl = ctrl, verbose = FALSE)
evaluate_model(fit_xgb_ads, test0)
  
## KNN
fit_knn_ads <- train(rec_adasyn_num_scaled, data = train0,
                      method = "knn", tuneLength = 10,
                      metric = "ROC", trControl = ctrl)
evaluate_model(fit_knn_ads, test0)
  
## SVM Radial
fit_svm_ads <- train(rec_adasyn_num_scaled, data = train0,
                      method = "svmRadial", tuneLength = 10,
                      metric = "ROC", trControl = ctrl)
evaluate_model(fit_svm_ads, test0)
  
## Neural Net
fit_nnet_ads <- train(rec_adasyn_num_scaled, data = train0,
                      method = "nnet", tuneLength = 10,
                      metric = "ROC", trControl = ctrl, trace = FALSE)
evaluate_model(fit_nnet_ads, test0)
  
## GBM
fit_gbm_ads <- train(rec_adasyn_num, data = train0,
                      method = "gbm", tuneLength = 10,
                      metric = "ROC", trControl = ctrl, verbose = FALSE)
evaluate_model(fit_gbm_ads, test0)
