"""
Phase 1: Train & benchmark all required models (un-tuned)

Models covered:
  => Raw preprocessed features : Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost
  => PCA features (95% var)    : PCA + Decision Tree, PCA + Random Forest, PCA + XGBoost

Outputs:
  - results/baseline_benchmark.csv
  - results/pca_explained_variance_ratio.npy
  - models/<model_name>.joblib  (end-to-end Pipelines accepting raw processed DataFrames)
"""

import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

#drop those columns again..
DROP_COLS = ["target", "issue_year"]

MODELS_DIR = "models"
RESULTS_DIR = "results"
#make directories if they dont exist.
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

#Load frozen train/val/test parquets and fitted preprocessor artifact..!
def load_frozen_splits():
    train_df = pd.read_parquet("processed/train.parquet")
    val_df = pd.read_parquet("processed/val.parquet")
    test_df = pd.read_parquet("processed/test.parquet")
    preprocessor = joblib.load("artifacts/preprocessor.joblib")

    X_train = train_df.drop(columns=DROP_COLS)
    y_train = train_df["target"].to_numpy(dtype=np.int8)

    X_val = val_df.drop(columns=DROP_COLS)
    y_val = val_df["target"].to_numpy(dtype=np.int8)

    X_test = test_df.drop(columns=DROP_COLS)
    y_test = test_df["target"].to_numpy(dtype=np.int8)

    return X_train, X_val, X_test, y_train, y_val, y_test, preprocessor


#helper function to measure the optimal threshold.
def best_f1_at_threshold(y_true, probs):
    #draw a prc
    prec, rec, thresh = precision_recall_curve(y_true, probs)

    f1_scores = (2 * prec[:-1] * rec[:-1]) / (prec[:-1] + rec[:-1] + 1e-12)
    idx = int(np.argmax(f1_scores))

    return float(f1_scores[idx]), float(thresh[idx])


#Train a model on pre-transformed arrays and log metrics, speed, storage size. (model size)
def train_and_evaluate(name, model, pipe_steps, X_tr_mat, y_train, X_va_mat, y_val):
    print(f"\n>>> Training: {name} ...")

    #start the counter
    t0 = time.perf_counter()
    model.fit(X_tr_mat, y_train)            #train the model
    fit_time = time.perf_counter() - t0     #stop the counter

    #make the predictions on train data, to get the loss..
    train_probs = model.predict_proba(X_tr_mat)[:, 1]

    t1 = time.perf_counter()
    val_probs = model.predict_proba(X_va_mat)[:, 1]
    infer_time = time.perf_counter() - t1

    #how many milli seconds to predict a batch of 1000 loan applications (infer time in seconds)
    pred_ms_per_1k = (infer_time / len(y_val)) * 1e6

    #evaluate the metrics..!
    train_auc = roc_auc_score(y_train, train_probs)
    val_auc = roc_auc_score(y_val, val_probs)
    val_pr_auc = average_precision_score(y_val, val_probs)
    val_logloss = log_loss(y_val, val_probs)
    val_brier = brier_score_loss(y_val, val_probs)
    val_f1, best_th = best_f1_at_threshold(y_val, val_probs)

    #create a new pipeline with this model!
    full_pipe = Pipeline(pipe_steps + [("model", model)])

    #save the model and get its size
    save_path = os.path.join(MODELS_DIR, f"{name}.joblib")
    joblib.dump(full_pipe, save_path, compress=3)
    model_mb = os.path.getsize(save_path) / (1024 ** 2)

    #construct the result dictionary!
    result = {
        "model": name,
        "train_roc_auc": round(train_auc, 4),
        "val_roc_auc": round(val_auc, 4),
        "overfit_gap": round(train_auc - val_auc, 4),
        "val_pr_auc": round(val_pr_auc, 4),
        "val_logloss": round(val_logloss, 4),
        "val_brier": round(val_brier, 4),
        "val_best_f1": round(val_f1, 4),
        "best_thresh": round(best_th, 3),
        "fit_time_s": round(fit_time, 2),
        "pred_ms_per_1k": round(pred_ms_per_1k, 2),
        "model_mb": round(model_mb, 2),
    }

    print(
        f"    Train AUC: {result['train_roc_auc']:.4f} | "
        f"Val AUC: {result['val_roc_auc']:.4f} (gap {result['overfit_gap']:+.4f}) | "
        f"PR-AUC: {result['val_pr_auc']:.4f} | "
        f"Fit: {result['fit_time_s']}s | Size: {result['model_mb']} MB"
    )
    return result


def main():
    print("Loading frozen splits + artifacts/preprocessor.joblib ...")
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = load_frozen_splits()
    print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test (SEALED): {X_test.shape}")

    #--------------------------
    #Part A : Raw preprocessed features (with 32-bit floats)
    #--------------------------

    t0 = time.perf_counter()
    X_tr_proc = preprocessor.transform(X_train).astype(np.float32)
    X_va_proc = preprocessor.transform(X_val).astype(np.float32)

    #measure how much time this transformation took. 
    #sklearn's tree construction stuff converts the 64bit floats to 32bit floats every time they are run.
    #so instead of doing this conversion every time, we do it here only once.
    print(f"Preprocessed matrix: {X_tr_proc.shape} (transformed in {time.perf_counter() - t0:.2f}s)")

    raw_models = {
        "decision_tree_raw": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=50, random_state=42       #deault criterion is gini!
        ),
        "random_forest_raw": RandomForestClassifier(
            n_estimators=150, max_depth=14, min_samples_leaf=20,    #does bagging, low bias, high variance base trees!
            max_features="sqrt", n_jobs=-1, random_state=42,        #each base tree only considers sqrt(total) features
        ),
        "adaboost_raw": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, random_state=42),
            n_estimators=100, learning_rate=0.5, random_state=42,
        ),
        "gradient_boosting_raw": GradientBoostingClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3,
            subsample=0.8, random_state=42,
        ),
        "xgboost_raw": XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist",    #"hist" is a training optimization trick
            eval_metric="logloss", n_jobs=-1, random_state=42,
        ),
    }

    results = []
    for name, clf in raw_models.items():
        results.append(
            train_and_evaluate(name, clf, [("prep", preprocessor)], X_tr_proc, y_train, X_va_proc, y_val)
        )

    #--------------------------
    #Part B: PCA-Reduced Features (95% Explained Variance on X_tr_proc)
    #--------------------------
    print("\nFitting PCA (95% variance) on X_tr_proc ...")
    t0 = time.perf_counter()
    pca = PCA(n_components=0.95, random_state=42)
    X_tr_pca = pca.fit_transform(X_tr_proc).astype(np.float32)
    X_va_pca = pca.transform(X_va_proc).astype(np.float32)
    cumulative_var = pca.explained_variance_ratio_.sum()
    
    print(
        f"PCA feature matrix: {X_tr_pca.shape} "
        f"({pca.n_components_} components explain {cumulative_var * 100:.2f}% variance; "
        f"fitted in {time.perf_counter() - t0:.2f}s)"
    )

    np.save(
        os.path.join(RESULTS_DIR, "pca_explained_variance_ratio.npy"),
        pca.explained_variance_ratio_,
    )

    pca_models = {
        "pca_decision_tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=50, random_state=42
        ),
        "pca_random_forest": RandomForestClassifier(
            n_estimators=150, max_depth=14, min_samples_leaf=20,
            max_features="sqrt", n_jobs=-1, random_state=42,
        ),
        "pca_xgboost": XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, tree_method="hist",
            eval_metric="logloss", n_jobs=-1, random_state=42,
        ),
    }

    for name, clf in pca_models.items():
        results.append(
            train_and_evaluate(
                name, clf, [("prep", preprocessor), ("pca", pca)],
                X_tr_pca, y_train, X_va_pca, y_val,
            )
        )

    #save the results and give the output
    res_df = pd.DataFrame(results).sort_values("val_roc_auc", ascending=False)
    out_csv = os.path.join(RESULTS_DIR, "baseline_benchmark.csv")
    res_df.to_csv(out_csv, index=False)

    print("\n================ BASELINE VALIDATION LEADERBOARD ================")
    print(res_df.to_string(index=False))
    print(f"\nSaved benchmark table to {out_csv} and all 8 pipelines to {MODELS_DIR}/")


if __name__ == "__main__":
    main()