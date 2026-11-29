"""
Phase 2: Systematic Hyperparameter Tuning on the teammate's frozen Train/Val split.
X_test remains strictly SEALED until Phase 3 final evaluation.

Outputs:
  - results/tuning_log.csv            (every trial config + Train/Val AUC + fit time)
  - results/tuned_val_leaderboard.csv (best tuned model per family)
  - models/tuned_<model_name>.joblib  (winning end-to-end Pipelines)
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

MODELS_DIR = "models"
RESULTS_DIR = "results"
DROP_COLS = ["target", "issue_year"]

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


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


def best_f1_at_threshold(y_true, probs):
    prec, rec, thresh = precision_recall_curve(y_true, probs)
    f1 = (2 * prec[:-1] * rec[:-1]) / (prec[:-1] + rec[:-1] + 1e-12)
    idx = int(np.argmax(f1))
    return float(f1[idx]), float(thresh[idx])


def evaluate_fitted(name, model, X_tr, y_train, X_va, y_val, fit_time, params_str=""):
    train_probs = model.predict_proba(X_tr)[:, 1]
    t0 = time.perf_counter()
    val_probs = model.predict_proba(X_va)[:, 1]
    pred_ms_per_1k = ((time.perf_counter() - t0) / len(y_val)) * 1e6

    train_auc = roc_auc_score(y_train, train_probs)
    val_auc = roc_auc_score(y_val, val_probs)
    val_pr = average_precision_score(y_val, val_probs)
    val_ll = log_loss(y_val, val_probs)
    val_brier = brier_score_loss(y_val, val_probs)
    val_f1, best_th = best_f1_at_threshold(y_val, val_probs)

    return {
        "model": name,
        "params": params_str,
        "train_roc_auc": round(train_auc, 4),
        "val_roc_auc": round(val_auc, 4),
        "overfit_gap": round(train_auc - val_auc, 4),
        "val_pr_auc": round(val_pr, 4),
        "val_logloss": round(val_ll, 4),
        "val_brier": round(val_brier, 4),
        "val_best_f1": round(val_f1, 4),
        "best_thresh": round(best_th, 3),
        "fit_time_s": round(fit_time, 2),
        "pred_ms_per_1k": round(pred_ms_per_1k, 2),
    }


def save_winner(save_name, pipe_steps, model, row):
    full_pipe = Pipeline(pipe_steps + [("model", model)])
    path = os.path.join(MODELS_DIR, f"tuned_{save_name}.joblib")
    joblib.dump(full_pipe, path, compress=3)
    row["model_mb"] = round(os.path.getsize(path) / (1024 ** 2), 2)
    print(
        f"  ★ WINNER [{save_name}]: Val AUC={row['val_roc_auc']:.4f} "
        f"(gap {row['overfit_gap']:+.4f}) | PR-AUC={row['val_pr_auc']:.4f} | "
        f"Fit={row['fit_time_s']}s | Size={row['model_mb']} MB\n"
        f"    Params: {row['params']}"
    )
    return row


def run_sweep(family_name, candidates, X_tr, y_train, X_va, y_val, fit_kwargs=None):
    print(f"\n================ TUNING: {family_name} ({len(candidates)} configs) ================")
    logs = []
    best_auc = -1.0
    best_model = None
    best_row = None

    for i, (params, clf) in enumerate(candidates, 1):
        t0 = time.perf_counter()
        if fit_kwargs:
            clf.fit(X_tr, y_train, **fit_kwargs)
        else:
            clf.fit(X_tr, y_train)
        fit_time = time.perf_counter() - t0

        extra = ""
        if hasattr(clf, "best_iteration") and clf.best_iteration is not None:
            extra = f", best_iter={clf.best_iteration}"
        elif hasattr(clf, "n_estimators_") and family_name == "gradient_boosting":
            extra = f", used_trees={clf.n_estimators_}"

        params_str = str(params) + extra
        row = evaluate_fitted(family_name, clf, X_tr, y_train, X_va, y_val, fit_time, params_str)
        logs.append(row)

        print(
            f"  [{i:02d}/{len(candidates):02d}] Val AUC={row['val_roc_auc']:.4f} "
            f"(Train={row['train_roc_auc']:.4f}, gap={row['overfit_gap']:+.4f}) | "
            f"PR={row['val_pr_auc']:.4f} | {row['fit_time_s']}s | {params_str}"
        )

        if row["val_roc_auc"] > best_auc:
            best_auc = row["val_roc_auc"]
            best_model = clf
            best_row = row

    return best_model, best_row, logs


def main():
    print("Loading frozen splits + artifacts/preprocessor.joblib (X_test stays SEALED)...")
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = load_frozen_splits()

    X_tr_proc = preprocessor.transform(X_train).astype(np.float32)
    X_va_proc = preprocessor.transform(X_val).astype(np.float32)
    print(f"Preprocessed shapes -> Train: {X_tr_proc.shape} | Val: {X_va_proc.shape}")

    all_logs = []
    winners = []

    # ------------------------------------------------------------------
    # 1. DECISION TREE (10 targeted configs)
    # ------------------------------------------------------------------
    dt_grid = [
        {"max_depth": 6,  "min_samples_leaf": 100, "criterion": "gini"},
        {"max_depth": 8,  "min_samples_leaf": 100, "criterion": "gini"},
        {"max_depth": 8,  "min_samples_leaf": 200, "criterion": "gini"},
        {"max_depth": 10, "min_samples_leaf": 150, "criterion": "gini"},
        {"max_depth": 10, "min_samples_leaf": 250, "criterion": "gini"},
        {"max_depth": 12, "min_samples_leaf": 250, "criterion": "gini"},
        {"max_depth": 8,  "min_samples_leaf": 150, "criterion": "entropy"},
        {"max_depth": 10, "min_samples_leaf": 200, "criterion": "entropy"},
        {"max_depth": 12, "min_samples_leaf": 200, "criterion": "entropy", "ccp_alpha": 1e-4},
        {"max_depth": 12, "min_samples_leaf": 150, "criterion": "gini",    "ccp_alpha": 2e-4},
    ]
    dt_cands = [(p, DecisionTreeClassifier(**p, random_state=42)) for p in dt_grid]
    m, row, logs = run_sweep("decision_tree", dt_cands, X_tr_proc, y_train, X_va_proc, y_val)
    all_logs.extend(logs)
    winners.append(save_winner("decision_tree", [("prep", preprocessor)], m, row))

    # ------------------------------------------------------------------
    # 2. RANDOM FOREST (6 targeted configs)
    # ------------------------------------------------------------------
    rf_grid = [
        {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 50,  "max_features": "sqrt"},
        {"n_estimators": 200, "max_depth": 16, "min_samples_leaf": 50,  "max_features": "sqrt"},
        {"n_estimators": 250, "max_depth": 18, "min_samples_leaf": 80,  "max_features": "sqrt"},
        {"n_estimators": 250, "max_depth": 16, "min_samples_leaf": 100, "max_features": "sqrt"},
        {"n_estimators": 250, "max_depth": 14, "min_samples_leaf": 80,  "max_features": 0.25},
        {"n_estimators": 300, "max_depth": 16, "min_samples_leaf": 60,  "max_features": 0.20},
    ]
    rf_cands = [(p, RandomForestClassifier(**p, n_jobs=-1, random_state=42)) for p in rf_grid]
    m, row, logs = run_sweep("random_forest", rf_cands, X_tr_proc, y_train, X_va_proc, y_val)
    all_logs.extend(logs)
    winners.append(save_winner("random_forest", [("prep", preprocessor)], m, row))

    # ------------------------------------------------------------------
    # 3. ADABOOST (4 high-impact configs)
    # ------------------------------------------------------------------
    ada_grid = [
        {"base_depth": 1, "n_estimators": 150, "learning_rate": 0.8},
        {"base_depth": 2, "n_estimators": 120, "learning_rate": 0.3},
        {"base_depth": 2, "n_estimators": 180, "learning_rate": 0.5},
        {"base_depth": 3, "n_estimators": 120, "learning_rate": 0.2},
    ]
    ada_cands = [
        (
            p,
            AdaBoostClassifier(
                estimator=DecisionTreeClassifier(
                    max_depth=p["base_depth"], min_samples_leaf=50, random_state=42
                ),
                n_estimators=p["n_estimators"],
                learning_rate=p["learning_rate"],
                random_state=42,
            ),
        )
        for p in ada_grid
    ]
    m, row, logs = run_sweep("adaboost", ada_cands, X_tr_proc, y_train, X_va_proc, y_val)
    all_logs.extend(logs)
    winners.append(save_winner("adaboost", [("prep", preprocessor)], m, row))

    # ------------------------------------------------------------------
    # 4. GRADIENT BOOSTING (5 configs with max_features + early stopping)
    # ------------------------------------------------------------------
    gb_grid = [
        {"n_estimators": 300, "learning_rate": 0.08, "max_depth": 3, "subsample": 0.8, "max_features": "sqrt", "min_samples_leaf": 50},
        {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "max_features": "sqrt", "min_samples_leaf": 50},
        {"n_estimators": 350, "learning_rate": 0.05, "max_depth": 5, "subsample": 0.8, "max_features": "sqrt", "min_samples_leaf": 80},
        {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "max_features": 0.3,    "min_samples_leaf": 80},
        {"n_estimators": 250, "learning_rate": 0.08, "max_depth": 5, "subsample": 0.8, "max_features": 0.3,    "min_samples_leaf": 100},
    ]
    gb_cands = [
        (
            p,
            GradientBoostingClassifier(
                **p, n_iter_no_change=15, validation_fraction=0.1, random_state=42
            ),
        )
        for p in gb_grid
    ]
    m, row, logs = run_sweep("gradient_boosting", gb_cands, X_tr_proc, y_train, X_va_proc, y_val)
    all_logs.extend(logs)
    winners.append(save_winner("gradient_boosting", [("prep", preprocessor)], m, row))

    # ------------------------------------------------------------------
    # 5. XGBOOST (10 configs with hist + early stopping)
    # ------------------------------------------------------------------
    xgb_grid = [
        {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 20,  "subsample": 0.8,  "colsample_bytree": 0.7,  "reg_alpha": 0.0, "reg_lambda": 1.0},
        {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 50,  "subsample": 0.8,  "colsample_bytree": 0.6,  "reg_alpha": 1.0, "reg_lambda": 5.0},
        {"max_depth": 5, "learning_rate": 0.03, "min_child_weight": 20,  "subsample": 0.8,  "colsample_bytree": 0.7,  "reg_alpha": 0.5, "reg_lambda": 2.0},
        {"max_depth": 5, "learning_rate": 0.03, "min_child_weight": 50,  "subsample": 0.8,  "colsample_bytree": 0.6,  "reg_alpha": 1.0, "reg_lambda": 5.0},
        {"max_depth": 5, "learning_rate": 0.03, "min_child_weight": 100, "subsample": 0.8,  "colsample_bytree": 0.7,  "reg_alpha": 2.0, "reg_lambda": 10.0},
        {"max_depth": 6, "learning_rate": 0.03, "min_child_weight": 50,  "subsample": 0.8,  "colsample_bytree": 0.6,  "reg_alpha": 1.0, "reg_lambda": 5.0},
        {"max_depth": 6, "learning_rate": 0.03, "min_child_weight": 100, "subsample": 0.8,  "colsample_bytree": 0.5,  "reg_alpha": 2.0, "reg_lambda": 10.0},
        {"max_depth": 7, "learning_rate": 0.02, "min_child_weight": 100, "subsample": 0.8,  "colsample_bytree": 0.5,  "reg_alpha": 3.0, "reg_lambda": 15.0},
        {"max_depth": 4, "learning_rate": 0.05, "min_child_weight": 30,  "subsample": 0.85, "colsample_bytree": 0.7,  "reg_alpha": 0.5, "reg_lambda": 3.0},
        {"max_depth": 5, "learning_rate": 0.02, "min_child_weight": 40,  "subsample": 0.8,  "colsample_bytree": 0.65, "reg_alpha": 1.0, "reg_lambda": 5.0},
    ]
    xgb_cands = [
        (
            p,
            XGBClassifier(
                **p,
                n_estimators=1500,
                tree_method="hist",
                eval_metric="auc",
                early_stopping_rounds=40,
                n_jobs=-1,
                random_state=42,
            ),
        )
        for p in xgb_grid
    ]
    best_xgb, row, logs = run_sweep(
        "xgboost",
        xgb_cands,
        X_tr_proc,
        y_train,
        X_va_proc,
        y_val,
        fit_kwargs={"eval_set": [(X_va_proc, y_val)], "verbose": False},
    )
    all_logs.extend(logs)
    winners.append(save_winner("xgboost", [("prep", preprocessor)], best_xgb, row))

    # ------------------------------------------------------------------
    # 6. PCA DIMENSIONALITY SWEEP (with winning XGBoost params)
    # ------------------------------------------------------------------
    print("\n================ TUNING: PCA n_components SWEEP ================")
    pca_full = PCA(n_components=0.95, random_state=42)
    X_tr_pca_full = pca_full.fit_transform(X_tr_proc).astype(np.float32)
    X_va_pca_full = pca_full.transform(X_va_proc).astype(np.float32)
    evr = pca_full.explained_variance_ratio_
    max_k = X_tr_pca_full.shape[1]
    print(f"95% variance reached at max_k = {max_k} components (from {X_tr_proc.shape[1]} features)")

    k_values = [k for k in [10, 20, 35, 50, 75] if k < max_k] + [max_k]
    best_xgb_params = {
        k: best_xgb.get_params()[k]
        for k in ["max_depth", "learning_rate", "min_child_weight", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda"]
    }

    best_pca_auc = -1.0
    best_k = max_k

    for k in k_values:
        cum_var = float(evr[:k].sum())
        clf = XGBClassifier(
            **best_xgb_params,
            n_estimators=1500,
            tree_method="hist",
            eval_metric="auc",
            early_stopping_rounds=40,
            n_jobs=-1,
            random_state=42,
        )
        t0 = time.perf_counter()
        clf.fit(
            X_tr_pca_full[:, :k],
            y_train,
            eval_set=[(X_va_pca_full[:, :k], y_val)],
            verbose=False,
        )
        fit_time = time.perf_counter() - t0
        params_str = f"n_components={k} ({cum_var*100:.1f}% var), best_iter={clf.best_iteration}"
        row = evaluate_fitted(
            "pca_xgboost", clf, X_tr_pca_full[:, :k], y_train, X_va_pca_full[:, :k], y_val, fit_time, params_str
        )
        all_logs.append(row)
        print(
            f"  [k={k:3d} | {cum_var*100:5.1f}% var] Val AUC={row['val_roc_auc']:.4f} "
            f"(Train={row['train_roc_auc']:.4f}, gap={row['overfit_gap']:+.4f}) | "
            f"PR={row['val_pr_auc']:.4f} | {row['fit_time_s']}s"
        )
        if row["val_roc_auc"] > best_pca_auc:
            best_pca_auc = row["val_roc_auc"]
            best_k = k

    # Cleanly refit PCA(best_k) + XGBClassifier together so saved pipeline has zero sign-flip mismatch
    print(f"  Refitting clean PCA(n_components={best_k}) + XGBoost for final artifact...")
    best_pca = PCA(n_components=best_k, random_state=42)
    X_tr_pca_best = best_pca.fit_transform(X_tr_proc).astype(np.float32)
    X_va_pca_best = best_pca.transform(X_va_proc).astype(np.float32)

    t0 = time.perf_counter()
    best_pca_model = XGBClassifier(
        **best_xgb_params,
        n_estimators=1500,
        tree_method="hist",
        eval_metric="auc",
        early_stopping_rounds=40,
        n_jobs=-1,
        random_state=42,
    )
    best_pca_model.fit(
        X_tr_pca_best, y_train, eval_set=[(X_va_pca_best, y_val)], verbose=False
    )
    pca_fit_time = time.perf_counter() - t0
    best_pca_row = evaluate_fitted(
        "pca_xgboost",
        best_pca_model,
        X_tr_pca_best,
        y_train,
        X_va_pca_best,
        y_val,
        pca_fit_time,
        f"n_components={best_k} ({best_pca.explained_variance_ratio_.sum()*100:.1f}% var), best_iter={best_pca_model.best_iteration}",
    )
    winners.append(
        save_winner("pca_xgboost", [("prep", preprocessor), ("pca", best_pca)], best_pca_model, best_pca_row)
    )

    # ------------------------------------------------------------------
    # Save Full Tuning Log & Winners Leaderboard
    # ------------------------------------------------------------------
    pd.DataFrame(all_logs).to_csv(os.path.join(RESULTS_DIR, "tuning_log.csv"), index=False)

    win_df = pd.DataFrame(winners).sort_values("val_roc_auc", ascending=False)
    win_df.to_csv(os.path.join(RESULTS_DIR, "tuned_val_leaderboard.csv"), index=False)

    print("\n================ TUNED VALIDATION LEADERBOARD ================")
    cols = [
        "model", "train_roc_auc", "val_roc_auc", "overfit_gap",
        "val_pr_auc", "val_logloss", "val_brier", "val_best_f1",
        "fit_time_s", "pred_ms_per_1k", "model_mb",
    ]
    print(win_df[cols].to_string(index=False))
    print("\nSaved full trial log -> results/tuning_log.csv")
    print("Saved winners table  -> results/tuned_val_leaderboard.csv")
    print("Saved tuned models   -> models/tuned_*.joblib")


if __name__ == "__main__":
    main()