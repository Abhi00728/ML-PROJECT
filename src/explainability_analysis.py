"""
Option F: Model Interpretability & Explainability Analysis
--------------------------------------------------------
Conducts systematic global and local explainability across all implemented
models on the frozen LendingClub splits:
  1. PCA Component Loadings & Variance Interpretability
  2. Global Feature Importance & Cross-Model Rank Agreement (Spearman)
  3. Global SHAP Analysis (XGBoost beeswarm + multi-model mean |SHAP|)
  4. Local SHAP Explanations (True Defaulter, Low-Risk Paid, Borderline FN)
  5. Partial Dependence Curves for top consensus features across models

Outputs:
  - results/explainability_analysis/explainability_plots/*.png
  - results/explainability_analysis/explainability_csv/pca_top_loadings.csv
  - results/explainability_analysis/explainability_csv/global_feature_importance.csv
  - results/explainability_analysis/explainability_csv/model_importance_rank_corr.csv
  - results/explainability_analysis/explainability_csv/shap_global_importance.csv
  - results/explainability_analysis/explainability_csv/local_case_explanations.csv
"""

import os
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.inspection import partial_dependence
from sklearn.metrics import average_precision_score, roc_auc_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "models"
EXPLAIN_DIR = ROOT / "results" / "explainability_analysis"
RESULTS_DIR = EXPLAIN_DIR / "explainability_csv"
PLOTS_DIR = EXPLAIN_DIR / "explainability_plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DROP_COLS = ["target", "issue_year"]
RANDOM_STATE = 42


def clean_feature_names(raw_names):
    """Strip ColumnTransformer prefixes like 'num__' or 'cat__' for readable plots."""
    cleaned = []
    for name in raw_names:
        if "__" in name:
            cleaned.append(name.split("__", 1)[1])
        else:
            cleaned.append(name)
    return cleaned


def load_splits_and_preprocessor():
    train_df = pd.read_parquet(ROOT / "processed" / "train.parquet")
    val_df = pd.read_parquet(ROOT / "processed" / "val.parquet")
    test_df = pd.read_parquet(ROOT / "processed" / "test.parquet")
    preprocessor = joblib.load(ROOT / "artifacts" / "preprocessor.joblib")

    X_train = train_df.drop(columns=DROP_COLS)
    y_train = train_df["target"].to_numpy(dtype=np.int8)
    X_val = val_df.drop(columns=DROP_COLS)
    y_val = val_df["target"].to_numpy(dtype=np.int8)
    X_test = test_df.drop(columns=DROP_COLS)
    y_test = test_df["target"].to_numpy(dtype=np.int8)

    X_tr_proc = preprocessor.transform(X_train).astype(np.float32)
    X_va_proc = preprocessor.transform(X_val).astype(np.float32)
    X_te_proc = preprocessor.transform(X_test).astype(np.float32)

    feat_names = clean_feature_names(preprocessor.get_feature_names_out())
    return (
        X_train, y_train, X_val, y_val, X_test, y_test,
        X_tr_proc, X_va_proc, X_te_proc, preprocessor, feat_names,
    )


def load_or_refit_models(X_tr_proc, y_train, X_va_proc, y_val):
    """Load tuned sklearn models; load or refit XGBoost models if binary version differs."""
    models = {}
    for name in ["decision_tree", "random_forest", "gradient_boosting", "adaboost"]:
        pipe = joblib.load(MODELS_DIR / f"tuned_{name}.joblib")
        models[name] = pipe.named_steps["model"]
        print(f"Loaded tuned_{name}.joblib")

    # Winning XGBoost params from results/tuned_val_leaderboard.csv
    xgb_params = {
        "max_depth": 5,
        "learning_rate": 0.03,
        "min_child_weight": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
    }
    try:
        pipe_xgb = joblib.load(MODELS_DIR / "tuned_xgboost.joblib")
        models["xgboost"] = pipe_xgb.named_steps["model"]
        print("Loaded tuned_xgboost.joblib")
    except Exception as exc:
        print(f"Refitting tuned XGBoost in-memory (joblib version mismatch: {type(exc).__name__})...")
        xgb = XGBClassifier(
            **xgb_params,
            n_estimators=1500,
            tree_method="hist",
            eval_metric="auc",
            early_stopping_rounds=40,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        xgb.fit(X_tr_proc, y_train, eval_set=[(X_va_proc, y_val)], verbose=False)
        models["xgboost"] = xgb
        print(f"  Refitted XGBoost (best_iteration={xgb.best_iteration})")

    # Fit PCA(n_components=49) matching tuned_pca_xgboost (95.1% variance)
    pca = PCA(n_components=49, random_state=RANDOM_STATE)
    pca.fit(X_tr_proc)
    return models, pca


def analyze_pca_loadings(pca, feat_names):
    """Analyze top feature loadings for PC1-PC4 and plot explained variance + loadings."""
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)

    rows = []
    for pc_idx in range(4):
        loadings = pca.components_[pc_idx]
        order = np.argsort(np.abs(loadings))[::-1][:10]
        for rank, f_idx in enumerate(order, 1):
            rows.append({
                "component": f"PC{pc_idx + 1}",
                "explained_var_pct": round(float(evr[pc_idx] * 100), 2),
                "rank": rank,
                "feature": feat_names[f_idx],
                "loading": round(float(loadings[f_idx]), 4),
            })
    df_pca = pd.DataFrame(rows)
    df_pca.to_csv(RESULTS_DIR / "pca_top_loadings.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    # Left: cumulative explained variance
    axes[0].plot(range(1, len(evr) + 1), cum_evr * 100, marker="o", markersize=3, color="#1f77b4")
    axes[0].axhline(95.0, color="#d62728", linestyle="--", label=f"95% threshold ({len(evr)} PCs)")
    axes[0].set_title("PCA Cumulative Explained Variance", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Number of Principal Components")
    axes[0].set_ylabel("Cumulative Explained Variance (%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    # Right: top loadings for PC1 and PC2
    pc1 = df_pca[df_pca["component"] == "PC1"].head(8).iloc[::-1]
    colors = ["#d62728" if v > 0 else "#1f77b4" for v in pc1["loading"]]
    axes[1].barh(pc1["feature"], pc1["loading"], color=colors)
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_title(f"PC1 Top Feature Loadings ({evr[0]*100:.1f}% Var)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Loading Weight")
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "01_pca_loadings.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved 01_pca_loadings.png and pca_top_loadings.csv")
    return df_pca


def analyze_global_feature_importance(models, feat_names):
    """Compare normalized feature_importances_ across all 5 tree/boosting models."""
    imp_dict = {}
    for name, clf in models.items():
        imp = np.asarray(clf.feature_importances_, dtype=float)
        imp = imp / (imp.sum() + 1e-12)
        imp_dict[name] = imp

    df_imp = pd.DataFrame(imp_dict, index=feat_names)
    df_imp["mean_importance"] = df_imp.mean(axis=1)
    df_imp = df_imp.sort_values("mean_importance", ascending=False)
    df_imp.index.name = "feature"
    df_imp.reset_index().to_csv(RESULTS_DIR / "global_feature_importance.csv", index=False)

    # Spearman rank correlation across models
    model_names = list(models.keys())
    corr_mat = pd.DataFrame(index=model_names, columns=model_names, dtype=float)
    for m1 in model_names:
        for m2 in model_names:
            r, _ = spearmanr(df_imp[m1], df_imp[m2])
            corr_mat.loc[m1, m2] = round(float(r), 4)
    corr_mat.to_csv(RESULTS_DIR / "model_importance_rank_corr.csv")

    # Plot top 15 consensus features across models + rank correlation heatmap
    top15 = df_imp.head(15).drop(columns=["mean_importance"]).iloc[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [1.5, 1.0]})
    top15.plot(kind="barh", ax=axes[0], width=0.8)
    axes[0].set_title("Top 15 Consensus Features Across All Models", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Normalized Feature Importance")
    axes[0].legend(title="Model", fontsize=9)
    axes[0].grid(axis="x", alpha=0.3)

    sns.heatmap(
        corr_mat.astype(float),
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        ax=axes[1],
    )
    axes[1].set_title("Spearman Rank Agreement of Feature Importances", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "02_global_feature_importance_comparison.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved 02_global_feature_importance_comparison.png")
    return df_imp, corr_mat


def extract_positive_shap(shap_vals):
    """Normalize SHAP output across versions/models to 2D array (n_samples, n_features)."""
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1], dtype=np.float32)
    arr = np.asarray(shap_vals)
    if arr.ndim == 3:
        return arr[:, :, 1].astype(np.float32)
    return arr.astype(np.float32)


def analyze_shap(models, X_te_proc, y_test, feat_names):
    """Compute global & local SHAP across tree/boosting models on a stratified test sample."""
    rng = np.random.default_rng(RANDOM_STATE)
    pos_idx = np.where(y_test == 1)[0]
    neg_idx = np.where(y_test == 0)[0]
    sample_pos = rng.choice(pos_idx, size=min(430, len(pos_idx)), replace=False)
    sample_neg = rng.choice(neg_idx, size=min(1570, len(neg_idx)), replace=False)
    sample_idx = np.concatenate([sample_pos, sample_neg])
    rng.shuffle(sample_idx)

    X_sample = X_te_proc[sample_idx]
    X_sample_df = pd.DataFrame(X_sample, columns=feat_names)

    shap_mean_abs = {}
    xgb_shap_vals = None
    xgb_explainer = None

    for name in ["xgboost", "gradient_boosting", "random_forest", "decision_tree"]:
        clf = models[name]
        # Random Forest has 300 deep trees (max_depth=16); use n=250 stratified rows for speed
        X_sub = X_sample[:250] if name == "random_forest" else X_sample
        print(f"Computing TreeExplainer SHAP values for {name} (n={len(X_sub)})...", flush=True)
        explainer = shap.TreeExplainer(clf)
        raw_sv = explainer.shap_values(X_sub, check_additivity=False)
        sv = extract_positive_shap(raw_sv)
        shap_mean_abs[name] = np.mean(np.abs(sv), axis=0)
        if name == "xgboost":
            xgb_shap_vals = sv
            xgb_explainer = explainer

    df_shap = pd.DataFrame(shap_mean_abs, index=feat_names)
    df_shap["mean_abs_shap"] = df_shap.mean(axis=1)
    df_shap = df_shap.sort_values("mean_abs_shap", ascending=False)
    df_shap.index.name = "feature"
    df_shap.reset_index().to_csv(RESULTS_DIR / "shap_global_importance.csv", index=False)

    # 1. XGBoost Beeswarm Plot
    plt.figure(figsize=(10, 7.5))
    shap.summary_plot(xgb_shap_vals, X_sample_df, max_display=15, show=False)
    plt.title("XGBoost Global SHAP Summary (Top 15 Features)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_shap_summary_xgboost.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 2. Multi-model mean |SHAP| comparison (normalized to % share for fair scale comparison)
    df_shap_pct = df_shap.drop(columns=["mean_abs_shap"]).copy()
    df_shap_pct = df_shap_pct.div(df_shap_pct.sum(axis=0), axis=1) * 100
    top12_shap = df_shap_pct.head(12).iloc[::-1]

    fig, ax = plt.subplots(figsize=(11, 6.5))
    top12_shap.plot(kind="barh", ax=ax, width=0.8)
    ax.set_title("Mean |SHAP| Contribution Share (%) Across Models (Top 12)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Share of Total Mean |SHAP| (%)")
    ax.legend(title="Model")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "04_shap_mean_abs_comparison.png", dpi=180, bbox_inches="tight")
    plt.close()

    # 3. Local SHAP explanations for 3 representative borrowers
    xgb_probs = models["xgboost"].predict_proba(X_te_proc)[:, 1]
    true_def_candidates = np.where((y_test == 1) & (xgb_probs >= 0.55))[0]
    true_paid_candidates = np.where((y_test == 0) & (xgb_probs <= 0.10))[0]
    borderline_fn_candidates = np.where((y_test == 1) & (xgb_probs >= 0.18) & (xgb_probs <= 0.25))[0]

    cases = [
        ("High-Risk True Defaulter", int(true_def_candidates[0])),
        ("Low-Risk Fully Paid", int(true_paid_candidates[0])),
        ("Borderline Defaulter (Near Threshold)", int(borderline_fn_candidates[0])),
    ]

    base_val = xgb_explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(np.asarray(base_val).ravel()[-1])
    else:
        base_val = float(base_val)

    local_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))
    for ax, (label, idx) in zip(axes, cases):
        x_row = X_te_proc[idx : idx + 1]
        sv_row = extract_positive_shap(xgb_explainer.shap_values(x_row, check_additivity=False))[0]
        prob = float(xgb_probs[idx])
        top_local = np.argsort(np.abs(sv_row))[::-1][:10]

        for rank, f_i in enumerate(top_local, 1):
            local_rows.append({
                "case": label,
                "test_index": idx,
                "actual_target": int(y_test[idx]),
                "pred_default_prob": round(prob, 4),
                "rank": rank,
                "feature": feat_names[f_i],
                "scaled_value": round(float(x_row[0, f_i]), 4),
                "shap_log_odds": round(float(sv_row[f_i]), 4),
            })

        plot_feats = [feat_names[i] for i in top_local][::-1]
        plot_vals = sv_row[top_local][::-1]
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in plot_vals]
        ax.barh(plot_feats, plot_vals, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"{label}\nActual={y_test[idx]} | P(Default)={prob:.2%}", fontsize=11, fontweight="bold")
        ax.set_xlabel("SHAP Contribution (Log-Odds)")
        ax.grid(axis="x", alpha=0.3)

    pd.DataFrame(local_rows).to_csv(RESULTS_DIR / "local_case_explanations.csv", index=False)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_shap_local_cases.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved 03_shap_summary_xgboost.png, 04_shap_mean_abs_comparison.png, 05_shap_local_cases.png")
    return df_shap


def analyze_partial_dependence(models, X_te_proc, feat_names, df_shap):
    """Plot 1D Partial Dependence Curves for top 4 continuous features across models."""
    # Pick top 4 continuous/numeric features (exclude one-hot or binary flags with <=2 unique values)
    candidate_feats = []
    for f in df_shap.index:
        f_idx = feat_names.index(f)
        if len(np.unique(X_te_proc[:1000, f_idx])) > 10:
            candidate_feats.append((f, f_idx))
        if len(candidate_feats) == 4:
            break

    X_pdp = X_te_proc[:1500]
    model_subset = ["xgboost", "gradient_boosting", "random_forest", "decision_tree"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.ravel()

    for ax, (f_name, f_idx) in zip(axes, candidate_feats):
        for m_name in model_subset:
            res = partial_dependence(
                models[m_name],
                X_pdp,
                features=[f_idx],
                grid_resolution=25,
                kind="average",
                method="brute",
                response_method="predict_proba",
            )
            grid_vals = res["grid_values"][0]
            avg_preds = res["average"][0]
            ax.plot(grid_vals, avg_preds, label=m_name, linewidth=2)
        ax.set_title(f"Partial Dependence: {f_name}", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"{f_name} (Standardized Scale)")
        ax.set_ylabel("Mean Predicted P(Default)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    plt.suptitle("Partial Dependence Curves Across Models (Top 4 Continuous Features)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(PLOTS_DIR / "06_partial_dependence_curves.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved 06_partial_dependence_curves.png")


def main():
    print("Loading frozen splits and preprocessor...")
    (
        X_train, y_train, X_val, y_val, X_test, y_test,
        X_tr_proc, X_va_proc, X_te_proc, preprocessor, feat_names,
    ) = load_splits_and_preprocessor()

    models, pca = load_or_refit_models(X_tr_proc, y_train, X_va_proc, y_val)

    # Quick sanity check on sealed test set
    print("\nSealed Test Set Sanity Check (ROC-AUC / PR-AUC):")
    for name, clf in models.items():
        probs = clf.predict_proba(X_te_proc)[:, 1]
        print(f"  {name:18s}: ROC-AUC={roc_auc_score(y_test, probs):.4f} | PR-AUC={average_precision_score(y_test, probs):.4f}")

    analyze_pca_loadings(pca, feat_names)
    analyze_global_feature_importance(models, feat_names)
    df_shap = analyze_shap(models, X_te_proc, y_test, feat_names)
    analyze_partial_dependence(models, X_te_proc, feat_names, df_shap)
    print("\nOption F Explainability Analysis complete!")


if __name__ == "__main__":
    main()
