"""
Pure ML & Risk Analytics backend for the Streamlit UI.
Handles:
  - Loading cached tuned Pipelines + feature metadata (with src.transformers on sys.path)
  - Reconstructing mathematically consistent 79-column borrower DataFrames
  - Per-borrower predictions across all 6 models & TreeSHAP explanations
  - Validation-set scoring for Cost-Sensitive Policy & Calibration Lab
"""

import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

# Ensure repo root is on sys.path so joblib can resolve `src.transformers`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
PROCESSED_DIR = ROOT / "processed"
RESULTS_DIR = ROOT / "results"

DROP_COLS = ["target", "issue_year"]

MODEL_REGISTRY = {
    "xgboost": {
        "label": "XGBoost (Champion)",
        "file": "tuned_xgboost.joblib",
        "calibrated": True,
        "shap_mode": "tree_raw",
        "note": "Highest ROC-AUC (0.7368), lowest Brier score (0.1477), fast & compact.",
    },
    "gradient_boosting": {
        "label": "Gradient Boosting",
        "file": "tuned_gradient_boosting.joblib",
        "calibrated": True,
        "shap_mode": "tree_raw",
        "note": "Strong runner-up (0.7348 Val AUC) with well-calibrated log-loss probabilities.",
    },
    "random_forest": {
        "label": "Random Forest",
        "file": "tuned_random_forest.joblib",
        "calibrated": True,
        "shap_mode": "tree_raw",
        "note": "Bagged ensemble (0.7284 Val AUC); larger 18 MB footprint & higher variance.",
    },
    "pca_xgboost": {
        "label": "PCA (49 PCs) + XGBoost",
        "file": "tuned_pca_xgboost.joblib",
        "calibrated": True,
        "shap_mode": "tree_pca",
        "note": "3x feature compression (147 -> 49 orthogonal PCs, 0.7283 Val AUC).",
    },
    "adaboost": {
        "label": "AdaBoost",
        "file": "tuned_adaboost.joblib",
        "calibrated": False,
        "shap_mode": "unsupported",
        "note": "Optimizes exponential loss — raw probabilities are uncalibrated (Brier 0.1694).",
    },
    "decision_tree": {
        "label": "Decision Tree (Depth 6)",
        "file": "tuned_decision_tree.joblib",
        "calibrated": True,
        "shap_mode": "tree_raw",
        "note": "Interpretable single-tree baseline (0.7125 Val AUC, 0.01 MB).",
    },
}

SUB_GRADES = [f"{g}{n}" for g in "ABCDEFG" for n in range(1, 6)]

HOME_OPTIONS = ["MORTGAGE", "RENT", "OWN", "OTHER"]
VERIF_OPTIONS = ["Not Verified", "Source Verified", "Verified"]
PURPOSE_OPTIONS = [
    "debt_consolidation", "credit_card", "home_improvement", "other",
    "major_purchase", "small_business", "medical", "car",
    "moving", "vacation", "house", "wedding", "renewable_energy",
]
US_STATES = [
    "CA", "TX", "NY", "FL", "IL", "NJ", "PA", "OH", "GA", "VA",
    "NC", "MI", "AZ", "MD", "MA", "CO", "WA", "MN", "IN", "MO",
    "TN", "NV", "WI", "CT", "AL", "OR", "LA", "SC", "KY", "OK",
    "KS", "AR", "UT", "NM", "HI", "NH", "RI", "WV", "MS", "DE",
    "NE", "MT", "DC", "AK", "ME", "VT", "SD", "WY", "ND", "ID",
]

# Three realistic LendingClub personas spanning the risk spectrum
PRESETS = {
    "Prime Borrower": {
        "loan_amnt": 12000.0,
        "term_months": 36,
        "int_rate": 6.89,
        "sub_grade": "A2",
        "annual_inc": 115000.0,
        "dti": 9.5,
        "fico_avg": 762.0,
        "home_ownership": "MORTGAGE",
        "purpose": "credit_card",
        "verification_status": "Not Verified",
        "emp_length_years": 9.0,
        "revol_util": 22.0,
        "credit_history_months": 210.0,
        "delinq_2yrs": 0,
        "inq_last_6mths": 0,
        # Deep bureau defaults
        "revol_bal": 8500.0,
        "open_acc": 10,
        "total_acc": 26,
        "mort_acc": 2,
        "pub_rec": 0,
        "pub_rec_bankruptcies": 0,
        "addr_state": "CA",
        "never_delinq": True,
        "no_recent_inq": True,
        "emp_missing": False,
    },
    "Borderline Applicant": {
        "loan_amnt": 18000.0,
        "term_months": 36,
        "int_rate": 13.99,
        "sub_grade": "C4",
        "annual_inc": 62000.0,
        "dti": 21.5,
        "fico_avg": 682.0,
        "home_ownership": "RENT",
        "purpose": "debt_consolidation",
        "verification_status": "Source Verified",
        "emp_length_years": 4.0,
        "revol_util": 61.0,
        "credit_history_months": 125.0,
        "delinq_2yrs": 0,
        "inq_last_6mths": 1,
        "revol_bal": 15500.0,
        "open_acc": 12,
        "total_acc": 22,
        "mort_acc": 0,
        "pub_rec": 0,
        "pub_rec_bankruptcies": 0,
        "addr_state": "TX",
        "never_delinq": False,
        "no_recent_inq": False,
        "emp_missing": False,
    },
    "High-Risk Applicant": {
        "loan_amnt": 28000.0,
        "term_months": 60,
        "int_rate": 23.99,
        "sub_grade": "F2",
        "annual_inc": 44000.0,
        "dti": 34.8,
        "fico_avg": 662.0,
        "home_ownership": "RENT",
        "purpose": "small_business",
        "verification_status": "Verified",
        "emp_length_years": 1.0,
        "revol_util": 88.5,
        "credit_history_months": 68.0,
        "delinq_2yrs": 2,
        "inq_last_6mths": 4,
        "revol_bal": 24000.0,
        "open_acc": 17,
        "total_acc": 24,
        "mort_acc": 0,
        "pub_rec": 1,
        "pub_rec_bankruptcies": 1,
        "addr_state": "FL",
        "never_delinq": False,
        "no_recent_inq": False,
        "emp_missing": False,
    },
}


@st.cache_resource
def load_metadata():
    return joblib.load(ARTIFACTS_DIR / "feature_metadata.joblib")


@st.cache_resource
def load_all_models():
    loaded = {}
    for key, cfg in MODEL_REGISTRY.items():
        path = MODELS_DIR / cfg["file"]
        if path.exists():
            loaded[key] = joblib.load(path)
    return loaded


@st.cache_resource
def get_tree_explainer(model_key: str):
    """Cache TreeExplainer per model so live SHAP stays sub-50ms."""
    models = load_all_models()
    pipe = models[model_key]
    estimator = pipe.named_steps["model"]
    return shap.TreeExplainer(estimator)


@st.cache_data
def load_val_dataframe():
    return pd.read_parquet(PROCESSED_DIR / "val.parquet")


@st.cache_data
def get_val_predictions(model_key: str):
    """Score the 30k validation set once per model and cache probabilities."""
    val_df = load_val_dataframe()
    X_val = val_df.drop(columns=DROP_COLS)
    y_val = val_df["target"].to_numpy(dtype=np.int8)
    pipe = load_all_models()[model_key]
    probs = pipe.predict_proba(X_val)[:, 1].astype(np.float64)
    return y_val, probs


@st.cache_data
def load_benchmark_artifacts():
    data = {}
    for name, fname in [
        ("baseline", "baseline_benchmark.csv"),
        ("tuned", "tuned_val_leaderboard.csv"),
        ("tuning_log", "tuning_log.csv"),
    ]:
        p = RESULTS_DIR / fname
        if p.exists():
            data[name] = pd.read_csv(p)
    evr_path = RESULTS_DIR / "pca_explained_variance_ratio.npy"
    if evr_path.exists():
        data["pca_evr"] = np.load(evr_path)
    return data


def compute_installment(principal: float, annual_rate_pct: float, term_months: int) -> float:
    """Exact loan amortization payment M = P * r(1+r)^n / ((1+r)^n - 1)."""
    n = max(int(term_months), 1)
    r = (float(annual_rate_pct) / 100.0) / 12.0
    if r <= 0:
        return principal / n
    factor = (1.0 + r) ** n
    return float(principal * (r * factor) / (factor - 1.0))


def build_applicant_dataframe(inputs: dict, metadata: dict) -> tuple[pd.DataFrame, dict]:
    """
    Merge user-edited fields with training median/mode defaults from feature_metadata,
    then recompute installment, grade, missingness flags, and the 4 engineered ratios.
    """
    row = dict(metadata["ui_defaults"])

    # Direct UI inputs
    loan_amnt = float(inputs["loan_amnt"])
    term_months = float(inputs["term_months"])
    int_rate = float(inputs["int_rate"])
    sub_grade = str(inputs["sub_grade"])
    annual_inc = max(float(inputs["annual_inc"]), 1000.0)
    revol_bal = max(float(inputs["revol_bal"]), 0.0)
    open_acc = float(inputs["open_acc"])
    total_acc = max(float(inputs["total_acc"]), open_acc)

    installment = compute_installment(loan_amnt, int_rate, int(term_months))
    grade = sub_grade[0]

    # Engineered underwriting ratios (identical to src/preprocessing.py Cell 3)
    loan_to_income = loan_amnt / (annual_inc + 1.0)
    installment_to_monthly_inc = installment / ((annual_inc / 12.0) + 1.0)
    revol_bal_to_income = revol_bal / (annual_inc + 1.0)
    open_to_total_acc = open_acc / (max(total_acc, 0.0) + 1.0)

    updates = {
        "loan_amnt": loan_amnt,
        "term_months": term_months,
        "int_rate": int_rate,
        "installment": installment,
        "grade": grade,
        "sub_grade": sub_grade,
        "annual_inc": annual_inc,
        "dti": float(inputs["dti"]),
        "fico_avg": float(inputs["fico_avg"]),
        "home_ownership": str(inputs["home_ownership"]),
        "purpose": str(inputs["purpose"]),
        "verification_status": str(inputs["verification_status"]),
        "emp_length_years": np.nan if inputs["emp_missing"] else float(inputs["emp_length_years"]),
        "emp_length_years_is_missing": 1.0 if inputs["emp_missing"] else 0.0,
        "revol_util": float(inputs["revol_util"]),
        "revol_bal": revol_bal,
        "credit_history_months": float(inputs["credit_history_months"]),
        "delinq_2yrs": float(inputs["delinq_2yrs"]),
        "inq_last_6mths": float(inputs["inq_last_6mths"]),
        "open_acc": open_acc,
        "total_acc": total_acc,
        "mort_acc": float(inputs["mort_acc"]),
        "pub_rec": float(inputs["pub_rec"]),
        "pub_rec_bankruptcies": float(inputs["pub_rec_bankruptcies"]),
        "addr_state": str(inputs["addr_state"]),
        # Informative missingness toggles
        "mths_since_last_delinq_is_missing": 1.0 if inputs["never_delinq"] else 0.0,
        "mths_since_recent_inq_is_missing": 1.0 if inputs["no_recent_inq"] else 0.0,
        # Ratios
        "loan_to_income": loan_to_income,
        "installment_to_monthly_inc": installment_to_monthly_inc,
        "revol_bal_to_income": revol_bal_to_income,
        "open_to_total_acc": open_to_total_acc,
    }

    for k, v in updates.items():
        if k in row:
            row[k] = v

    ordered_cols = metadata["raw_feature_cols"]
    df_row = pd.DataFrame([{c: row[c] for c in ordered_cols}])

    derived = {
        "installment": installment,
        "grade": grade,
        "loan_to_income": loan_to_income,
        "installment_to_monthly_inc": installment_to_monthly_inc,
        "revol_bal_to_income": revol_bal_to_income,
        "open_to_total_acc": open_to_total_acc,
    }
    return df_row, derived


def score_all_models(df_row: pd.DataFrame) -> dict[str, float]:
    models = load_all_models()
    return {
        key: float(pipe.predict_proba(df_row)[0, 1])
        for key, pipe in models.items()
    }


def compute_single_shap(model_key: str, df_row: pd.DataFrame, metadata: dict, top_k: int = 10):
    """
    Compute top-k SHAP contributions for a single applicant.
    Handles XGBoost, sklearn GradientBoosting, RandomForest, DecisionTree, and PCA+XGBoost.
    """
    mode = MODEL_REGISTRY[model_key]["shap_mode"]
    if mode == "unsupported":
        return None, "AdaBoost is not supported by TreeExplainer (switch to XGBoost or Gradient Boosting for exact feature attributions)."

    pipe = load_all_models()[model_key]
    prep = pipe.named_steps["prep"]
    X_proc = prep.transform(df_row).astype(np.float32)

    if mode == "tree_pca":
        pca = pipe.named_steps["pca"]
        X_model_in = pca.transform(X_proc).astype(np.float32)
        feat_names = [f"PC{i + 1}" for i in range(X_model_in.shape[1])]
    else:
        X_model_in = X_proc
        feat_names = metadata["transformed_feature_names"]

    explainer = get_tree_explainer(model_key)
    raw_sv = explainer.shap_values(X_model_in)

    # Normalize SHAP output shapes across shap versions & model families -> 1D array for class 1
    if isinstance(raw_sv, list):
        sv_1d = np.asarray(raw_sv[1])[0]
    else:
        arr = np.asarray(raw_sv)
        if arr.ndim == 3:
            sv_1d = arr[0, :, 1]
        elif arr.ndim == 2:
            sv_1d = arr[0]
        else:
            sv_1d = arr

    shap_df = pd.DataFrame({
        "feature": feat_names,
        "shap_value": sv_1d.astype(float),
        "abs_shap": np.abs(sv_1d).astype(float),
    }).sort_values("abs_shap", ascending=False).head(top_k)

    # Sort ascending by abs value so largest bar sits at the top of a horizontal Plotly bar chart
    shap_df = shap_df.sort_values("abs_shap", ascending=True)
    return shap_df, None


def compute_cost_curve(y_true: np.ndarray, probs: np.ndarray, cost_fn: float, cost_fp: float):
    """Sweep probability thresholds 0.02 -> 0.80 and compute expected financial loss per loan."""
    thresholds = np.linspace(0.02, 0.80, 157)
    n = len(y_true)
    rows = []
    for t in thresholds:
        reject = probs >= t
        fn = int(((~reject) & (y_true == 1)).sum())  # Approved a defaulter
        fp = int((reject & (y_true == 0)).sum())     # Rejected a good borrower
        tp = int((reject & (y_true == 1)).sum())     # Caught a defaulter
        total_cost = fn * cost_fn + fp * cost_fp
        rows.append({
            "threshold": float(t),
            "avg_cost_per_app": total_cost / n,
            "total_cost": total_cost,
            "approval_rate_pct": float((~reject).mean() * 100.0),
            "default_recall_pct": float(tp / max(int((y_true == 1).sum()), 1) * 100.0),
            "approved_default_rate_pct": float(fn / max(int((~reject).sum()), 1) * 100.0),
            "fn": fn,
            "fp": fp,
        })
    return pd.DataFrame(rows)


def compute_calibration_bins(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10):
    """Equal-frequency (quantile) reliability curve bins."""
    df = pd.DataFrame({"y": y_true, "p": probs})
    df["bin"] = pd.qcut(df["p"], q=n_bins, duplicates="drop")
    agg = df.groupby("bin", observed=True).agg(
        mean_pred=("p", "mean"),
        actual_rate=("y", "mean"),
        count=("y", "size"),
    ).reset_index(drop=True)
    return agg