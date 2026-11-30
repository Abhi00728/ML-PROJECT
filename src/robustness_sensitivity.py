#!/usr/bin/env python
# coding: utf-8
"""End-to-end model robustness and sensitivity analysis (Steps 0-6)."""

import copy
import inspect
import sys
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=UserWarning)

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name in ("src", "notebooks") else SCRIPT_DIR
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ROB_RES_DIR = ROOT / "results" / "robustness"/"robustness_results_csv"
ROB_PLOT_DIR = ROOT / "results" / "robustness"/"robustness_plots"

DROP_COLS = ["target", "issue_year"]
MODEL_NAMES = [
    "xgboost",
    "gradient_boosting",
    "random_forest",
    "pca_xgboost",
    "adaboost",
    "decision_tree",
]
FAST_MODELS = ["xgboost", "pca_xgboost", "random_forest", "decision_tree"]

SIGMAS = [0.0, 0.05, 0.10, 0.25, 0.50, 1.00]
MISSING_RATES = [0.0, 0.05, 0.10, 0.20, 0.30, 0.50]
NOISE_SEEDS = [42, 101, 202]
FRACTIONS = [0.05, 0.10, 0.25, 0.50, 0.75, 1.00]
STAB_SEEDS = [42, 7, 101, 202, 303]
THRESH_GRID = np.round(np.arange(0.05, 0.61, 0.01), 2)

PERTURBATIONS = [
    {
        "feature": "int_rate",
        "label": "Interest Rate (%)",
        "deltas": [-4, -2, 0, 2, 4],
        "unit": "% pts",
        "mode": "add",
        "clip": (0.0, None),
        "worst_shock": 4,
        "shock_label": "int_rate +4%",
    },
    {
        "feature": "dti",
        "label": "Debt-to-Income (DTI)",
        "deltas": [-10, -5, 0, 5, 10],
        "unit": "pts",
        "mode": "add",
        "clip": (0.0, 100.0),
        "worst_shock": 10,
        "shock_label": "dti +10",
    },
    {
        "feature": "fico_avg",
        "label": "FICO Score",
        "deltas": [-40, -20, 0, 20, 40],
        "unit": "pts",
        "mode": "add",
        "clip": (300.0, 850.0),
        "worst_shock": -40,
        "shock_label": "fico_avg -40",
    },
    {
        "feature": "annual_inc",
        "label": "Annual Income (% change)",
        "deltas": [-30, -15, 0, 15, 30],
        "unit": "%",
        "mode": "rel_pct",
        "clip": (1000.0, None),
        "worst_shock": -30,
        "shock_label": "annual_inc -30%",
    },
]


def predict_from_proc(pipe, X_proc: np.ndarray) -> np.ndarray:
    """Run saved pipeline starting after 'prep' (handles PCA automatically)."""
    X_in = (
        pipe.named_steps["pca"].transform(X_proc).astype(np.float32)
        if "pca" in pipe.named_steps
        else X_proc
    )
    return pipe.named_steps["model"].predict_proba(X_in)[:, 1]


def fresh_model(tuned_models: dict, name: str, seed: int = 42):
    """Return an unfitted copy of a tuned estimator with exact winning hyperparameters."""
    base_est = tuned_models[name].named_steps["model"]
    params = base_est.get_params()
    if "random_state" in params:
        params["random_state"] = seed
    return base_est.__class__(**params)


def fit_and_score_fast(
    tuned_models: dict,
    pca_k: int,
    name: str,
    X_tr_mat: np.ndarray,
    y_tr_arr: np.ndarray,
    X_va_mat: np.ndarray,
    y_va_arr: np.ndarray,
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Fit one fast model (refitting PCA cleanly if pca_xgboost) and return metrics."""
    t0 = time.perf_counter()

    if name == "pca_xgboost":
        pca_local = PCA(n_components=pca_k, random_state=seed)
        X_tr_in = pca_local.fit_transform(X_tr_mat).astype(np.float32)
        X_va_in = pca_local.transform(X_va_mat).astype(np.float32)
    else:
        X_tr_in, X_va_in = X_tr_mat, X_va_mat

    clf = fresh_model(tuned_models, name, seed=seed)
    if name in ("xgboost", "pca_xgboost"):
        clf.fit(X_tr_in, y_tr_arr, eval_set=[(X_va_in, y_va_arr)], verbose=False)
    else:
        clf.fit(X_tr_in, y_tr_arr)

    fit_s = time.perf_counter() - t0
    tr_probs = clf.predict_proba(X_tr_in)[:, 1]
    va_probs = clf.predict_proba(X_va_in)[:, 1]

    tr_auc = roc_auc_score(y_tr_arr, tr_probs)
    va_auc = roc_auc_score(y_va_arr, va_probs)
    va_pr = average_precision_score(y_va_arr, va_probs)
    return tr_auc, va_auc, va_pr, fit_s


def apply_perturbation(df_in: pd.DataFrame, cfg: dict, delta: float) -> pd.DataFrame:
    """Apply realistic raw-feature nudge; recompute income ratios when annual_inc moves."""
    df_out = df_in.copy()
    feat = cfg["feature"]
    lo, hi = cfg["clip"]

    if cfg["mode"] == "add":
        df_out[feat] = (df_out[feat] + delta).clip(lower=lo, upper=hi)
    elif cfg["mode"] == "rel_pct":
        df_out[feat] = (df_out[feat] * (1.0 + delta / 100.0)).clip(lower=lo, upper=hi)

    if feat == "annual_inc":
        df_out["loan_to_income"] = df_out["loan_amnt"] / (df_out["annual_inc"] + 1.0)
        df_out["installment_to_monthly_inc"] = df_out["installment"] / (
            (df_out["annual_inc"] / 12.0) + 1.0
        )
        df_out["revol_bal_to_income"] = df_out["revol_bal"] / (df_out["annual_inc"] + 1.0)

    return df_out


def patch_missing_init_params(est):
    """Fill missing sklearn 1.6+ default params on an unpickled estimator tree."""
    if isinstance(est, BaseEstimator):
        sig = inspect.signature(est.__class__.__init__)
        for pname, p in sig.parameters.items():
            if pname in ("self", "args", "kwargs"):
                continue
            if not hasattr(est, pname) and p.default is not inspect.Parameter.empty:
                setattr(est, pname, p.default)
        for attr in ("steps", "transformers", "estimators"):
            items = getattr(est, attr, None)
            if isinstance(items, (list, tuple)):
                for item in items:
                    patch_missing_init_params(
                        item[1] if isinstance(item, (list, tuple)) and len(item) >= 2 else item
                    )
        patch_missing_init_params(getattr(est, "remainder", None))
    return est


def load_and_verify_models(
    X_val: pd.DataFrame, y_val: np.ndarray, leaderboard: pd.DataFrame
) -> dict:
    """Step 0: Load all 6 tuned pipelines and verify validation ROC-AUC against leaderboard."""
    tuned_models = {}
    for name in MODEL_NAMES:
        pipe = joblib.load(ROOT / "models" / f"tuned_{name}.joblib")
        tuned_models[name] = pipe

        probs = pipe.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, probs)
        exp_auc = float(leaderboard.loc[name, "val_roc_auc"])
        assert abs(val_auc - exp_auc) < 0.001, (
            f"Loaded AUC mismatch for {name}: expected {exp_auc:.4f}, got {val_auc:.4f}"
        )
    return tuned_models


def run_gaussian_noise_analysis(
    tuned_models: dict,
    X_val_proc: np.ndarray,
    y_val: np.ndarray,
    cont_idx: list[int],
    thresholds: dict,
    base_preds: dict,
    base_aucs: dict,
) -> None:
    """Step 1: Input noise robustness via Gaussian perturbation on standardized continuous features."""
    noise_rows = []
    for sigma in SIGMAS:
        seeds_to_run = [42] if sigma == 0.0 else NOISE_SEEDS
        per_model_runs = {name: [] for name in MODEL_NAMES}

        for seed in seeds_to_run:
            if sigma == 0.0:
                X_noisy = X_val_proc
            else:
                rng = np.random.default_rng(seed)
                X_noisy = X_val_proc.copy()
                X_noisy[:, cont_idx] += rng.normal(
                    loc=0.0, scale=sigma, size=(X_val_proc.shape[0], len(cont_idx))
                ).astype(np.float32)

            for name in MODEL_NAMES:
                probs = predict_from_proc(tuned_models[name], X_noisy)
                auc = roc_auc_score(y_val, probs)
                pr = average_precision_score(y_val, probs)
                preds = (probs >= thresholds[name]).astype(np.int8)
                flip_pct = float(np.mean(preds != base_preds[name]) * 100.0)
                per_model_runs[name].append((auc, pr, flip_pct))

        for name in MODEL_NAMES:
            arr = np.array(per_model_runs[name])
            mean_auc, mean_pr, mean_flip = arr.mean(axis=0)
            std_auc = arr[:, 0].std()
            noise_rows.append({
                "model": name,
                "sigma": sigma,
                "roc_auc_mean": round(float(mean_auc), 4),
                "roc_auc_std": round(float(std_auc), 4),
                "auc_drop": round(float(base_aucs[name] - mean_auc), 4),
                "pr_auc_mean": round(float(mean_pr), 4),
                "flip_rate_pct": round(float(mean_flip), 2),
            })

    noise_df = pd.DataFrame(noise_rows)
    noise_df.to_csv(ROB_RES_DIR / "step1_gaussian_noise.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name in MODEL_NAMES:
        sub = noise_df[noise_df["model"] == name]
        axes[0].plot(sub["sigma"], sub["roc_auc_mean"], marker="o", linewidth=2, label=name)
        axes[1].plot(sub["sigma"], sub["flip_rate_pct"], marker="o", linewidth=2, label=name)

    axes[0].set_title("ROC-AUC Degradation Under Gaussian Noise", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Noise Level (sigma in standardized units)")
    axes[0].set_ylabel("Validation ROC-AUC")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9)

    axes[1].set_title("Borrower Decision Flip Rate vs. Clean Baseline", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Noise Level (sigma in standardized units)")
    axes[1].set_ylabel("Predictions Flipped (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(ROB_PLOT_DIR / "step1_gaussian_noise.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_missing_dropout_analysis(
    tuned_models: dict,
    preprocessor,
    meta: dict,
    X_val: pd.DataFrame,
    X_val_proc: np.ndarray,
    y_val: np.ndarray,
    thresholds: dict,
    base_preds: dict,
    base_aucs: dict,
) -> None:
    """Step 2: Missing data / feature dropout robustness (MCAR cell masking)."""
    X_val_raw_safe = X_val.copy()
    for c in X_val_raw_safe.select_dtypes(include=["string", "category"]).columns:
        X_val_raw_safe[c] = X_val_raw_safe[c].astype("object")

    drop_target_cols = [c for c in X_val_raw_safe.columns if c not in meta["binary_flag_cols"]]

    drop_rows = []
    for rate in MISSING_RATES:
        seeds_to_run = [42] if rate == 0.0 else NOISE_SEEDS
        per_model_runs = {name: [] for name in MODEL_NAMES}

        for seed in seeds_to_run:
            if rate == 0.0:
                X_drop_proc = X_val_proc
            else:
                rng = np.random.default_rng(seed)
                X_drop = X_val_raw_safe.copy()
                mask = rng.random((len(X_drop), len(drop_target_cols))) < rate
                X_drop[drop_target_cols] = X_drop[drop_target_cols].mask(mask, np.nan)
                X_drop_proc = preprocessor.transform(X_drop).astype(np.float32)

            for name in MODEL_NAMES:
                probs = predict_from_proc(tuned_models[name], X_drop_proc)
                auc = roc_auc_score(y_val, probs)
                pr = average_precision_score(y_val, probs)
                preds = (probs >= thresholds[name]).astype(np.int8)
                flip_pct = float(np.mean(preds != base_preds[name]) * 100.0)
                per_model_runs[name].append((auc, pr, flip_pct))

        for name in MODEL_NAMES:
            arr = np.array(per_model_runs[name])
            mean_auc, mean_pr, mean_flip = arr.mean(axis=0)
            std_auc = arr[:, 0].std()
            drop_rows.append({
                "model": name,
                "missing_rate": rate,
                "roc_auc_mean": round(float(mean_auc), 4),
                "roc_auc_std": round(float(std_auc), 4),
                "auc_drop": round(float(base_aucs[name] - mean_auc), 4),
                "pr_auc_mean": round(float(mean_pr), 4),
                "flip_rate_pct": round(float(mean_flip), 2),
            })

    dropout_df = pd.DataFrame(drop_rows)
    dropout_df.to_csv(ROB_RES_DIR / "step2_missing_dropout.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name in MODEL_NAMES:
        sub = dropout_df[dropout_df["model"] == name]
        x_pct = sub["missing_rate"] * 100
        axes[0].plot(x_pct, sub["roc_auc_mean"], marker="o", linewidth=2, label=name)
        axes[1].plot(x_pct, sub["flip_rate_pct"], marker="o", linewidth=2, label=name)

    axes[0].set_title("ROC-AUC Degradation Under Random Missing Data", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Randomly Masked Cells (%)")
    axes[0].set_ylabel("Validation ROC-AUC")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9)

    axes[1].set_title("Borrower Decision Flip Rate Under Missing Data", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Randomly Masked Cells (%)")
    axes[1].set_ylabel("Predictions Flipped (%)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(ROB_PLOT_DIR / "step2_missing_dropout.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_feature_perturbation_analysis(
    tuned_models: dict,
    preprocessor,
    X_val: pd.DataFrame,
    X_val_proc: np.ndarray,
    thresholds: dict,
    base_probs: dict,
    base_preds: dict,
) -> None:
    """Step 3: Feature perturbation sensitivity on key real-world underwriting levers."""
    pert_rows = []
    for cfg in PERTURBATIONS:
        feat = cfg["feature"]
        for delta in cfg["deltas"]:
            if delta == 0:
                X_pert_proc = X_val_proc
            else:
                X_pert = apply_perturbation(X_val, cfg, delta)
                X_pert_proc = preprocessor.transform(X_pert).astype(np.float32)

            for name in MODEL_NAMES:
                probs = predict_from_proc(tuned_models[name], X_pert_proc)
                diff_pp = (probs - base_probs[name]) * 100.0
                preds = (probs >= thresholds[name]).astype(np.int8)
                flip_pct = float(np.mean(preds != base_preds[name]) * 100.0)

                pert_rows.append({
                    "feature": feat,
                    "delta": delta,
                    "model": name,
                    "mean_shift_pp": round(float(np.mean(diff_pp)), 3),
                    "mean_abs_shift_pp": round(float(np.mean(np.abs(diff_pp))), 3),
                    "flip_rate_pct": round(flip_pct, 2),
                })

    pert_df = pd.DataFrame(pert_rows)
    pert_df.to_csv(ROB_RES_DIR / "step3_feature_perturbation.csv", index=False)

    shock_records = []
    for cfg in PERTURBATIONS:
        sub = pert_df[
            (pert_df["feature"] == cfg["feature"]) & (pert_df["delta"] == cfg["worst_shock"])
        ]
        for _, r in sub.iterrows():
            shock_records.append({
                "model": r["model"],
                "shock": cfg["shock_label"],
                "mean_shift_pp": r["mean_shift_pp"],
                "flip_rate_pct": r["flip_rate_pct"],
            })
    shock_df = pd.DataFrame(shock_records)
    shock_order = [cfg["shock_label"] for cfg in PERTURBATIONS]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, cfg in zip(axes.ravel(), PERTURBATIONS):
        sub_feat = pert_df[pert_df["feature"] == cfg["feature"]]
        for name in MODEL_NAMES:
            s = sub_feat[sub_feat["model"] == name]
            ax.plot(s["delta"], s["mean_shift_pp"], marker="o", linewidth=2, label=name)
        ax.axhline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.axvline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.6)
        ax.set_title(f"Sensitivity to {cfg['label']}", fontsize=11, fontweight="bold")
        ax.set_xlabel(f"Perturbation ({cfg['unit']})")
        ax.set_ylabel("Mean Δ P(Default) (pct pts)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(ROB_PLOT_DIR / "step3_perturbation_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    flip_piv = shock_df.pivot(index="shock", columns="model", values="flip_rate_pct").loc[
        shock_order, MODEL_NAMES
    ]
    ax = flip_piv.plot(kind="bar", figsize=(11, 5), width=0.78)
    ax.set_title(
        "Borrower Decision Flip Rate Under Adverse Underwriting Shocks",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Adverse Shock Scenario")
    ax.set_ylabel("Decisions Flipped (%)")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(title="Model", fontsize=9)

    fig_flip = ax.get_figure()
    plt.tight_layout()
    fig_flip.savefig(ROB_PLOT_DIR / "step3_perturbation_flips.png", dpi=200, bbox_inches="tight")
    plt.close(fig_flip)


def run_data_reduction_analysis(
    tuned_models: dict,
    pca_k: int,
    X_tr_proc: np.ndarray,
    y_train: np.ndarray,
    X_val_proc: np.ndarray,
    y_val: np.ndarray,
) -> None:
    """Step 4: Data reduction and sample efficiency learning curves."""
    lc_rows = []
    all_idx = np.arange(len(y_train))

    for frac in FRACTIONS:
        if frac < 1.0:
            sub_idx, _ = train_test_split(
                all_idx, train_size=frac, stratify=y_train, random_state=42
            )
        else:
            sub_idx = all_idx

        X_sub = X_tr_proc[sub_idx]
        y_sub = y_train[sub_idx]
        n_rows = len(sub_idx)

        for name in FAST_MODELS:
            tr_auc, va_auc, va_pr, fit_s = fit_and_score_fast(
                tuned_models, pca_k, name, X_sub, y_sub, X_val_proc, y_val, seed=42
            )
            gap = tr_auc - va_auc
            lc_rows.append({
                "model": name,
                "train_frac": frac,
                "train_rows": n_rows,
                "train_roc_auc": round(float(tr_auc), 4),
                "val_roc_auc": round(float(va_auc), 4),
                "overfit_gap": round(float(gap), 4),
                "val_pr_auc": round(float(va_pr), 4),
                "fit_time_s": round(float(fit_s), 2),
            })

    lc_df = pd.DataFrame(lc_rows)
    lc_df.to_csv(ROB_RES_DIR / "step4_data_reduction.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name in FAST_MODELS:
        sub = lc_df[lc_df["model"] == name]
        x_k = sub["train_rows"] / 1000.0
        axes[0].plot(x_k, sub["val_roc_auc"], marker="o", linewidth=2, label=name)
        axes[1].plot(x_k, sub["overfit_gap"], marker="o", linewidth=2, label=name)

    axes[0].set_title("Learning Curve: Val ROC-AUC vs. Training Size", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Training Rows (thousands)")
    axes[0].set_ylabel("Validation ROC-AUC")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=9)

    axes[1].set_title("Overfitting Behavior vs. Training Size", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Training Rows (thousands)")
    axes[1].set_ylabel("Overfit Gap (Train AUC − Val AUC)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    fig.savefig(ROB_PLOT_DIR / "step4_data_reduction.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_temporal_drift_analysis(
    tuned_models: dict,
    preprocessor,
    pca_k: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    y_val: np.ndarray,
    base_probs: dict,
) -> None:
    """Step 5: Out-of-time temporal distribution shift (Train 2015 -> Test 2016)."""
    dev_df = pd.concat([train_df, val_df], ignore_index=True)
    dev_years = dev_df["issue_year"].astype(int)

    tr_2015 = dev_df[dev_years == 2015].reset_index(drop=True)
    te_2016 = dev_df[dev_years == 2016].reset_index(drop=True)

    X_2015 = tr_2015.drop(columns=DROP_COLS)
    y_2015 = tr_2015["target"].to_numpy(dtype=np.int8)
    X_2016 = te_2016.drop(columns=DROP_COLS)
    y_2016 = te_2016["target"].to_numpy(dtype=np.int8)

    rate_2015_pct = float(y_2015.mean() * 100.0)
    rate_2016_pct = float(y_2016.mean() * 100.0)

    prep_2015 = clone(patch_missing_init_params(copy.deepcopy(preprocessor)))
    X_2015_proc = prep_2015.fit_transform(X_2015).astype(np.float32)
    X_2016_proc = prep_2015.transform(X_2016).astype(np.float32)

    idx_fit, idx_es = train_test_split(
        np.arange(len(y_2015)), test_size=0.15, stratify=y_2015, random_state=42
    )

    val_years = val_df["issue_year"].astype(int).to_numpy()
    val_2015_mask = val_years == 2015
    val_2016_mask = val_years == 2016

    drift_rows = []
    for name in FAST_MODELS:
        t0 = time.perf_counter()

        mix_p_2015 = base_probs[name][val_2015_mask]
        mix_p_2016 = base_probs[name][val_2016_mask]
        mix_auc_2015 = roc_auc_score(y_val[val_2015_mask], mix_p_2015)
        mix_auc_2016 = roc_auc_score(y_val[val_2016_mask], mix_p_2016)
        mix_brier_2016 = brier_score_loss(y_val[val_2016_mask], mix_p_2016)

        clf = fresh_model(tuned_models, name, seed=42)
        if name == "pca_xgboost":
            pca_2015 = PCA(n_components=pca_k, random_state=42)
            X_fit_in = pca_2015.fit_transform(X_2015_proc[idx_fit]).astype(np.float32)
            X_es_in = pca_2015.transform(X_2015_proc[idx_es]).astype(np.float32)
            X_16_in = pca_2015.transform(X_2016_proc).astype(np.float32)
            clf.fit(X_fit_in, y_2015[idx_fit], eval_set=[(X_es_in, y_2015[idx_es])], verbose=False)
        elif name == "xgboost":
            X_16_in = X_2016_proc
            clf.fit(
                X_2015_proc[idx_fit],
                y_2015[idx_fit],
                eval_set=[(X_2015_proc[idx_es], y_2015[idx_es])],
                verbose=False,
            )
        else:
            X_16_in = X_2016_proc
            clf.fit(X_2015_proc, y_2015)

        fit_s = time.perf_counter() - t0
        oot_p_2016 = clf.predict_proba(X_16_in)[:, 1]

        oot_auc_2016 = roc_auc_score(y_2016, oot_p_2016)
        oot_pr_2016 = average_precision_score(y_2016, oot_p_2016)
        oot_brier_2016 = brier_score_loss(y_2016, oot_p_2016)
        oot_ll_2016 = log_loss(y_2016, oot_p_2016)
        oot_mean_prob_pct = float(oot_p_2016.mean() * 100.0)

        drift_rows.append({
            "model": name,
            "mixed_val_2015_auc": round(float(mix_auc_2015), 4),
            "mixed_val_2016_auc": round(float(mix_auc_2016), 4),
            "oot_2015_to_2016_auc": round(float(oot_auc_2016), 4),
            "auc_drift_vs_mix16": round(float(oot_auc_2016 - mix_auc_2016), 4),
            "oot_2016_pr_auc": round(float(oot_pr_2016), 4),
            "mixed_2016_brier": round(float(mix_brier_2016), 4),
            "oot_2016_brier": round(float(oot_brier_2016), 4),
            "oot_2016_logloss": round(float(oot_ll_2016), 4),
            "oot_pred_rate_pct": round(oot_mean_prob_pct, 2),
            "actual_2016_rate_pct": round(rate_2016_pct, 2),
            "calib_gap_pp": round(oot_mean_prob_pct - rate_2016_pct, 2),
            "fit_time_s": round(float(fit_s), 2),
        })

    drift_df = pd.DataFrame(drift_rows)
    drift_df.to_csv(ROB_RES_DIR / "step5_temporal_drift.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    x = np.arange(len(FAST_MODELS))
    w = 0.25

    b1 = axes[0].bar(x - w, drift_df["mixed_val_2015_auc"], width=w, label="Mixed Model -> Val 2015")
    b2 = axes[0].bar(x, drift_df["mixed_val_2016_auc"], width=w, label="Mixed Model -> Val 2016")
    b3 = axes[0].bar(
        x + w, drift_df["oot_2015_to_2016_auc"], width=w, label="OOT (Train 2015 -> Test 2016)"
    )

    all_aucs = np.concatenate([
        drift_df["mixed_val_2015_auc"],
        drift_df["mixed_val_2016_auc"],
        drift_df["oot_2015_to_2016_auc"],
    ])
    axes[0].set_ylim(max(0.5, all_aucs.min() - 0.025), min(1.0, all_aucs.max() + 0.015))
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(FAST_MODELS, rotation=15)
    axes[0].set_title(
        "Temporal Drift: Mixed-Year vs. Out-of-Time ROC-AUC", fontsize=11.5, fontweight="bold"
    )
    axes[0].set_ylabel("ROC-AUC")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5, loc="lower right")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.0012,
                f"{h:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                rotation=90,
            )

    bars_cal = axes[1].bar(
        FAST_MODELS,
        drift_df["oot_pred_rate_pct"],
        width=0.5,
        color="#4C72B0",
        alpha=0.85,
        label="OOT Mean Predicted Risk (on 2016)",
    )
    axes[1].axhline(
        rate_2015_pct,
        color="#2CA02C",
        linestyle="--",
        linewidth=2,
        label=f"2015 Actual Default Rate ({rate_2015_pct:.2f}%)",
    )
    axes[1].axhline(
        rate_2016_pct,
        color="#D62728",
        linestyle="-",
        linewidth=2,
        label=f"2016 Actual Default Rate ({rate_2016_pct:.2f}%)",
    )

    for bar in bars_cal:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.25,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    axes[1].set_ylim(0, max(rate_2015_pct, rate_2016_pct, drift_df["oot_pred_rate_pct"].max()) + 4.5)
    axes[1].set_title(
        "Calibration Shift: 2015-Trained Predictions on 2016 Loans", fontsize=11.5, fontweight="bold"
    )
    axes[1].set_ylabel("Default Rate / Mean Predicted Prob (%)")
    axes[1].tick_params(axis="x", rotation=15)
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="lower right")

    plt.tight_layout()
    fig.savefig(ROB_PLOT_DIR / "step5_temporal_drift.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_stability_and_threshold_analysis(
    tuned_models: dict,
    pca_k: int,
    X_tr_proc: np.ndarray,
    y_train: np.ndarray,
    X_val_proc: np.ndarray,
    y_val: np.ndarray,
    thresholds: dict,
    base_probs: dict,
) -> None:
    """Step 6: Multi-seed training stability and decision threshold sensitivity."""
    seed_rows = []
    for seed in STAB_SEEDS:
        for name in FAST_MODELS:
            tr_auc, va_auc, va_pr, fit_s = fit_and_score_fast(
                tuned_models, pca_k, name, X_tr_proc, y_train, X_val_proc, y_val, seed=seed
            )
            seed_rows.append({
                "model": name,
                "seed": seed,
                "train_roc_auc": round(float(tr_auc), 5),
                "val_roc_auc": round(float(va_auc), 5),
                "val_pr_auc": round(float(va_pr), 5),
                "fit_time_s": round(float(fit_s), 2),
            })

    seed_raw_df = pd.DataFrame(seed_rows)
    seed_raw_df.to_csv(ROB_RES_DIR / "step6_multiseed_runs.csv", index=False)

    seed_summary = (
        seed_raw_df.groupby("model")
        .agg(
            auc_mean=("val_roc_auc", "mean"),
            auc_std=("val_roc_auc", "std"),
            auc_min=("val_roc_auc", "min"),
            auc_max=("val_roc_auc", "max"),
            pr_mean=("val_pr_auc", "mean"),
            pr_std=("val_pr_auc", "std"),
        )
        .loc[FAST_MODELS]
    )
    seed_summary["auc_range"] = seed_summary["auc_max"] - seed_summary["auc_min"]
    seed_summary = seed_summary.round(5)
    seed_summary.to_csv(ROB_RES_DIR / "step6_multiseed_summary.csv")

    thresh_rows = []
    for name in MODEL_NAMES:
        probs = base_probs[name]
        for tau in THRESH_GRID:
            preds = (probs >= tau).astype(np.int8)
            thresh_rows.append({
                "model": name,
                "threshold": float(tau),
                "precision": round(float(precision_score(y_val, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_val, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_val, preds, zero_division=0)), 4),
                "reject_rate_pct": round(float(preds.mean() * 100.0), 2),
            })

    thresh_df = pd.DataFrame(thresh_rows)
    thresh_df.to_csv(ROB_RES_DIR / "step6_threshold_sensitivity.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))

    x_pos = np.arange(len(FAST_MODELS))
    means = seed_summary["auc_mean"].to_numpy()
    stds = seed_summary["auc_std"].to_numpy()

    axes[0].errorbar(
        x_pos,
        means,
        yerr=stds,
        fmt="o",
        capsize=6,
        markersize=8,
        linewidth=2,
        color="#1f77b4",
        label="Mean ± 1 SD (5 seeds)",
    )
    for i, name in enumerate(FAST_MODELS):
        vals = seed_raw_df.loc[seed_raw_df["model"] == name, "val_roc_auc"].to_numpy()
        jitter = np.linspace(-0.08, 0.08, len(vals))
        axes[0].scatter(
            np.full_like(vals, i) + jitter, vals, color="#ff7f0e", s=28, alpha=0.85, zorder=4
        )
        axes[0].text(
            i,
            means[i] + max(stds[i], 0.0005) + 0.0012,
            f"{means[i]:.4f}\n(±{stds[i]:.4f})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(FAST_MODELS, rotation=15)
    axes[0].set_ylim(means.min() - 0.008, means.max() + 0.008)
    axes[0].set_title("5-Seed Training Stability (Val ROC-AUC)", fontsize=11.5, fontweight="bold")
    axes[0].set_ylabel("Validation ROC-AUC")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8.5, loc="lower left")

    for name in MODEL_NAMES:
        sub = thresh_df[thresh_df["model"] == name]
        (line,) = axes[1].plot(sub["threshold"], sub["f1"], linewidth=2, label=name)
        best_t = thresholds[name]
        best_f1 = float(f1_score(y_val, (base_probs[name] >= best_t).astype(np.int8), zero_division=0))
        axes[1].scatter([best_t], [best_f1], color=line.get_color(), s=45, zorder=5)

    axes[1].axvline(
        0.50, color="gray", linestyle="--", linewidth=1.2, alpha=0.7, label="Default cutoff (0.50)"
    )
    axes[1].set_title(
        "Decision Threshold Sensitivity (F1-Score Across Cutoffs)", fontsize=11.5, fontweight="bold"
    )
    axes[1].set_xlabel("Default Probability Threshold (τ)")
    axes[1].set_ylabel("Validation F1-Score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    fig.savefig(ROB_PLOT_DIR / "step6_stability_and_threshold.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ROB_RES_DIR.mkdir(parents=True, exist_ok=True)
    ROB_PLOT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(ROOT / "processed" / "train.parquet")
    val_df = pd.read_parquet(ROOT / "processed" / "val.parquet")

    X_train = train_df.drop(columns=DROP_COLS)
    y_train = train_df["target"].to_numpy(dtype=np.int8)
    X_val = val_df.drop(columns=DROP_COLS)
    y_val = val_df["target"].to_numpy(dtype=np.int8)

    meta = joblib.load(ROOT / "artifacts" / "feature_metadata.joblib")
    preprocessor = joblib.load(ROOT / "artifacts" / "preprocessor.joblib")
    leaderboard = pd.read_csv(ROOT / "results" / "tuned_val_leaderboard.csv").set_index("model")

    tuned_models = load_and_verify_models(X_val, y_val, leaderboard)

    X_val_proc = preprocessor.transform(X_val).astype(np.float32)
    X_tr_proc = preprocessor.transform(X_train).astype(np.float32)

    feat_names = preprocessor.get_feature_names_out().tolist()
    cont_cols = meta["skewed_num_cols"] + meta["regular_num_cols"]
    cont_idx = [feat_names.index(c) for c in cont_cols]

    thresholds = {name: float(leaderboard.loc[name, "best_thresh"]) for name in MODEL_NAMES}
    base_probs = {}
    base_preds = {}
    base_aucs = {}
    for name in MODEL_NAMES:
        p = predict_from_proc(tuned_models[name], X_val_proc)
        base_probs[name] = p
        base_preds[name] = (p >= thresholds[name]).astype(np.int8)
        base_aucs[name] = roc_auc_score(y_val, p)

    pca_k = int(tuned_models["pca_xgboost"].named_steps["pca"].n_components_)

    run_gaussian_noise_analysis(
        tuned_models, X_val_proc, y_val, cont_idx, thresholds, base_preds, base_aucs
    )
    run_missing_dropout_analysis(
        tuned_models, preprocessor, meta, X_val, X_val_proc, y_val, thresholds, base_preds, base_aucs
    )
    run_feature_perturbation_analysis(
        tuned_models, preprocessor, X_val, X_val_proc, thresholds, base_probs, base_preds
    )
    run_data_reduction_analysis(tuned_models, pca_k, X_tr_proc, y_train, X_val_proc, y_val)
    run_temporal_drift_analysis(
        tuned_models, preprocessor, pca_k, train_df, val_df, y_val, base_probs
    )
    run_stability_and_threshold_analysis(
        tuned_models, pca_k, X_tr_proc, y_train, X_val_proc, y_val, thresholds, base_probs
    )


if __name__ == "__main__":
    main()
