"""
Option C: Model Efficiency Analysis
-----------------------------------
WHAT THIS ANALYSIS DOES:
  Systematically evaluates computational cost, structural complexity, and the
  predictive performance vs. efficiency trade-off across all 6 tuned models
  (decision_tree, random_forest, adaboost, gradient_boosting, xgboost, pca_xgboost)
  on the frozen LendingClub splits:
    1. Model Size & Structural Complexity:
       - Compressed (.joblib) & uncompressed disk size (MB)
       - Input dimensions (147 vs 49 PCA), tree count, total nodes, leaves, tree depth
    2. Controlled Computational Cost (same hardware):
       - Fresh local training time on 100% of X_train (140,000 rows)
       - Batch inference latency (ms / 1,000 loans) & throughput (loans/sec) on sealed X_test
       - Single-loan end-to-end Pipeline latency (ms/loan, simulating Streamlit UI)
       - Peak memory allocation during batch inference (MB via tracemalloc)
    3. Performance vs. Efficiency Trade-Off & Pareto Frontier:
       - Sealed Test ROC-AUC & PR-AUC vs. fit time, inference latency, and model size
       - Identifies Pareto-optimal models (no other model is both faster/smaller AND more accurate)
    4. Data Scaling Efficiency Curves:
       - Training time & Val ROC-AUC across 10%, 25%, 50%, and 100% of X_train
    5. Dimensionality Reduction (PCA) & Tuning Efficiency Impact:
       - Compares Raw vs. PCA counterparts and Baseline vs. Tuned efficiency shifts

HOW TO RUN (from the ML-PROJECT repository root):
    python3 src/modelEfficiency_annalysis.py

WHERE OUTPUTS ARE STORED:
    - results/efficiency_analysis/efficiency_results/
        ├── efficiency_master_summary.csv
        ├── efficiency_scaling_curve.csv
        └── efficiency_pca_and_tuning_comparison.csv
    - results/efficiency_analysis/efficiency_plots/
        ├── 01_efficiency_overview_bars.png
        ├── 02_pareto_tradeoff_analysis.png
        ├── 03_complexity_vs_efficiency.png
        ├── 04_data_scaling_curves.png
        └── 05_pca_and_baseline_vs_tuned_efficiency.png
"""

import gc
import os
import sys
import tempfile
import time
import tracemalloc
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"  # Existing benchmark/tuning CSVs live here

EFF_BASE_DIR = RESULTS_DIR / "efficiency_analysis"
EFF_RESULTS_DIR = EFF_BASE_DIR / "efficiency_results"
PLOTS_DIR = EFF_BASE_DIR / "efficiency_plots"

EFF_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

DROP_COLS = ["target", "issue_year"]
RANDOM_STATE = 42

MODEL_ORDER = [
    "decision_tree",
    "random_forest",
    "adaboost",
    "gradient_boosting",
    "xgboost",
    "pca_xgboost",
]

MODEL_LABELS = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "adaboost": "AdaBoost",
    "gradient_boosting": "Gradient Boosting",
    "xgboost": "XGBoost",
    "pca_xgboost": "PCA + XGBoost",
}

MODEL_COLORS = {
    "decision_tree": "#4e79a7",
    "random_forest": "#f28e2b",
    "adaboost": "#e15759",
    "gradient_boosting": "#76b7b2",
    "xgboost": "#59a14f",
    "pca_xgboost": "#b07aa1",
}


# ======================================================================
# 1. DATA & MODEL LOADING HELPERS
# ======================================================================
def load_splits_and_preprocessor():
    """Load frozen train/val/test parquets and fitted preprocessor."""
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

    t0 = time.perf_counter()
    X_tr_proc = preprocessor.transform(X_train).astype(np.float32)
    X_va_proc = preprocessor.transform(X_val).astype(np.float32)
    X_te_proc = preprocessor.transform(X_test).astype(np.float32)
    prep_time = time.perf_counter() - t0
    print(f"Transformed splits to float32 {X_tr_proc.shape} in {prep_time:.2f}s")

    return (
        X_train, y_train, X_val, y_val, X_test, y_test,
        X_tr_proc, X_va_proc, X_te_proc, preprocessor,
    )


def load_tuned_pipelines(preprocessor, X_tr_proc, y_train, X_va_proc, y_val):
    """Load all 6 tuned Pipelines; safely refit XGBoost models if binary version mismatches."""
    pipelines = {}
    xgb_fallback_params = {
        "max_depth": 5,
        "learning_rate": 0.03,
        "min_child_weight": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
    }

    for name in MODEL_ORDER:
        path = MODELS_DIR / f"tuned_{name}.joblib"
        try:
            pipelines[name] = joblib.load(path)
            print(f"Loaded {path.name}")
        except Exception as exc:
            if name not in ("xgboost", "pca_xgboost"):
                raise RuntimeError(f"Could not load {path}: {exc}") from exc

            print(f"Refitting tuned_{name} in-memory ({type(exc).__name__})...")
            if name == "xgboost":
                clf = XGBClassifier(
                    **xgb_fallback_params,
                    n_estimators=1500,
                    tree_method="hist",
                    eval_metric="auc",
                    early_stopping_rounds=40,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                )
                clf.fit(X_tr_proc, y_train, eval_set=[(X_va_proc, y_val)], verbose=False)
                pipe = Pipeline([("prep", preprocessor), ("model", clf)])
            else:
                pca = PCA(n_components=49, random_state=RANDOM_STATE)
                X_tr_pca = pca.fit_transform(X_tr_proc).astype(np.float32)
                X_va_pca = pca.transform(X_va_proc).astype(np.float32)
                clf = XGBClassifier(
                    **xgb_fallback_params,
                    n_estimators=1500,
                    tree_method="hist",
                    eval_metric="auc",
                    early_stopping_rounds=40,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                )
                clf.fit(X_tr_pca, y_train, eval_set=[(X_va_pca, y_val)], verbose=False)
                pipe = Pipeline([("prep", preprocessor), ("pca", pca), ("model", clf)])

            joblib.dump(pipe, path, compress=3)
            pipelines[name] = pipe
            print(f"  Saved refreshed {path.name}")

    return pipelines


# ======================================================================
# 2. COMPLEXITY, SIZE & LATENCY MEASUREMENT
# ======================================================================
def extract_model_complexity(name, pipe, n_proc_features):
    """Extract tree count, node/leaf counts, tree depth, and active input dimension."""
    clf = pipe.named_steps["model"]
    has_pca = "pca" in pipe.named_steps
    input_dim = int(pipe.named_steps["pca"].n_components_) if has_pca else int(n_proc_features)

    if name == "decision_tree":
        n_trees = 1
        total_nodes = int(clf.tree_.node_count)
        total_leaves = int(clf.get_n_leaves())
        avg_depth = float(clf.get_depth())
        max_depth = int(clf.get_depth())

    elif name in ("random_forest", "adaboost"):
        trees = clf.estimators_
        n_trees = len(trees)
        total_nodes = int(sum(t.tree_.node_count for t in trees))
        total_leaves = int(sum(t.get_n_leaves() for t in trees))
        depths = [t.get_depth() for t in trees]
        avg_depth = float(np.mean(depths))
        max_depth = int(np.max(depths))

    elif name == "gradient_boosting":
        trees = clf.estimators_.ravel()
        n_trees = len(trees)
        total_nodes = int(sum(t.tree_.node_count for t in trees))
        total_leaves = int(sum(t.get_n_leaves() for t in trees))
        depths = [t.get_depth() for t in trees]
        avg_depth = float(np.mean(depths))
        max_depth = int(np.max(depths))

    elif name in ("xgboost", "pca_xgboost"):
        trees_df = clf.get_booster().trees_to_dataframe()
        n_trees = int(trees_df["Tree"].nunique())
        total_nodes = int(len(trees_df))
        total_leaves = int((trees_df["Feature"] == "Leaf").sum())

        # Compute exact depth per XGBoost tree from parent -> child links
        depths = []
        for _, grp in trees_df.groupby("Tree"):
            children = {}
            for row in grp.itertuples(index=False):
                if row.Feature != "Leaf":
                    children[row.ID] = (row.Yes, row.No)
            root_id = grp["ID"].iloc[0]
            stack = [(root_id, 0)]
            tree_max_d = 0
            while stack:
                node_id, d = stack.pop()
                if d > tree_max_d:
                    tree_max_d = d
                if node_id in children:
                    left_id, right_id = children[node_id]
                    stack.append((left_id, d + 1))
                    stack.append((right_id, d + 1))
            depths.append(tree_max_d)

        avg_depth = float(np.mean(depths)) if depths else float(clf.max_depth or 0)
        max_depth = int(np.max(depths)) if depths else int(clf.max_depth or 0)

    else:
        n_trees = total_nodes = total_leaves = max_depth = 0
        avg_depth = 0.0

    return {
        "input_features": input_dim,
        "n_trees": n_trees,
        "total_nodes": total_nodes,
        "total_leaves": total_leaves,
        "avg_nodes_per_tree": round(total_nodes / max(n_trees, 1), 1),
        "avg_depth": round(avg_depth, 2),
        "max_depth": max_depth,
    }


def measure_disk_sizes(name, pipe):
    """Measure compressed (on-disk) and uncompressed (raw pickle) size in MB."""
    saved_path = MODELS_DIR / f"tuned_{name}.joblib"
    comp_mb = saved_path.stat().st_size / (1024 ** 2)

    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        joblib.dump(pipe, tmp_path, compress=0)
        raw_mb = os.path.getsize(tmp_path) / (1024 ** 2)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    return round(comp_mb, 3), round(raw_mb, 3)


def benchmark_inference(pipe, X_test_raw, X_te_proc, n_batch_repeats=5, n_single_repeats=25):
    """
    Measure:
      1. Model-only batch latency (ms / 1k loans) & throughput (loans/sec) on 30k rows
      2. End-to-end Pipeline batch latency (ms / 1k loans) on raw DataFrame
      3. Single-loan real-time UI latency (ms / loan) on 1-row raw DataFrame
      4. Peak Python memory allocation (MB) during batch prediction
    """
    clf = pipe.named_steps["model"]
    has_pca = "pca" in pipe.named_steps
    X_model_in = pipe.named_steps["pca"].transform(X_te_proc).astype(np.float32) if has_pca else X_te_proc
    n_rows = len(X_test_raw)

    # Warm-up (eliminates first-call threadpool/cache cold-start jitter)
    _ = clf.predict_proba(X_model_in[:200])
    _ = pipe.predict_proba(X_test_raw.iloc[:5])

    # 1. Model-only batch timing (includes PCA transform if PCA model)
    model_times = []
    for _ in range(n_batch_repeats):
        t0 = time.perf_counter()
        if has_pca:
            X_tmp = pipe.named_steps["pca"].transform(X_te_proc).astype(np.float32)
            probs = clf.predict_proba(X_tmp)[:, 1]
        else:
            probs = clf.predict_proba(X_te_proc)[:, 1]
        model_times.append(time.perf_counter() - t0)
    median_model_s = float(np.median(model_times))
    model_ms_per_1k = (median_model_s / n_rows) * 1e6
    throughput_loans_per_s = n_rows / median_model_s

    # 2. End-to-end Pipeline batch timing (raw DataFrame -> probabilities)
    e2e_times = []
    for _ in range(3):
        t0 = time.perf_counter()
        _ = pipe.predict_proba(X_test_raw)[:, 1]
        e2e_times.append(time.perf_counter() - t0)
    e2e_ms_per_1k = (float(np.median(e2e_times)) / n_rows) * 1e6

    # 3. Single-loan real-time latency (simulating Streamlit UI form submit)
    single_row_df = X_test_raw.iloc[[0]]
    single_times = []
    for _ in range(n_single_repeats):
        t0 = time.perf_counter()
        _ = pipe.predict_proba(single_row_df)[:, 1]
        single_times.append((time.perf_counter() - t0) * 1000.0)
    ui_single_ms = float(np.median(single_times))

    # 4. Peak RAM overhead during batch inference
    gc.collect()
    tracemalloc.start()
    if has_pca:
        _ = clf.predict_proba(pipe.named_steps["pca"].transform(X_te_proc).astype(np.float32))[:, 1]
    else:
        _ = clf.predict_proba(X_te_proc)[:, 1]
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_infer_mb = peak_bytes / (1024 ** 2)

    return probs, {
        "model_ms_per_1k": round(model_ms_per_1k, 2),
        "e2e_ms_per_1k": round(e2e_ms_per_1k, 2),
        "ui_single_ms": round(ui_single_ms, 2),
        "throughput_loans_s": int(round(throughput_loans_per_s)),
        "peak_infer_ram_mb": round(peak_infer_mb, 2),
    }


def clone_fixed_budget_estimator(name, fitted_clf):
    """
    Clone a fitted tuned estimator using its exact converged tree count so
    scaling experiments measure true computational scaling cleanly without
    early-stopping variance across sample sizes.
    """
    est = clone(fitted_clf)
    if name == "gradient_boosting":
        used_trees = int(getattr(fitted_clf, "n_estimators_", fitted_clf.n_estimators))
        est.set_params(n_estimators=used_trees, n_iter_no_change=None)
    elif name in ("xgboost", "pca_xgboost"):
        best_iter = getattr(fitted_clf, "best_iteration", None)
        n_trees = int(best_iter + 1) if best_iter is not None else int(fitted_clf.n_estimators)
        est.set_params(n_estimators=n_trees, early_stopping_rounds=None)
    return est


# ======================================================================
# 3. DATA SCALING EFFICIENCY EXPERIMENT (10%, 25%, 50%, 100% OF X_TRAIN)
# ======================================================================
def run_data_scaling_experiment(pipelines, X_tr_proc, y_train, X_va_proc, y_val):
    """
    Refit every winning model configuration across 4 training data sizes on
    this exact machine. Returns:
      - scaling_df: full table of fit_time_s, peak_train_ram_mb, val_roc_auc
      - full_train_stats: dict of same-hardware 100% training times + peak train RAM
    """
    fractions = [0.10, 0.25, 0.50, 1.00]
    rows = []
    full_train_stats = {}

    print("\n================ DATA SCALING EFFICIENCY SWEEP ================")
    for frac in fractions:
        if frac < 1.0:
            sss = StratifiedShuffleSplit(n_splits=1, train_size=frac, random_state=RANDOM_STATE)
            sub_idx, _ = next(sss.split(X_tr_proc, y_train))
            X_sub = X_tr_proc[sub_idx]
            y_sub = y_train[sub_idx]
        else:
            X_sub = X_tr_proc
            y_sub = y_train

        n_samples = len(y_sub)
        print(f"\n--- Train Fraction: {int(frac * 100)}% (n={n_samples:,}) ---")

        for name in MODEL_ORDER:
            pipe = pipelines[name]
            est = clone_fixed_budget_estimator(name, pipe.named_steps["model"])
            has_pca = "pca" in pipe.named_steps

            gc.collect()
            tracemalloc.start()
            t0 = time.perf_counter()

            if has_pca:
                k = int(pipe.named_steps["pca"].n_components_)
                pca_local = PCA(n_components=k, random_state=RANDOM_STATE)
                X_sub_in = pca_local.fit_transform(X_sub).astype(np.float32)
                pca_fit_s = time.perf_counter() - t0
                est.fit(X_sub_in, y_sub)
                total_fit_s = time.perf_counter() - t0
                X_va_in = pca_local.transform(X_va_proc).astype(np.float32)
            else:
                pca_fit_s = 0.0
                est.fit(X_sub, y_sub)
                total_fit_s = time.perf_counter() - t0
                X_va_in = X_va_proc

            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_train_mb = peak_bytes / (1024 ** 2)

            val_probs = est.predict_proba(X_va_in)[:, 1]
            val_auc = roc_auc_score(y_val, val_probs)
            val_pr = average_precision_score(y_val, val_probs)

            print(
                f"  {MODEL_LABELS[name]:18s} | Fit={total_fit_s:6.2f}s "
                f"| Val AUC={val_auc:.4f} | Peak RAM={peak_train_mb:6.1f} MB"
            )

            rows.append({
                "model": name,
                "label": MODEL_LABELS[name],
                "train_fraction": frac,
                "n_samples": n_samples,
                "fit_time_s": round(total_fit_s, 3),
                "pca_fit_time_s": round(pca_fit_s, 3),
                "peak_train_ram_mb": round(peak_train_mb, 2),
                "val_roc_auc": round(val_auc, 4),
                "val_pr_auc": round(val_pr, 4),
            })

            if frac == 1.0:
                full_train_stats[name] = {
                    "local_fit_time_s": round(total_fit_s, 2),
                    "pca_fit_time_s": round(pca_fit_s, 2),
                    "peak_train_ram_mb": round(peak_train_mb, 2),
                }

    scaling_df = pd.DataFrame(rows)
    scaling_df.to_csv(EFF_RESULTS_DIR / "efficiency_scaling_curve.csv", index=False)
    return scaling_df, full_train_stats


# ======================================================================
# 4. PARETO FRONTIER & PCA / BASELINE COMPARISON
# ======================================================================
def mark_pareto_frontier(df, cost_col, metric_col="test_roc_auc"):
    """Return boolean Series marking models on the Pareto frontier (min cost, max metric)."""
    order = df.sort_values([cost_col, metric_col], ascending=[True, False])
    pareto_idx = []
    best_metric = -np.inf
    for idx, row in order.iterrows():
        if row[metric_col] > best_metric + 1e-6:
            pareto_idx.append(idx)
            best_metric = row[metric_col]
    return df.index.isin(pareto_idx)


def build_pca_and_tuning_comparison(master_df):
    """Compare Baseline vs Tuned and Raw vs PCA efficiency using existing benchmark CSVs."""
    rows = []
    base_path = RESULTS_DIR / "baseline_benchmark.csv"
    if base_path.exists():
        base_df = pd.read_csv(base_path)
        for pair in [
            ("decision_tree_raw", "pca_decision_tree", "Baseline Decision Tree"),
            ("random_forest_raw", "pca_random_forest", "Baseline Random Forest"),
            ("xgboost_raw", "pca_xgboost", "Baseline XGBoost"),
        ]:
            raw_r = base_df[base_df["model"] == pair[0]]
            pca_r = base_df[base_df["model"] == pair[1]]
            if not raw_r.empty and not pca_r.empty:
                r0, r1 = raw_r.iloc[0], pca_r.iloc[0]
                rows.append({
                    "comparison": pair[2],
                    "raw_val_auc": r0["val_roc_auc"],
                    "pca_val_auc": r1["val_roc_auc"],
                    "auc_delta": round(r1["val_roc_auc"] - r0["val_roc_auc"], 4),
                    "raw_fit_s": r0["fit_time_s"],
                    "pca_fit_s": r1["fit_time_s"],
                    "speedup_x": round(r0["fit_time_s"] / max(r1["fit_time_s"], 1e-6), 2),
                    "raw_mb": r0["model_mb"],
                    "pca_mb": r1["model_mb"],
                })

    # Add tuned XGBoost vs tuned PCA+XGBoost
    t_xgb = master_df[master_df["model"] == "xgboost"].iloc[0]
    t_pxg = master_df[master_df["model"] == "pca_xgboost"].iloc[0]
    rows.append({
        "comparison": "Tuned XGBoost (Sealed Test)",
        "raw_val_auc": t_xgb["test_roc_auc"],
        "pca_val_auc": t_pxg["test_roc_auc"],
        "auc_delta": round(t_pxg["test_roc_auc"] - t_xgb["test_roc_auc"], 4),
        "raw_fit_s": t_xgb["local_fit_time_s"],
        "pca_fit_s": t_pxg["local_fit_time_s"],
        "speedup_x": round(t_xgb["local_fit_time_s"] / max(t_pxg["local_fit_time_s"], 1e-6), 2),
        "raw_mb": t_xgb["compressed_mb"],
        "pca_mb": t_pxg["compressed_mb"],
    })

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(EFF_RESULTS_DIR / "efficiency_pca_and_tuning_comparison.csv", index=False)
    return comp_df


# ======================================================================
# 5. VISUALIZATIONS (SAVED TO results/efficiency_analysis/efficiency_plots/)
# ======================================================================
def plot_efficiency_overview(master_df):
    """Plot 1: Training time, inference latency, and model size across all 6 tuned models."""
    df = master_df.sort_values("test_roc_auc", ascending=True)
    labels = [MODEL_LABELS[m] for m in df["model"]]
    colors = [MODEL_COLORS[m] for m in df["model"]]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

    # Panel A: Training Time
    bars0 = axes[0].barh(labels, df["local_fit_time_s"], color=colors)
    axes[0].set_title("Training Time on 140k Loans (s)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Seconds (lower is better)")
    axes[0].grid(axis="x", alpha=0.3)
    for b, val in zip(bars0, df["local_fit_time_s"]):
        axes[0].text(val + df["local_fit_time_s"].max() * 0.02, b.get_y() + b.get_height() / 2,
                     f"{val:.2f}s", va="center", fontsize=9)
    axes[0].set_xlim(0, df["local_fit_time_s"].max() * 1.22)

    # Panel B: Batch Inference Latency (ms / 1k loans)
    bars1 = axes[1].barh(labels, df["model_ms_per_1k"], color=colors)
    axes[1].set_title("Batch Inference Latency (ms / 1,000 Loans)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Milliseconds per 1k Loans (lower is better)")
    axes[1].grid(axis="x", alpha=0.3)
    for b, val in zip(bars1, df["model_ms_per_1k"]):
        axes[1].text(val + df["model_ms_per_1k"].max() * 0.02, b.get_y() + b.get_height() / 2,
                     f"{val:.1f} ms", va="center", fontsize=9)
    axes[1].set_xlim(0, df["model_ms_per_1k"].max() * 1.25)

    # Panel C: Model Size on Disk (Compressed vs Uncompressed)
    y_pos = np.arange(len(labels))
    h = 0.36
    axes[2].barh(y_pos + h / 2, df["compressed_mb"], height=h, color=colors, label="Compressed (.joblib)")
    axes[2].barh(y_pos - h / 2, df["uncompressed_mb"], height=h, color=colors, alpha=0.35, hatch="//", label="Uncompressed")
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(labels)
    axes[2].set_title("Model Artifact Size (MB)", fontsize=12, fontweight="bold")
    axes[2].set_xlabel("Megabytes (lower is better)")
    axes[2].grid(axis="x", alpha=0.3)
    axes[2].legend(fontsize=8, loc="lower right")
    for y_i, c_val, u_val in zip(y_pos, df["compressed_mb"], df["uncompressed_mb"]):
        axes[2].text(max(c_val, u_val) + df["uncompressed_mb"].max() * 0.02, y_i,
                     f"{c_val:.2f} / {u_val:.2f} MB", va="center", fontsize=8.5)
    axes[2].set_xlim(0, df["uncompressed_mb"].max() * 1.38)

    plt.suptitle("Computational Cost Comparison Across All Tuned Models", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(PLOTS_DIR / "01_efficiency_overview_bars.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved 01_efficiency_overview_bars.png")


def plot_pareto_tradeoffs(master_df):
    """Plot 2: Test ROC-AUC vs Training Time, Inference Latency, and Size with Pareto Frontier."""
    specs = [
        ("local_fit_time_s", "pareto_time", "Training Time (s, log scale)", "Performance vs. Training Cost"),
        ("model_ms_per_1k", "pareto_latency", "Batch Latency (ms / 1k loans, log scale)", "Performance vs. Inference Speed"),
        ("compressed_mb", "pareto_size", "Compressed Model Size (MB, log scale)", "Performance vs. Storage Footprint"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.8))
    for ax, (x_col, p_col, xlabel, title) in zip(axes, specs):
        for _, row in master_df.iterrows():
            m = row["model"]
            is_pareto = bool(row[p_col])
            ax.scatter(
                row[x_col],
                row["test_roc_auc"],
                s=190 if is_pareto else 110,
                color=MODEL_COLORS[m],
                edgecolors="black" if is_pareto else "gray",
                linewidths=1.8 if is_pareto else 0.8,
                zorder=4,
            )
            ax.annotate(
                MODEL_LABELS[m],
                (row[x_col], row["test_roc_auc"]),
                textcoords="offset points",
                xytext=(6, 6 if row["test_roc_auc"] < master_df["test_roc_auc"].max() else -12),
                fontsize=9,
                fontweight="bold" if is_pareto else "normal",
            )

        # Draw Pareto step line
        p_df = master_df[master_df[p_col]].sort_values(x_col)
        ax.plot(
            p_df[x_col], p_df["test_roc_auc"],
            linestyle="--", color="#222222", linewidth=1.6, zorder=3, label="Pareto Frontier"
        )
        ax.set_xscale("log")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Sealed Test ROC-AUC (higher is better)")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="lower right", fontsize=9)

    plt.suptitle("Performance vs. Efficiency Trade-Off & Pareto Frontiers (Top-Left = Ideal)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(PLOTS_DIR / "02_pareto_tradeoff_analysis.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved 02_pareto_tradeoff_analysis.png")


def plot_complexity_vs_efficiency(master_df):
    """Plot 3: Structural complexity (total tree nodes) vs disk size and single-loan UI latency."""
    df = master_df.sort_values("total_nodes", ascending=True)
    labels = [MODEL_LABELS[m] for m in df["model"]]
    colors = [MODEL_COLORS[m] for m in df["model"]]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Left: Total Tree Nodes (log scale) annotated with n_trees & avg_depth
    bars = axes[0].barh(labels, df["total_nodes"], color=colors)
    axes[0].set_xscale("log")
    axes[0].set_title("Structural Complexity: Total Decision Nodes (Log Scale)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Total Tree Nodes Across Ensemble")
    axes[0].grid(axis="x", which="both", alpha=0.25)
    for b, row in zip(bars, df.itertuples(index=False)):
        axes[0].text(
            row.total_nodes * 1.15,
            b.get_y() + b.get_height() / 2,
            f"{row.total_nodes:,} nodes ({row.n_trees} trees, d={row.avg_depth})",
            va="center",
            fontsize=8.5,
        )
    axes[0].set_xlim(1, df["total_nodes"].max() * 18)

    # Right: Single-loan real-time UI latency vs End-to-end batch throughput
    x = np.arange(len(labels))
    axes[1].bar(x, df["ui_single_ms"], color=colors, width=0.55)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].set_title("Real-Time Single-Loan UI Latency (End-to-End Pipeline)", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("Median Latency per Single Loan (ms)")
    axes[1].grid(axis="y", alpha=0.3)
    for i, val in enumerate(df["ui_single_ms"]):
        axes[1].text(i, val + df["ui_single_ms"].max() * 0.02, f"{val:.1f} ms", ha="center", fontsize=9)
    axes[1].set_ylim(0, df["ui_single_ms"].max() * 1.18)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "03_complexity_vs_efficiency.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved 03_complexity_vs_efficiency.png")


def plot_data_scaling_curves(scaling_df):
    """Plot 4: Training time scaling and Val ROC-AUC scaling across 10%-100% of X_train."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    for name in MODEL_ORDER:
        sub = scaling_df[scaling_df["model"] == name].sort_values("n_samples")
        axes[0].plot(
            sub["n_samples"] / 1000.0, sub["fit_time_s"],
            marker="o", linewidth=2.2, color=MODEL_COLORS[name], label=MODEL_LABELS[name]
        )
        axes[1].plot(
            sub["n_samples"] / 1000.0, sub["val_roc_auc"],
            marker="o", linewidth=2.2, color=MODEL_COLORS[name], label=MODEL_LABELS[name]
        )

    axes[0].set_title("Training Time Scaling vs. Dataset Size", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Training Set Size (Thousands of Borrowers)")
    axes[0].set_ylabel("Training Time (seconds)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=9)

    axes[1].set_title("Predictive Performance Scaling vs. Dataset Size", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Training Set Size (Thousands of Borrowers)")
    axes[1].set_ylabel("Validation ROC-AUC")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9, loc="lower right")

    plt.suptitle("Data Scaling Efficiency Analysis (14k -> 140k Training Borrowers)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(PLOTS_DIR / "04_data_scaling_curves.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved 04_data_scaling_curves.png")


def plot_pca_and_tuning_efficiency(comp_df, master_df):
    """Plot 5: PCA dimensionality trade-off (from tuning_log + raw vs PCA pairs)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # Left: Raw vs PCA training time comparison
    if not comp_df.empty:
        x = np.arange(len(comp_df))
        w = 0.35
        axes[0].bar(x - w / 2, comp_df["raw_fit_s"], width=w, label="Raw Features (147 dims)", color="#4e79a7")
        axes[0].bar(x + w / 2, comp_df["pca_fit_s"], width=w, label="PCA Features (95% var)", color="#b07aa1")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(comp_df["comparison"], rotation=18, ha="right")
        axes[0].set_title("Raw (147d) vs. PCA (95% Var): Fit Time & AUC Delta", fontsize=12, fontweight="bold")
        axes[0].set_ylabel("Training Time (seconds)")
        axes[0].grid(axis="y", alpha=0.3)
        axes[0].legend(fontsize=9)
        for i, row in comp_df.iterrows():
            top_y = max(row["raw_fit_s"], row["pca_fit_s"])
            axes[0].text(
                i, top_y + max(comp_df["raw_fit_s"].max(), comp_df["pca_fit_s"].max()) * 0.03,
                f"ΔAUC: {row['auc_delta']:+.4f}",
                ha="center", fontsize=8.5, fontweight="bold",
            )
        axes[0].set_ylim(0, max(comp_df["raw_fit_s"].max(), comp_df["pca_fit_s"].max()) * 1.18)

    # Right: PCA k-component sweep from tuning_log.csv (fit_time vs Val ROC-AUC)
    tuning_path = RESULTS_DIR / "tuning_log.csv"
    if tuning_path.exists():
        tlog = pd.read_csv(tuning_path)
        pca_log = tlog[tlog["model"] == "pca_xgboost"].copy()
        pca_log["k"] = pca_log["params"].str.extract(r"n_components=(\d+)").astype(float)
        pca_log = pca_log.dropna(subset=["k"]).drop_duplicates(subset=["k"], keep="first").sort_values("k")

        if not pca_log.empty:
            ax2 = axes[1].twinx()
            l1 = axes[1].plot(pca_log["k"], pca_log["val_roc_auc"], marker="o", color="#59a14f",
                              linewidth=2.2, label="Val ROC-AUC")
            l2 = ax2.plot(pca_log["k"], pca_log["fit_time_s"], marker="s", linestyle="--", color="#e15759",
                          linewidth=2.0, label="Fit Time (s)")
            axes[1].set_title("PCA Dimensionality Sweep (XGBoost): k vs. AUC & Cost", fontsize=12, fontweight="bold")
            axes[1].set_xlabel("Number of Principal Components (k)")
            axes[1].set_ylabel("Validation ROC-AUC", color="#59a14f")
            ax2.set_ylabel("Training Time (seconds)", color="#e15759")
            axes[1].grid(alpha=0.3)
            lines = l1 + l2
            axes[1].legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=9)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "05_pca_and_baseline_vs_tuned_efficiency.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("Saved 05_pca_and_baseline_vs_tuned_efficiency.png")


# ======================================================================
# 6. MAIN EXECUTION
# ======================================================================
def main():
    print("=================================================================")
    print("  OPTION C: MODEL EFFICIENCY ANALYSIS (LENDINGCLUB BENCHMARK)")
    print("=================================================================")

    (
        X_train, y_train, X_val, y_val, X_test, y_test,
        X_tr_proc, X_va_proc, X_te_proc, preprocessor,
    ) = load_splits_and_preprocessor()

    pipelines = load_tuned_pipelines(preprocessor, X_tr_proc, y_train, X_va_proc, y_val)

    # 1. Run same-hardware data scaling sweep (also captures exact 100% fit time + peak RAM)
    scaling_df, full_train_stats = run_data_scaling_experiment(
        pipelines, X_tr_proc, y_train, X_va_proc, y_val
    )

    # 2. Measure complexity, disk size, inference latency, peak RAM, and sealed Test metrics
    print("\n================ SEALED TEST EFFICIENCY BENCHMARK ================")
    master_rows = []
    for name in MODEL_ORDER:
        pipe = pipelines[name]
        comp = extract_model_complexity(name, pipe, X_tr_proc.shape[1])
        comp_mb, raw_mb = measure_disk_sizes(name, pipe)
        test_probs, infer_stats = benchmark_inference(pipe, X_test, X_te_proc)

        test_auc = roc_auc_score(y_test, test_probs)
        test_pr = average_precision_score(y_test, test_probs)
        test_ll = log_loss(y_test, test_probs)

        row = {
            "model": name,
            "label": MODEL_LABELS[name],
            "test_roc_auc": round(test_auc, 4),
            "test_pr_auc": round(test_pr, 4),
            "test_logloss": round(test_ll, 4),
            **full_train_stats[name],
            **infer_stats,
            "compressed_mb": comp_mb,
            "uncompressed_mb": raw_mb,
            **comp,
            "auc_per_fit_sec": round(test_auc / max(full_train_stats[name]["local_fit_time_s"], 1e-6), 4),
            "auc_per_mb": round(test_auc / max(comp_mb, 1e-6), 4),
        }
        master_rows.append(row)

        print(
            f"  {MODEL_LABELS[name]:18s} | Test AUC={row['test_roc_auc']:.4f} | "
            f"Fit={row['local_fit_time_s']:6.2f}s | Batch={row['model_ms_per_1k']:6.1f} ms/1k | "
            f"UI(1 row)={row['ui_single_ms']:5.1f} ms | Size={row['compressed_mb']:5.2f} MB | "
            f"Nodes={row['total_nodes']:,}"
        )

    master_df = pd.DataFrame(master_rows)

    # 3. Mark Pareto-optimal models across all 3 efficiency dimensions
    master_df["pareto_time"] = mark_pareto_frontier(master_df, "local_fit_time_s")
    master_df["pareto_latency"] = mark_pareto_frontier(master_df, "model_ms_per_1k")
    master_df["pareto_size"] = mark_pareto_frontier(master_df, "compressed_mb")

    master_df = master_df.sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
    master_df.to_csv(EFF_RESULTS_DIR / "efficiency_master_summary.csv", index=False)

    # 4. Build PCA & tuning efficiency comparison table
    comp_df = build_pca_and_tuning_comparison(master_df)

    # 5. Generate all 5 report-ready figures
    print(f"\nGenerating efficiency visualizations -> {PLOTS_DIR} ...")
    plot_efficiency_overview(master_df)
    plot_pareto_tradeoffs(master_df)
    plot_complexity_vs_efficiency(master_df)
    plot_data_scaling_curves(scaling_df)
    plot_pca_and_tuning_efficiency(comp_df, master_df)

    # 6. Print Final Report Summary
    print("\n================ MASTER EFFICIENCY SUMMARY TABLE ================")
    display_cols = [
        "label", "test_roc_auc", "local_fit_time_s", "model_ms_per_1k",
        "ui_single_ms", "compressed_mb", "n_trees", "total_nodes",
        "pareto_time", "pareto_latency", "pareto_size",
    ]
    print(master_df[display_cols].to_string(index=False))

    print("\n================ KEY TAKEAWAYS FOR REPORT / VIVA ================")
    best_auc_row = master_df.iloc[0]
    fastest_fit = master_df.loc[master_df["local_fit_time_s"].idxmin()]
    smallest_mod = master_df.loc[master_df["compressed_mb"].idxmin()]
    pareto_all = master_df[
        master_df["pareto_time"] & master_df["pareto_latency"] & master_df["pareto_size"]
    ]["label"].tolist()

    print(f"  1. Highest Predictive Power : {best_auc_row['label']} (Test AUC={best_auc_row['test_roc_auc']:.4f}, "
          f"Fit={best_auc_row['local_fit_time_s']}s, Size={best_auc_row['compressed_mb']} MB)")
    print(f"  2. Fastest Training         : {fastest_fit['label']} ({fastest_fit['local_fit_time_s']}s, "
          f"Test AUC={fastest_fit['test_roc_auc']:.4f})")
    print(f"  3. Smallest Footprint       : {smallest_mod['label']} ({smallest_mod['compressed_mb']} MB compressed / "
          f"{smallest_mod['uncompressed_mb']} MB raw)")
    print(f"  4. Universally Pareto-Opt   : {', '.join(pareto_all) if pareto_all else 'See per-axis Pareto flags'}")
    print(f"\nAll CSVs saved to : {EFF_RESULTS_DIR}")
    print(f"All plots saved to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()