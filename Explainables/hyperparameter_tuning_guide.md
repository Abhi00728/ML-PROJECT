# Understanding `src/tune_models.py` From Scratch (Line by Line)

If `train_benchmark.py` was **Phase 1 (Horizontal Comparison)**—putting all model families side by side with reasonable starter guesses—then `src/tune_models.py` is **Phase 2 (Vertical Optimization)**.

Think of it like buying a car and then tuning it for a specific racetrack. In Phase 1, we drove six different models straight off the factory floor and noticed exact flaws in each one:
* Our **Random Forest** was memorizing training noise (`Train AUC = 0.8319` vs. `Val AUC = 0.7275`, a massive `+0.1043` gap).
* Our **Decision Tree** was slightly too deep and noisy.
* Our **Gradient Boosting** model was accurate, but painfully slow (`106.95s`) because it checked all 147 columns at every single split.
* Our **XGBoost** model stopped at 200 trees, even though slower, finer learning with regularization could squeeze out more accuracy.
* Our **PCA** test only tried one compression level (`95%` variance = `49` components), leaving us wondering how well `10`, `20`, or `35` components would do.

In `tune_models.py`, we take all **6 model families**, systematically try **39 carefully designed configurations** on `train.parquet` and `val.parquet` (while keeping `test.parquet` strictly locked away), log every single attempt into `results/tuning_log.csv`, and save **only the 6 winners** to `models/tuned_*.joblib`.

---

## Before Reading the Code: What Is a "Hyperparameter"?

When a model trains, there are two totally different kinds of numbers:

1. **Parameters (learned automatically during `.fit()`):** Things like *"split on `int_rate <= 13.5%`"* or the numerical leaf weights inside XGBoost. The model figures these out on its own from `X_train`.
2. **Hyperparameters (settings *you* choose before `.fit()` starts):** Knobs like `max_depth`, `learning_rate`, or `n_estimators`. The model cannot learn these from a single training pass—if you let a tree pick its own `max_depth`, it would always pick "infinite depth" because that scores `100%` on training data (while bombing on unseen borrowers).

**Hyperparameter tuning** simply means trying different combinations of those knobs, training each version on `X_train`, and checking which setting scores highest on unseen borrowers in `X_val`.

---

## Why We Wrote Our Own Tuning Loop Instead of Using `GridSearchCV`

If you have read `scikit-learn` tutorials, you might have seen a built-in tool called `GridSearchCV`. We intentionally did **not** use it here for two practical reasons:

1. **Speed on 140,000 rows:** `GridSearchCV` uses $k$-fold cross-validation (typically $k = 5$), meaning it trains every single configuration **5 separate times**. That would turn an 8-minute run into 40+ minutes. Since we already have a large, cleanly stratified **30,000-row** validation set (`val.parquet`), evaluating directly on `X_val` is statistically stable and 5 times faster.
2. **Control over early stopping, custom metrics, and disk space:** Writing our own 35-line `run_sweep()` function lets us pass XGBoost's validation early stopping, log exact training/inference times, record `overfit_gap` and `val_brier` on every trial, and save **only the 6 champions** instead of dumping 33 losing models onto disk.

---

## Part 1: Imports, Folders, and Data Loading (Lines 1-60)

```python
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
```

Nothing mysterious here—this is the exact same foundation as `train_benchmark.py`:
* `os.makedirs(..., exist_ok=True)` ensures `models/` and `results/` exist without crashing if they are already there.
* `DROP_COLS = ["target", "issue_year"]` guarantees neither the answer key (`target`) nor the loan origination year (`issue_year`) ever slips into feature matrix `X`.
* Right below that sit `load_frozen_splits()` and `best_f1_at_threshold(y_true, probs)`, identical to `train_benchmark.py`:
  * `load_frozen_splits()` reads `processed/{train,val,test}.parquet` and `artifacts/preprocessor.joblib`, splits out `X` and `y` (`int8`), and keeps `X_test` / `y_test` untouched.
  * `best_f1_at_threshold()` scans every probability cutoff from `precision_recall_curve` (slicing `[:-1]` to drop sklearn's trailing plot anchor and adding $10^{-12}$ to prevent `0/0`) and returns the highest F1 score along with the threshold that achieved it.

---

## Part 2: Splitting Work Into Three Clean Helpers (Lines 66-145)

In `train_benchmark.py`, one function (`train_and_evaluate`) trained, scored, *and* immediately saved every model to disk. In `tune_models.py`, we test **39** models and only want to save **6**. Dumping all 39 models to disk would waste over 100 MB writing losers we will immediately discard.

So we split that single function into **three focused helpers**:
1. `evaluate_fitted(...)` — scores a model that is already trained (no disk write).
2. `save_winner(...)` — bundles and saves *only* the winning model of each family.
3. `run_sweep(...)` — loops through a list of candidate models, fits each one, calls `evaluate_fitted`, and remembers the highest-scoring one.

Let's inspect each one line by line.

### Helper 1: `evaluate_fitted(...)`

```python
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
```

* **Why is `model` already fitted before calling this (and why do we pass `fit_time` in)?** Because different models take different arguments inside `.fit()`. Plain `scikit-learn` models only take `clf.fit(X_tr, y_train)`, whereas XGBoost with early stopping needs `clf.fit(X_tr, y_train, eval_set=[(X_va, y_val)], verbose=False)`. Letting `run_sweep` handle `.fit()` keeps `evaluate_fitted` completely clean and model-agnostic.
* **`train_probs` vs. `val_probs`:** Both grab column `1` (`[:, 1]`), which is the predicted probability of Default ($P(y = 1)$). Only `val_probs` is wrapped in `time.perf_counter()` so `pred_ms_per_1k` measures pure inference speed per 1,000 borrowers.
* **`params_str`:** Stores a human-readable string of the exact knobs tested in this trial (e.g., `"{'max_depth': 6, 'min_samples_leaf': 100, 'criterion': 'gini'}"`). Without this column, `tuning_log.csv` would have 10 rows all labeled `"xgboost"` with no way to tell which knobs produced which score.
* **Notice what is intentionally absent:** There is no `Pipeline(...)`, no `joblib.dump(...)`, and no `"model_mb"` key yet. Disk writing waits until a champion is crowned.

---

### Helper 2: `save_winner(...)`

```python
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
```

* **`Pipeline(pipe_steps + [("model", model)])`:** Links the already-fitted preprocessing steps (`[("prep", preprocessor)]`, or `[("prep", preprocessor), ("pca", best_pca)]` for PCA) directly in front of the already-fitted winning model. Wrapping already-fitted objects in `Pipeline(...)` does **not** retrain anything—it simply creates a single end-to-end object that accepts a raw 79-column borrower DataFrame and outputs default probabilities.
* **`f"tuned_{save_name}.joblib"`:** Prefixing with `tuned_` keeps Phase 2 champions neatly separated from Phase 1 baselines (`xgboost_raw.joblib` vs. `tuned_xgboost.joblib`).
* **`compress=3`:** Level-3 zlib compression shrinks model files dramatically on disk (for example, keeping our 300-tree Random Forest at `18.16 MB` instead of 60+ MB) with negligible load-time overhead.
* **Subtle Python detail on `row["model_mb"] = ...`:** In Python, dictionaries are passed by object reference. The `row` dictionary passed into `save_winner` is the *exact same dictionary object* sitting inside `all_logs`. So adding `"model_mb"` here automatically populates the `model_mb` column for the winning row in both `tuned_val_leaderboard.csv` and `tuning_log.csv` (while non-winning trials leave `model_mb` empty because they were never saved to disk).

---

### Helper 3: `run_sweep(...)`

```python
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
```

Every piece of this loop has a specific purpose:

* **What `candidates` looks like:** A Python list of 2-element tuples: `(params_dict, unfitted_model)`. For example: `({"max_depth": 6, ...}, DecisionTreeClassifier(...))`. Passing the small `params_dict` alongside the model gives us crisp, readable logs instead of dumping 30 default sklearn arguments.
* **`best_auc = -1.0`:** A dummy starting score lower than any real ROC-AUC (which always lives in $[0.0, 1.0]$). That guarantees trial `#1` always becomes the initial leader.
* **`for i, (params, clf) in enumerate(candidates, 1):`** `enumerate(..., 1)` starts the counter `i` at `1` instead of `0` and simultaneously unpacks each tuple into `params` and `clf`. In the `print` statement, `{i:02d}` formats `1` as `01`, keeping all rows cleanly aligned vertically in your terminal (`[01/10]` through `[10/10]`).
* **How `**fit_kwargs` works:** In Python, putting `**` in front of a dictionary unpacks its key-value pairs as named function arguments.
  * When `fit_kwargs` is `None` (DT, RF, AdaBoost, GB), it runs `clf.fit(X_tr, y_train)`.
  * When `fit_kwargs` is `{"eval_set": [(X_va_proc, y_val)], "verbose": False}` (XGBoost), Python expands `clf.fit(X_tr, y_train, **fit_kwargs)` into `clf.fit(X_tr, y_train, eval_set=[(X_va_proc, y_val)], verbose=False)`.
* **Checking early-stopping metadata (`hasattr` block):**
  * `hasattr(obj, "attr_name")` safely asks Python *"Does this object have an attribute with this name?"* without crashing if it doesn't.
  * For **XGBoost**, when early stopping triggers, XGBoost saves the 0-indexed round where validation AUC peaked in `clf.best_iteration` (for example, `best_iter=804` means 805 trees were retained).
  * For **`GradientBoostingClassifier`**, `scikit-learn` stores the actual number of trees built before early stopping triggered in `clf.n_estimators_`. *(Handy `scikit-learn` convention to remember: any attribute ending with a trailing underscore `_`, like `n_estimators_` or `explained_variance_ratio_`, was learned during `.fit()` rather than passed in at initialization.)*
* **Crowning the winner (`if row["val_roc_auc"] > best_auc:`):** Strictly picks the configuration with the highest **Validation ROC-AUC** (threshold-free risk ranking). Using strict `>` means if two configs tie to 4 decimal places, the earlier (usually simpler/faster) config keeps the crown.

---

## Part 3: Inside `main()` — Setup & All 6 Tuning Sweeps

### Setup Block

```python
def main():
    print("Loading frozen splits + artifacts/preprocessor.joblib (X_test stays SEALED)...")
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = load_frozen_splits()

    X_tr_proc = preprocessor.transform(X_train).astype(np.float32)
    X_va_proc = preprocessor.transform(X_val).astype(np.float32)
    print(f"Preprocessed shapes -> Train: {X_tr_proc.shape} | Val: {X_va_proc.shape}")

    all_logs = []
    winners = []
```

Just like `train_benchmark.py`, we transform `X_train` (`140,000 x 147`) and `X_val` (`30,000 x 147`) **once** into `float32` NumPy matrices. We also create two lists:
* `all_logs` collects **all 39** trial dictionaries (using `.extend(logs)` to append multiple dicts at once).
* `winners` collects **only the 6** winning dictionaries (using `.append(...)`).

---

### Sweep 1: Decision Tree (10 Configs)

```python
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
```

**How `dt_cands` works:** That one-line list comprehension loops over every dictionary `p` in `dt_grid` and unpacks `**p` straight into `DecisionTreeClassifier(...)`, pairing each `p` with its newly created model.

**What each knob is testing:**
* **`max_depth` (`6, 8, 10, 12`) & `min_samples_leaf` (`100, 150, 200, 250`) — Pre-pruning:** Stops the tree from growing too deep or carving tiny noisy leaves while building it.
* **`criterion` (`"gini"` vs. `"entropy"`):** The two mathematical ways a Decision Tree scores how "pure" a split is (where $p$ is the fraction of defaulters in a node):

  $$\text{Gini}(p) = 2p(1 - p) \qquad \text{vs.} \qquad \text{Entropy}(p) = -p\log_2(p) - (1 - p)\log_2(1 - p)$$

  Both reach `0` when a node is 100% pure (all defaults or all paid) and peak when a node is a 50/50 mix. Gini avoids computing logarithms, so it is slightly faster and usually performs almost identically.
* **`ccp_alpha` (`1e-4`, `2e-4`) — Post-pruning (Cost-Complexity Pruning):** Instead of stopping growth early, this lets the tree grow up to depth `12`, then walks backward snipping off weak branches that don't reduce impurity enough to justify their extra leaves. Formally, it minimizes:

  $$R_{\alpha}(T) = R(T) + \alpha \cdot |T|$$

  where $R(T)$ is total leaf impurity, $|T|$ is the number of leaves, and $\alpha$ (`ccp_alpha`) is the "tax" charged for each extra leaf.

**What your actual run proved:**
Look at the progression in your logs: as depth climbed from `6` to `8` to `10`, training AUC rose (`0.7222` -> `0.7359` -> `0.7454`), **but validation AUC steadily dropped (`0.7125` -> `0.7089` -> `0.7053`)**. A single tree memorizes noisy credit borrowers very quickly. Post-pruning (`ccp_alpha=0.0001`) nearly saved depth 12 (`0.7114`), while `0.0002` pruned too aggressively (`0.7064`). The simplest, cleanest tree won:
* **Winner:** `max_depth=6, min_samples_leaf=100, criterion="gini"` -> **Val AUC `0.7125`** (up from `0.7088`), cutting the overfit gap nearly in thirds (`+0.0272` -> `+0.0097`) in `2.47s` and `0.01 MB`.

---

### Sweep 2: Random Forest (6 Configs)

```python
rf_grid = [
    {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 50,  "max_features": "sqrt"},
    {"n_estimators": 200, "max_depth": 16, "min_samples_leaf": 50,  "max_features": "sqrt"},
    {"n_estimators": 250, "max_depth": 18, "min_samples_leaf": 80,  "max_features": "sqrt"},
    {"n_estimators": 250, "max_depth": 16, "min_samples_leaf": 100, "max_features": "sqrt"},
    {"n_estimators": 250, "max_depth": 14, "min_samples_leaf": 80,  "max_features": 0.25},
    {"n_estimators": 300, "max_depth": 16, "min_samples_leaf": 60,  "max_features": 0.20},
]
rf_cands = [(p, RandomForestClassifier(**p, n_jobs=-1, random_state=42)) for p in rf_grid]
```

**Why we chose these exact 6 configs:**
In Phase 1, Random Forest (`max_depth=14, min_samples_leaf=20, max_features="sqrt"`) had a massive **`+0.1043` overfit gap**.
1. **Raising `min_samples_leaf` (`20` -> `50, 60, 80, 100`):** Directly targets overfitting by forbidding noisy small leaves. Immediately brought the overfit gap down from `+0.1043` into the `+0.041` to `+0.073` range.
2. **Raising `n_estimators` (`150` -> `200, 250, 300`):** Averaging more independent trees always stabilizes predictions without causing overfitting.
3. **Why test `max_features=0.20` and `0.25` against `"sqrt"`?** Think about our 147 preprocessed columns: roughly **50 of them are one-hot encoded US state columns** (`addr_state_WY`, `addr_state_MT`, etc.) that carry very weak default signal. When `max_features="sqrt"`, each tree split only inspects $\lfloor \sqrt{147} \rfloor = 12$ random columns—meaning many splits accidentally get stuck choosing among weak state dummies and never even see `int_rate`, `sub_grade`, `dti`, or `term_months`! Raising `max_features` to `0.20` ($\approx 29$ columns per split) or `0.25` ($\approx 36$ columns per split) lets almost every split see strong predictors.

**What your actual run proved:**
Sure enough, configs `#5` (`0.25`) and `#6` (`0.20`) beat every `"sqrt"` config!
* **Winner:** `n_estimators=300, max_depth=16, min_samples_leaf=60, max_features=0.20` -> **Val AUC `0.7284`**, **PR-AUC `0.4241`**, overfit gap trimmed to `+0.0730`.
* **The trade-off:** Checking 29 features instead of 12 across 300 deep trees pushed fit time from `10s` to `32.5s` and ballooned file size to **`18.16 MB`**—by far the heaviest model in the project.

---

### Sweep 3: AdaBoost (4 Configs)

```python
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
```

**Why we couldn't use `AdaBoostClassifier(**p)` here:**
`AdaBoostClassifier` doesn't have an argument named `base_depth`—that belongs to the **inner** weak-learner `DecisionTreeClassifier` passed into `estimator=...`. So we manually build the inner tree with `max_depth=p["base_depth"]` and `min_samples_leaf=50` inside the list comprehension.

**What each knob is testing:**
* **`base_depth` (`1, 2, 3`):** Depth `1` is a "decision stump" (1 split = zero interaction between features). Depth `2` captures 2-way interactions (up to 4 leaves). Depth `3` captures 3-way interactions (up to 8 leaves).
* **`min_samples_leaf=50` inside the base tree:** Crucial stabilizer. Remember AdaBoost updates sample weights exponentially via $W_{t+1}(i) \propto W_t(i)\exp(-\alpha_t y_i h_t(x_i))$. If a weak tree isolates 3 weird outlier borrowers in a tiny leaf, their weights can explode and derail subsequent rounds. Requiring 50 borrowers per leaf prevents that.
* **Inverse pairing of `base_depth` and `learning_rate`:** Stumps (`depth=1`) learn very slowly, so we pair them with a high learning rate (`0.8`) and `150` rounds. Stronger `depth=3` trees move much faster per round, so we dial `learning_rate` down to `0.2`.

**What your actual run proved:**
* **Winner:** `base_depth=2, n_estimators=180, learning_rate=0.5` -> **Val AUC `0.7282`** (up from `0.7267`), with the lowest overfit gap of any ensemble (`+0.0056`).
* **The two big caveats:** Because AdaBoost is strictly sequential and single-threaded, 180 depth-2 trees took **`173.96s` (nearly 3 minutes)**. Worse, pushing more AdaBoost rounds actually degraded its probability calibration (`Log-Loss` worsened from `0.5088` to `0.5217`, `Brier` from `0.1644` to `0.1694`) because AdaBoost minimizes exponential loss instead of log-loss.

---

### Sweep 4: Gradient Boosting (5 Configs)

```python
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
```

In Phase 1, `GradientBoostingClassifier` scored `0.7315` AUC, **but took `106.95s` for just 100 trees** because it scanned all 147 features at every single split. In Phase 2, we added three smart upgrades:

1. **`max_features="sqrt"` vs. `0.3`:** Sampling 12 random features (`"sqrt"`) per split instead of all 147 made each tree build dramatically faster *and* reduced correlation across boosting rounds.
2. **Finer `learning_rate` (`0.05` / `0.08`) with deeper trees (`max_depth=4-5`) and smooth leaves (`min_samples_leaf=50-100`).**
3. **Built-in Internal Early Stopping (`n_iter_no_change=15, validation_fraction=0.1`):**
   * Unlike XGBoost, `scikit-learn`'s `GradientBoostingClassifier` does not accept an external `eval_set`.
   * Setting `validation_fraction=0.1` tells `.fit()` to automatically carve off **10% of `X_tr_proc`** (14,000 rows) as a private internal monitor, training on the other 126,000 rows.
   * After every tree, it measures log-loss on that 10% slice. If loss fails to improve by at least `1e-4` for **`15` trees in a row**, training halts automatically so it stops wasting time and doesn't overfit.

**What your actual run proved:**
This was the single biggest tuning win of the whole script:
* **Winner (Config #3):** `n_estimators=350, learning_rate=0.05, max_depth=5, subsample=0.8, max_features="sqrt", min_samples_leaf=80` — early stopping halted it cleanly at **`used_trees=318`**, hitting **Val AUC `0.7348`** (beating untuned XGBoost!) in just **`45.99s`**—**2.3 times faster** than the untuned 100-tree baseline, and only `0.44 MB` on disk.

---

### Sweep 5: XGBoost (10 Configs)

```python
xgb_grid = [
    {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 20,  "subsample": 0.8,  "colsample_bytree": 0.7,  "reg_alpha": 0.0, "reg_lambda": 1.0},
    {"max_depth": 4, "learning_rate": 0.03, "min_child_weight": 50,  "subsample": 0.8,  "colsample_bytree": 0.6,  "reg_alpha": 1.0, "reg_lambda": 5.0},
    {"max_depth": 5, "learning_rate": 0.03, "min_child_weight": 20,  "subsample": 0.8,  "colsample_bytree": 0.7,  "reg_alpha": 0.5, "reg_lambda": 2.0},
    ... # 7 more configs sweeping depth 4-7, lr 0.02-0.05, mcw 20-100, alpha/lambda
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
```

At boosting round $t$, XGBoost builds a tree $f_t$ with $T$ leaves (having leaf scores $w_1, \dots, w_T$) to minimize a second-order approximation of binary log-loss plus explicit penalties on leaf size:

$$\mathcal{L}^{(t)} \approx \sum_{i=1}^{N} \left[ g_i f_t(x_i) + \frac{1}{2} h_i f_t(x_i)^2 \right] + \frac{1}{2}\lambda \sum_{j=1}^{T} w_j^2 + \alpha \sum_{j=1}^{T} |w_j|$$

For binary classification, each borrower's first derivative (gradient) is simply their prediction error $g_i = \hat{p}_i - y_i$, and their second derivative (Hessian / curvature) is $h_i = \hat{p}_i(1 - \hat{p}_i)$. Every single hyperparameter in `xgb_grid` maps straight to one part of that formula:

| Hyperparameter | Plain-English Meaning |
| :--- | :--- |
| **`max_depth`** (`4, 5, 6, 7`) | How many nested splits each boosting tree can make (controls interaction depth). |
| **`learning_rate`** (`0.02, 0.03, 0.05`) | How small each corrective step is. Dropping from `0.05` (baseline) to `0.02-0.03` lets XGBoost stack 700-1,170 delicate corrections instead of 200 rough ones. |
| **`min_child_weight`** (`20` to `100`) | ** this is NOT a raw row count!** It is the minimum **sum of Hessians** $\sum_{i \in \text{leaf}} \hat{p}_i(1 - \hat{p}_i)$ required inside a leaf. At our 21.5% base default rate, $\hat{p}(1-\hat{p}) \approx 0.169$, so `min_child_weight=20` requires at least $20 / 0.169 \approx 118$ average borrowers in a leaf—and for ultra-safe borrowers ($\hat{p} \approx 0.05 \implies h_i \approx 0.0475$), it demands **~420 borrowers**! That naturally blocks noisy splits in low-risk tails. |
| **`reg_lambda`** ($\lambda$, `1.0` to `15.0`) | **$L_2$ leaf regularization.** Each leaf's optimal score is $w_j^* = -\frac{\sum g_i}{\sum h_i + \lambda}$. Adding $\lambda$ to the denominator smoothly shrinks extreme leaf predictions toward zero. |
| **`reg_alpha`** ($\alpha$, `0.0` to `3.0`) | **$L_1$ leaf regularization.** Pushes tiny noisy leaf weights all the way to exact `0.0`. |
| **`subsample` & `colsample_bytree`** | Row subsampling (`0.8-0.85` of borrowers per tree) + column subsampling (`0.5-0.7` of features per tree) to keep sequential trees diverse. |
| **`n_estimators=1500` + `early_stopping_rounds=40` + `eval_metric="auc"`** | `1500` is a **maximum ceiling**, not a fixed tree count. After every tree, XGBoost checks ROC-AUC on `eval_set=[(X_va_proc, y_val)]`. If validation AUC goes 40 straight rounds without beating its all-time peak, training stops and XGBoost automatically locks predictions to `best_iteration` (ignoring the 40 trailing trees). |
| **`verbose=False`** | Stops XGBoost from printing 800+ lines of progress text per trial. |

**Why did we store the winner in `best_xgb` (instead of throwing it into generic `m`)?**
Because right below in Sweep 6, we need to read `best_xgb`'s winning hyperparameters so our PCA sweep uses the exact same tuned XGBoost engine.

**What your actual run proved:**
All 10 configs landed tightly between `0.7356` and `0.7368` (depth `7` was actually the *worst* at `0.7356`—too deep for noisy credit data). That tight plateau is strong evidence we have hit the real predictability ceiling of Day-0 LendingClub features.
* **Overall Project Champion (Config #3):** `max_depth=5, learning_rate=0.03, min_child_weight=20, subsample=0.8, colsample_bytree=0.7, reg_alpha=0.5, reg_lambda=2.0`, stopped at **`best_iter=804`** -> **Val AUC `0.7368`**, **PR-AUC `0.4351`**, **Log-Loss `0.4584`**, **Brier `0.1477`**, trained in **`12.39s`**, size **`0.60 MB`**.

*(Important point: because XGBoost used `X_val` to decide when to stop early, `0.7368` has a tiny sliver of validation optimism. Scoring `tuned_xgboost.joblib` once on our completely sealed `test.parquet` in Phase 3 gives the true unbiased score.)*

---

### Sweep 6: PCA Dimensionality Sweep & The SVD Sign-Flip Refit (4 Configs)

This final section is the subtlest piece of engineering in `tune_models.py`, so let's read it in two chunks.

#### Chunk A: Fitting PCA Once and Slicing Columns

```python
pca_full = PCA(n_components=0.95, random_state=42)
X_tr_pca_full = pca_full.fit_transform(X_tr_proc).astype(np.float32)
X_va_pca_full = pca_full.transform(X_va_proc).astype(np.float32)
evr = pca_full.explained_variance_ratio_
max_k = X_tr_pca_full.shape[1]

k_values = [k for k in [10, 20, 35, 50, 75] if k < max_k] + [max_k]
best_xgb_params = {
    k: best_xgb.get_params()[k]
    for k in ["max_depth", "learning_rate", "min_child_weight", "subsample", "colsample_bytree", "reg_alpha", "reg_lambda"]
}
```

* **`pca_full` & `max_k`:** Fits exact PCA on `X_tr_proc` down to 95% explained variance. On your preprocessed matrix, 95% variance was reached at **`max_k = 49`** components (a 3x reduction from 147 features).
* **Why that list comprehension for `k_values`?** Writing `[k for k in [10, 20, 35, 50, 75] if k < max_k] + [max_k]` automatically adapts to whatever `max_k` turns out to be—here it dropped `50` and `75` (which are $> 49$) and swept **`[10, 20, 35, 49]`** without ever crashing out of bounds.
* **`best_xgb.get_params()`:** Automatically copies the 7 winning hyperparameters from `best_xgb` so that every $k \in \{10, 20, 35, 49\}$ uses the exact same classifier settings—isolating the effect of $k$ alone.
* **Why slicing `X_tr_pca_full[:, :k]` inside the loop is valid:** PCA sorts its principal axes strictly from highest variance to lowest ($\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_{49}$). The first $k$ columns of a 49-component PCA span the exact same subspace as fitting a brand-new `PCA(n_components=k)`. Slicing lets us test all 4 values of $k$ without re-running PCA four times!
* **`cum_var = float(evr[:k].sum())`:** Sums the variance fraction of the first $k$ components (`57.0%`, `75.2%`, `89.0%`, `95.1%`) so every logged row records both component count and variance retained.

#### Chunk B: Why We Refit `best_pca` + `best_pca_model` Together at the End (The Sign-Flip Trap!)

```python
best_pca = PCA(n_components=best_k, random_state=42)
X_tr_pca_best = best_pca.fit_transform(X_tr_proc).astype(np.float32)
X_va_pca_best = best_pca.transform(X_va_proc).astype(np.float32)

best_pca_model = XGBClassifier(**best_xgb_params, n_estimators=1500, ...)
best_pca_model.fit(
    X_tr_pca_best, y_train, eval_set=[(X_va_pca_best, y_val)], verbose=False
)
...
winners.append(
    save_winner("pca_xgboost", [("prep", preprocessor), ("pca", best_pca)], best_pca_model, best_pca_row)
)
```

You might look at those lines and ask: *"Wait—we already trained `clf` inside the loop when `k = 49`, so why refit `PCA(n_components=best_k)` AND retrain `best_pca_model` right before saving?"*

This catches a sneaky linear-algebra bug that trips up even senior ML engineers:

1. **Column-count safety:** Suppose `best_k` had been `35` instead of `49`. If we saved `pca_full` (which outputs 49 columns) in front of a model trained on `[:, :35]` (which expects 35 columns), loading the saved `.joblib` later would immediately crash!
2. **The SVD Sign-Flip Trap:** Suppose instead you kept the `clf` trained inside the loop on `pca_full` (`n_components=0.95`), created a fresh `best_pca = PCA(n_components=best_k)`, fitted `best_pca`, and bolted them together into one `Pipeline`. **Danger!** In linear algebra, if vector $q_j$ is a unit eigenvector of covariance matrix $\Sigma$, then **$-q_j$ is also a completely valid unit eigenvector** with the exact same eigenvalue! Even worse, `scikit-learn` uses full LAPACK SVD when `n_components` is a float (`0.95`) and can switch to an integer/randomized SVD solver when `n_components` is an integer (`49`)—which can flip the sign on one or more components (`+PC3` becomes `-PC3`). If `PC3` flips sign inside `best_pca` after `clf` was already trained on the unflipped `PC3`, every split `PC3 <= 1.2` would evaluate backward and silently ruin predictions!

Refitting `best_pca` (`n_components=best_k`) first and then fitting `best_pca_model` directly on `X_tr_pca_best` guarantees 100% coordinate alignment inside `models/tuned_pca_xgboost.joblib`.

**What your PCA sweep showed:**

| Components ($k$) | Variance Retained | Train AUC | Val AUC | Val PR-AUC | Fit Time |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `10` | 57.0% | 0.7420 | 0.7179 | 0.4045 | 3.47 s |
| `20` | 75.2% | 0.7533 | 0.7243 | 0.4115 | 4.24 s |
| `35` | 89.0% | 0.7632 | 0.7277 | 0.4184 | 10.80 s |
| **`49` (Winner)** | **95.1%** | 0.7671 | **0.7283** | **0.4233** | **9.02 s** |

Even at just **35 components** (compressing 147 columns by more than 4x), XGBoost already hits `0.7277` AUC—and at **49 components**, `tuned_pca_xgboost` (`0.7283` AUC, `9.02s`, `0.41 MB`) virtually ties tuned `Random Forest` (`0.7284` AUC, `32.5s`, `18.16 MB`) while being **3.6 times faster and 44 times smaller on disk**.

---

## Part 4: Exporting Logs, Printing the Leaderboard & Script Guard (Final Lines)

```python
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

if __name__ == "__main__":
    main()
```

* **`results/tuning_log.csv`:** Saves all **39 rows** in chronological order (including `params` and `best_thresh`) so we can plot hyperparameter sensitivity curves later without re-running anything.
* **`results/tuned_val_leaderboard.csv`:** Saves the **6 winning rows** (all 13 columns, sorted highest `val_roc_auc` first).
* **`win_df[cols].to_string(index=False)`:** Selects only the 11 compact numeric columns when printing to the terminal—hiding the long 120-character `params` dictionary string so the table stays crisp and unwrapped.
* **`if __name__ == "__main__": main()`:** Standard Python guard ensuring that if another script imports `load_frozen_splits` or `best_f1_at_threshold` from `src.tune_models`, Python won't accidentally kick off a 9-minute tuning run!

---

## Your Final Tuned Validation Leaderboard (Before vs. After)

| Rank | Model | Baseline Val AUC | Tuned Val AUC | Overfit Gap | Val PR-AUC | Log-Loss | Brier | Fit Time | Latency (ms/1k) | Disk Size |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`xgboost`** | 0.7344 | **0.7368** | `+0.0480` | **0.4351** | **0.4584** | **0.1477** | 12.39 s | 1.31 | 0.60 MB |
| 2 | **`gradient_boosting`** | 0.7315 | **0.7348** | `+0.0274` | 0.4312 | 0.4597 | 0.1482 | 45.99 s | 7.83 | 0.44 MB |
| 3 | **`random_forest`** | 0.7275 | **0.7284** | `+0.0730` | 0.4241 | 0.4630 | 0.1493 | 32.50 s | 5.36 | 18.16 MB |
| 4 | **`pca_xgboost`** | 0.7270 | **0.7283** | `+0.0388` | 0.4233 | 0.4632 | 0.1493 | 9.02 s | 1.53 | 0.41 MB |
| 5 | **`adaboost`** | 0.7267 | **0.7282** | `+0.0056` | 0.4207 | 0.5217 | 0.1694 | 173.96 s | 11.69 | 0.06 MB |
| 6 | **`decision_tree`** | 0.7088 | **0.7125** | `+0.0097` | 0.3900 | 0.4718 | 0.1525 | 2.47 s | 0.09 | 0.01 MB |

Every single model beat its Phase 1 baseline, all 6 tuned end-to-end pipelines are saved in `models/tuned_*.joblib`, and `processed/test.parquet` remains completely sealed for Phase 3 final evaluation.