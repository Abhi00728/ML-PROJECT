# Understanding `src/train_benchmark.py` From Scratch

Once `baseline.py` proves the data pipeline works, `src/train_benchmark.py` runs **Phase 1: Horizontal Benchmarking**.

The goal here is **not** to squeeze out the absolute maximum score yet—that comes later in `tune_models.py`. Instead, the goal is to line up all the required ML model families side by side using reasonable starter settings, evaluate them on the exact same training and validation sets, and see:
1. Which model families naturally perform best on loan default data?
2. Which ones are overfitting (memorizing training noise) vs. underfitting?
3. How much does compressing the features with **PCA** help or hurt?
4. How fast is each model to train and run, and how big is it on disk?

By the end of the run, this script saves **8 trained end-to-end pipelines** in `models/`, a full comparison table in `results/baseline_benchmark.csv`, and PCA's variance curve in `results/pca_explained_variance_ratio.npy`.

---

## The Big Architectural Idea: Transform Once, Bundle at Save Time

Before diving into individual lines, there is one clever design choice used throughout this file (and `tune_models.py`) that is worth understanding up front.

Normally in `scikit-learn`, you put your preprocessor and your model together inside a `Pipeline` and call `pipeline.fit(X_train, y_train)`. If you do that 8 times in a loop, `scikit-learn` transforms the 140,000-row table 8 separate times—wasting time and CPU.

So instead, we do this:
1. Run `preprocessor.transform(X_train)` **once** at the start of `main()` to get the fast `float32` NumPy matrix `X_tr_proc`.
2. Train all 5 raw models directly on `X_tr_proc` (and all 3 PCA models on `X_tr_pca`).
3. Right before saving each model to disk, wrap the **already-fitted** `preprocessor` (plus `pca`, if used) and the **already-fitted** `model` into a `scikit-learn` `Pipeline` and save that bundle as a single `.joblib` file.

Why is that awesome? Because later, when your Streamlit UI (`app/app.py`) or test evaluation script loads `models/xgboost_raw.joblib`, it can just feed in a raw 79-column borrower DataFrame and call `.predict_proba()`. The saved `Pipeline` automatically handles imputation, clipping, log transforms, scaling, one-hot encoding, optional PCA, and prediction in one seamless shot.

---

## Part 1: Setup & Helper Functions (Lines 1-118)

### Imports & Output Folders (Lines 15-43)

```python
MODELS_DIR = "models"
RESULTS_DIR = "results"
DROP_COLS = ["target", "issue_year"]

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)
```

* `os` lets Python build file paths and check saved file sizes in bytes.
* `time` gives us a high-precision stopwatch (`time.perf_counter()`).
* `os.makedirs(..., exist_ok=True)` creates the `models/` and `results/` folders automatically if they do not exist yet, and quietly moves on if they already do (so re-running the script won't crash).

### `load_frozen_splits()` (Lines 46-59)

```python
def load_frozen_splits():
    train_df = pd.read_parquet("processed/train.parquet")
    val_df = pd.read_parquet("processed/val.parquet")
    test_df = pd.read_parquet("processed/test.parquet")
    preprocessor = joblib.load("artifacts/preprocessor.joblib")
    ...
    return X_train, X_val, X_test, y_train, y_val, y_test, preprocessor
```

This is the exact same loading code from `baseline.py`, wrapped into a clean helper function. Notice it loads `test.parquet` only so `main()` can print `Test (SEALED): (30000, 79)` and confirm the file is intact—`X_test` and `y_test` are never passed to any model here.

### `best_f1_at_threshold(y_true, probs)` (Lines 62-66)

```python
def best_f1_at_threshold(y_true, probs):
    prec, rec, thresh = precision_recall_curve(y_true, probs)
    f1_scores = (2 * prec[:-1] * rec[:-1]) / (prec[:-1] + rec[:-1] + 1e-12)
    idx = int(np.argmax(f1_scores))
    return float(f1_scores[idx]), float(thresh[idx])
```

To make an actual Approve/Reject decision from a probability (say, `0.27`), you have to pick a cutoff threshold $t$: anyone with $\hat{p} \ge t$ gets flagged as a defaulter.

At any threshold $t$, two competing metrics matter:
* **Precision:** Out of everyone we flagged as a defaulter, what fraction actually defaulted?
* **Recall:** Out of all actual defaulters in the dataset, what fraction did we manage to catch?

The **F1 Score** balances both into a single harmonic mean:

$$F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

Here is what each line does:
* **`precision_recall_curve(y_true, probs)`** automatically tries every unique predicted probability as a threshold $t$ and returns three arrays: `prec`, `rec`, and `thresh`.
* **Why `[:-1]`?** This is a classic `scikit-learn` quirk: `prec` and `rec` always have **one extra element** at the end (`prec=1.0, rec=0.0`) purely as a visual anchor so plotting libraries draw the curve neatly down to the axis. `thresh` does not have that extra element. Slicing `[:-1]` drops the dummy anchor so all three arrays line up element-for-element.
* **Why `+ 1e-12`?** If both Precision and Recall ever hit `0.0` at an extreme threshold, `0.0 / 0.0` produces `NaN` (Not a Number)—and `np.argmax()` gets tripped up by `NaN`s. Adding $10^{-12}$ to the denominator prevents division by zero without affecting any real number.
* **`np.argmax(f1_scores)`** grabs the index of the highest F1 score and returns both that peak F1 and the exact threshold `thresh[idx]` that achieved it.

### `train_and_evaluate(...)` (Lines 69-118)

This function is the workhorse of the script. You hand it a model name, an unfitted model, its `pipe_steps` (the fitted transformers that came before it), and the transformed train/val matrices. It does four jobs:

#### Job 1: High-Precision Timing (Lines 73-82)
```python
t0 = time.perf_counter()
model.fit(X_tr_mat, y_train)
fit_time = time.perf_counter() - t0

train_probs = model.predict_proba(X_tr_mat)[:, 1]

t1 = time.perf_counter()
val_probs = model.predict_proba(X_va_mat)[:, 1]
infer_time = time.perf_counter() - t1
pred_ms_per_1k = (infer_time / len(y_val)) * 1e6
```
* **Why `time.perf_counter()` instead of `time.time()`?** `time.time()` reads the OS clock, which can jump if your computer syncs time over the internet. `perf_counter()` uses your CPU's monotonic high-resolution stopwatch—built specifically for benchmarking.
* **Why `pred_ms_per_1k = (infer_time / len(y_val)) * 1e6`?** `infer_time` is in seconds for all `30,000` validation rows. Dividing by `len(y_val)` gives seconds per single borrower. Multiplying by `1,000` gives seconds per 1,000 borrowers, and multiplying by `1,000` again converts seconds to milliseconds ($1000 \times 1000 = 10^6$). That gives a clean production metric: *"How many milliseconds does it take to score a batch of 1,000 loan applications?"*

#### Job 2: Five Complementary Metrics (Lines 84-89)
```python
train_auc = roc_auc_score(y_train, train_probs)
val_auc = roc_auc_score(y_val, val_probs)
val_pr_auc = average_precision_score(y_val, val_probs)
val_logloss = log_loss(y_val, val_probs)
val_brier = brier_score_loss(y_val, val_probs)
val_f1, best_th = best_f1_at_threshold(y_val, val_probs)
```

Every metric measures a slightly different aspect of performance:

* **`train_roc_auc` vs. `val_roc_auc` (`overfit_gap`):** Comparing how well the model ranks borrowers on data it studied (`train`) vs. data it has never seen (`val`). A huge gap (like `+0.10`) means the model is memorizing training quirks instead of learning general rules.
* **`val_pr_auc`:** Focuses strictly on catching the minority default class (random baseline = `0.2154`).
* **`val_logloss` (Binary Cross-Entropy):**

  $$\text{LogLoss} = -\frac{1}{N} \sum_{i=1}^{N} \Big[ y_i \ln(\hat{p}_i) + (1 - y_i)\ln(1 - \hat{p}_i) \Big]$$

  Lower is better. Unlike ROC-AUC (which only cares about *ordering*), Log-Loss punishes **overconfident wrong guesses** brutally. Predicting `1%` default risk on someone who actually defaults incurs a huge penalty.
* **`val_brier` (Brier Score):**

  $$\text{Brier} = \frac{1}{N} \sum_{i=1}^{N} (\hat{p}_i - y_i)^2$$

  Lower is better. Literally the Mean Squared Error between predicted probabilities and actual `0/1` outcomes. It measures **calibration**: when the model says a group of borrowers has a `25%` chance of default, do roughly `25%` of them actually default? (For reference, blindly predicting `0.2154` for everyone gets a Brier score of $0.2154 \times (1 - 0.2154) = 0.1690$.)
* **`val_best_f1` & `best_thresh`:** Best single classification operating point, plus a subtle calibration check—on well-calibrated models, `best_thresh` naturally lands near the true base rate (`~0.22`).

#### Job 3: Bundling and Saving to Disk (Lines 91-94)
```python
full_pipe = Pipeline(pipe_steps + [("model", model)])
save_path = os.path.join(MODELS_DIR, f"{name}.joblib")
joblib.dump(full_pipe, save_path, compress=3)
model_mb = os.path.getsize(save_path) / (1024 ** 2)
```
* `pipe_steps + [("model", model)]` creates a fresh list linking the already-fitted transformers to the already-fitted model (using `+` avoids modifying `pipe_steps` across loop iterations).
* `joblib.dump(..., compress=3)` writes the whole bundle to `models/<name>.joblib` with fast level-3 zlib compression (which shrinks giant Random Forests by 3-4 times on disk with almost zero slowdown).
* `os.path.getsize(save_path) / (1024 ** 2)` converts bytes into Megabytes (`MiB`) so we can compare storage footprints across models.

#### Job 4: Logging & Returning a Dictionary (Lines 96-118)
Packs all 12 metrics into a flat dictionary, prints a one-line live summary in your terminal so you can watch progress, and returns the dictionary to `main()`.

---

## Part 2: Inside `main()` — The Two Model Tracks (Lines 121-225)

### Track A: The 5 Models on Preprocessed Features (Lines 129-164)

First, we transform `X_train` and `X_val` once into `X_tr_proc` (`140,000 x 147`) and `X_va_proc` (`30,000 x 147`). Then we define 5 models representing every required paradigm:

#### 1. `decision_tree_raw` (Lines 135-137)
```python
DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=42)
```
* **Idea:** One single tree using Gini impurity ($G = 2p(1-p)$) to split borrowers.
* **Strength / Weakness:** Super fast (`3.0s`), tiny (`0.02 MB`), easy to inspect—but a single tree is rigid and can't capture nuanced combinations of 79 credit features without overfitting.

#### 2. `random_forest_raw` (Lines 138-141)
```python
RandomForestClassifier(
    n_estimators=150, max_depth=14, min_samples_leaf=20,
    max_features="sqrt", n_jobs=-1, random_state=42,
)
```
* **Idea (Bagging):** Instead of trusting one tree, train **`150` independent trees in parallel**, each on a slightly different random bootstrap draw of the training rows, and average their predicted probabilities.
* **Why deeper than the single tree (`max_depth=14, min_samples_leaf=20`)?** Averaging many noisy, deep trees cancels out their individual mistakes (slashing variance).
* **What `max_features="sqrt"` does:** At every single split inside every tree, the tree is only allowed to look at a random sample of $\lfloor \sqrt{147} \rfloor = 12$ features instead of all 147. That stops the strongest features (like `int_rate` and `sub_grade`) from forcing all 150 trees to look identical—diverse trees average much better!
* **What `n_jobs=-1` does:** Tells `scikit-learn` to use **all CPU cores** simultaneously (`-1` = every available core), which is why 150 trees trained in just `8.28s`.

#### 3. `adaboost_raw` (Lines 142-145)
```python
AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=2, random_state=42),
    n_estimators=100, learning_rate=0.5, random_state=42,
)
```
* **Idea (Sequential Reweighting):** Unlike Random Forest (parallel independent trees), Boosting trains trees **one after another in a chain**. Every borrower starts with equal weight $W_1(i) = 1/N$. After tree $t$ finishes, AdaBoost computes its weighted error $\epsilon_t$, gives the tree a voting strength $\alpha_t = \frac{1}{2}\ln\left(\frac{1-\epsilon_t}{\epsilon_t}\right)$, and **increases the weights of borrowers it got wrong** via $W_{t+1}(i) \propto W_t(i)\exp(-\alpha_t y_i h_t(x_i))$. The next tree is forced to pay extra attention to those tough borrowers.
* **Why `max_depth=2`?** Boosting wants *weak* (shallow, low-variance) learners. Depth 2 lets each weak tree make up to 4 leaves (capturing 2-way interactions like high interest rate *and* high DTI).
* **Why `learning_rate=0.5`?** Shrinks each tree's vote by half so noisy outliers (like a high-income borrower who randomly defaulted) don't blow up the sample weights.
* **Why did it take `95.71s`?** Because tree $t$ depends on the weights produced by tree $t-1$, it cannot run in parallel across trees—there is no `n_jobs` shortcut.

#### 4. `gradient_boosting_raw` (Lines 146-149)
```python
GradientBoostingClassifier(
    n_estimators=100, learning_rate=0.1, max_depth=3,
    subsample=0.8, random_state=42,
)
```
* **Idea (Sequential Residual Fitting):** Instead of reweighting rows like AdaBoost, Gradient Boosting starts with a constant baseline guess and trains each new shallow tree $f_t(x)$ to directly predict the **mistakes (residuals)** left over by the previous trees:

  $$F^{(t)}(x) = F^{(t-1)}(x) + \nu \cdot f_t(x)$$

  For binary classification with log-loss, each borrower's residual is simply $r_i = y_i - \hat{p}_i$ (actual outcome minus current predicted probability).
* **`learning_rate=0.1` ($\nu$) & `max_depth=3`:** Takes 100 cautious steps of size `0.1` using small depth-3 trees.
* **`subsample=0.8`:** Each new tree only trains on a random 80% slice of borrowers—adds randomness that reduces overfitting and trims runtime by ~20%. (Still took `106.95s` because `scikit-learn`'s classic `GradientBoostingClassifier` searches exact splits single-threaded across all 147 columns.)

#### 5. `xgboost_raw` (Lines 150-154)
```python
XGBClassifier(
    n_estimators=200, learning_rate=0.05, max_depth=5,
    subsample=0.8, colsample_bytree=0.8, tree_method="hist",
    eval_metric="logloss", n_jobs=-1, random_state=42,
)
```
* **Idea (eXtreme Gradient Boosting):** Same core residual-boosting idea as Gradient Boosting, upgraded with three superpowers:
  1. **Second-order math (Gradients + Hessians):** Uses both the slope *and* curvature of the loss function to pick cleaner splits and exact leaf weights.
  2. **Built-in regularization:** Automatically shrinks overly confident leaf weights toward zero so deeper trees (`max_depth=5`) don't immediately overfit.
  3. **Speed (`tree_method="hist"` + `n_jobs=-1`):** Instead of sorting 140,000 exact floating-point numbers per column at every split, `"hist"` buckets each continuous feature into **256 histogram bins** once and scans across all CPU cores in parallel.
* **`colsample_bytree=0.8`:** Borrows Random Forest's column-subsampling trick—each tree only sees a random 80% of the 147 features.
* **`eval_metric="logloss"`:** Tells XGBoost to monitor binary log-loss.

---

### Track B: PCA Compression + Controlled Comparison (Lines 166-208)

```python
pca = PCA(n_components=0.95, random_state=42)
X_tr_pca = pca.fit_transform(X_tr_proc).astype(np.float32)
X_va_pca = pca.transform(X_va_proc).astype(np.float32)
```

**What PCA actually does (in plain English):**
Many of our 147 columns overlap heavily—for example, `revol_bal`, `total_rev_hi_lim`, `tot_cur_bal`, and `avg_cur_bal` all measure overlapping slices of a borrower's debt. **PCA (Principal Component Analysis)** rotates the coordinate axes into brand-new perpendicular directions called **Principal Components**, ordered from the direction where borrowers vary the most (`PC1`) down to pure noise (`PC147`).

* **Why `n_components=0.95`?** Passing a decimal between `0` and `1` tells `scikit-learn`: *"Keep just enough principal components to preserve at least 95% of the total information (variance) in the dataset, and throw away the rest."* On our 147-column matrix, PCA compressed 147 features all the way down to **49 components** (retaining `95.05%` of variance) in just `0.23s`!
* **Leakage rule:** Notice `pca.fit_transform(X_tr_proc)` learns the new coordinate axes strictly from training data, while `pca.transform(X_va_proc)` projects the validation set onto those exact same frozen axes.
* **`np.save(..., pca.explained_variance_ratio_)`:** Saves the variance share of all 49 components so we can easily plot the PCA scree / cumulative variance graph later without re-fitting.

Then we train **3 models** (`pca_decision_tree`, `pca_random_forest`, `pca_xgboost`) with the **exact same hyperparameters** as Track A, bundling `[("prep", preprocessor), ("pca", pca)]` into their saved pipelines. Keeping every hyperparameter identical makes this a clean, fair scientific comparison: the *only* difference between Track A and Track B is 147 raw features vs. 49 PCA components.

---

## Reading Your Actual Baseline Leaderboard

Here is the real table your run produced (sorted by Validation ROC-AUC):

| Model | Train AUC | Val AUC | Overfit Gap | Val PR-AUC | Log-Loss | Brier | Best F1 (@ Thresh) | Fit Time | Latency (ms/1k) | Disk Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`xgboost_raw`** | 0.7652 | **0.7344** | `+0.0309` | **0.4320** | **0.4597** | **0.1481** | **0.4683** (`0.219`) | 5.77 s | 0.33 | 0.17 MB |
| **`gradient_boosting_raw`** | 0.7417 | 0.7315 | `+0.0102` | 0.4272 | 0.4615 | 0.1488 | 0.4657 (`0.220`) | 106.95 s | 1.95 | 0.05 MB |
| **`random_forest_raw`** | 0.8319 | 0.7275 | **`+0.1043`** | 0.4223 | 0.4640 | 0.1497 | 0.4614 (`0.227`) | 8.28 s | 2.92 | **13.40 MB** |
| **`pca_xgboost`** | 0.7646 | 0.7270 | `+0.0376` | 0.4208 | 0.4641 | 0.1496 | 0.4625 (`0.241`) | 3.43 s | 0.27 | 0.20 MB |
| **`adaboost_raw`** | 0.7316 | 0.7267 | `+0.0049` | 0.4186 | **0.5088** | **0.1644** | 0.4584 (`0.361`) | 95.71 s | 6.74 | 0.03 MB |
| **`pca_random_forest`** | 0.8534 | 0.7211 | `+0.1323` | 0.4144 | 0.4695 | 0.1513 | 0.4598 (`0.234`) | 15.61 s | 2.15 | 11.41 MB |
| **`decision_tree_raw`** | 0.7360 | 0.7088 | `+0.0272` | 0.3894 | 0.4744 | 0.1532 | 0.4486 (`0.213`) | 3.00 s | 0.11 | 0.02 MB |
| **`pca_decision_tree`** | 0.7308 | 0.7001 | `+0.0307` | 0.3755 | 0.4806 | 0.1552 | 0.4442 (`0.234`) | 5.08 s | 0.07 | 0.05 MB |

### Four Big Takeaways From This Table

1. **The ranking matches ML theory to the letter:** `XGBoost > Gradient Boosting > Random Forest > AdaBoost > Decision Tree`.
2. **XGBoost crushes efficiency:** It beat sklearn's `GradientBoosting` while running **18.5 times faster** (`5.77s` vs `106.95s`) and beat `Random Forest` while taking **79 times less disk space** (`0.17 MB` vs `13.40 MB`).
3. **Why PCA slightly hurt tree models:** Every PCA model scored `0.006` to `0.009` lower than its raw counterpart (`0.7270` vs `0.7344` for XGBoost). Why? Trees excel at sharp single-feature thresholds like *"is `int_rate` > 14%?"*. PCA mixes all 147 features together into dense linear combinations, forcing trees to carve clumsy staircases to recreate simple rules. Still, `pca_xgboost` compressed features by **3x** (`147 -> 49`) and trained faster (`3.43s` vs `5.77s`) while retaining ~99% of the AUC.
4. **Two glaring diagnostic clues for Phase 2 Tuning:**
   * **Random Forest is overfitting badly** (`Train 0.8319` vs `Val 0.7275`, gap `+0.1043`) -> we need larger `min_samples_leaf` and better `max_features`.
   * **AdaBoost is miscalibrated** (`Log-Loss = 0.5088`, `Brier = 0.1644`, `best_thresh = 0.361` instead of `~0.22`) because exponential loss distorts raw probabilities even when ranking (`0.7267` AUC) is decent.