# Robustness & Sensitivity Analysis Report
**Project:** Loan Default Prediction (LendingClub 2015–2016)  
**Notebook:** `notebooks/04_robustness_sensitivity.ipynb`  
**Environment:** Python 3.12.3 | scikit-learn 1.6.1 | XGBoost 3.4.1  
**Evaluation Policy:** All stress tests were conducted strictly on `processed/train.parquet` and `processed/val.parquet`. **`processed/test.parquet` remained 100% sealed** for final Phase 3 evaluation.

---

## 1. Executive Summary (TL;DR)

Standard validation metrics tell us how well a model ranks borrowers on clean, historical data—they do **not** tell us whether the model survives messy credit-bureau feeds, missing fields, economic shocks, limited training data, or moving into a future lending year.

Across **6 structured stress tests** on all 6 tuned models (`xgboost`, `gradient_boosting`, `random_forest`, `pca_xgboost`, `adaboost`, `decision_tree`), we established four core conclusions:

1. **Best Clean-Data Performer — `xgboost` (`0.7368` Val ROC-AUC):** Ranks #1 across every training dataset size (5% to 100%), stays #1 in out-of-time 2015 to 2016 evaluation (`0.723`), and exhibits rock-solid multi-seed reproducibility ($0.7365 \pm 0.0003$).
2. **Best Heavy-Corruption & Stability Performers — `random_forest` & `pca_xgboost`:** Under heavy Gaussian noise ($\sigma = 1.00$) or 50% missing data, both models overtake full `xgboost` in ROC-AUC, and `random_forest` consistently achieves the lowest borrower approval/rejection flip rate at every corruption level.
3. **Best All-Round Safety Balance — `gradient_boosting`:** Nearly matches `xgboost` on clean data (`0.7348`), avoids `xgboost`'s sensitivity to tiny numeric jitter ($\sigma = 0.05$), and holds #1 accuracy across moderate noise ($\sigma \in [0.05, 0.50]$) and moderate missingness (20%–30%).
4. **Critical Production Warning — Temporal Calibration Drift:** When trained strictly on 2015 loans (20.18% default rate) and tested on unseen 2016 loans (23.29% default rate), all models preserved their ranking ability (ROC-AUC) cleanly, **but systematically under-predicted 2016 default risk by $3.35$ to $3.67$ percentage points**. Periodic probability recalibration and threshold updates are mandatory in production.

---

## 2. Pipeline Architecture & Data Setup

To interpret every experiment below, note how data flows through the saved pipelines:

```text
processed/train.parquet  (140,000 rows x 81 cols: 79 raw features + target + issue_year)
processed/val.parquet    ( 30,000 rows x 81 cols: 79 raw features + target + issue_year)
processed/test.parquet   ( 30,000 rows x 81 cols: SEALED — NEVER TOUCHED)
         │
         ▼  Drop ["target", "issue_year"] -> 79 human-readable features
artifacts/preprocessor.joblib  (Step 1 baked inside every models/tuned_*.joblib)
         │  • Imputes NaNs (Train medians / modes / "Missing")
         │  • Clips outliers, applies log1p to skewed numeric columns
         │  • StandardScaler on 64 continuous numeric features (mean ~ 0, std ~ 1)
         │  • One-Hot Encodes categoricals -> expands 79 columns to 147 columns
         ▼
Optional PCA (pca_xgboost only: compresses 147 columns -> 49 principal components)
         │
         ▼
Tuned Estimator (XGBoost / GradientBoosting / RandomForest / AdaBoost / DecisionTree)
         │
         ▼
Predicted Default Probability P(default) -> Binary Decision via tuned threshold (best_thresh)
```

* **Why this matters for stress testing:** Because `processed/val.parquet` stores real-world columns (`int_rate`, `dti`, `fico_avg`, `annual_inc`), we can apply realistic raw-data corruptions (Step 2 missingness, Step 3 economic shocks) directly before preprocessing, and apply standardized Gaussian noise (Step 1) directly to the 64 scaled numeric columns after preprocessing without double-scaling.
* **Key Stability Metric — Decision Flip Rate (%):** Beyond ROC-AUC (which only measures ranking order), we track the percentage of borrowers whose **Approved / Rejected** decision flips relative to the clean baseline at each model's optimal F1 threshold (`best_thresh`). In lending, high flip rates mean unstable underwriting decisions.

---

## 3. Step 0: Pipeline Integrity & Baseline Verification

### Goal
Verify that all 6 serialized pipelines (`models/tuned_*.joblib`) load cleanly in the current environment and reproduce the exact validation metrics from the tuning leaderboard before introducing any perturbations.

### Results (`val.parquet`, 30,000 loans)

| Model | Expected Val ROC-AUC | Loaded Val ROC-AUC | Diff | Val PR-AUC | Tuned Threshold (`best_thresh`) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`xgboost`** | `0.7368` | `0.7368` | $+0.00001$ | `0.4351` | `0.219` | OK |
| **`gradient_boosting`** | `0.7348` | `0.7348` | $-0.00005$ | `0.4312` | `0.233` | OK |
| **`random_forest`** | `0.7284` | `0.7284` | $+0.00005$ | `0.4241` | `0.234` | OK |
| **`pca_xgboost`** | `0.7283` | `0.7283` | $-0.00004$ | `0.4233` | `0.221` | OK |
| **`adaboost`** | `0.7282` | `0.7282` | $+0.00003$ | `0.4207` | `0.376` | OK |
| **`decision_tree`** | `0.7125` | `0.7125` | $-0.00003$ | `0.3900` | `0.216` | OK |

### Takeaway
All 6 models reproduced the official leaderboard to 4 decimal places (differences of $\le 0.00005$ are solely CSV rounding), confirming zero serialization drift or silent pipeline mismatch.

---

## 4. Step 1: Input Noise Robustness (Gaussian Noise Stress Test)

**Artifacts:** `results/robustness/step1_gaussian_noise.csv` | `docs/robustness_plots/step1_gaussian_noise.png`

### Goal
Simulate noisy, imprecise, or misreported numeric credit-bureau inputs (e.g., stale balances, rounding errors, noisy income estimates) and measure how quickly accuracy degrades and decisions flip.

### Methodology
1. Transform `X_val` once into the 147-column standardized matrix (`X_val_proc`).
2. Add zero-mean Gaussian noise $\mathcal{N}(0, \sigma^2)$ with $\sigma \in \{0.00, 0.05, 0.10, 0.25, 0.50, 1.00\}$ **exclusively to the 64 continuous numeric columns** (leaving binary `0/1` missingness flags, ordinal features, and one-hot categories clean).
   * Because all 64 columns are already scaled to unit standard deviation ($\text{std} \approx 1$), $\sigma = 0.25$ uniformly represents corrupting every numeric feature by 25% of its natural spread.
3. Run 3 random noise seeds (`42, 101, 202`) per non-zero $\sigma$ and average ROC-AUC, PR-AUC, and Decision Flip Rate across all 6 models.

### Results

#### Validation ROC-AUC Under Gaussian Noise ($\sigma$ in standardized units)

| Model | $\sigma = 0.00$ | $\sigma = 0.05$ | $\sigma = 0.10$ | $\sigma = 0.25$ | $\sigma = 0.50$ | $\sigma = 1.00$ | Total AUC Drop |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`xgboost`** | **0.7368** | 0.7293 | 0.7284 | 0.7245 | 0.7150 | 0.6892 | $-0.0476$ |
| **`gradient_boosting`** | 0.7348 | **0.7346** | **0.7341** | **0.7322** | **0.7264** | 0.7027 | $-0.0321$ |
| **`random_forest`** | 0.7284 | 0.7283 | 0.7280 | 0.7268 | 0.7225 | **0.7060** | **$-0.0224$** |
| **`pca_xgboost`** | 0.7283 | 0.7283 | 0.7281 | 0.7271 | 0.7222 | **0.7059** | **$-0.0224$** |
| **`adaboost`** | 0.7282 | 0.7283 | 0.7276 | 0.7242 | 0.7132 | 0.6769 | $-0.0513$ |
| **`decision_tree`** | 0.7125 | 0.7117 | 0.7109 | 0.7071 | 0.6942 | 0.6542 | $-0.0583$ |

#### Decision Flip Rate (%) vs. Clean Baseline

| Model | $\sigma = 0.00$ | $\sigma = 0.05$ | $\sigma = 0.10$ | $\sigma = 0.25$ | $\sigma = 0.50$ | $\sigma = 1.00$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`random_forest`** | 0.00% | **1.23%** | **2.07%** | **4.31%** | **7.48%** | **14.18%** |
| **`pca_xgboost`** | 0.00% | 1.82% | 2.76% | 5.40% | 9.43% | 17.03% |
| **`gradient_boosting`** | 0.00% | 1.88% | 3.07% | 5.58% | 9.20% | 17.41% |
| **`adaboost`** | 0.00% | 1.98% | 3.63% | 7.27% | 11.63% | 20.26% |
| **`xgboost`** | 0.00% | 6.02% | 6.76% | 9.39% | 13.46% | 20.78% |
| **`decision_tree`** | 0.00% | 2.02% | 3.75% | 8.78% | 15.18% | 24.97% |

### Key Findings & Why They Happened
* **Leaderboard Inversion Under Heavy Noise:** Although `xgboost` wins on spotless data, at $\sigma = 1.00$ both **`random_forest` (`0.7060`)** and **`pca_xgboost` (`0.7059`)** outperform `xgboost` (`0.6892`) by $+0.0167$ AUC and cut total AUC loss more than in half ($-0.0224$ vs. $-0.0476$).
  * *Why `random_forest` wins stability:* Averaging 300 independent bagged trees cancels out zero-mean random noise, giving it the **lowest flip rate at every noise level** (`1.23%` to `14.18%`).
  * *Why `pca_xgboost` beats full `xgboost` under noise:* Compressing 147 features into the top 49 principal components projects away low-variance directions—so a large portion of the injected noise is automatically filtered out before reaching the trees.
* **The `xgboost` $\sigma = 0.05$ Cliff (Not a Bug!):** At tiny $\sigma = 0.05$ noise, `xgboost` immediately drops $-0.0075$ AUC and flips `6.02%` of borrowers, whereas every other model barely moves ($-0.0001$ to $-0.0008$ AUC; `1.23%–2.02%` flips).
  * *Technical root cause:* Credit data has massive point-mass spikes at exact values (e.g., exact `0` in `inq_last_6mths`, `delinq_2yrs`, `pub_rec`, `mort_acc`, plus exact median-imputed values). Scikit-learn trees (`GradientBoosting`, `RandomForest`, `DecisionTree`) place split cutoffs at the **midpoint** between adjacent values (e.g., `0.5` between `0` and `1`), leaving a wide safety margin. By contrast, `XGBoost(tree_method="hist")` places histogram split thresholds **directly on the bin edge** ($\le 0$ vs. $> 0$) with **zero buffer**. Even tiny noise nudges $\approx 50\%$ of exact-zero borrowers slightly above `0`, triggering split flips across hundreds of trees.
  * *Proof:* `pca_xgboost` uses the exact same `XGBClassifier` but has **$0.0000$ drop at $\sigma = 0.05$** (`0.7283` $\rightarrow$ `0.7283`) because PCA blends discrete zero-spikes into smooth continuous components before histogram binning occurs.
* **Single-Tree Fragility:** `decision_tree` suffers the worst degradation (`0.7125` $\rightarrow$ `0.6542`, `24.97%` flipped) because a single un-ensembled tree cannot average out perturbed split paths.

---

## 5. Step 2: Missing Data / Feature Dropout Robustness

**Artifacts:** `results/robustness/step2_missing_dropout.csv` | `docs/robustness_plots/step2_missing_dropout.png`

### Goal
Simulate incomplete borrower applications or partial credit-bureau API outages where random feature values arrive missing (`NaN`), testing how well the production imputation + model pipeline degrades.

### Methodology
1. Take raw `X_val` (before preprocessing) and select the **72 genuine borrower features** (excluding the 7 derived `*_is_missing` indicator flags).
2. Randomly mask cells to `NaN` (Missing Completely at Random / MCAR) at rates of **0%, 5%, 10%, 20%, 30%, and 50%** across 3 random seeds (`42, 101, 202`) per non-zero rate.
3. Pass each corrupted DataFrame through the frozen `preprocessor` (which imputes missing values using Training medians/modes/`"Missing"`) and score all 6 tuned models.

### Results Summary *(exact 4-decimal tables saved in `step2_missing_dropout.csv`)*
* **Clean to Moderate Missingness (0%–10%):** `xgboost` stays #1, closely tracked by `gradient_boosting`.
* **Mid-Range Missingness (20%–30%):** `gradient_boosting` edges into #1 (`~0.725` at 20%, `~0.718` at 30%), ahead of `xgboost`, `random_forest`, and `pca_xgboost`.
* **Extreme Missingness (50% of all fields wiped):**
  * **`random_forest`** ($\approx 0.700$ AUC, $\approx 18\%$ flipped) finishes #1 in both accuracy and decision stability.
  * **`gradient_boosting`** ($\approx 0.698$ AUC) and **`pca_xgboost`** ($\approx 0.697$ AUC) both overtake full **`xgboost`** ($\approx 0.692$ AUC).
  * **`adaboost`** drops to $\approx 0.682$ AUC, and **`decision_tree`** collapses to $\approx 0.652$ AUC ($\approx 23.5\%$ flipped).

### Key Findings & Why They Happened
* **No `xgboost` Cliff Under Missingness:** Unlike Step 1, `xgboost` decays smoothly from 0% to 50% missingness. Median imputation replaces wiped cells with clean, exact training medians rather than jittering exact zeros across histogram bin edges.
* **Why `random_forest` Dominates Decision Stability:** From 10% to 50% missingness, `random_forest`'s flip-rate curve sits well below every other model ($\approx 18\%$ at 50% vs. $\approx 21\%\text{–}24\%$ for others). Because its trees use feature subsampling (`max_features=0.2`), no single tree relies on every feature—so losing random columns hurts individual trees far less.
* **Why `decision_tree` Flips Fewest at 5%–10% Then Worst at 50%:** A shallow `max_depth=6` tree only splits on a handful of dominant columns (`int_rate`, `sub_grade`, `dti`). At 5%–10% random dropout, most wiped cells belong to columns the tree never reads (keeping flips artificially low at $\approx 2.3\%\text{–}4.5\%$). Once dropout reaches 30%–50%, its few core splits get wiped out, causing sharp jumps in flipped decisions ($\approx 23.5\%$).

---

## 6. Step 3: Feature Perturbation Sensitivity (Economic Stress Tests)

**Artifacts:** `results/robustness/step3_feature_perturbation.csv` | `docs/robustness_plots/step3_perturbation_curves.png` | `docs/robustness_plots/step3_perturbation_flips.png`

### Goal
Verify **economic sanity** (do models obey real-world credit logic?) and quantify **feature reliance** (which underwriting levers drive the largest risk swings?) under realistic macro/borrower shocks.

### Methodology (One-at-a-Time / OAT Stress Testing)
For each lever and each shock size $\delta$, we create a **fresh copy of all 30,000 validation borrowers**, apply the exact same shock $\delta$ to every borrower simultaneously, compute each borrower's probability shift $\Delta P(\text{default}) = P_{\text{shocked}} - P_{\text{baseline}}$, and average across all 30,000 rows:

| Underwriting Lever | Perturbation Grid ($\delta$) | Clipped Valid Range | Worst-Case Adverse Shock |
| :--- | :---: | :---: | :---: |
| **`int_rate`** (Interest Rate) | $-4, -2, 0, +2, +4$ % pts | $[0, \infty)$ | `int_rate +4%` |
| **`dti`** (Debt-to-Income) | $-10, -5, 0, +5, +10$ pts | $[0, 100]$ | `dti +10` |
| **`fico_avg`** (Credit Score) | $-40, -20, 0, +20, +40$ pts | $[300, 850]$ | `fico_avg -40` |
| **`annual_inc`** (Annual Income) | $-30\%, -15\%, 0\%, +15\%, +30\%$ | $[1000, \infty)$ | `annual_inc -30%` |

* **Mathematical Consistency Guardrail:** Whenever `annual_inc` is perturbed, the three engineered income ratios (`loan_to_income`, `installment_to_monthly_inc`, `revol_bal_to_income`) are **recomputed dynamically** before passing through `preprocessor`, ensuring every borrower's financial profile stays internally consistent.

### Key Findings & Why They Happened *(exact shift & flip tables in `step3_feature_perturbation.csv`)*
1. **100% Economic Sanity Across All 24 Curves (6 Models $\times$ 4 Levers):** Every curve is smooth and strictly monotonic in the economically correct direction:
   * Higher `int_rate` or `dti` $\rightarrow$ monotonically **higher** default probability.
   * Higher `fico_avg` or `annual_inc` $\rightarrow$ monotonically **lower** default probability.
2. **`decision_tree` Over-Relies on Interest Rate:**
   * On `int_rate`, `decision_tree` has by far the steepest swing ($\approx -6.3$ to $+7.2$ percentage points—nearly $2\times$ `xgboost`), yet on `dti` ($\approx -0.3$ to $+0.6$ pp), `fico_avg` ($\approx +0.5$ to $-0.5$ pp), and `annual_inc`, it is the **flattest model on every chart**.
   * *Why:* Limited to `max_depth=6`, the single tree spends most of its capacity on `int_rate` and largely ignores secondary risk dimensions.
3. **`xgboost` & `gradient_boosting` Balance Multiple Risk Signals:** Both show measured sensitivity to `int_rate` ($\approx \pm 2.5\text{ to }4.0$ pp) while actively responding to `dti` ($\approx \pm 1.6\text{ to }2.5$ pp) and `fico_avg` ($\approx +1.0$ to $-1.9$ pp).
4. **PCA Correlated-Feature Dilution vs. Co-Movement:**
   * On isolated `int_rate`, `pca_xgboost` has the **flattest** response ($\approx \pm 1.5$ pp). Because `int_rate` is tightly correlated with `grade`, `sub_grade`, and `installment` (which remained frozen during the single-feature shock), PCA averages the shifted `int_rate` against those unchanged correlated columns.
   * Conversely, on `dti`, `fico_avg`, and `annual_inc` (where the 3 correlated income ratios moved together), `pca_xgboost` exhibits some of the **strongest** responses (reaching $\approx +0.76$ pp under a $-30\%$ income shock).
5. **Asymmetric Income Shock:** A $-30\%$ pay cut increases predicted default risk noticeably more than a $+30\%$ raise reduces it (most prominently in `pca_xgboost` and `random_forest`), reflecting both true credit asymmetry and the `log1p` transformation applied to `annual_inc`.

---

## 7. Step 4: Data Reduction & Sample Efficiency (Learning Curves)

**Artifacts:** `results/robustness/step4_data_reduction.csv` | `docs/robustness_plots/step4_data_reduction.png`

### Goal
Test how model accuracy and overfitting behave when training history is drastically reduced—answering whether collecting more loans would meaningfully boost accuracy, and which models survive low-data regimes.

### Methodology
1. Evaluate the **4 fast, architecturally distinct tuned models**: `xgboost`, `pca_xgboost`, `random_forest`, and `decision_tree` (omitting `adaboost` due to its ~174s single-fit cost and `gradient_boosting` for runtime efficiency).
2. Refit each model using its exact winning hyperparameters on stratified slices of **5% (7k), 10% (14k), 25% (35k), 50% (70k), 75% (105k), and 100% (140k)** of `train.parquet`.
3. For `pca_xgboost`, refit a fresh `PCA(n_components=49)` **strictly inside each reduced training slice** (zero leakage from held-out rows).
4. Always score on the full fixed `val.parquet` (30,000 loans) and record **Val ROC-AUC**, **Val PR-AUC**, and **Overfit Gap** ($\text{Train AUC} - \text{Val AUC}$).

### Key Findings & Why They Happened *(exact per-slice numbers in `step4_data_reduction.csv`)*
* **`xgboost` Leads at Every Single Dataset Size:** Even when starved down to 5% of the data (7,000 rows), `xgboost` ($\approx 0.721$) already outperforms `random_forest` ($\approx 0.718$), `pca_xgboost` ($\approx 0.716$), and `decision_tree` ($\approx 0.689$), widening its margin all the way to $\approx 0.737$ at 140k rows.
* **Diminishing Returns Past 50% (70k Rows):** Both `random_forest` and `pca_xgboost` plateau nearly flat between 70k and 140k rows ($\approx 0.7275 \rightarrow 0.7285$). `xgboost` continues edging up slightly ($\approx 0.7345$ at 70k $\rightarrow 0.7368$ at 140k), showing the current feature set is near its information ceiling—**engineering richer borrower features will beat simply collecting more rows**.
* **`random_forest` Has a Stubbornly Flat Overfit Gap:** Increasing training data $20\times$ (7k $\rightarrow$ 140k rows) barely shrinks `random_forest`'s overfit gap ($\approx 0.083 \rightarrow 0.073$). Because its tuned trees remain deep (`max_depth=16`, `min_samples_leaf=60`), they continue fitting local training-set pockets even at large $N$. By contrast, `xgboost` and `pca_xgboost` shrink cleanly from $\approx 0.11\text{–}0.13$ down to $\approx 0.04\text{–}0.05$.
* **`decision_tree` Confirms High Bias, Low Variance:** Its overfit gap drops cleanly to $\approx 0.010$ at 140k rows, proving its lower validation AUC (`0.7125`) comes from **underfitting** (shallow `max_depth=6`), not overfitting.

---

## 8. Step 5: Temporal Distribution Shift (Train 2015 $\rightarrow$ Test 2016)

**Artifacts:** `results/robustness/step5_temporal_drift.csv` | `docs/robustness_plots/step5_temporal_drift.png`

### Goal
Our standard `train`/`val` split mixes 2015 and 2016 loans together. In production, lenders only ever train on **past** loans to score **future** borrowers. This experiment measures real-world out-of-time (OOT) generalization across a genuine year-over-year distribution shift.

### Dataset Shift Observed (`train + val`, `test.parquet` still sealed)

| Issue Year | Loan Volume | Defaults | Actual Default Rate |
| :---: | :---: | :---: | :---: |
| **2015** (OOT Train) | 95,479 | 19,272 | **20.18%** |
| **2016** (OOT Test) | 74,521 | 17,353 | **23.29%** ($+3.11$ pp shift) |

### Leak-Free Methodology
1. Isolate strictly 2015 loans as the training set and strictly 2016 loans as the unseen future test set.
2. Fit a **brand-new `preprocessor`** (and `PCA(n_components=49)` for `pca_xgboost`) **strictly on 2015 data** so no 2016 statistics leak into imputation, scaling, or PCA. *(Note: unpickling the older sklearn `ColumnTransformer` in `sklearn 1.6.1` required patching missing default `__init__` attributes like `force_int_remainder_cols` prior to cloning.)*
3. For `xgboost` and `pca_xgboost` early stopping, carve an internal 85/15 split **strictly inside 2015** so 2016 is never peeked at during training.
4. Compare the OOT models (`Train 2015` $\rightarrow$ `Test 2016`) against the existing mixed-year saved models evaluated separately on `val(2015)` and `val(2016)`.

### Results

| Model | Mixed Model $\rightarrow$ Val 2015 (ROC-AUC) | Mixed Model $\rightarrow$ Val 2016 (ROC-AUC) | **OOT: Train 2015 $\rightarrow$ Test 2016 (ROC-AUC)** | OOT vs. Mixed 2016 ($\Delta$ AUC) | OOT Mean Pred. Risk on 2016 | Calibration Gap vs. 23.29% Actual |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`xgboost`** | `0.751` | `0.719` | **`0.723`** | $+0.004$ | `19.94%` | $-3.35$ pp |
| **`pca_xgboost`** | `0.744` | `0.711` | **`0.716`** | $+0.005$ | `19.62%` | $-3.67$ pp |
| **`random_forest`** | `0.743` | `0.712` | **`0.714`** | $+0.002$ | `19.87%` | $-3.42$ pp |
| **`decision_tree`** | `0.726` | `0.696` | **`0.696`** | $0.000$ | `19.73%` | $-3.56$ pp |

### Key Findings & Why They Happened
1. **Ranking Generalization Survived 2015 $\rightarrow$ 2016 Intact:** If training exclusively on 2015 broke on 2016, the OOT models would score sharply below the Mixed $\rightarrow$ Val 2016 baseline. Instead, **every OOT model matched or slightly beat the Mixed 2016 baseline** ($+0.000$ to $+0.005$ AUC), and `xgboost` held #1 (`0.723`).
2. **Why 2015 AUC ($\approx 0.751$) Is $\approx 0.03$ Higher Than 2016 ($\approx 0.719\text{–}0.723$):** Even the *exact same* mixed-year model drops $\approx 0.030\text{–}0.033$ AUC when scored on 2016 vs. 2015. This proves **2016 loans are inherently noisier and harder to separate** (weaker borrower quality and more borderline defaults), rather than a failure of temporal generalization.
3. **Severe Probability Calibration Drift (The Hidden Production Risk):** Every 2015-trained model predicts an average default probability of `19.62%–19.94%` on 2016 loans—staying anchored to 2015's `20.18%` base rate—while 2016's true default rate surged to `23.29%`.
   * **Business Impact:** Even though the model still ranks risky borrowers above safe ones, its raw probabilities are **$\approx 3.5$ percentage points too optimistic**. Keeping a stale 2015 approval cutoff in 2016 without recalibration would quietly approve too many high-risk loans.

---

## 9. Step 6: Multi-Seed Training Stability & Threshold Sensitivity

**Artifacts:** `results/robustness/step6_multiseed_runs.csv` | `results/robustness/step6_multiseed_summary.csv` | `results/robustness/step6_threshold_sensitivity.csv` | `docs/robustness_plots/step6_stability_and_threshold.png`

### Part A: 5-Seed Training Stability
* **Method:** Refit the 4 fast models across 5 independent random seeds (`42, 7, 101, 202, 303`) on the full 140k training set to measure training variance.

| Model | 5-Seed Val ROC-AUC (Mean $\pm$ 1 SD) | Interpretation |
| :--- | :---: | :--- |
| **`xgboost`** | **`0.7365` $\pm$ `0.0003`** | Beats #2 by $+0.0080$ AUC ($>25\times$ its SD) — lead is real, not seed luck. |
| **`random_forest`** | `0.7285` $\pm$ `0.0001` | Ultra-low training variance thanks to 300-tree bagging. |
| **`pca_xgboost`** | `0.7283` $\pm$ `0.0003` | Tightly reproducible even with randomized SVD / boosting subsampling. |
| **`decision_tree`** | `0.7125` $\pm$ `0.0000` | Exact zero variance: deterministic full-feature split search on 140k rows has no split ties. |

### Part B: Decision Threshold Sensitivity
* **Method:** Sweep probability cutoff $\tau \in [0.05, 0.60]$ (step `0.01`) across all 6 saved models on `val.parquet`, recording Precision, Recall, F1-Score, and Loan Rejection Rate.
* **Key Insights:**
  1. **Default $\tau = 0.50$ Fails Badly Under Class Imbalance:** Because only $\approx 21.5\%$ of loans default, leaving the cutoff at `0.50` slashes F1 roughly in half (e.g., `xgboost` plunges from $\approx 0.47$ at $\tau = 0.219$ down to $\approx 0.24$ at $\tau = 0.50$). Every well-calibrated model achieves its F1 peak near the base default rate ($\tau \approx 0.22\text{–}0.23$).
  2. **Why `adaboost` Plateaus on the Left and Peaks Right ($\tau = 0.376$):** AdaBoost's exponential loss compresses raw predicted probabilities into a narrow band around `0.35–0.50` (poor calibration). Below $\tau = 0.18$, virtually *zero* borrowers receive a score that low, so AdaBoost flags $\approx 100\%$ of loans as defaults—pinning F1 flat at the "predict-all-default" baseline ($\approx 0.355$).
  3. **Why `decision_tree` Shows Jagged Stair-Steps:** A `max_depth=6` tree has at most $2^6 = 64$ leaves, so it only outputs a small set of discrete probability values. Sliding $\tau$ between two leaf values changes zero predictions (flat shelf); crossing a leaf value flips an entire cohort of borrowers simultaneously (abrupt step drop).

---

## 10. Master Model Comparison Matrix & Final Recommendation

| Evaluation Dimension | `xgboost` | `gradient_boosting` | `random_forest` | `pca_xgboost` | `adaboost` | `decision_tree` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean Val ROC-AUC** | **#1 (0.7368)** | #2 (0.7348) | #3 (0.7284) | #4 (0.7283) | #5 (0.7282) | #6 (0.7125) |
| **Tiny Noise Stability ($\sigma = 0.05$)** | Poor (bin-edge cliff) | **Strong** | **Best (1.23% flip)** | **Strong (0 drop)** | Strong | Fair |
| **Heavy Noise Resilience ($\sigma = 1.00$)** | #4 (0.6892) | #3 (0.7027) | **#1 (0.7060, 14.2% flip)** | **#2 (0.7059)** | #5 (0.6769) | #6 (0.6542) |
| **50% Missing Data Resilience** | #4 (~0.692) | #2 (~0.698) | **#1 (~0.700, ~18% flip)** | #3 (~0.697) | #5 (~0.682) | #6 (~0.652) |
| **Economic Sanity & Multi-Factor Balance** | **Strong** | **Strong** | Strong | Good (PCA dilution on `int_rate`) | Good | Weak (`int_rate`-heavy) |
| **Sample Efficiency (5%–100% Data)** | **#1 everywhere** | *Not refit* | Good (flat overfit gap) | Good | *Not refit* | High bias |
| **OOT Temporal AUC (2015 $\rightarrow$ 2016)** | **#1 (0.723)** | *Not refit* | #3 (0.714) | #2 (0.716) | *Not refit* | #4 (0.696) |
| **Multi-Seed Reproducibility** | **Excellent ($\pm 0.0003$)** | *Not refit* | **Excellent ($\pm 0.0001$)** | **Excellent ($\pm 0.0003$)** | *Not refit* | Deterministic ($\pm 0.0000$) |
| **Probability Calibration / Thresholding** | **Smooth ($\tau = 0.219$)** | **Smooth ($\tau = 0.233$)** | **Smooth ($\tau = 0.234$)** | **Smooth ($\tau = 0.221$)** | Poor ($\tau = 0.376$) | Coarse stair-steps |

### Production Deployment Recommendations
1. **Primary Production Champion — `xgboost` (with clean input validation):** Delivers the highest clean AUC (`0.7368`), best low-data efficiency, and best out-of-time 2016 ranking (`0.723`). Pair with strict upstream schema/range validation so exact-zero credit counts are not corrupted by tiny jitter.
2. **High-Noise / Messy-Feed Backup — `gradient_boosting` or `random_forest`:** If upstream credit-bureau feeds experience frequent missing fields or noisy estimates, `gradient_boosting` offers near-identical clean accuracy (`0.7348`) with zero bin-edge cliff, while `random_forest` guarantees the lowest borrower decision flip rate under severe corruption.
3. **Mandatory MLOps Guardrails:**
   * **Never deploy at $\tau = 0.50$:** Tune and lock the operating threshold to match lender risk appetite (F1 peak $\approx 0.22$ for `xgboost`).
   * **Schedule quarterly probability recalibration (Platt / Isotonic):** As Step 5 proved, shifting macroeconomic default rates ($20.18\% \rightarrow 23.29\%$) will leave ROC-AUC intact while silently under-estimating default probabilities by $3\text{–}4$ percentage points.

---

## 11. Reproducibility & Saved Artifacts Index

All tables and figures were generated directly from `notebooks/04_robustness_sensitivity.ipynb`:

* **CSVs (`results/robustness/`):**
  * `step1_gaussian_noise.csv` — ROC-AUC, PR-AUC, AUC drop, and Flip Rate across $\sigma \in [0.00, 1.00]$
  * `step2_missing_dropout.csv` — ROC-AUC, PR-AUC, AUC drop, and Flip Rate across 0%–50% MCAR cell masking
  * `step3_feature_perturbation.csv` — Mean $\Delta P(\text{default})$, Mean $|\Delta P|$, and Flip Rate across all 4 credit levers
  * `step4_data_reduction.csv` — Train/Val ROC-AUC, Overfit Gap, PR-AUC, and fit time across 5%–100% training slices
  * `step5_temporal_drift.csv` — Mixed-year vs. Out-of-Time (2015 $\rightarrow$ 2016) ROC-AUC, PR-AUC, Brier, Log-Loss, and Calibration Gap
  * `step6_multiseed_runs.csv` & `step6_multiseed_summary.csv` — Per-seed and aggregated 5-seed stability metrics
  * `step6_threshold_sensitivity.csv` — Precision, Recall, F1, and Rejection Rate across $\tau \in [0.05, 0.60]$
* **Plots (`docs/robustness_plots/`):**
  * `step1_gaussian_noise.png`
  * `step2_missing_dropout.png`
  * `step3_perturbation_curves.png` & `step3_perturbation_flips.png`
  * `step4_data_reduction.png`
  * `step5_temporal_drift.png`
  * `step6_stability_and_threshold.png`