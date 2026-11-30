# Option F: Model Interpretability & Explainability Report

**Script:** `src/explainability_analysis.py`  
**Evaluation Split:** Frozen sealed test set (`processed/test.parquet`, 30,000 borrowers) & frozen preprocessor (`artifacts/preprocessor.joblib`, 147 engineered features).  
**Models Covered:** Tuned Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, and PCA (`n_components=49`, 95.1% variance).

---

## 1. PCA Component Interpretability
* **Plot:** `results/explainability_analysis/explainability_plots/01_pca_loadings.png`
* **Table:** `results/explainability_analysis/explainability_csv/pca_top_loadings.csv`

| Component | Variance Explained | Dominant Feature Cluster | Interpretation |
| :--- | :--- | :--- | :--- |
| **PC1** | 13.75% | `num_op_rev_tl` (+0.258), `open_acc` (+0.256), `total_rev_hi_lim` (+0.248), `num_bc_sats` (+0.243) | **Credit Breadth & Revolving Capacity** (number and limit of open credit/revolving accounts). |
| **PC2** | 7.79% | `avg_cur_bal` (+0.288), `mo_sin_rcnt_rev_tl_op` (+0.242), `tot_cur_bal` (+0.236), `num_tl_op_past_12m` (-0.222) | **Balance Depth & Account Maturity** vs. recent credit-opening velocity. |
| **PC3** | 7.17% | `bc_util` (+0.327), `revol_util` (+0.319), `sub_grade` (+0.311), `int_rate` (+0.305) | **Credit Utilization & Pricing Risk** (high utilization paired with worse LendingClub grades/rates). |

**Takeaway:** PCA compresses correlated credit-line counts and balances into orthogonal factors, which reduces collinearity, but blending pricing risk (`int_rate`, `sub_grade`) with utilization in PC3 slightly blurs the sharp nonlinear thresholds that raw tree/boosting models exploit (explaining why `pca_xgboost` trails raw `xgboost` in ROC-AUC).

---

## 2. Global Feature Importance & Cross-Model Agreement
* **Plot:** `results/explainability_analysis/explainability_plots/02_global_feature_importance_comparison.png`
* **Tables:** `results/explainability_analysis/explainability_csv/global_feature_importance.csv`, `results/explainability_analysis/explainability_csv/model_importance_rank_corr.csv`

### Top Consensus Risk Drivers (Normalized Mean Importance)
1. **`int_rate`** (0.346 mean) — Ranked #1 across almost all models; Decision Tree (0.752) and AdaBoost (0.586) rely heavily on it.
2. **`term_months`** (0.071 mean) — 60-month vs. 36-month loans carry substantially higher default risk.
3. **`grade` / `sub_grade`** (0.063 / 0.061 mean) — LendingClub's internal credit tiering.
4. **`fico_avg`** (0.027), **`avg_cur_bal`** (0.022), **`dti`** (0.020), **`loan_to_income`** (0.018), **`installment_to_monthly_inc`** (0.015), **`acc_open_past_24mths`** (0.015).

### Cross-Model Rank Agreement (Spearman Correlation)
* **Random Forest & Gradient Boosting** show the strongest ranking agreement ($\rho = 0.9054$).
* **Gradient Boosting & XGBoost** also align strongly ($\rho = 0.7896$).
* **Decision Tree** shows weaker agreement with ensembles ($\rho = 0.5151\text{–}0.6066$) because a single shallow tree (`max_depth=6`) concentrates 75.2% of its split gain in `int_rate` alone, whereas boosting models distribute predictive signal across debt burden (`dti`, `loan_to_income`), credit history (`mo_sin_old_rev_tl_op`, `acc_open_past_24mths`), and informative missingness (`emp_length_years_is_missing`).

---

## 3. Global SHAP Explainability (Magnitude & Direction)
* **Plots:** `results/explainability_analysis/explainability_plots/03_shap_summary_xgboost.png`, `results/explainability_analysis/explainability_plots/04_shap_mean_abs_comparison.png`
* **Table:** `results/explainability_analysis/explainability_csv/shap_global_importance.csv`

Using `shap.TreeExplainer` on a stratified test sample (`n=2,000` for XGBoost, Gradient Boosting, Decision Tree; `n=250` for Random Forest):
* **Top Global SHAP Features (Mean |SHAP| across models):** `int_rate` (0.158), `term_months` (0.131), `dti` (0.065), `sub_grade` (0.055), `acc_open_past_24mths` (0.051), `grade` (0.050), `fico_avg` (0.046).
* **Directional Insights (XGBoost Beeswarm):**
  * Higher **`int_rate`**, **`term_months`** (60-month), **`dti`**, **`acc_open_past_24mths`**, and **`home_ownership_RENT`** push predicted default log-odds **up**.
  * Higher **`fico_avg`**, longer revolving credit history (**`mo_sin_old_rev_tl_op`**), longer time since most recent bankcard (**`mths_since_recent_bc`**), and higher **`total_rev_hi_lim`** push predicted default risk **down**.
  * **`emp_length_years_is_missing`** appears in the top 15 SHAP features (0.0457 mean `|SHAP|` in XGBoost), validating the preprocessing decision to preserve missingness as an explicit signal rather than dropping or blindly imputing it.

---

## 4. Local SHAP Explanations (Individual Borrowers)
* **Plot:** `results/explainability_analysis/explainability_plots/05_shap_local_cases.png`
* **Table:** `results/explainability_analysis/explainability_csv/local_case_explanations.csv`

| Case (Test Index) | Actual Target | XGBoost P(Default) | Top Positive Risk Drivers (Log-Odds) | Top Protective Drivers (Log-Odds) |
| :--- | :--- | :--- | :--- | :--- |
| **High-Risk True Defaulter** (`#19`) | 1 (Default) | **57.08%** | `term_months` (+0.493), `int_rate` (+0.383), `dti` (+0.303), `home_ownership_RENT` (+0.110) | `acc_open_past_24mths` (-0.183), `mo_sin_old_rev_tl_op` (-0.081) |
| **Low-Risk Fully Paid** (`#1`) | 0 (Paid) | **7.26%** | `acc_open_past_24mths` (+0.133), `num_actv_rev_tl` (+0.112) | `int_rate` (-0.696), `term_months` (-0.167), `fico_avg` (-0.145), `sub_grade` (-0.128) |
| **Borderline Defaulter** (`#2`) | 1 (Default) | **19.25%** | `dti` (+0.133), `bc_util` (+0.100), `fico_avg` (+0.085), `home_ownership_RENT` (+0.077) | `int_rate` (-0.309), `acc_open_past_24mths` (-0.228), `term_months` (-0.210) |

**Insight on Borderline Case (`#2`):** Even though borrower `#2` had a relatively favorable interest rate (`int_rate` SHAP = -0.309) and 36-month term (-0.210), elevated `dti` (+0.133), high bankcard utilization `bc_util` (+0.100), and lower `fico_avg` (+0.085) pushed their risk into the borderline zone (~19.25%, just below the ~21.9% F1-optimal threshold). This illustrates why credit-policy thresholds and cost-sensitive lending (e.g., 10:1 FN:FP cost ratio) matter for catching borderline defaulters.

---

## 5. Partial Dependence Curves Across Models
* **Plot:** `results/explainability_analysis/explainability_plots/06_partial_dependence_curves.png`

1D Partial Dependence plots for the top 4 continuous/ordinal features (`int_rate`, `dti`, `sub_grade`, `acc_open_past_24mths`) across **XGBoost, Gradient Boosting, Random Forest, and Decision Tree** (all evaluated on the same `predict_proba` probability scale) show:
* **`int_rate`:** Monotonic, steep increase in predicted default probability across all models; Decision Tree exhibits coarse step jumps (`max_depth=6`), whereas XGBoost and Gradient Boosting trace smooth, well-calibrated curves.
* **`dti` & `acc_open_past_24mths`:** Positive upward risk curves—predicted default probability rises steadily as debt-to-income and recent account openings increase.
* **`sub_grade`:** Monotonic upward risk curve across LendingClub sub-grades, with Random Forest and Gradient Boosting showing strong sensitivity to sub-grade tiering.
