# Loan Default Prediction: The Preprocessing Story

> **Who this is for:** every teammate. Read this before the viva.
> **What it covers:** *why* our preprocessing looks the way it does, the order we did things in, and the questions and arguments we went through to get there.
> **Companion docs:**
> - `PREPROCESSING_CODE_WALKTHROUGH.md` explains every cell line by line, plus the scikit-learn syntax.
> - `JOBLIB_EXPLAINED.md` covers what the `.joblib` files are and how the rest of the project uses them.

---

## Table of Contents

1. [The Problem in One Paragraph](#1-the-problem-in-one-paragraph)
2. [Banking Vocabulary You Need First](#2-banking-vocabulary-you-need-first)
3. [The Big Picture: Our Pipeline at a Glance](#3-the-big-picture-our-pipeline-at-a-glance)
4. [Stage 0: Picking the Dataset](#4-stage-0--picking-the-dataset)
5. [Stage 1: Teammate's Data Cleaning (`lending_clean.parquet`)](#5-stage-1--teammates-data-cleaning-lending_cleanparquet)
6. [Stage 2: Our Notebook, Step by Step](#6-stage-2--our-notebook-step-by-step)
7. [The Key Debates (and Why We Decided What We Decided)](#7-the-key-debates-and-why-we-decided-what-we-decided)
8. [What We Deliberately Did NOT Do](#8-what-we-deliberately-did-not-do)
9. [Final Numbers to Remember](#9-final-numbers-to-remember)
10. [Viva Cheat Sheet](#10-viva-cheat-sheet)
11. [Honest Limitations (Know These Before the Examiner Does)](#11-honest-limitations-know-these-before-the-examiner-does)
12. [Glossary](#12-glossary)

---

## 1. The Problem in One Paragraph

We play the analytics team at a lender. When someone applies for a loan, we want to predict **whether they will default** (stop paying). The project brief requires a real dataset with **at least 100,000 borrowers and 50+ features**. It also gives two warnings that shaped everything we did:

1. **Leakage:** some columns are recorded *after* the loan is approved (payments, recoveries, collections). Using them amounts to "seeing the future."
2. **Missing values carry information.** We can't just fill them in blindly.

Preprocessing is worth only **2 marks** in the rubric. But it also feeds the **5 viva marks**, because the examiner will ask each of us *why* we did each step.

---

## 2. Banking Vocabulary You Need First

Every row in our data is **one loan**, and every loan follows a timeline:

```
Day 0 (Origination)                         Years later
     │                                              │
     ▼                                              ▼
Bank approves & sends money ─── borrower pays EMIs ───► Fully Paid  (target = 0)
                                                     └► Charged Off (target = 1)
```

| Term | Plain-English meaning |
|---|---|
| **Origination** | The day the bank approves the loan and sends the money. That's "Day 0." |
| **Pre-origination** | Everything the bank knows **on or before Day 0**. It's the only info a real model has when a new customer applies. ✅ We keep it. |
| **Post-origination** | Anything that happens **after Day 0**: payments, late fees, debt collectors. ❌ It leaks the answer, so we drop it. |
| **Default / Charged Off** | The borrower stopped paying for months and the lender wrote the loan off as a loss. That's our `target = 1`. |
| **Fully Paid** | The borrower paid everything back. `target = 0`. |
| **FICO score** | The US credit score (300–850), similar to CIBIL in India. Higher means more reliable. LendingClub stores it as a 4-point band (`fico_range_low`, `fico_range_high`, e.g. 700–704). |
| **DTI (`dti`)** | Debt-to-Income ratio: the % of monthly income *already* going to other debts. Earn $5,000/month and already pay $1,000/month on car + card → `dti = 20`. Higher DTI means less breathing room and more risk. |
| **Grade / Sub-grade** | LendingClub's own risk rating. A (safest, ~6–8% interest) to G (riskiest, ~25–30%). Each grade has 5 sub-grades (A1…A5, …, G5), giving 35 in total. |
| **Delinquency** | Missing a payment deadline. `delinq_2yrs` counts the times someone was 30+ days late in the past 2 years. |
| **Recoveries** | Money debt collectors recover *after* a default. It's always $0 for good borrowers, which makes it a pure "future" column. |
| **Joint App** | Two people apply together (e.g., spouses). This matters later for the `annual_inc < 1000` story. |

**The ML terms:**

| Term | Plain-English meaning |
|---|---|
| **Data leakage** | The model sees information it would never have in real life. Analogy: predicting on Day 1 of the semester who'll fail the final, using "number of re-exam forms filled" as a feature. You'd get 99% accuracy by cheating. |
| **Preprocessing leakage** | A subtler kind: computing statistics (median, mean, etc.) on *all* the data, including the test set, before splitting. The test set then "peeks" into training. |
| **ROC-AUC** | A ranking score from 0.5 to 1.0. Pick one random defaulter and one random good borrower: how often does the model give the defaulter the higher risk score? **0.50** is a coin flip. **0.70–0.75** is genuinely good for real lending. **0.99** is a red flag that leakage is hiding somewhere. |

---

## 3. The Big Picture: Our Pipeline at a Glance

```mermaid
flowchart TD
    A["Raw LendingClub file<br/>accepted_2007_to_2018Q4.csv.gz<br/>~2.26M rows × 151 cols"] --> B["STAGE 1 (teammate)<br/>Keep resolved loans, drop leakage,<br/>parse text columns, 2015–2016,<br/>stratified sample"]
    B --> C["lending_clean.parquet<br/>200,000 rows × 91 cols"]
    C --> D["Cell 2: drop 14 schema-shift cols,<br/>add 2 missing flags, dup check"]
    D --> E["Cell 3: fix impossible values,<br/>merge FICO, drop num_sats,<br/>add 4 ratios"]
    E --> F["Cell 4: stratified 70/15/15 split<br/>on issue_year + target<br/>🧱 THE LEAKAGE WALL"]
    F --> G["Cell 5: save train/val/test.parquet"]
    F --> H["Cell 6: group 79 features into<br/>5 buckets (using X_train only)"]
    H --> I["Cell 7: ColumnTransformer<br/>.fit on X_train ONLY<br/>.transform on val/test"]
    I --> J["X_train_proc 140k × 147<br/>X_val_proc 30k × 147<br/>X_test_proc 30k × 147"]
    I --> K["Cell 9: preprocessor.joblib<br/>feature_metadata.joblib"]
```

**The single most important idea:** everything *above* the split (Cells 2–3) looks at **one row at a time**, so it can't leak. Everything that *learns a number from data* (medians, percentiles, means, category lists) happens **after** the split, and learns **only from the training rows**.

---

## 4. Stage 0: Picking the Dataset

### Which dataset?
We used **`wordsforthewise/lending-club`** on Kaggle, specifically `accepted_2007_to_2018Q4.csv.gz` (374 MB compressed, ~2.26M rows, 151 columns). It's the standard full LendingClub dump from a genuine lender, as the brief requires.

**Things we checked or rejected along the way:**

- **`utkarshx27/lending-club-loan-dataset`:** a red flag. Many small re-uploads are a famous 9,578-row / 14-column tutorial subset, which fails the "100k rows + 50 features" rule. The quick test: the real file is hundreds of MB, not ~10 MB.
- **`accepted` vs `rejected` files:** we use **only `accepted`**. `rejected` holds applications LendingClub refused upfront. Those people never got a loan, so there's **no default outcome (no target)**, and the file has only 9 columns anyway.
  - 💡 *Viva flex:* training only on accepted loans introduces **sample selection bias** (banks call it the *reject inference* problem). Our model only ever sees people who already passed LendingClub's filter.
- **A GitHub capstone we looked at (`bacover/Capstone-LendingClub`):** useful as a sanity check for the feature list, but it had 4 traps we avoided:
  1. It kept **Current (unfinished) loans** and lumped them with "Fully Paid." That's wrong, because we don't know their outcome yet.
  2. It reported **accuracy only**, on imbalanced data.
  3. It **hard-coded imputation** (e.g., filled `mths_since_last_delinq` with 85) on the whole CSV *before* splitting, which is blind imputation plus preprocessing leakage.
  4. It used a reversed 30% train / 70% test split because the laptop choked.

### Practical setup problems we hit
- **GitHub rejects files over 100 MB** (error GH001). Fix: `git reset --soft HEAD~1`, `git rm --cached` the file, add `Data/` to `.gitignore`. Everyone downloads the raw data themselves; it never goes into git.
- **Reading a `.csv.gz`:** pandas decompresses it automatically with `pd.read_csv(path, compression="gzip", low_memory=False)`. No need to unzip.
- **`FileNotFoundError` from inside `notebooks/`:** Jupyter's working directory is the notebook's folder, so we compute `ROOT` (the project root) with `pathlib`. Cell 1 does this.

### Why scikit-learn and not PyTorch?
We asked this because our TA's demo notebook used PyTorch. The short answer:
- The rubric needs **PCA, Decision Tree, Random Forest, and Boosting**. PyTorch has none of these built in. It's a neural network library.
- On tabular data like ours, tree boosting (XGBoost/LightGBM/CatBoost) usually **beats** neural nets.
- Everything runs on a **laptop CPU in minutes**. No GPU needed.
- Even the TA's "PyTorch version" did all its *preprocessing* with pandas + scikit-learn. PyTorch only showed up as a tiny 1-layer model.

---

## 5. Stage 1: Teammate's Data Cleaning (`lending_clean.parquet`)

This happened *before* our notebook (see the teammate's `01_eda_audit.ipynb` / `DATA_CLEANING.md`). In summary:

### 5.1 Keep only resolved loans
`loan_status` had these values:

| Status | Count | What it means | Decision |
|---|---|---|---|
| Fully Paid | 1,076,751 | Paid everything back | Keep → `0` |
| Charged Off | 268,559 | Stopped paying 150+ days; written off | Keep → `1` |
| Default | 40 | 121–150 days late (a short "waiting room" before Charged Off) | Keep → `1` |
| Current | 878,317 | Still being paid, outcome unknown | ❌ Drop |
| In Grace Period / Late (16–30) / Late (31–120) | ~34k | Overdue but not finished | ❌ Drop |
| "Does not meet the credit policy…" | ~2,749 | Ancient pre-2010 loans under old rules | ❌ Drop |
| NaN | 33 | Junk footer rows from merging CSVs | ❌ Drop |

That leaves **~1.345M resolved loans, roughly 80% paid / 20% default.**

> **Why did a teammate once say "~700k rows"?** Filtering resolved loans to just **2015–2016** gives **668,651 rows**. That's what our cleaned file is based on. Earlier confusion: "2.6M" was a misread of 2.26M.

### 5.2 Drop leakage and junk columns
Upstream cleaning removed **41 post-origination leakage columns** (e.g. `total_pymnt`, `total_rec_prncp`, `recoveries`, `last_pymnt_amnt`, `last_fico_range_low/high`, `hardship_*`, `settlement_*`), **8 metadata/ID columns** (`id`, `url`, `emp_title`, `zip_code`, …), and **16 near-empty joint-applicant columns**.

#### "How did you know which columns leak?" (the viva answer)
Don't say "from the column names." Our method had four parts:

1. **Timeline rule (t = 0):** we checked each column against LendingClub's official data dictionary and asked whether it's known on Day 0. Best example: `fico_range_low` (pulled at application, kept) vs `last_fico_range_low` (pulled *months or years later*, after missed payments crashed the score, dropped). Same kind of number, completely different timing.
2. **Class-conditional fingerprints:** `recoveries` is exactly `0` for 100% of Fully Paid loans and only positive after a default. `total_rec_prncp == loan_amnt` for paid loans, by definition.
3. **Single-feature ROC-AUC screen:** honest Day-0 features top out around **0.65–0.70** AUC on their own (`int_rate` ≈ 0.68). Any single column scoring **0.85–0.99** is almost certainly leakage.
4. **Before/after model check:** with leaky columns a tree scores an "impossible" ~0.98–0.99 AUC. Without them it drops to a realistic ~0.71–0.73.

### 5.3 Other upstream work
- Parsed messy text into numbers: `term` → `term_months` (36/60), `emp_length` → `emp_length_years`, `earliest_cr_line` → `credit_history_months`.
- Created **5 informative-missingness flags** (`*_is_missing`) for the delinquency/record columns.
- Used **2015–2016 loans** and took a **stratified sample of 200,000 rows** (stratified on year + target).

#### Why sample 200k instead of using all the rows?
- The brief **allows** a representative subset of ≥100k, as long as we justify it.
- We have to train **PCA + DT + RF + 5 boosting models + SHAP**. On 200k rows that takes minutes on a laptop. On 1.3M, Random Forest and SHAP would take hours (the GitHub capstone literally crashed with `KeyboardInterrupt`).
- Stratifying on (year, target) keeps the sample **representative**: same default rate, same year mix.

**Result:** `lending_clean.parquet` with **200,000 rows × 91 columns** (89 features + `target` + `issue_year`). It deliberately **still contains NaNs and text categories**. Those get handled in our notebook, after the split, so nothing leaks.

---

## 6. Stage 2: Our Notebook, Step by Step

> File: `notebooks/01_split_and_preprocess.ipynb`. Helper classes live in `src/transformers.py`.

### Why does this stage even exist if the data is "already clean"?
If you feed `lending_clean.parquet` straight into PCA or Random Forest, **it crashes**. Three things are still unfinished:

1. **NaNs are still there.** Most scikit-learn models and PCA can't do math on NaN (`ValueError: Input X contains NaN`).
2. **Text is still text.** `grade = "B"` or `purpose = "credit_card"` aren't numbers.
3. **Scales are wildly different.** `tot_hi_cred_lim` runs ~200,000 while `delinq_2yrs` is 0 or 1. PCA looks for the "biggest spread," so without scaling it would think dollar columns are 100,000× more important.

And we have to do all of this **without leaking** test-set information.

### Step 1: Load and do the row-level "safe" cleaning (Cell 2)

| Action | Why |
|---|---|
| **Drop 14 "schema-shift" columns** (`total_bal_il`, `open_il_24m`, `il_util`, `all_util`, `inq_last_12m`, … see the walkthrough for the full list) | LendingClub only started collecting these in **Dec 2015**. They're **~95% missing in 2015** and almost fully filled in 2016. Every other column differs by at most 1.6% between years. |
| **Add 2 more missing flags:** `emp_length_years_is_missing`, `mths_since_recent_inq_is_missing` | That makes **7 informative-missingness flags** in total (5 from upstream + these 2). See Debate 7.3. |
| **Duplicate row check** | A TA checklist item, and it makes sure the same borrower can't sit in both train and test. Result: **0 duplicates**. |
| **Negative `dti` / `credit_history_months` → NaN** | You can't have negative debt or negative credit history. Result: 0 found. |

> **Why is dropping the 14 columns so important?** Even though we drop `issue_year` from the features, imagine filling 95% of the 2015 rows with the *same* median. That stamps a hidden "this is a 2015 loan" sign on them. Trees would find it instantly (`total_bal_il == median?` means 2015), and the 2015 and 2016 default rates differ (20.19% vs 23.29%). The model would learn the *year* instead of the *borrower*. PCA would also get distorted by 14 columns of fake constants.
>
> After the drop we still have **77 features** (well above the 50-feature floor).

### Step 2: Fix edge cases, merge redundant columns, add ratios (Cell 3)

This step came from comparing our pipeline against a friend's AI-written "preprocessing spec" (see Debate 7.8). Everything here is still **row-by-row**, so it's safe before the split.

| Action | Result in our run | Why |
|---|---|---|
| Strip whitespace from text and turn fake nulls (`""`, `"NA"`, `"N/A"`, `"null"`, `"None"`) into real NaN | — | So `" RENT"` and `"RENT"` don't become two categories, and `"NA"` isn't treated as a real word. |
| Merge `home_ownership` values `ANY` / `NONE` → `OTHER` | 15 rows merged | Almost everyone is MORTGAGE/RENT/OWN. One-hot encoding would otherwise create columns that are 99.99% zeros and might exist only in train or only in test. |
| `dti < 0` or `dti > 100` → NaN | **31 rows** | `-1` and `999` are LendingClub error codes (e.g., income was $0 so the ratio broke) or typos. Nobody pays 999% of their salary in debt. |
| `annual_inc < 1000` → NaN | **19 rows** | See Debate 7.10. All 19 were **Joint App** rows with $0 or $1 income. |
| `revol_bal`, `revol_util`, `bc_util`, `emp_length_years`, `credit_history_months` `< 0` → NaN | 0 each | Physically impossible values. (Note: `revol_util` slightly **above 100%** is valid, since you can go over your limit. We don't touch that.) |
| **Merge** `fico_range_low` + `fico_range_high` → `fico_avg` | — | They're **100% correlated** (high is always low + 4). Two copies of the same info double-count FICO in PCA. |
| **Drop `num_sats`** | — | 0.9986 correlated with `open_acc` ("satisfactory open accounts" vs "open accounts"). Basically the same column. |
| Drop `funded_amnt`/`funded_amnt_inv` if still present and >0.99 correlated with `loan_amnt` | Not present (already gone) | Safety net. |
| **Create 4 underwriting ratios** | — | See below. |
| Audit for any remaining pair with \|corr\| > 0.98 | **`[]` (none)** | Makes sure no other near-duplicate columns slipped through. |

**The 4 new ratio features** (real underwriting ideas loan officers use):

| Feature | Formula | Meaning |
|---|---|---|
| `loan_to_income` | `loan_amnt / (annual_inc + 1)` | How big the loan is compared to yearly salary |
| `installment_to_monthly_inc` | `installment / (annual_inc/12 + 1)` | Share of monthly income eaten by *this* new EMI |
| `revol_bal_to_income` | `revol_bal / (annual_inc + 1)` | Credit-card debt burden relative to salary |
| `open_to_total_acc` | `open_acc / (total_acc + 1)` | Currently active credit lines vs. all lines ever |

The `+ 1` stops division by zero. If `annual_inc` is NaN (from the `< 1000` fix), the ratio is NaN too, and it gets filled with the **train median** later.

**Shape after Cell 3:** 200,000 × 81 → **79 features** + `target` + `issue_year`.

### Step 3: The split, a.k.a. the "Leakage Wall" (Cell 4)

- **70% Train (140,000)**, used to *learn* preprocessing rules and to train models.
- **15% Validation (30,000)**, used to tune hyperparameters and pick the cost-optimal decision threshold.
- **15% Test (30,000)**, locked away and used **once** at the end for final scores.

We stratify on a combined key **`issue_year + "_" + target`** (4 buckets: `2015_0`, `2015_1`, `2016_0`, `2016_1`). That gives every split the same default rate **and** the same 2015/2016 mix:

```
Train -> rows: 140,000 | default rate: 21.54% | 2015 share: 56.16%
Val   -> rows:  30,000 | default rate: 21.54% | 2015 share: 56.16%
Test  -> rows:  30,000 | default rate: 21.54% | 2015 share: 56.17%
```

(The 0.01% difference on Test is one row of rounding: 16,849 vs 16,850 rows.)

We save the **raw, human-readable** splits to `processed/*.parquet` (Cell 5), so every teammate trains and evaluates on **the exact same 30,000 test borrowers**.

### Step 4: Sort the 79 features into 5 buckets (Cell 6)

Each type of column needs different treatment, so we sort them (using **X_train only**):

| Bucket | Count | Examples | Treatment |
|---|---|---|---|
| **Skewed numeric** | 20 | `annual_inc`, `revol_bal`, `tot_cur_bal`, `tot_coll_amt`, `delinq_2yrs`, `pub_rec` | impute → clip → **log1p** → scale |
| **Regular numeric** | 44 | `loan_amnt`, `int_rate`, `installment`, `dti`, `inq_last_6mths`, `mths_since_last_delinq` | impute → clip → scale |
| **Binary 0/1 flags** | 7 | all `*_is_missing` columns | impute only (stay exactly 0/1) |
| **Ordinal** | 2 | `grade`, `sub_grade` | impute → ordered numbers → scale |
| **Nominal** | 6 | `home_ownership`, `verification_status`, `purpose`, `addr_state`, `initial_list_status`, `application_type` | fill "Missing" → one-hot |

`target` and `issue_year` are removed from the inputs here. `target` *is* the answer. `issue_year` was only a helper for fair splitting; feeding it in would teach "2016 loans default more," which is useless for a customer applying today.

**What counts as "truly skewed"?** A column gets the log treatment only if:
- it has **more than 20 unique values** (so no flags or tiny counts),
- its **minimum is ≥ 0** (log doesn't make sense for negatives), and
- its skewness is still **> 1.5 *after* removing the top 0.5%**. That way a few typos can't fake skew in an otherwise normal column.

### Step 5: Build and fit the ColumnTransformer (Cell 7)

Think of it as **5 assembly lines running side by side**, with the outputs glued together left to right:

```
Skewed numeric:  [Median fill] → [Clip 0.1%–99.5%] → [log(1+x)] → [Standardize]
Regular numeric: [Median fill] → [Clip 0.1%–99.5%] → [Standardize]
Binary flags:    [Most-frequent fill]                          (stays 0/1)
Ordinal:         [Most-frequent fill] → [A=0..G=6, A1=0..G5=34] → [Standardize]
Nominal:         [Fill "Missing"] → [One-hot 0/1 columns]
```

**What each step does, in plain English:**

- **Median fill (`SimpleImputer`)**: replaces NaN with the column's **training** median. We use the median rather than the mean because one $5M income drags the mean way up while the median stays put.
- **QuantileClipper** (our custom class): puts a **floor and ceiling** on extreme values. With incomes `[40k, 60k, 80k, 100k, 5,000,000]` and a 99.5th-percentile ceiling of $250k, the $5M becomes $250k, so a single outlier can't squash everyone else together when we scale. It **skips columns with ≤ 20 unique values**, so rare-but-important signals like "1 bankruptcy" don't get clipped to 0.
- **SafeLog1p** (our custom class): `log(1 + x)`. It compresses long right tails: `0 → 0`, `1,000 → 6.9`, `10,000 → 9.2`, `100,000 → 11.5`. The `+1` makes `0` safe (log(0) = −∞), and "Safe" means negatives get clamped to 0 first so it never produces NaN.
- **StandardScaler**: turns each value into "how many standard deviations above/below the average borrower": `z = (x − mean) / std`. Afterwards every column has mean 0 and std 1.
- **OrdinalEncoder**: maps grades to numbers **in risk order** (we hard-code the order instead of trusting alphabetical sorting).
- **OneHotEncoder**: `home_ownership = RENT` becomes `home_ownership_RENT = 1`, `…_OWN = 0`, `…_MORTGAGE = 0`, and so on. We do this because "debt_consolidation" isn't "bigger than" "medical."

**The golden rule:** `.fit_transform(X_train)` learns every number (medians, clip bounds, means, stds, category lists) from the **140k training rows only**. `.transform(X_val)` and `.transform(X_test)` *reuse* those numbers and never learn anything new.

**Result:** **79 input columns → 147 output columns.** The growth comes from one-hot encoding: 6 text columns become **74** 0/1 columns, mostly from ~50 US states and ~13 loan purposes. The other 64 numeric + 7 flags + 2 ordinal columns stay one-to-one. We cast to `float32`, which **halves the RAM** (train is 82.3 MB) with no meaningful loss in accuracy.

### Step 6: Prove it worked (Cells 8, 10, 11, 12)

| Check | Result |
|---|---|
| NaNs / Infs in all 3 matrices | **0 / 0** ✅ |
| Binary flags still exactly `{0, 1}` | ✅ |
| Scaled columns have mean ≈ 0, std ≈ 1 | ✅ (`annual_inc`, `tot_cur_bal`, `loan_amnt`) |
| `dti > 100` left in train | 0 ✅ |
| `annual_inc <= 0` left in train | 0 ✅ |
| `home_ownership` categories | MORTGAGE / RENT / OWN / OTHER(9) ✅ |

**Skewness before → after:**

| Feature | Before | After |
|---|---|---|
| `annual_inc` | 27.72 | **0.10** (nearly perfectly symmetric) |
| `revol_bal` | 19.25 | **−2.39** |
| `tot_cur_bal` | 2.91 | **−0.41** |
| `tot_hi_cred_lim` | 4.88 | **−0.25** |

> **Why did `revol_bal` flip to −2.39?** A small group has **$0 revolving balance**, so `log(1+0) = 0` sits far to the left while most people cluster around `log(10,000) ≈ 9.2`. That's a small left tail, and still a huge improvement over +19.25.

### Step 7: Save the reusable "recipe" (Cell 9)

- `artifacts/preprocessor.joblib` (17 KB): the fitted ColumnTransformer with all the learned numbers inside.
- `artifacts/feature_metadata.joblib` (4.4 KB): column lists, output feature names, and `ui_defaults` (the training median or most common value of every raw column, so the Streamlit UI can auto-fill the ~70 fields a user won't type).

See `JOBLIB_EXPLAINED.md` for the full story.

---

## 7. The Key Debates (and Why We Decided What We Decided)

These are the real questions we raised while building this, so expect the examiner to ask them too.

### 7.1 "What are `target` and `issue_year`, and why drop them from X?"
`target` is the answer key, so leaving it in X is the ultimate leak. `issue_year` was kept **only** to make the split fair. As a feature it would teach a time shortcut that doesn't generalize to a new applicant.

### 7.2 "How does `strat_key` actually work?"
`train_test_split(stratify=...)` accepts only **one** label column, so we glue year and target into one string, e.g. `"2015_1"`. Internally sklearn:
1. Groups the row numbers into 4 buckets by that label (~89,650 / ~22,679 / ~67,252 / ~20,419 rows).
2. Shuffles **inside each bucket** (seeded with `random_state=42`).
3. Takes 30% **of each bucket** for temp and 70% for train.
4. Merges and shuffles the pieces.

So every bucket gets split in the same ratio. Cut 2 rebuilds the key (`temp_strat`) for the 60k temp rows, because the stratify array must be the **same length** as the data being split. (Full code walkthrough in the other doc.)

### 7.3 "Are we really just replacing NaN with the median? Isn't that bad?"
On its own, yes, it would be. The trick is **median + `_is_missing` flag**.

Take `mths_since_last_delinq` (months since last missed payment), with a median of 31:

| Borrower | Real meaning | Median only | Median + flag |
|---|---|---|---|
| A | missed 5 months ago | 5 | (5, **0**) |
| B | missed 31 months ago | 31 | (31, **0**) |
| C | **never** missed (NaN) | 31 ← looks like B! | (31, **1**) ← clearly different |

With the flag, a tree just asks "is `_is_missing == 1`?", sends all the spotless borrowers one way, and ignores the placeholder 31. Linear models can learn a weight on the flag that cancels out the placeholder.

**What each of the 7 flags means when the value is blank:**

| Column | Blank usually means… |
|---|---|
| `mths_since_last_delinq` | never missed a payment |
| `mths_since_last_record` | clean public record (no bankruptcy/tax lien) |
| `mths_since_last_major_derog` | never 90+ days late |
| `mths_since_recent_bc_dlq` | never late on a credit card |
| `mths_since_recent_revol_delinq` | never late on revolving credit |
| `mths_since_recent_inq` | no recent credit checks (not shopping for loans) |
| `emp_length_years` | often self-employed, retired, or unemployed |

Our EDA plot (`03_informative_missingness.png`) **proves** the signal is real. Missing `emp_length_years` → **~28% default** vs ~21% when present. Missing `mths_since_recent_inq` → **~15.5%** vs ~22.2%.

**Why not the alternatives?**
- **Leave NaN:** PCA and most sklearn models crash.
- **Fill with 0:** for "months since a missed payment," 0 means "missed one *this month*." That's the opposite of the truth.
- **Fill with 999:** creates a huge artificial spike that throws off the mean, the std, and PCA.
- **Let XGBoost/LightGBM handle NaN natively:** works for those models, but breaks PCA and StandardScaler. We want **one identical feature table for every model**, so the benchmark is apples to apples.
- **KNNImputer / IterativeImputer:** too slow on 140k rows, and it would *invent* a fake "months since delinquency" for someone who was never delinquent.

And the **mode for `grade`/`sub_grade`?** Those columns have **0% missing**, so the imputer fills nothing. It's a seatbelt in case the UI ever sends an empty grade.

### 7.4 "Shouldn't we normalise? Balances are huge and flags are 0/1."
We already did: `StandardScaler` is the last step of the numeric and ordinal lines.

- **StandardScaler vs MinMaxScaler:** PCA wants zero-centred data. MinMax (squishing to [0,1]) is fragile, because one big value pins itself to 1.0 and crushes everyone else into a tiny band like [0, 0.15].
- **Why not scale the one-hot and flag columns?** Take a rare state with p = 0.001. Standardising it would blow a `1` up to about **+31.6** and give a rare state the same importance as `int_rate` in PCA. Left as 0/1, its variance stays naturally small (≤ 0.25).
- **For trees, scaling changes nothing.** Trees only ask "is x > threshold?", and scaling and log keep the **order** of values the same.

### 7.5 "Do we normalise across a row or a column?"
**Down each column.** A column holds one measurement in one unit for all borrowers (all dollars, or all %). A row mixes `$80,000`, `710` (FICO), `15` (%), and `0` (count). Averaging those is meaningless, and it would erase real differences between borrowers. (Row-wise normalisation is used where every column shares a unit, like word counts or image pixels.)

### 7.6 "Why is the global max 150.15? Did something break?"
No. The top columns are rare credit-distress counts:

| Column | Meaning | raw max | max z |
|---|---|---|---|
| `acc_now_delinq` | accounts the borrower is late on **right now** | 14 | 150.15 |
| `delinq_amnt` | $ currently past due on overdue accounts | 76,735 | 86.47 |
| `collections_12_mths_ex_med` | non-medical collections in last 12 months | 14 | 82.75 |
| `num_tl_120dpd_2m` | accounts 120+ days past due (last 2 months) | 2 | 62.58 |
| `num_tl_30dpd` | accounts 30 days past due | 4 | 59.07 |
| `chargeoff_within_12_mths` | charge-offs in last 12 months | 6 | 53.71 |
| `num_tl_90g_dpd_24m` | accounts 90+ days past due in last 24 months | 20 | 38.73 |
| `pub_rec_bankruptcies` | public-record bankruptcies | 8 | 19.70 |

These columns are **0 for 99%+ of borrowers**, so their std is tiny (~0.03), and dividing a real `2` by 0.03 gives ~62. The values aren't corrupt; they're **real red flags**.
- Clipping them would have erased the signal (the 99.5th percentile is 0, so every non-zero value would become 0). That's exactly why QuantileClipper skips columns with ≤ 20 unique values.
- Trees only care about order, so there's zero impact. In PCA, at most a minor component might lean toward a few extreme rows.

### 7.7 "Why put `QuantileClipper`/`SafeLog1p` in `src/transformers.py` instead of a notebook cell?"
scikit-learn doesn't ship a "train-only percentile clipper" or a "safe log1p," so we wrote both. They **must** live in a `.py` file because `joblib` saves only the learned numbers plus **the import path** of each class. Defined in a notebook, the path becomes `__main__.QuantileClipper`, and loading it from `app.py` crashes with `AttributeError: Can't get attribute 'QuantileClipper'`. In `src/transformers.py` the path is `src.transformers.QuantileClipper`, which any script can import. (More in `JOBLIB_EXPLAINED.md`.)

### 7.8 Comparison with a friend's AI "Preprocessing Spec"
A friend's AI produced a long spec. We already matched ~80% of it, and here's what happened to the rest:

| Spec idea | What we did |
|---|---|
| Drop 14 schema-shift cols, dup check, 7 missing flags | ✅ Already identical |
| Extra edge cases (`dti > 100`, `annual_inc`, rare `home_ownership`, string cleanup) | ✅ **Adopted** in Cell 3 |
| `fico_avg` + domain ratios | ✅ **Adopted** (4 ratios + `fico_avg`) |
| Binary flags left as raw 0/1 (not scaled) | ✅ **Adopted** (separate `binary_flag_cols` bucket) |
| 80/20 split stratified on `y` only | ❌ Kept our **70/15/15 on (year, target)**. We need a separate **validation set** to tune the cost-sensitive threshold without touching test. |
| Two preprocessors ("tree" mode raw, "scaled" mode for PCA) | ❌ Rejected, see 7.9 |
| Yeo-Johnson for left-skewed columns, skew threshold 1.0 | ❌ Skipped. Low value for our columns, and our 1.5 threshold with the pre-clip test works well. |
| 6-stage PyTorch/SGD "scoreboard" notebook | ❌ Skipped. Nice for slides, but not in the rubric. Our time is better spent on the 13 remaining marks. |

### 7.9 "Why not two separate datasets for trees and PCA?"
We briefly built a second "tree" preprocessor, then removed it. Trees can read scaled data perfectly well: log and scaling **don't change the order** of values, so trees make the same splits. The only differences:
- Clipping squishes the top 0.5% together, which changes tree AUC by ~0.000–0.001.
- Plots would show `int_rate = 18.5` instead of `+1.34`. That's fixable at display time by feeding SHAP the raw table just for the labels.

One preprocessor means **less code, no chance of feeding the wrong matrix to the wrong model, and the UI loads a single file.**

### 7.10 "Why mask `annual_inc < 1000`? Real people could earn that."
We pushed back on this cutoff ourselves. Our reasons for keeping it:
- It's **yearly US income** on loans that were **approved and funded** ($1k–$40k). $1,000/year is $83/month, and no lender gives a solo applicant a $15,000 unsecured loan on that.
- **The math bug it fixed:** the first version only masked `<= 0`, and the correlation audit then showed `loan_to_income`, `installment_to_monthly_inc`, and `revol_bal_to_income` at **0.998+ correlation**. In real life those are nowhere near identical. The cause: a few rows with income like $1. Dividing by `1 + 1` makes **all three ratios shoot into the thousands on the same row**, and those shared spikes fake a near-perfect correlation.
- **We checked instead of guessing (Cell 13):** all **19 of 19** rows with `annual_inc < 1000` were **Joint App** borrowers with **$0 or $1** income and **NaN dti**. The partner's income lived in a joint-income column that was dropped upstream. So these are data-entry artefacts, not real low earners. After the fix, the correlation audit came back as `[]`.

### 7.11 The `num_sats` bug
The first version of Cell 3 had `df.drop(columns=["num_sats"])` **without** `df = …`. Pandas returns a *new* DataFrame and the original stays unchanged, so the column was never actually dropped. The fix: `df = df.drop(columns=["num_sats"], errors="ignore")`. (`errors="ignore"` also stops a crash if you re-run the cell.) It's a classic pandas gotcha.

### 7.12 "What does the UI have to do with preprocessing?"
The UI (Streamlit) doesn't train anything. It loads the saved `preprocessor.joblib` and the model files, takes a borrower's inputs, transforms them **with the exact same learned rules**, and shows a default probability plus an approve/reject decision. That's why we save the preprocessor as a file, and why `ui_defaults` exists: the user types ~10 key fields, and the rest are filled with training medians.

---

## 8. What We Deliberately Did NOT Do

| Not done | Why |
|---|---|
| **SMOTE / oversampling** | It distorts predicted probabilities, and our cost-sensitive threshold (e.g., 10:1 cost ratio) needs honest probabilities. Imbalance (21.5% defaults, ~3.64:1) is handled **inside the models** (`class_weight="balanced"`, `scale_pos_weight`) plus threshold tuning on validation. |
| **Blind 1.5×IQR clipping** | For sparse counts like `delinq_2yrs`, Q1 = Q3 = 0, so IQR clipping would turn every non-zero value into 0. |
| **`dropna()` on rows** | It would wipe out hundreds of thousands of borrowers and throw away the missingness signal. |
| **Fit anything on the full dataset** | That's preprocessing leakage. Our TA's demo notebook fitted the scaler before splitting, purely to keep the demo short. Ours is the production-correct way (good viva point). |
| **Feed `issue_year` to the model** | It's a time shortcut, not a borrower trait. |
| **Commit data/`.parquet`/`.joblib` to git** | Large files, plus the repo README rule. Teammates regenerate them by running the notebook. |

---

## 9. Final Numbers to Remember

| Item | Value |
|---|---|
| Raw dataset | ~2.26M loans × 151 columns |
| Resolved loans (all years) | ~1.345M (≈80/20) |
| 2015–2016 resolved | 668,651 |
| Our modelling sample | **200,000** |
| Default rate | **21.54%** (imbalance ≈ 3.64 : 1) |
| 2015 share | 56.16% |
| Features in `lending_clean.parquet` | 89 |
| After dropping 14 schema-shift cols | 75 |
| After +2 missing flags | 77 |
| After Cell 3 (−2 FICO, +`fico_avg`, −`num_sats`, +4 ratios) | **79** |
| Feature buckets | 20 skewed / 44 regular / 7 binary / 2 ordinal / 6 nominal |
| Output columns after encoding | **147** |
| Train / Val / Test | **140,000 / 30,000 / 30,000** |
| NaNs / Infs after preprocessing | **0 / 0** |
| `preprocessor.joblib` | ~17 KB |
| Expected leak-free ROC-AUC | ~0.70–0.74 (if > 0.85–0.90, stop and look for leakage) |

---

## 10. Viva Cheat Sheet

Short answers. Say them in your own words.

1. **How did you avoid leakage?** Two layers. (a) *Target leakage:* we dropped every post-origination column using a Day-0 timeline rule, checked with single-feature AUC and class fingerprints. (b) *Preprocessing leakage:* we split first, fit every statistic on X_train only, and only transform val/test.
2. **Why stratify on year + target?** So every split has the same 21.54% default rate *and* the same 2015/2016 mix.
3. **Why drop the 14 columns?** They only exist from Dec 2015, so they're ~95% empty in 2015. Imputing them would secretly encode the year.
4. **Why median + flag?** Missing means "the bad event never happened." The flag keeps that information, and the median is a harmless, centred placeholder.
5. **Why log1p?** Money columns have long right tails. log compresses them (`annual_inc` skew 27.7 → 0.1) so PCA and scaling aren't dominated by a few rich borrowers.
6. **Why clip, and why skip rare counts?** One $5M income would hijack the mean and std. Rare counts are real red flags, and clipping would zero them out.
7. **Why StandardScaler and not MinMax?** PCA needs centred data, and MinMax is fragile to extremes.
8. **Why are OHE and flags left unscaled?** Scaling a rare 0/1 column inflates it to huge values and floods PCA with noise.
9. **Why 147 columns?** One-hot encoding expands 6 text columns into 74.
10. **Why one preprocessor for all models?** Trees don't care about monotonic scaling, and one pipeline gives an apples-to-apples benchmark and a simpler UI.
11. **Why not SMOTE?** It breaks probability calibration, which our cost-sensitive threshold depends on.
12. **What is DTI?** Monthly debt payments ÷ monthly income × 100. Values like −1 or 999 are error codes.
13. **Why `annual_inc < 1000`?** All 19 such rows were Joint Apps with $0/$1 income. They created fake ratio spikes (0.998 correlation).
14. **Why sample 200k?** It's allowed if justified, it's representative (stratified), and it lets us run 8+ models plus SHAP on a laptop CPU.
15. **Selection bias?** We train only on approved loans, so the model never sees people LendingClub rejected (the reject inference problem).

---

## 11. Honest Limitations (Know These Before the Examiner Does)

- **A few "structural" decisions used the full 200k rows:** the `annual_inc < 1000` cutoff, the `> 0.98` correlation audit (which led to dropping `num_sats`), and the `funded_amnt` check. These choose *which columns exist*. They aren't learned parameters like medians or means, so the impact is negligible, but strictly speaking they could have been decided on train only. If asked, say so honestly. Every **learned number** (medians, clip bounds, means, stds, categories, skew routing) comes from X_train only.
- **Cells 2–3 are not inside `preprocessor.joblib`.** Any new input (e.g., in the UI) must go through the same row-level steps (missing flags, `fico_avg`, the 4 ratios, the edge-case masking) **before** `preprocessor.transform()`. Best practice: move that logic into a function in `src/` and call it from both the notebook and `app.py`. (Details in `JOBLIB_EXPLAINED.md`.)
- **Upstream `lending_clean.parquet` decisions** (the 2015–2016 window, the 200k sample) were made in the teammate's notebook. Read `DATA_CLEANING.md` for the details.
- **Rare-count z-scores up to ~150** remain. That's harmless for trees and minor for PCA, but worth mentioning if the PCA components look odd.

---

## 12. Glossary

| Word | Meaning |
|---|---|
| **Feature / X** | An input column the model uses (income, dti, …) |
| **Target / y** | What we predict (0 = paid, 1 = default) |
| **Train / Val / Test** | Learn / tune / final exam |
| **Stratify** | Split so each piece keeps the same proportions of some label |
| **Imputation** | Filling in missing values |
| **Median** | The middle value when sorted; robust to outliers |
| **Mode** | The most common value |
| **Quantile / percentile** | The 0.995 quantile is the value 99.5% of rows fall below |
| **Clipping** | Capping values at a floor and ceiling |
| **Skewness** | How lopsided a distribution is (0 = symmetric, big positive = long right tail) |
| **log1p** | `log(1 + x)`; compresses large values and is safe at 0 |
| **Standardise (z-score)** | `(x − mean) / std` → mean 0, std 1 |
| **Ordinal encoding** | Text with a natural order → ranked numbers |
| **One-hot encoding** | Text without order → one 0/1 column per category |
| **Pipeline** | A chain of steps run in order (an assembly line) |
| **ColumnTransformer** | Runs different pipelines on different columns, then glues the results together |
| **fit / transform** | fit = learn the rules from data, transform = apply the rules |
| **Leakage** | Information the model shouldn't have at prediction time |
| **PCA** | Compresses many correlated columns into fewer "summary" directions with the most variance |
| **`float32`** | 4-byte decimal number; half the memory of the default `float64` |
| **joblib** | A library for saving and loading Python objects (fitted pipelines, models) to disk |
