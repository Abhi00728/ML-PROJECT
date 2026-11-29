# Preprocessing Code Walkthrough: Every Cell, Every Line

> **Notebook:** `notebooks/01_split_and_preprocess.ipynb` (13 cells) + `src/transformers.py`
> **For:** teammates who are new to pandas and scikit-learn syntax.
> **How to read this:** for each cell you get **(1)** what it does in one line, **(2)** the code, **(3)** a line-by-line breakdown, **(4)** the output we got and what it means, and **(5)** gotchas.
> For the *why* behind the decisions, read `PREPROCESSING_WORKFLOW.md`.

---

## Table of Contents

- [Part 0: scikit-learn in 5 Minutes (Read This First)](#part-0--scikit-learn-in-5-minutes-read-this-first)
- [Part 1: `src/transformers.py` (Our Two Custom Steps)](#part-1--srctransformerspy-our-two-custom-steps)
- [Cell 1: Imports & Path Setup](#cell-1--imports--path-setup)
- [Cell 2: Load, Drop Schema-Shift Columns, Add Flags, Duplicates](#cell-2--load-drop-schema-shift-columns-add-flags-duplicates)
- [Cell 3: Edge Cases, Merges, Ratios, Correlation Audit](#cell-3--edge-cases-merges-ratios-correlation-audit)
- [Cell 4: Stratified 70/15/15 Split](#cell-4--stratified-701515-split)
- [Cell 5: Save the Splits](#cell-5--save-the-splits)
- [Cell 6: Separate X/y and Group Columns](#cell-6--separate-xy-and-group-columns)
- [Cell 7: Build & Fit the ColumnTransformer](#cell-7--build--fit-the-columntransformer)
- [Cell 8: Sanity Checks & Skewness Table](#cell-8--sanity-checks--skewness-table)
- [Cell 9: Save `preprocessor.joblib` & Metadata](#cell-9--save-preprocessorjoblib--metadata)
- [Cell 10: Range Check on Scaled Columns](#cell-10--range-check-on-scaled-columns)
- [Cell 11: Which Columns Have Huge z-Scores?](#cell-11--which-columns-have-huge-z-scores)
- [Cell 12: Edge-Case Verification](#cell-12--edge-case-verification)
- [Cell 13: Inspect the `annual_inc < 1000` Rows](#cell-13--inspect-the-annual_inc--1000-rows)
- [Appendix A: Python/Pandas Syntax Cheat Sheet](#appendix-a--pythonpandas-syntax-cheat-sheet-used-in-this-notebook)
- [Appendix B: How to Run & Common Errors](#appendix-b--how-to-run--common-errors)

---

## Part 0: scikit-learn in 5 Minutes (Read This First)

Almost everything in this notebook rests on **four ideas**.

### Idea 1: Every preprocessing tool is an object with `.fit()` and `.transform()`

```python
imp = SimpleImputer(strategy="median")   # 1. create the tool (no data yet)
imp.fit(X_train)                         # 2. LEARN from data (computes medians)
X_train_filled = imp.transform(X_train)  # 3. APPLY what it learned
X_test_filled  = imp.transform(X_test)   #    ...to any other data, using TRAIN medians
```

- **`.fit(X)`** looks at data and **memorises numbers** (medians, means, category lists…).
- **`.transform(X)`** **applies** the memorised numbers. It never learns anything new.
- **`.fit_transform(X)`** is just `.fit(X)` followed by `.transform(X)` in one call. **Use it only on X_train.**

> 🔑 **Leakage rule:** `fit` / `fit_transform` → X_train only. `transform` → X_val, X_test, and new UI inputs.

### Idea 2: Learned things end with an underscore `_`
After `.fit()`, sklearn stores what it learned in attributes ending in `_`:

| Tool | Learned attribute | Contents |
|---|---|---|
| `SimpleImputer` | `statistics_` | the median (or mode) of each column |
| `StandardScaler` | `mean_`, `scale_` | mean and std of each column |
| `OneHotEncoder` / `OrdinalEncoder` | `categories_` | list of categories seen per column |
| Our `QuantileClipper` | `lower_`, `upper_` | the floor/ceiling per column |

That underscore is how you can tell "this was learned from data."

### Idea 3: `Pipeline` = an assembly line of steps run in order
```python
Pipeline([
    ("imputer", SimpleImputer(strategy="median")),   # step 1, named "imputer"
    ("scaler",  StandardScaler()),                   # step 2, named "scaler"
])
```
- It's a **list of `(name, tool)` tuples**. The names are labels you pick, used for accessing steps later (`pipe.named_steps["scaler"]`).
- `pipe.fit(X)` runs fit → transform for step 1, feeds the result into step 2's fit, and so on.
- `pipe.transform(X)` runs each step's `.transform` in order.

### Idea 4: `ColumnTransformer` = different assembly lines for different columns
```python
ColumnTransformer(transformers=[
    ("num", numeric_pipeline, ["loan_amnt", "dti"]),        # (name, tool, columns)
    ("cat", categorical_pipeline, ["purpose", "addr_state"]),
])
```
- It's a **list of `(name, transformer, column_list)` tuples**.
- It sends each column list to its own pipeline, runs them, and then **glues the outputs side by side** (horizontally).
- ⚠️ Any column **not** listed in any group gets **silently dropped** (the default is `remainder="drop"`). That's why Cell 6 has an `assert` making sure every column is assigned.

Keep these four ideas in mind and the rest of the code reads easily.

---

## Part 1: `src/transformers.py` (Our Two Custom Steps)

**What it does:** defines two tools that scikit-learn doesn't have: a **train-only percentile clipper** and a **crash-proof `log(1+x)`**.

**Why a separate `.py` file and not a notebook cell?** When `joblib` saves the preprocessor, it stores the *import path* of each class, not the code itself. A class defined in a notebook gets the path `__main__.QuantileClipper`, which doesn't exist when `app.py` or another notebook loads the file, so you get a crash (`AttributeError: Can't get attribute 'QuantileClipper' on <module '__main__'>`). Put it in `src/transformers.py` and the path becomes `src.transformers.QuantileClipper`, which anyone can import. (Also make sure `src/__init__.py` exists, even empty, so Python treats `src` as a package.)

```python
import numpy as np
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin


class QuantileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Caps extreme outliers using quantiles learned strictly on X_train.
    Skips binary/low-cardinality count columns so rare delinquency flags stay intact.
    """

    def __init__(self, lower_q=0.001, upper_q=0.995, min_unique=20):
        self.lower_q = lower_q
        self.upper_q = upper_q
        self.min_unique = min_unique

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        self.lower_ = np.full(self.n_features_in_, -np.inf, dtype=np.float64)
        self.upper_ = np.full(self.n_features_in_, np.inf, dtype=np.float64)
        for j in range(self.n_features_in_):
            col = X[:, j]
            valid = col[~np.isnan(col)]
            if len(np.unique(valid)) > self.min_unique:
                lo = np.quantile(valid, self.lower_q)
                hi = np.quantile(valid, self.upper_q)
                if hi > lo:
                    self.lower_[j] = lo
                    self.upper_[j] = hi
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.clip(X, self.lower_, self.upper_)


class SafeLog1p(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Applies ln(1 + max(x, 0)) to compress heavy right-skew safely without NaNs."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return np.log1p(np.maximum(X, 0.0))
```

### Line by line

**The class header: `class QuantileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):`**
We "inherit" ready-made behaviour from three sklearn helper classes:
| Parent | What it gives us for free |
|---|---|
| `BaseEstimator` | `get_params()` / `set_params()`, needed for printing, cloning, and saving. **Rule:** `__init__` must store each argument under the *same name* (`self.lower_q = lower_q`) and do nothing else. |
| `TransformerMixin` | A free `.fit_transform()` method (it calls `fit` then `transform`). |
| `OneToOneFeatureMixin` | A free `.get_feature_names_out()` that says "output columns = input columns, same names." Without it, `preprocessor.get_feature_names_out()` in Cell 7 would crash. |

**`__init__(self, lower_q=0.001, upper_q=0.995, min_unique=20)`**
- `lower_q=0.001` is the 0.1st percentile (the floor).
- `upper_q=0.995` is the 99.5th percentile (the ceiling).
- `min_unique=20` means a column must have **more than 20 distinct values** before we clip it at all.
- Nothing is computed here. `__init__` only stores settings.

**`fit(self, X, y=None)`**
- `y=None`: sklearn always passes `y` to `fit`. We don't need it, but the signature must accept it.
- `X = np.asarray(X, dtype=np.float64)` converts whatever comes in (a DataFrame or array) into a NumPy array of 64-bit decimals.
- `self.n_features_in_ = X.shape[1]` stores the number of columns (`shape` is `(rows, columns)`, so `[1]` is the column count). sklearn expects this attribute.
- `np.full(n, -np.inf)` creates an array of length `n` filled with −∞ (and `+np.inf` for upper). **Default bounds are infinite, i.e., "don't clip."**
- `for j in range(self.n_features_in_):` loops over each column index.
  - `col = X[:, j]` means "all rows (`:`), column `j`."
  - `valid = col[~np.isnan(col)]` keeps the non-NaN values. `np.isnan` gives True/False and `~` flips it. (Inside our pipeline the imputer already removed NaNs, so this is just defensive.)
  - `if len(np.unique(valid)) > self.min_unique:` counts distinct values. Flags like `{0,1}` or small counts like `acc_now_delinq` (0–14) fail this check and **stay unclipped**.
  - `np.quantile(valid, 0.001)` / `np.quantile(valid, 0.995)` compute the floor and ceiling from **training data**.
  - `if hi > lo:` catches **zero-inflated** columns. Example: `delinq_amnt` has many different dollar values (>20 unique), but 99.5%+ of rows are $0, so both quantiles are 0 and `hi == lo`. Clipping would turn every non-zero debt into 0, so we skip it. **This is why `delinq_amnt` keeps its real values (z-score up to 86 in Cell 11).**
- `return self`: sklearn rule. `fit` must return the object itself (this allows chaining like `clipper.fit(X).transform(X)`).

**`transform(self, X)`**
- `np.clip(X, self.lower_, self.upper_)` clips **each column with its own bounds**: values below `lower_[j]` become `lower_[j]` and values above `upper_[j]` become `upper_[j]`. Columns with ±∞ bounds pass through unchanged.

**`SafeLog1p`**
- `fit` learns nothing and only records the column count. It exists because every pipeline step must have a `fit`.
- `np.maximum(X, 0.0)` turns any negative number into 0 (element by element).
- `np.log1p(...)` computes `ln(1 + x)`. Examples: `0 → 0`, `1,000 → 6.91`, `10,000 → 9.21`, `100,000 → 11.51`. Huge multiplicative gaps become small, even steps.
- Why "Safe": plain `log1p(-5)` gives NaN. Clamping to 0 first means it **can never produce NaN**, even if a weird value sneaks in from the UI.

---

## Cell 1: Imports & Path Setup

**One-liner:** load the libraries, find the project folder, find the data file, and create the output folders. No ML happens here.

```python
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.transformers import QuantileClipper, SafeLog1p

candidates = [
    ROOT / "Data" / "lending_clean.parquet",
    ROOT / "data" / "lending_clean.parquet",
    ROOT / "lending_clean.parquet",
]
DATA_PATH = next((p for p in candidates if p.exists()), None)
assert DATA_PATH is not None, f"Put lending_clean.parquet inside {ROOT / 'Data'}"

PROCESSED_DIR = ROOT / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
PROCESSED_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)

print("Using input file:", DATA_PATH)
```

### What each import is for
| Import | Used for |
|---|---|
| `sys` | editing `sys.path` (where Python looks for modules) |
| `Path` (pathlib) | OS-safe file paths |
| `joblib` | saving the fitted preprocessor (Cell 9) |
| `numpy as np` | arrays, NaN, math |
| `pandas as pd` | DataFrames (tables) |
| `ColumnTransformer` | different pipelines for different columns (Cell 7) |
| `SimpleImputer` | filling NaNs |
| `train_test_split` | splitting data (Cell 4) |
| `Pipeline` | chaining steps |
| `OneHotEncoder`, `OrdinalEncoder`, `StandardScaler` | encoding text and scaling numbers |

### Line by line
- **`Path.cwd()`** gives the folder Jupyter is running in. If the notebook lives in `ML-PROJECT/notebooks/`, then `cwd` is `.../notebooks`.
- **`ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()`** is a one-line `if/else` (a "ternary"). If we're inside `notebooks/`, go up one level (`.parent`); otherwise we're already at the root. So `ROOT` always points to `ML-PROJECT/`.
- **`if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))`**: Python only searches certain folders when you `import`. Our `src/` folder is in `ML-PROJECT/`, which isn't searched by default from inside `notebooks/`. Adding `ROOT` at position 0 (highest priority) makes `from src.transformers import …` work. `str(...)` is there because `sys.path` holds strings.
- **`from src.transformers import QuantileClipper, SafeLog1p`** imports our custom classes (Part 1).
- **`ROOT / "Data" / "lending_clean.parquet"`**: with `pathlib`, the `/` operator **joins paths**. It works on Windows, Mac, and Linux.
- **`candidates = [...]`** lists the three places the file might be (`Data/` vs `data/`, because people name the folder differently).
- **`next((p for p in candidates if p.exists()), None)`**:
  - `(p for p in candidates if p.exists())` is a *generator* that yields each path that actually exists.
  - `next(generator, None)` takes the **first** one, or returns `None` if there are none.
- **`assert DATA_PATH is not None, "..."`**: `assert condition, message` stops the program with that message if the condition is False. It's a friendly crash instead of a confusing one later.
- **`.mkdir(exist_ok=True)`** creates the folder, and `exist_ok=True` means "don't complain if it already exists."

### Output
```
Using input file: /home/abhinav/3rd_Year/ML/ML-PROJECT/data/lending_clean.parquet
```
The file was found in lowercase `data/`.

### Gotchas
- `ModuleNotFoundError: No module named 'src'` means `src/__init__.py` is missing or you're running from an unexpected folder.
- If you later turn this into `src/preprocessing.py`, use `ROOT = Path(__file__).resolve().parent.parent` instead, because `cwd` depends on where you launch the terminal.

---

## Cell 2: Load, Drop Schema-Shift Columns, Add Flags, Duplicates

**One-liner:** read the data, remove the 14 columns that only exist from Dec-2015, add 2 missingness flags, check for duplicates, and turn negative values into NaN.

```python
df = pd.read_parquet(DATA_PATH)
print(f"Loaded shape: {df.shape}")

# 1. Drop the 14 Dec-2015 schema-shift columns (README Rule 2)
SCHEMA_SHIFT_COLS = [
    "total_bal_il", "open_il_24m", "open_il_12m", "open_act_il",
    "open_acc_6m", "open_rv_12m", "inq_fi", "max_bal_bc",
    "inq_last_12m", "total_cu_tl", "open_rv_24m", "all_util",
    "mths_since_rcnt_il", "il_util",
]
df = df.drop(columns=SCHEMA_SHIFT_COLS, errors="ignore")
print(f"Shape after dropping 14 schema-shift cols: {df.shape}")

# 2. Add explicit informative missingness flags (README Rule 3)
for col in ["emp_length_years", "mths_since_recent_inq"]:
    if col in df.columns:
        df[f"{col}_is_missing"] = df[col].isna().astype("int8")

# 3. Duplicate check
n_dupes = df.duplicated().sum()
print(f"Exact duplicate rows found: {n_dupes}")
if n_dupes > 0:
    df = df.drop_duplicates().reset_index(drop=True)

# 4. Unmask impossible negative values as NaN
for col in ["dti", "credit_history_months"]:
    if col in df.columns:
        bad_mask = df[col] < 0
        print(f"Impossible negative values in '{col}': {bad_mask.sum()} -> set to NaN")
        df.loc[bad_mask, col] = np.nan

print(f"Final clean shape before split: {df.shape} ({df.shape[1] - 2} features + target + issue_year)")
print(f"Default rate: {df['target'].mean() * 100:.2f}%")
print(f"Columns with NaNs remaining: {(df.isna().sum() > 0).sum()}")
```

### Line by line
- **`pd.read_parquet(DATA_PATH)`** reads a Parquet file into a DataFrame. Parquet is a compressed, column-based format that's much faster and smaller than CSV, and it **remembers column types** (CSV doesn't).
- **`df.shape`** gives `(rows, columns)`.
- **`df.drop(columns=[...], errors="ignore")`** returns a new table without those columns. `errors="ignore"` means "if a column is already gone, don't crash," which makes the cell safe to re-run.
- ⚠️ **`df = df.drop(...)`**: we **reassign** to `df`. pandas methods return a *new* DataFrame and the original stays unchanged unless you assign the result (see the `num_sats` bug in Cell 3).

**What the 14 schema-shift columns mean** (all newer credit-bureau fields, mostly about installment loans and recent account opening):
| Column | Meaning |
|---|---|
| `total_bal_il` | total balance on installment accounts |
| `open_il_12m` / `open_il_24m` | installment accounts opened in last 12/24 months |
| `open_act_il` | currently active installment trades |
| `open_acc_6m` | accounts opened in last 6 months |
| `open_rv_12m` / `open_rv_24m` | revolving accounts opened in last 12/24 months |
| `inq_fi` | personal-finance inquiries |
| `inq_last_12m` | credit inquiries in last 12 months |
| `max_bal_bc` | max balance owed on revolving (bank card) accounts |
| `total_cu_tl` | finance trades |
| `all_util` | balance-to-limit across all trades |
| `il_util` | installment balance ÷ original credit |
| `mths_since_rcnt_il` | months since most recent installment account opened |

They're ~95% missing in 2015 and nearly full in 2016. Keeping them would leak the **year** (see the workflow doc).

- **The `for col in [...]` loop for missing flags**:
  - `df[col].isna()` gives a True/False column (True where the value is NaN).
  - `.astype("int8")` turns True/False into 1/0 stored in **1 byte** (the default is 8 bytes).
  - `df[f"{col}_is_missing"] = ...` creates a **new column**, e.g., `emp_length_years_is_missing`. The `f"..."` is an *f-string* that puts the variable's value into the text.
  - These must be created **before** imputation, otherwise the NaNs (and the information that something was missing) are gone.
  - ✅ No leakage: each row's flag depends only on that row.
- **`df.duplicated()`** returns True for each row that is an **exact copy** of an earlier row (all columns equal). `.sum()` counts the Trues, because True counts as 1.
- **`df.drop_duplicates().reset_index(drop=True)`** removes the copies and renumbers rows from 0. (Not triggered here, since there were 0 duplicates.)
- **`bad_mask = df[col] < 0`** is a True/False "mask" column.
- **`df.loc[bad_mask, col] = np.nan`**: `.loc[rows, column]` selects cells. Here that's "rows where the mask is True, in column `col`," and we set them to NaN. Always use `.loc` to modify a DataFrame (chained indexing like `df[col][mask] = …` may silently fail).
- **`df['target'].mean() * 100`**: `target` is 0/1, so its mean is the **fraction of 1s**, i.e. the default rate.
- **`(df.isna().sum() > 0).sum()`**: `df.isna().sum()` counts NaNs per column, `> 0` gives True for columns with any NaN, and the outer `.sum()` counts those columns.
- **`:.2f`** formats the number with 2 decimal places.

### Output
```
Loaded shape: (200000, 91)
Shape after dropping 14 schema-shift cols: (200000, 77)
Exact duplicate rows found: 0
Impossible negative values in 'dti': 0 -> set to NaN
Impossible negative values in 'credit_history_months': 0 -> set to NaN
Final clean shape before split: (200000, 79) (77 features + target + issue_year)
Default rate: 21.54%
Columns with NaNs remaining: 16
```
91 − 14 = 77 columns, then +2 flags = 79. That's **77 features**. The 16 columns with NaNs get filled later, *after* the split.

---

## Cell 3: Edge Cases, Merges, Ratios, Correlation Audit

**One-liner:** clean text, fix impossible numbers, merge duplicate columns, create 4 ratio features, and check that no near-identical columns remain. Everything here is row by row, so it's safe before the split.

```python
# 1. Clean text columns (remove stray spaces & disguised null words)
cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns
for col in cat_cols:
    s = df[col].astype("object")
    mask = s.notna()
    s.loc[mask] = s.loc[mask].astype(str).str.strip()
    df[col] = s.replace({"": np.nan, "NA": np.nan, "N/A": np.nan, "null": np.nan, "None": np.nan})

# Merge ultra-rare home_ownership labels (ANY / NONE -> OTHER)
if "home_ownership" in df.columns:
    n_rare = int(df["home_ownership"].isin(["ANY", "NONE"]).sum())
    df["home_ownership"] = df["home_ownership"].replace({"ANY": "OTHER", "NONE": "OTHER"})
    print(f"Merged {n_rare} rare home_ownership rows (ANY/NONE -> OTHER)")

# 2. Unmask impossible / error-code numbers as NaN (filled later using Train median)
bad_checks = [
    ("dti", lambda s: (s < 0) | (s > 100)),          # catches -1 and 999 error codes
    ("annual_inc", lambda s: s < 1000),                # avoids dividing by 0 in ratios
    ("revol_bal", lambda s: s < 0),
    ("revol_util", lambda s: s < 0),
    ("bc_util", lambda s: s < 0),
    ("emp_length_years", lambda s: s < 0),
    ("credit_history_months", lambda s: s < 0),
]
print("\nBad / impossible values converted to NaN:")
for col, cond in bad_checks:
    if col in df.columns:
        bad_mask = cond(df[col])
        n_bad = int(bad_mask.sum())
        if n_bad > 0:
            df.loc[bad_mask, col] = np.nan
        print(f"  {col:25s}: {n_bad:4d}")

# 3. Merge perfectly redundant columns
if {"fico_range_low", "fico_range_high"}.issubset(df.columns):
    df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2.0
    df = df.drop(columns=["fico_range_low", "fico_range_high"])
    print("\nMerged fico_range_low + fico_range_high -> fico_avg")
df = df.drop(columns = ["num_sats"],errors = "ignore")
for dup_col in ["funded_amnt", "funded_amnt_inv"]:
    if dup_col in df.columns and "loan_amnt" in df.columns:
        if df[dup_col].corr(df["loan_amnt"]) > 0.99:
            df = df.drop(columns=[dup_col])
            print(f"Dropped near-identical duplicate column: {dup_col}")

# 4. Create 4 underwriting ratios
df["loan_to_income"] = df["loan_amnt"] / (df["annual_inc"] + 1.0)
df["installment_to_monthly_inc"] = df["installment"] / ((df["annual_inc"] / 12.0) + 1.0)
df["revol_bal_to_income"] = df["revol_bal"] / (df["annual_inc"] + 1.0)
df["open_to_total_acc"] = df["open_acc"] / (df["total_acc"].clip(lower=0) + 1.0)

# 5. Quick safety audit
num_check = df.select_dtypes(include=[np.number]).drop(columns=["target", "issue_year"], errors="ignore")
corr_upper = num_check.corr().abs().where(np.triu(np.ones((num_check.shape[1], num_check.shape[1])), k=1).astype(bool))
high_pairs = [
    (r, c, round(corr_upper.loc[r, c], 4))
    for r in corr_upper.index for c in corr_upper.columns
    if corr_upper.loc[r, c] > 0.98
]
print(f"\nRemaining pairs with |corr| > 0.98: {high_pairs}")
print(f"Clean shape ready for 70/15/15 split: {df.shape} ({df.shape[1] - 2} features + target + issue_year)")
```

### Block 1: text cleanup
- **`df.select_dtypes(include=["object", "string", "category"])`** selects only the text-type columns. `.columns` gives their names.
- **`s = df[col].astype("object")`** converts to the generic Python-object type so we can freely put strings and NaN in it.
- **`mask = s.notna()`**: True where there's a real value. We only want to clean real values (calling `str()` on NaN would turn it into the text `"nan"`).
- **`s.loc[mask].astype(str).str.strip()`**: `.str` gives access to string methods for every cell, and `.strip()` removes leading and trailing spaces (`"  RENT "` → `"RENT"`).
- **`s.replace({...})`** takes a dictionary `{old: new}` and swaps "fake null" words for real `np.nan`.
- **`.isin(["ANY", "NONE"])`** is True if the value is in that list. `int(... .sum())` counts them.
- **`.replace({"ANY": "OTHER", "NONE": "OTHER"})`** merges the rare labels.

### Block 2: impossible numbers
- **`bad_checks`** is a **list of tuples**, each `(column_name, rule)`.
- **`lambda s: (s < 0) | (s > 100)`**: a `lambda` is a tiny unnamed function. `lambda s: …` means "given `s`, return …". In pandas, `|` means element-wise **OR** (use `|` and `&`, not `or` / `and`, and **always wrap each condition in brackets**).
- **`for col, cond in bad_checks:`** *unpacks* each tuple into two variables.
- **`cond(df[col])`** calls the lambda on that column and gets back a True/False mask.
- **`{col:25s}`** pads the text to 25 characters, and **`{n_bad:4d}`** prints an integer padded to 4 characters. That's purely cosmetic, so the printout lines up.

**What these columns mean:**
| Column | Meaning | Why the rule |
|---|---|---|
| `dti` | monthly debt ÷ monthly income × 100 | `-1` / `999` are error codes (e.g., income $0) or typos |
| `annual_inc` | yearly self-reported income ($) | `< 1000` were all Joint Apps with $0/$1 (verified in Cell 13) |
| `revol_bal` | total credit-card (revolving) balance ($) | can't be negative |
| `revol_util` | revolving balance ÷ credit limit (%) | can't be negative (*above* 100 is valid: over the limit) |
| `bc_util` | bank-card balance ÷ bank-card limit (%) | can't be negative |
| `emp_length_years` | years at current job (0–10) | can't be negative |
| `credit_history_months` | months since first credit line opened | can't be negative |

### Block 3: merges
- **`{"fico_range_low", "fico_range_high"}.issubset(df.columns)`**: `{…}` is a Python **set**, and `.issubset` checks that both names exist. That guard means re-running the cell won't crash after the columns have been dropped.
- **`fico_avg = (low + high) / 2`**: `high` is always `low + 4`, so they're 100% correlated. One column holds all the information.
- **`df = df.drop(columns=["num_sats"], errors="ignore")`**: `num_sats` (satisfactory accounts) is 0.9986 correlated with `open_acc`. ⚠️ An earlier version was `df.drop(columns=["num_sats"])` **without** `df =`, so it did nothing. Always reassign.
- **`df[a].corr(df[b])`** gives the Pearson correlation between two columns (−1 to +1). Here it's a safety net for `funded_amnt` (not present in our file, so nothing printed).

### Block 4: ratios
- Column arithmetic is **element-wise**: `df["loan_amnt"] / df["annual_inc"]` divides row by row, with no loop needed.
- **`+ 1.0`** keeps us from dividing by 0.
- **`.clip(lower=0)`** turns negatives into 0 (pandas' version of `np.maximum`).
- If `annual_inc` is NaN, the result is NaN. It gets filled with the **train median** in Cell 7, so no leakage.

### Block 5: the correlation audit
This finds **every pair of numeric columns that are more than 98% correlated**.
- **`num_check.corr()`** builds the full correlation matrix (every column vs every column). `.abs()` takes absolute values, since −0.99 is just as redundant as +0.99.
- The matrix is symmetric (A-vs-B == B-vs-A) and its diagonal is 1 (a column vs itself). We only want each pair once:
  - **`np.ones((n, n))`** is an n×n matrix of 1s.
  - **`np.triu(..., k=1)`** keeps only the **upper triangle above the diagonal** (`k=1` skips the diagonal itself) and zeroes everything else.
  - **`.astype(bool)`** turns 1/0 into True/False.
  - **`.where(mask)`** keeps values where the mask is True and replaces the rest with NaN.
- **The list comprehension** `[(r, c, value) for r in rows for c in cols if value > 0.98]` is a compact double loop that collects matching pairs. NaN comparisons are always False, so the hidden lower triangle is ignored automatically.
- **`round(x, 4)`** rounds to 4 decimal places.

### Output
```
Merged 15 rare home_ownership rows (ANY/NONE -> OTHER)

Bad / impossible values converted to NaN:
  dti                      :   31
  annual_inc               :   19
  revol_bal                :    0
  ...
Merged fico_range_low + fico_range_high -> fico_avg

Remaining pairs with |corr| > 0.98: []
Clean shape ready for 70/15/15 split: (200000, 81) (79 features + target + issue_year)
```
79 columns → −2 FICO +1 `fico_avg` −1 `num_sats` +4 ratios = **81 columns = 79 features**. The empty `[]` confirms no redundant pairs are left. (Before the `annual_inc < 1000` fix, this list showed the 3 income ratios at 0.998+. That was the clue to the $1-income bug.)

---

## Cell 4: Stratified 70/15/15 Split

**One-liner:** cut the 200k rows into Train (70%), Val (15%), and Test (15%), keeping the default rate **and** the 2015/2016 mix identical in all three.

```python
strat_key = df["issue_year"].astype(str) + "_" + df["target"].astype(str)

train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=strat_key,
    random_state=42,
)

temp_strat = temp_df["issue_year"].astype(str) + "_" + temp_df["target"].astype(str)
val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_strat,
    random_state=42,
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)
test_df = test_df.reset_index(drop=True)

for name, split in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    yr_2015_pct = (split["issue_year"] == 2015).mean() * 100
    print(
        f"{name:5s} -> rows: {len(split):6,} | "
        f"default rate: {split['target'].mean() * 100:.2f}% | "
        f"2015 share: {yr_2015_pct:.2f}%"
    )
```

### Why two cuts?
`train_test_split` can only cut into **2** pieces at a time. So:
1. **Cut 1:** 100% → 70% train + 30% temp (`test_size=0.30`).
2. **Cut 2:** that 30% temp → half and half (`test_size=0.50`), giving 15% val + 15% test.

### Building `strat_key`
- **`.astype(str)`** turns `2015` into `"2015"` and `1` into `"1"`.
- **`+ "_" +`** glues the strings together, so every row gets one of **4 labels**: `"2015_0"`, `"2015_1"`, `"2016_0"`, `"2016_1"`.
- Why combine them? `stratify=` accepts only **one** 1-D label array, and passing two columns raises an error. Gluing turns the 2×2 combination into one 4-class label.

| Row | issue_year | target | strat_key |
|---|---|---|---|
| 0 | 2015 | 0 | `"2015_0"` |
| 1 | 2016 | 1 | `"2016_1"` |
| 2 | 2015 | 1 | `"2015_1"` |
| … | … | … | … |

### `train_test_split` arguments
| Argument | Meaning |
|---|---|
| `df` | the table to split (it can also take several arrays at once, e.g. `X, y`) |
| `test_size=0.30` | fraction that goes to the **second** output (`temp_df`) |
| `stratify=strat_key` | keep the proportions of each label equal in both outputs |
| `random_state=42` | fixed random seed, so **everyone on the team gets the exact same split** every run (42 is just a convention) |

It returns **two** DataFrames, which we "unpack" into `train_df, temp_df`.

### What stratification actually does internally
sklearn **never looks at your features**. It only works with row numbers grouped by the label:
1. **Group** row numbers into 4 buckets by `strat_key`.
2. **Shuffle inside each bucket** (seeded).
3. **Take 30% of each bucket** for temp and 70% for train.
4. **Merge** the bucket pieces back together and shuffle.

| Bucket | Total (approx.) | → train (70%) | → temp (30%) |
|---|---|---|---|
| `2015_0` | ~89,650 | ~62,755 | ~26,895 |
| `2015_1` | ~22,679 | ~15,875 | ~6,804 |
| `2016_0` | ~67,252 | ~47,076 | ~20,176 |
| `2016_1` | ~20,419 | ~14,293 | ~6,126 |
| **Total** | **200,000** | **140,000** | **60,000** |

The same logic in plain Python, so you can see there's no magic:
```python
rng = np.random.default_rng(42)
train_idx, temp_idx = [], []
for label in strat_key.unique():                 # loop over 4 buckets
    bucket = np.where(strat_key == label)[0]     # row numbers with this label
    rng.shuffle(bucket)                          # shuffle within bucket
    cut = int(round(len(bucket) * 0.30))         # 30% quota
    temp_idx.append(bucket[:cut])                # first 30% → temp
    train_idx.append(bucket[cut:])               # rest → train
train_idx = rng.permutation(np.concatenate(train_idx))
temp_idx  = rng.permutation(np.concatenate(temp_idx))
train_df, temp_df = df.iloc[train_idx], df.iloc[temp_idx]
```
(sklearn's real implementation is `StratifiedShuffleSplit`. It's the same idea with careful rounding.)

### Why rebuild `temp_strat` for Cut 2?
The `stratify` array must be **the same length** as the data being split, row for row. `temp_df` has 60,000 rows, while the original `strat_key` has 200,000, so reusing it would crash with a length mismatch. We rebuild the label from `temp_df` itself.

> Edge case: if any label appeared only **once**, sklearn would crash, because one row can't be divided between two sides. Our smallest bucket has ~20k rows, so we're safe.

### `reset_index(drop=True)`
After shuffling, rows keep their old index numbers (e.g., 142091, 17, 88402…). `reset_index` renumbers them 0…N−1. `drop=True` throws the old numbers away instead of adding them as a new `"index"` column.

### The print loop
- **`for name, split in [("Train", train_df), ...]`** loops over (label, table) pairs.
- **`(split["issue_year"] == 2015).mean()`**: the comparison gives True/False, and the mean of True/False is the fraction of Trues, i.e. the share of 2015 loans.
- **`{name:5s}`** pads to 5 chars. **`{len(split):6,}`** pads to 6 chars **with a thousands comma** (`140,000`).

### Output
```
Train -> rows: 140,000 | default rate: 21.54% | 2015 share: 56.16%
Val   -> rows: 30,000 | default rate: 21.54% | 2015 share: 56.16%
Test  -> rows: 30,000 | default rate: 21.54% | 2015 share: 56.17%
```
✅ The split is perfect. The 56.17% is single-row rounding (112,329 × 0.15 = 16,849.35, so Val gets 16,849 and Test gets 16,850).

---

## Cell 5: Save the Splits

**One-liner:** write the three raw (still human-readable) splits to disk so the whole team uses the identical rows.

```python
train_df.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
val_df.to_parquet(PROCESSED_DIR / "val.parquet", index=False)
test_df.to_parquet(PROCESSED_DIR / "test.parquet", index=False)

for fname in ["train.parquet", "val.parquet", "test.parquet"]:
    size_mb = (PROCESSED_DIR / fname).stat().st_size / (1024**2)
    print(f"Saved processed/{fname} ({size_mb:.2f} MB)")
```

- **`.to_parquet(path, index=False)`** saves as Parquet, and `index=False` means don't save the row numbers as a column.
- **`Path.stat().st_size`** gives the file size in bytes. Dividing by `1024**2` (`**` is "to the power of") converts it to megabytes.

### Output
```
Saved processed/train.parquet (13.63 MB)
Saved processed/val.parquet (3.25 MB)
Saved processed/test.parquet (3.25 MB)
```

### Why save the *raw* splits (not the transformed matrices)?
- They still have readable columns (`grade = "B"`, `dti = 18.3`), which is useful for **error analysis** ("which grades do we get wrong?") and for plotting.
- Anyone can re-create the transformed matrix in under a second with `preprocessor.transform(...)`.
- They contain `target` and `issue_year`, so the evaluation code has the true labels.

---

## Cell 6: Separate X/y and Group Columns

**One-liner:** split inputs (X) from answers (y), and sort all 79 features into 5 buckets so each type gets the right treatment, deciding **only from X_train**.

```python
DROP_FROM_X = ["target", "issue_year"]

X_train = train_df.drop(columns=DROP_FROM_X)
y_train = train_df["target"].to_numpy(dtype=np.int8)

X_val = val_df.drop(columns=DROP_FROM_X)
y_val = val_df["target"].to_numpy(dtype=np.int8)

X_test = test_df.drop(columns=DROP_FROM_X)
y_test = test_df["target"].to_numpy(dtype=np.int8)

ordinal_cols = ["grade", "sub_grade"]
grade_order = ["A", "B", "C", "D", "E", "F", "G"]
subgrade_order = [f"{g}{n}" for g in grade_order for n in range(1, 6)]

nominal_cols = [
    c for c in X_train.select_dtypes(exclude=[np.number]).columns
    if c not in ordinal_cols
]
numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

binary_flag_cols = [
    c for c in numeric_cols
    if set(X_train[c].dropna().unique()).issubset({0, 1})
]
cont_num_cols = [c for c in numeric_cols if c not in binary_flag_cols]


def is_truly_skewed(series: pd.Series) -> bool:
    valid = series.dropna()
    if valid.nunique() <= 20 or valid.min() < 0:
        return False
    hi = valid.quantile(0.995)
    return valid.clip(upper=hi).skew() > 1.5


skewed_num_cols = [c for c in cont_num_cols if is_truly_skewed(X_train[c])]
regular_num_cols = [c for c in cont_num_cols if c not in skewed_num_cols]

total_assigned = (
    len(ordinal_cols) + len(nominal_cols) + len(binary_flag_cols)
    + len(skewed_num_cols) + len(regular_num_cols)
)
assert total_assigned == X_train.shape[1], "Column mismatch!"

print(...)  # prints the 5 groups
```

### Block 1: X and y
- **`X` = features (inputs), `y` = target (the answer).** That's standard ML naming. Capital X because it's a 2-D table; lowercase y because it's a 1-D list.
- **`train_df.drop(columns=DROP_FROM_X)`** gives a new table without `target` and `issue_year`. The original `train_df` is untouched.
  - `target` is the answer itself. Leaving it in X is the ultimate leak.
  - `issue_year` was only for fair splitting; as a feature it teaches a "which year" shortcut.
- **`.to_numpy(dtype=np.int8)`** converts the pandas Series to a plain NumPy array of 1-byte integers. That's 8× smaller than the default `int64`, and it avoids index-alignment surprises when passing `y` to XGBoost, LightGBM, and similar libraries.

### Block 2: ordinal columns and their order
- **`grade_order`** is the explicit risk ranking. `OrdinalEncoder` will map `A→0, B→1, …, G→6`.
- **`[f"{g}{n}" for g in grade_order for n in range(1, 6)]`** is a **nested list comprehension**. It reads like:
  ```python
  subgrade_order = []
  for g in grade_order:          # outer loop: A, B, ..., G
      for n in range(1, 6):      # inner loop: 1, 2, 3, 4, 5  (range stops BEFORE 6)
          subgrade_order.append(f"{g}{n}")
  # → ["A1","A2","A3","A4","A5","B1",...,"G5"]  (35 items, mapped to 0..34)
  ```
- Why not let sklearn sort them automatically? Being explicit means the mapping **never shifts**, even if a rare sub-grade like `G5` happens to be absent from some sample.

### Block 3: nominal vs numeric
- **`select_dtypes(exclude=[np.number])`** gives every non-numeric column. `if c not in ordinal_cols` removes `grade` and `sub_grade`, so they aren't one-hot encoded *as well*.
- **`select_dtypes(include=[np.number])`** gives every numeric column (int8, float64, …). `.tolist()` converts the pandas Index into a normal Python list.

The 6 nominal columns:
| Column | Meaning | Example values |
|---|---|---|
| `home_ownership` | housing status | MORTGAGE, RENT, OWN, OTHER |
| `verification_status` | was income verified? | Verified, Source Verified, Not Verified |
| `purpose` | what the loan is for | debt_consolidation, credit_card, medical, … |
| `addr_state` | US state | CA, NY, TX, … (~50) |
| `initial_list_status` | how the loan was listed to investors | w (whole), f (fractional) |
| `application_type` | single or joint borrower | Individual, Joint App |

### Block 4: binary flags
- **`X_train[c].dropna().unique()`** gives the distinct non-NaN values.
- **`set(...)`** turns that into a Python set, and **`.issubset({0, 1})`** checks "are all values just 0 and/or 1?"
- Result: the 7 `*_is_missing` flags. They get their own bucket so they **stay exactly 0/1** (no clipping, no log, no scaling).

### Block 5: `is_truly_skewed`, the skew detector
- **`series: pd.Series) -> bool`** are *type hints*. They're documentation only ("takes a Series, returns True/False") and Python doesn't enforce them.
- **`valid = series.dropna()`** ignores NaNs for this check only (X_train isn't modified).
- **`valid.nunique() <= 20`** skips flags and small counts. A column that's 98% zeros has huge mathematical skew, but `log` doesn't help a `{0,1,2}` column.
- **`valid.min() < 0`** skips anything with negatives, because `log(1+x)` doesn't make sense there.
- **`hi = valid.quantile(0.995)`** gives the 99.5th percentile (matching the clipper's ceiling).
- **`valid.clip(upper=hi).skew() > 1.5`**: **first remove the top 0.5%, then measure skewness.** This stops a bell-shaped column with 5 typo rows at 999,999 from being falsely flagged as skewed.
- **What is skewness?** A number describing how lopsided a distribution is. ≈0 means symmetric, a big positive value means a long right tail (a few huge values), and a negative value means a long left tail. pandas `.skew()` computes the standard *sample skewness*: roughly the average of `((x − mean)/std)³`. Cubing preserves the sign, so a big right tail gives a big positive number.

Then:
- **`skewed_num_cols = [c for c in cont_num_cols if is_truly_skewed(X_train[c])]`** tests each column on **X_train only**, so even the decision of *which columns get logged* has zero test leakage.
- **`regular_num_cols`** is everything else.

### Block 6: the safety check
- `assert total_assigned == X_train.shape[1]` makes sure the 5 buckets add up to all 79 columns. **Remember:** `ColumnTransformer` silently drops unassigned columns, so this assert is what catches a mistake.

### Output
```
Total input features: 79
  Skewed numeric -> log1p (20): ['annual_inc', 'delinq_2yrs', 'pub_rec', 'revol_bal', 'tot_coll_amt', 'tot_cur_bal'] ...
  Regular numeric (44): ['loan_amnt', 'int_rate', 'installment', 'dti', 'inq_last_6mths', 'mths_since_last_delinq'] ...
  Binary 0/1 flags unscaled (7): ['mths_since_last_major_derog_is_missing', ..., 'mths_since_recent_inq_is_missing']
  Ordinal (2): ['grade', 'sub_grade']
  Nominal (6): ['home_ownership', 'verification_status', 'purpose', 'addr_state', 'initial_list_status', 'application_type']
```
20 + 44 + 7 + 2 + 6 = **79** ✅. (`delinq_2yrs` and `pub_rec` landed in "skewed" because they have more than 20 distinct values and stay right-skewed after the 99.5% clip.)

---

## Cell 7: Build & Fit the ColumnTransformer

**One-liner:** define the 5 assembly lines, combine them into one `preprocessor`, **learn on X_train**, and transform all three splits into clean numeric matrices.

```python
skewed_num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("clipper", QuantileClipper(lower_q=0.001, upper_q=0.995)),
    ("log1p", SafeLog1p()),
    ("scaler", StandardScaler()),
])

regular_num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("clipper", QuantileClipper(lower_q=0.001, upper_q=0.995)),
    ("scaler", StandardScaler()),
])

binary_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
])

ordinal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    (
        "encoder",
        OrdinalEncoder(
            categories=[grade_order, subgrade_order],
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        ),
    ),
    ("scaler", StandardScaler()),
])

nominal_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num_skew", skewed_num_pipeline, skewed_num_cols),
        ("num_reg", regular_num_pipeline, regular_num_cols),
        ("bin", binary_pipeline, binary_flag_cols),
        ("ord", ordinal_pipeline, ordinal_cols),
        ("nom", nominal_pipeline, nominal_cols),
    ],
    verbose_feature_names_out=False,
)

X_train_proc = preprocessor.fit_transform(X_train).astype(np.float32)
X_val_proc = preprocessor.transform(X_val).astype(np.float32)
X_test_proc = preprocessor.transform(X_test).astype(np.float32)

feature_names = preprocessor.get_feature_names_out().tolist()

print("Transformed shapes (float32):")
print("  X_train_proc:", X_train_proc.shape)
print("  X_val_proc:  ", X_val_proc.shape)
print("  X_test_proc: ", X_test_proc.shape)

for col in binary_flag_cols[:3]:
    idx = feature_names.index(col)
    print(f"  Flag check '{col}': unique = {np.unique(X_train_proc[:, idx])}")
```

> **Important:** defining the pipelines (the top half) **does nothing to data yet**. It's just a blueprint. The data is only touched at `fit_transform`.

### Each tool explained (with its arguments)

#### `SimpleImputer`
| Argument | Meaning | Learns (`.statistics_`) |
|---|---|---|
| `strategy="median"` | fill NaN with the column's median | median of each column in X_train |
| `strategy="most_frequent"` | fill with the most common value (the mode); works for text too | mode of each column |
| `strategy="constant", fill_value="Missing"` | fill with a fixed value | nothing (just uses `"Missing"`) |

- **Median** for numbers, because it's robust to outliers.
- **Most frequent** for flags and grades. These have 0 NaNs in our data, so it's a **seatbelt**: if the UI ever sends an empty grade, nothing crashes.
- **`"Missing"`** for nominal text, which makes "missing" its own category, so one-hot encoding can give it its own column.

#### `QuantileClipper(lower_q=0.001, upper_q=0.995)` (ours)
Floors and ceilings per column, learned on train. Skips columns with ≤ 20 unique values and zero-inflated columns. (See Part 1.)

#### `SafeLog1p()` (ours)
`log(1 + max(x, 0))`, only on the 20 skewed columns.

#### `StandardScaler()`
- Learns `mean_` and `scale_` (std) per column, then applies `z = (x − mean) / std`.
- Output: each column has mean 0 and std 1. A value of `+2` means "2 standard deviations above the typical borrower."
- **Down each column**, never across a row.
- **Order matters:** we scale **after** clipping and log, so the mean and std describe the clean bulk of the data rather than the extreme tails.

#### `OrdinalEncoder(...)`
| Argument | Meaning |
|---|---|
| `categories=[grade_order, subgrade_order]` | one ordered list **per column**, in the same order as `ordinal_cols` (`grade` uses the first list, `sub_grade` the second) |
| `handle_unknown="use_encoded_value"` | don't crash on an unseen value… |
| `unknown_value=-1` | …encode it as −1 instead |

Output: `grade` → 0–6 and `sub_grade` → 0–34, then scaled. (We scale them so `sub_grade`'s 0–34 range doesn't dominate PCA.)

#### `OneHotEncoder(handle_unknown="ignore", sparse_output=False)`
- For each category it creates a 0/1 column named `<column>_<value>`, e.g. `purpose_credit_card`.
  ```
  home_ownership      →   home_ownership_MORTGAGE  _OTHER  _OWN  _RENT
  "RENT"                          0                  0       0     1
  "OWN"                           0                  0       1     0
  ```
- `handle_unknown="ignore"`: if a category never seen in training shows up (say, in the UI), output all 0s instead of crashing.
- `sparse_output=False`: return a normal dense NumPy array. (The default is a "sparse" matrix that stores only the non-zeros. It saves memory but is awkward to mix with the other blocks.) Note: older sklearn (< 1.2) called this argument `sparse`.
- One-hot columns are **not scaled**. Scaling a rare 0/1 column would blow it up (see the workflow doc, 7.4).

### `ColumnTransformer(...)`
- `transformers=[(name, pipeline, columns), …]` lists the 5 lines. The names (`"num_skew"`, …) are labels, and you can access the fitted pipelines later via `preprocessor.named_transformers_["num_skew"]`.
- **Output column order = the order of this list:** 20 skewed → 44 regular → 7 flags → 2 ordinal → 74 one-hot = **147**. So `feature_names[0]` is `annual_inc`.
- `verbose_feature_names_out=False` gives clean names (`annual_inc`, `addr_state_CA`) instead of prefixed ones (`num_skew__annual_inc`, `nom__addr_state_CA`).

### The three transform lines (the heart of leakage prevention)
```python
X_train_proc = preprocessor.fit_transform(X_train)   # LEARN + APPLY on train
X_val_proc   = preprocessor.transform(X_val)         # APPLY only
X_test_proc  = preprocessor.transform(X_test)        # APPLY only
```
When `.fit_transform(X_train)` runs, inside each line:
1. The imputer learns the train medians, fills the NaNs, and passes the result on.
2. The clipper learns the train percentiles, clips, and passes on.
3. Log, then the scaler learns the train mean and std, scales, and passes on.
4. The encoder learns the category list from train.

`.transform(X_val)` reuses **all** of those numbers. That guarantees (a) **zero leakage** and (b) **identical 147-column layouts** for train, val, and test. If you called `fit_transform` on test, one-hot could even create *different* columns, and the model would break.

### `.astype(np.float32)`
The default output is `float64` (8 bytes per number). `float32` (4 bytes) **halves memory**, and train goes to ~82 MB. ML models don't need that extra precision.

### `get_feature_names_out()`
The output is a bare NumPy array **with no column names**. This returns the 147 names in order, which we need later for feature-importance and SHAP plots. (It works with our custom classes thanks to `OneToOneFeatureMixin`.)

### Flag check
- `feature_names.index(col)` finds the position of the column in the list.
- `X_train_proc[:, idx]` gives all rows of that column, and `np.unique(...)` gives its distinct values.

### Output
```
Transformed shapes (float32):
  X_train_proc: (140000, 147)
  X_val_proc:   (30000, 147)
  X_test_proc:  (30000, 147)
  Flag check 'mths_since_last_major_derog_is_missing': unique = [0. 1.]
  ...
```
✅ The same 147 columns in every split, and the flags are still exactly 0/1.

---

## Cell 8: Sanity Checks & Skewness Table

**One-liner:** prove there are no NaN or Inf values left, and show how much the skew dropped.

```python
for name, arr in [("Train", X_train_proc), ("Val", X_val_proc), ("Test", X_test_proc)]:
    n_nan = np.isnan(arr).sum()
    n_inf = np.isinf(arr).sum()
    assert n_nan == 0 and n_inf == 0, f"{name} has invalid values!"
    print(f"{name:5s} OK -> NaNs: {n_nan}, Infs: {n_inf}, RAM: {arr.nbytes / 1e6:.1f} MB")

check_cols = [c for c in ["annual_inc", "revol_bal", "tot_cur_bal", "tot_hi_cred_lim"] if c in skewed_num_cols]
rows = []
for c in check_cols:
    idx = feature_names.index(c)
    rows.append({
        "feature": c,
        "skew_before": round(float(X_train[c].skew()), 2),
        "skew_after": round(float(pd.Series(X_train_proc[:, idx]).skew()), 2),
    })
display(pd.DataFrame(rows))
```

- **`np.isnan(arr).sum()`** counts NaN cells in the whole matrix. **`np.isinf`** counts ±infinity (which can come from dividing by zero).
- **`assert ... and ...`**: both must be zero, or the notebook stops.
- **`arr.nbytes / 1e6`** gives the memory in MB (`1e6` = 1,000,000).
- **`rows.append({...})`** builds a list of dictionaries, one per feature. `pd.DataFrame(rows)` turns that list into a table.
- **`skew_before`** comes from the raw `X_train` column. **`skew_after`** comes from the transformed matrix column (wrapped in `pd.Series` to use `.skew()`).
- **`display(...)`** is Jupyter's pretty table printer. ⚠️ It **doesn't exist in a plain `.py` script**, so use `print(df.to_string(index=False))` there.

### Output
```
Train OK -> NaNs: 0, Infs: 0, RAM: 82.3 MB
Val   OK -> NaNs: 0, Infs: 0, RAM: 17.6 MB
Test  OK -> NaNs: 0, Infs: 0, RAM: 17.6 MB

           feature  skew_before  skew_after
0       annual_inc        27.72        0.10
1        revol_bal        19.25       -2.39
2      tot_cur_bal         2.91       -0.41
3  tot_hi_cred_lim         4.88       -0.25
```
`revol_bal` went slightly negative because the borrowers with a $0 balance sit at `log(1) = 0`, far left of the main group around 9. Still a big improvement.

**Column meanings:** `tot_cur_bal` is the total current balance across all accounts. `tot_hi_cred_lim` is the total high credit / credit limit across all accounts.

---

## Cell 9: Save `preprocessor.joblib` & Metadata

**One-liner:** save the fitted preprocessor plus a "metadata" dictionary so model training and the UI can reuse them.

```python
joblib.dump(preprocessor, ARTIFACTS_DIR / "preprocessor.joblib")

ui_defaults = {}
for col in numeric_cols:
    ui_defaults[col] = float(X_train[col].median())
for col in ordinal_cols + nominal_cols:
    ui_defaults[col] = str(X_train[col].mode(dropna=True).iloc[0])

metadata = {
    "raw_feature_cols": X_train.columns.tolist(),
    "numeric_cols": numeric_cols,
    "skewed_num_cols": skewed_num_cols,
    "regular_num_cols": regular_num_cols,
    "binary_flag_cols": binary_flag_cols,
    "ordinal_cols": ordinal_cols,
    "nominal_cols": nominal_cols,
    "transformed_feature_names": feature_names,
    "ui_defaults": ui_defaults,
}
joblib.dump(metadata, ARTIFACTS_DIR / "feature_metadata.joblib")

prep_kb = (ARTIFACTS_DIR / "preprocessor.joblib").stat().st_size / 1024
meta_kb = (ARTIFACTS_DIR / "feature_metadata.joblib").stat().st_size / 1024
print(f"Saved artifacts/preprocessor.joblib ({prep_kb:.1f} KB)")
print(f"Saved artifacts/feature_metadata.joblib ({meta_kb:.1f} KB)")
```

- **`joblib.dump(obj, path)`** writes any Python object to disk. (Full explanation in `JOBLIB_EXPLAINED.md`.)
- **`ui_defaults = {}`** creates an empty dictionary (`{key: value}` pairs).
- **`X_train[col].median()`** gives the train median for numeric columns (pandas skips NaN automatically). `float(...)` converts it from a NumPy number to a plain Python float.
- **`X_train[col].mode(dropna=True).iloc[0]`**: `.mode()` returns a Series (there could be ties), and `.iloc[0]` takes the first one. Used for text columns.
- **`ordinal_cols + nominal_cols`**: adding two lists joins them.
- Why `ui_defaults`? The model needs all 79 raw columns, but in the UI a user will only type ~10 (loan amount, income, grade…). The rest get auto-filled with a "typical borrower" value from **training data**.
- **`metadata`** is a dictionary bundling every column list, so other notebooks don't have to recompute the groups.

### Output
```
Saved artifacts/preprocessor.joblib (17.0 KB)
Saved artifacts/feature_metadata.joblib (4.4 KB)
```
17 KB is tiny because the preprocessor stores only learned numbers (a few hundred medians, bounds, means, stds, and category names), **not the data**.

---

## Cell 10: Range Check on Scaled Columns

**One-liner:** confirm the big-dollar columns are now small z-scores, and see the global min/max.

```python
cols_to_check = ["annual_inc", "tot_cur_bal", "loan_amnt", "mths_since_last_delinq_is_missing"]
for col in cols_to_check:
    idx = feature_names.index(col)
    v = X_train_proc[:, idx]
    print(f"{col:35s} | min={v.min():6.2f}  max={v.max():6.2f}  mean={v.mean():6.3f}  std={v.std():5.3f}")

print(f"\nGlobal range across ALL 147 columns: min={X_train_proc.min():.2f}, max={X_train_proc.max():.2f}")
```

- **`v.min() / .max() / .mean() / .std()`** are NumPy array statistics.
- **`:6.2f`** means width 6, 2 decimals. **`:6.3f`** means 3 decimals.
- **`X_train_proc.min()`** with no axis gives the min over the **entire** matrix.

### Output
```
annual_inc                          | min= -3.48  max=  3.13  mean= 0.000  std=1.000
tot_cur_bal                         | min= -4.01  max=  1.93  mean= 0.000  std=1.000
loan_amnt                           | min= -1.57  max=  2.37  mean=-0.000  std=1.000
mths_since_last_delinq_is_missing   | min=  0.00  max=  1.00  mean= 0.477  std=0.499

Global range across ALL 147 columns: min=-7.90, max=150.15
```
- Scaled columns: mean 0, std 1 ✅. (`-0.000` is just a tiny negative rounding error.)
- The flag stays 0/1, with mean 0.477, meaning **47.7%** of borrowers have no delinquency history.
- `max = 150.15` looks scary. Cell 11 explains it.

---

## Cell 11: Which Columns Have Huge z-Scores?

**One-liner:** find the 8 columns with the largest transformed values and compare them with their raw max.

```python
max_per_col = X_train_proc.max(axis=0)
top_idx = np.argsort(max_per_col)[::-1][:8]
for idx in top_idx:
    print(f"{feature_names[idx]:35s} | max_z = {max_per_col[idx]:7.2f} | raw_max = {X_train[feature_names[idx]].max() if feature_names[idx] in X_train.columns else 'OHE'}")
```

- **`.max(axis=0)`**: `axis=0` means "go down the rows," giving **one max per column** (147 numbers). (`axis=1` would give one per row.)
- **`np.argsort(arr)`** returns the **positions** that would sort the array in ascending order. **`[::-1]`** reverses it (Python slice syntax `start:stop:step`, and step −1 goes backwards), giving descending order. **`[:8]`** takes the first 8.
- The inline **`x if condition else 'OHE'`** looks up the raw max only for original columns (one-hot columns don't exist in raw `X_train`).

### Output
```
acc_now_delinq                      | max_z =  150.15 | raw_max = 14.0
delinq_amnt                         | max_z =   86.47 | raw_max = 76735.0
collections_12_mths_ex_med          | max_z =   82.75 | raw_max = 14.0
num_tl_120dpd_2m                    | max_z =   62.58 | raw_max = 2.0
num_tl_30dpd                        | max_z =   59.07 | raw_max = 4.0
chargeoff_within_12_mths            | max_z =   53.71 | raw_max = 6.0
num_tl_90g_dpd_24m                  | max_z =   38.73 | raw_max = 20.0
pub_rec_bankruptcies                | max_z =   19.70 | raw_max = 8.0
```
These are **rare credit-distress counts**: 0 for 99%+ of borrowers. Their std is tiny, so even a real `2` becomes z ≈ 62. The clipper **deliberately skipped them** (≤ 20 unique values, or 99.5th percentile = 0). That's correct, because clipping would erase real red flags. Trees aren't affected at all, and the effect on PCA is minor. (Column meanings are in the workflow doc, 7.6.)

---

## Cell 12: Edge-Case Verification

**One-liner:** double-check that Cell 3's fixes actually landed in the saved training split.

```python
print("dti > 100 count:", (train_df["dti"] > 100).sum(), "| max dti:", train_df["dti"].max())
print("annual_inc <= 0 count:", (train_df["annual_inc"] <= 0).sum())
print("\nhome_ownership counts:\n", train_df["home_ownership"].value_counts())
```

- **`.value_counts()`** counts how many times each distinct value appears.

### Output
```
dti > 100 count: 0 | max dti: 99.4
annual_inc <= 0 count: 0

home_ownership counts:
MORTGAGE    67856
RENT        56115
OWN         16020
OTHER           9
```
✅ All of Cell 3's fixes are confirmed. (Note: NaN comparisons are False, so the masked rows don't show up in these counts. That's what we want.)

---

## Cell 13: Inspect the `annual_inc < 1000` Rows

**One-liner:** look at the *raw* file to see who the `< $1,000` income borrowers really are before we mask them, instead of trusting the cutoff blindly.

```python
raw_check = pd.read_parquet(DATA_PATH)
tiny_inc = raw_check[raw_check["annual_inc"] < 1000][
    ["annual_inc", "loan_amnt", "application_type", "dti", "grade", "target"]
]
print(f"Total rows with annual_inc < $1,000: {len(tiny_inc)}")
display(tiny_inc.head(20))
```

- We re-read the **original** file because `df` has already been modified.
- **`raw_check[condition]`** is *boolean indexing*: it keeps the rows where the condition is True.
- **`[[...list of columns...]]`**: **double brackets** select several columns and return a DataFrame. (Single brackets with one name return a Series.)
- **`.head(20)`** gives the first 20 rows.

### Output (summary)
All **19 of 19** rows are **`Joint App`**, with `annual_inc` of **$0 or $1**, `dti = NaN`, and loans of $6k–$24k. The co-borrower's income was in a joint-income column dropped upstream. That proves these rows are data-entry artefacts, not real low earners, so masking them is justified.

> This cell is a one-time investigation. Delete it (and Cells 10–12) if you convert the notebook into `src/preprocessing.py`.

---

## Appendix A: Python/Pandas Syntax Cheat Sheet (Used in This Notebook)

| Syntax | Meaning | Example |
|---|---|---|
| `f"text {var}"` | f-string, puts a variable into text | `f"rows: {len(df)}"` |
| `{x:.2f}` | 2 decimal places | `21.54` |
| `{x:6,}` | width 6, thousands comma | `140,000` |
| `{s:25s}` | pad a string to 25 chars | |
| `[expr for x in items if cond]` | list comprehension (a compact loop) | `[c for c in cols if c != "id"]` |
| `lambda s: s < 0` | tiny unnamed function | |
| `a if cond else b` | one-line if/else | |
| `a, b = func()` | unpack 2 return values | `train_df, temp_df = train_test_split(...)` |
| `{"a", "b"}` | set (unique items) | `.issubset(...)` |
| `{"k": v}` | dictionary | `ui_defaults["dti"] = 17.8` |
| `assert cond, "msg"` | crash with a message if cond is False | |
| `Path / "folder"` | join paths | |
| `df[col]` | one column (Series) | |
| `df[[c1, c2]]` | several columns (DataFrame) | |
| `df[mask]` | rows where mask is True | |
| `df.loc[mask, col] = v` | set cells safely | |
| `(cond1) \| (cond2)` / `&` | element-wise OR / AND (brackets required) | |
| `.isna()` / `.notna()` | NaN True/False mask | |
| `.astype("int8")` | change type | |
| `.drop(columns=[...])` | remove columns (**must reassign**) | `df = df.drop(...)` |
| `.reset_index(drop=True)` | renumber rows 0..N−1 | |
| `.value_counts()` | count each distinct value | |
| `.select_dtypes(include/exclude=...)` | pick columns by type | |
| `.to_numpy()` | pandas → NumPy array | |
| `arr[:, j]` | NumPy: all rows, column j | |
| `arr.max(axis=0)` | per-column max | |
| `np.argsort(a)[::-1]` | positions sorted descending | |

---

## Appendix B: How to Run & Common Errors

### Run order
1. Make sure `data/lending_clean.parquet`, `src/__init__.py`, and `src/transformers.py` exist.
2. In JupyterLab: **Kernel → Restart Kernel and Run All Cells**. That ensures a clean, top-to-bottom run. Cells depend on earlier ones (e.g., Cell 3 changes `df` in place), so running cells out of order or twice can give wrong results.

### Common errors
| Error | Cause | Fix |
|---|---|---|
| `AssertionError: Put lending_clean.parquet inside ...` | data file not found | place it in `data/` or `Data/` |
| `ModuleNotFoundError: No module named 'src'` | `src/__init__.py` missing or wrong folder | create the empty `__init__.py`; run from the repo |
| `AttributeError: Can't get attribute 'QuantileClipper' on <module '__main__'>` | class defined in a notebook, not in `src/` | keep it in `src/transformers.py` |
| `KeyError: "['num_sats'] not found in axis"` | re-ran Cell 3 after the column was dropped | `errors="ignore"` (already there) or Restart & Run All |
| `ValueError: The least populated class in y has only 1 member` | a stratify bucket with 1 row | not an issue for us (smallest bucket ~20k) |
| `TypeError: __init__() got an unexpected keyword argument 'sparse_output'` | old scikit-learn (< 1.2) | `pip install -U scikit-learn` (or use `sparse=False`) |
| `ImportError: cannot import name 'OneToOneFeatureMixin'` | scikit-learn < 1.1 | upgrade scikit-learn |
| `NameError: name 'display' is not defined` | running as a `.py` script | replace with `print(...)` |
| `AssertionError: Column mismatch!` | a column didn't fit any bucket (e.g., a datetime or bool column) | check `X_train.dtypes` |

### Converting to a script
```bash
jupyter nbconvert --to script --no-prompt notebooks/01_split_and_preprocess.ipynb --output ../src/preprocessing
```
Then: replace `display` with `print`, delete Cells 10–13, use `ROOT = Path(__file__).resolve().parent.parent`, and wrap everything in `def main():` + `if __name__ == "__main__": main()` so that importing the file doesn't re-run the whole split.
