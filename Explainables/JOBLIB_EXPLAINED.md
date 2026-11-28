# `.joblib` Files: What They Are and Why Our Project Depends on Them

> **For:** every teammate, especially whoever builds model training (`03_model_benchmarking`) and the Streamlit UI (`app.py`).
> **TL;DR:** a `.joblib` file is a **saved, frozen Python object** (here, our fitted preprocessor and our trained models) written to disk. You fit once, save, and then any notebook or app can load it in milliseconds and get **exactly the same behaviour** without retraining.

---

## Table of Contents
1. [The Problem joblib Solves](#1-the-problem-joblib-solves)
2. [What a `.joblib` File Actually Is](#2-what-a-joblib-file-actually-is)
3. [joblib vs pickle vs Other Options](#3-joblib-vs-pickle-vs-other-options)
4. [What's Inside OUR Files](#4-whats-inside-our-files)
5. [How Each Part of the Project Uses Them](#5-how-each-part-of-the-project-uses-them)
6. [⚠️ The Big Gotcha: Cells 2–3 Are NOT Inside the Preprocessor](#6-️-the-big-gotcha-cells-23-are-not-inside-the-preprocessor)
7. [Why Our Custom Classes Must Live in `src/`](#7-why-our-custom-classes-must-live-in-src)
8. [Rules, Risks & Best Practices](#8-rules-risks--best-practices)
9. [Code Recipes (Copy-Paste)](#9-code-recipes-copy-paste)
10. [Viva Q&A](#10-viva-qa)

---

## 1. The Problem joblib Solves

When you run `preprocessor.fit_transform(X_train)`, scikit-learn computes hundreds of numbers: medians, clip bounds, means, standard deviations, category lists. When you train a Random Forest, it builds hundreds of trees full of split rules.

**All of that lives only in RAM.** Restart the kernel or close the notebook and it's **gone**.

Without saving, every teammate would have to:
- re-run the whole preprocessing notebook before training anything,
- retrain every model before doing error analysis or SHAP,
- and the Streamlit UI would have to **train models every time it starts** (slow, and it might produce slightly different models).

Worse, if two people re-fit separately with even one small difference, **their numbers wouldn't match**, and the benchmark would no longer compare like with like.

**joblib fixes this:** fit once, `dump` to a file, and everyone `load`s **the identical object**.

```
 Notebook 01 (fit once)                         Anywhere else (load in ms)
 ┌──────────────────────┐   joblib.dump    ┌──────────────────────────────┐
 │ preprocessor (in RAM)│ ───────────────► │ artifacts/preprocessor.joblib │
 └──────────────────────┘                  └──────────────┬───────────────┘
                                                          │ joblib.load
                         ┌────────────────────────────────┼──────────────────────────┐
                         ▼                                ▼                          ▼
              03_model_benchmarking             04_analyses (SHAP,           app.py (Streamlit UI)
                                                 error analysis)
```

---

## 2. What a `.joblib` File Actually Is

- `joblib` is a Python library (it ships alongside scikit-learn) for **saving and loading Python objects**.
- Saving an object to bytes is called **serialisation** (or "pickling"). Loading it back is **deserialisation**.
- Under the hood joblib uses Python's built-in **pickle** format, with optimisations for objects that contain **big NumPy arrays**, which is exactly what ML models are (tree thresholds, weights, means…).

Two functions are all you need:
```python
import joblib
joblib.dump(obj, "path/file.joblib")   # save
obj = joblib.load("path/file.joblib")  # load
```

### What gets saved, and what doesn't
| Saved ✅ | NOT saved ❌ |
|---|---|
| The object's **state**: every attribute, e.g. `statistics_` (medians), `mean_`, `scale_`, `lower_`/`upper_`, `categories_`, tree structures | The **source code** of the class |
| The **import path** of each class, e.g. `sklearn.preprocessing._data.StandardScaler`, `src.transformers.QuantileClipper` | The training data itself |
| Hyperparameters you set (`lower_q=0.001`, `strategy="median"`…) | Your notebook variables (`X_train`, `df`, …) |

So loading means: "import the class from its path, create an empty instance, and pour the saved state back in." **That's why the class must be importable when you load** (see Section 7).

---

## 3. joblib vs pickle vs Other Options

| Option | Pros | Cons | Use here? |
|---|---|---|---|
| **`joblib`** | Fast and efficient for large NumPy arrays; optional compression; officially recommended by scikit-learn | Same security risk as pickle; tied to library versions | ✅ **Yes, our standard** |
| `pickle` (built-in) | No extra library | Slower and bigger with large arrays | Works, but no reason to switch |
| Native model formats (`xgb.save_model("m.json")`, LightGBM `.txt`, CatBoost `.cbm`) | Portable across library versions | Only the model, not our sklearn preprocessor | Optional extra for boosting models |
| `skops` / ONNX | Safer, or portable to other languages | Extra setup, and our custom classes need extra work | Overkill for a course project |

**Why joblib for us:** it's the scikit-learn standard, a single line, it handles our custom transformers, and it's quick enough to load inside a Streamlit app.

---

## 4. What's Inside OUR Files

### 4.1 `artifacts/preprocessor.joblib` (~17 KB)
The **fitted `ColumnTransformer`** from Cell 7. That's the whole "recipe" for turning a raw borrower row (79 columns) into the 147 model-ready numbers:

| Inside | Learned from X_train |
|---|---|
| `num_skew` pipeline | 20 medians → 20 floor/ceiling pairs → 20 means + stds (after log1p) |
| `num_reg` pipeline | 44 medians → 44 floor/ceiling pairs → 44 means + stds |
| `bin` pipeline | 7 modes (most frequent values) |
| `ord` pipeline | 2 modes, the grade orders (A–G, A1–G5), 2 means + stds |
| `nom` pipeline | category lists for 6 text columns (→ 74 one-hot columns) |
| column lists and order | which raw column goes to which pipeline, and the output order |

**Why only 17 KB?** It stores a few hundred learned numbers and some strings, **not the 140,000 rows**.

You can look inside it yourself:
```python
pre = joblib.load(ROOT / "artifacts" / "preprocessor.joblib")

skew = pre.named_transformers_["num_skew"]
print(skew.named_steps["imputer"].statistics_[:5])   # train medians
print(skew.named_steps["clipper"].upper_[:5])        # 99.5% ceilings
print(skew.named_steps["scaler"].mean_[:5])          # means used for scaling

print(pre.named_transformers_["nom"].named_steps["ohe"].categories_)  # learned categories
print(pre.get_feature_names_out()[:10])              # first 10 output column names
```
(`named_transformers_` gets a fitted branch of the ColumnTransformer by its name. `named_steps` gets a step of a Pipeline by its name.)

### 4.2 `artifacts/feature_metadata.joblib` (~4.4 KB)
A plain Python **dictionary** (any Python object can be saved, not just models):

| Key | Contents | Who needs it |
|---|---|---|
| `raw_feature_cols` | the 79 raw column names, in order | UI (to build an input row with the right columns) |
| `numeric_cols`, `skewed_num_cols`, `regular_num_cols`, `binary_flag_cols`, `ordinal_cols`, `nominal_cols` | the column groups | analysis notebooks, ablation studies |
| `transformed_feature_names` | the 147 output names | feature importance, SHAP plots, PCA loadings |
| `ui_defaults` | train **median** (numbers) or **mode** (text) of every raw column | UI auto-fills the ~70 fields users won't type |

### 4.3 Coming next: model files (created in `03_model_benchmarking`)
e.g. `dt_model.joblib`, `rf_model.joblib`, `xgb_model.joblib`, `lgbm_model.joblib`, `catboost_model.joblib`, `pca_model.joblib`. Each contains the trained model: for trees, every split feature, threshold, and leaf value; for PCA, the component vectors and the mean.

---

## 5. How Each Part of the Project Uses Them

| Project part | Rubric marks | How `.joblib` helps |
|---|---|---|
| **Model benchmarking** | 5 | Load `preprocessor.joblib` instead of re-fitting, so **every model sees identical features**. Save each trained model for later use. |
| **Analysis C: Efficiency** | 2 | **Model size on disk** is a required metric: `os.path.getsize("artifacts/rf_model.joblib") / 1e6` gives MB. Expect a deep Random Forest to be large (tens to 100+ MB) and a pruned tree or LightGBM to be tiny. |
| **Analysis E/F: Errors and SHAP** | 4 | Load the trained models and explain or analyse them **without retraining**. `transformed_feature_names` gives the SHAP plots real column names. |
| **UI (Streamlit)** | 2 (mandatory) | The app **never trains**. It loads the preprocessor + model in about a second and predicts instantly for whatever the user types. |
| **Viva** | 5 | You can show that the same frozen object is used everywhere, and explain *why* (reproducibility, no leakage). |

### Why this matters for leakage
The preprocessor was fitted **once, on X_train only**. Loading that same file everywhere guarantees nobody accidentally re-fits on validation, test, or UI data. The "fit on train only" rule is literally **frozen into the file**.

---

## 6. ⚠️ The Big Gotcha: Cells 2–3 Are NOT Inside the Preprocessor

`preprocessor.joblib` only contains **Cell 7**. The **row-level steps from Cells 2 and 3** happened to the DataFrame *before* the ColumnTransformer and are **not saved** in it:

| Step done in Cells 2–3 | In `preprocessor.joblib`? |
|---|---|
| Drop 14 schema-shift columns, `num_sats`, raw FICO | ❌ |
| Create `emp_length_years_is_missing`, `mths_since_recent_inq_is_missing` (the 5 others come from upstream) | ❌ |
| Strip text, merge `ANY`/`NONE` → `OTHER` | ❌ |
| Mask `dti` outside 0–100, `annual_inc < 1000`, negatives → NaN | ❌ |
| Create `fico_avg` and the 4 ratios | ❌ |
| Impute, clip, log, scale, encode | ✅ |

**Why it matters:** the preprocessor expects **exactly the 79 columns** listed in `raw_feature_cols`, including `fico_avg`, `loan_to_income`, and the missing flags. If the UI sends a row with `fico_range_low` / `fico_range_high` and no ratios, `transform` **crashes** with missing columns. Worse, if the UI fills `loan_to_income` with its median default instead of computing it from the user's loan and income, **the prediction is silently wrong**.

### The fix (recommended before building the UI)
Move the row-level logic into one shared function, e.g. `src/features.py`, and call it from **both** the notebook and `app.py`:

```python
# src/features.py
import numpy as np
import pandas as pd

def engineer_row_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-by-row steps from Cells 2–3. Safe for 1 UI row or 200k rows."""
    df = df.copy()
    # missingness flags (must run BEFORE anything fills NaN)
    for col in ["emp_length_years", "mths_since_recent_inq"]:
        if col in df.columns:
            df[f"{col}_is_missing"] = df[col].isna().astype("int8")
    # rare labels
    if "home_ownership" in df.columns:
        df["home_ownership"] = df["home_ownership"].replace({"ANY": "OTHER", "NONE": "OTHER"})
    # impossible values -> NaN
    if "dti" in df.columns:
        df.loc[(df["dti"] < 0) | (df["dti"] > 100), "dti"] = np.nan
    if "annual_inc" in df.columns:
        df.loc[df["annual_inc"] < 1000, "annual_inc"] = np.nan
    # merges + ratios
    if {"fico_range_low", "fico_range_high"}.issubset(df.columns):
        df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2.0
        df = df.drop(columns=["fico_range_low", "fico_range_high"])
    df["loan_to_income"] = df["loan_amnt"] / (df["annual_inc"] + 1.0)
    df["installment_to_monthly_inc"] = df["installment"] / ((df["annual_inc"] / 12.0) + 1.0)
    df["revol_bal_to_income"] = df["revol_bal"] / (df["annual_inc"] + 1.0)
    df["open_to_total_acc"] = df["open_acc"] / (df["total_acc"].clip(lower=0) + 1.0)
    return df
```
*(This is a sketch. Copy the exact rules from Cells 2–3 so the two stay identical.)* In the UI, the user enters a FICO score directly, so you can set `fico_avg` from it, and always **compute the ratios** from the user's own inputs instead of using defaults.

> 💡 Alternative: wrap this function in an sklearn `FunctionTransformer` and put it as step 1 of a bigger `Pipeline([("features", ...), ("prep", preprocessor), ("model", model)])`. Then a **single** `.joblib` contains everything. The function must live in `src/` for the same reason as our custom classes.

---

## 7. Why Our Custom Classes Must Live in `src/`

Remember: joblib saves the **import path**, not the code.

| Where `QuantileClipper` is defined | Saved path | Loading in `app.py` |
|---|---|---|
| A notebook cell | `__main__.QuantileClipper` | ❌ `AttributeError: Can't get attribute 'QuantileClipper' on <module '__main__'>` |
| `src/transformers.py` | `src.transformers.QuantileClipper` | ✅ works, as long as `src` is importable |

So **any script that loads `preprocessor.joblib` must be able to `import src.transformers`**:
```python
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent          # app.py in the repo root
sys.path.insert(0, str(ROOT))
import src.transformers                          # optional: fails early with a clear error if src/ isn't reachable
pre = joblib.load(ROOT / "artifacts" / "preprocessor.joblib")
```
And **never rename or move** `QuantileClipper` / `SafeLog1p` (or `src/transformers.py`) without re-running Notebook 01 and re-saving, because old files point to the old path.

---

## 8. Rules, Risks & Best Practices

1. **🔒 Only load `.joblib` files you or your team created.** Loading a pickle or joblib file can **execute arbitrary code** hidden inside it. Never `joblib.load` a random file from the internet.
2. **📌 Use the same library versions.** A file saved with scikit-learn 1.5 may warn or break under 1.3. Pin versions in `requirements.txt` (e.g. `scikit-learn==1.x.y`) and check with `import sklearn; print(sklearn.__version__)`. The same applies to xgboost, lightgbm, and catboost.
3. **🚫 Don't commit them to git** (per our README). They're generated outputs, and model files can be large. Add `artifacts/` and `processed/` to `.gitignore`. Teammates regenerate them by running Notebook 01 (it takes seconds), or share them via Drive.
4. **🔁 Re-run Notebook 01 after any preprocessing change.** If you edit Cells 2–7, the old `.joblib` no longer matches. Then retrain the models too, since they were trained on the old 147-column layout.
5. **✅ Re-check after loading.** A quick test:
   ```python
   assert pre.get_feature_names_out().tolist() == meta["transformed_feature_names"]
   ```
6. **🗜️ Optional compression for big models:** `joblib.dump(rf, path, compress=3)` makes the file smaller and loading a bit slower. If you use it, report size both ways in Analysis C or keep it consistent across all models so the comparison is fair.
7. **🧱 Never `fit` a loaded preprocessor on new data.** Only call `.transform()`. Re-fitting would overwrite the training statistics.

---

## 9. Code Recipes (Copy-Paste)

### Save (already in Cell 9)
```python
joblib.dump(preprocessor, ARTIFACTS_DIR / "preprocessor.joblib")
joblib.dump(metadata,     ARTIFACTS_DIR / "feature_metadata.joblib")
```

### Load in the modelling notebook
```python
import sys, joblib, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))

pre  = joblib.load(ROOT / "artifacts" / "preprocessor.joblib")
meta = joblib.load(ROOT / "artifacts" / "feature_metadata.joblib")

train_df = pd.read_parquet(ROOT / "processed" / "train.parquet")
X_train = train_df.drop(columns=["target", "issue_year"])
y_train = train_df["target"].to_numpy(np.int8)

X_train_proc = pre.transform(X_train).astype(np.float32)   # transform ONLY, no fit
```

### Train, save, and measure model size (Analysis C)
```python
import os, time
from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=200, max_depth=16, min_samples_leaf=20,
                            class_weight="balanced_subsample", n_jobs=-1, random_state=42)
t0 = time.perf_counter(); rf.fit(X_train_proc, y_train); train_time = time.perf_counter() - t0

path = ROOT / "artifacts" / "rf_model.joblib"
joblib.dump(rf, path)
print(f"train {train_time:.1f}s | size {os.path.getsize(path)/1e6:.2f} MB")
```

### Predict in the Streamlit UI
```python
import joblib, pandas as pd
from src.features import engineer_row_features   # see Section 6

pre  = joblib.load("artifacts/preprocessor.joblib")
meta = joblib.load("artifacts/feature_metadata.joblib")
model = joblib.load("artifacts/rf_model.joblib")

row = dict(meta["ui_defaults"])                  # start from a "typical" borrower
row.update({"loan_amnt": 15000, "annual_inc": 65000, "int_rate": 13.5,
            "grade": "C", "sub_grade": "C3", "dti": 22.0})   # user's inputs
raw = pd.DataFrame([row])
raw = engineer_row_features(raw)                 # recompute ratios / flags from inputs
raw = raw[meta["raw_feature_cols"]]              # exact column order

X = pre.transform(raw).astype("float32")
p_default = model.predict_proba(X)[0, 1]         # [row 0, class 1] = P(default)
print(f"Default probability: {p_default:.1%}")
```
In Streamlit, wrap the loading in `@st.cache_resource` so the files load **once**, not on every slider move.

### Optional: one file for everything
```python
from sklearn.pipeline import Pipeline
full = Pipeline([("prep", pre), ("model", rf)])  # pre is already fitted, rf already trained
joblib.dump(full, ROOT / "artifacts" / "rf_full_pipeline.joblib")
# later: full.predict_proba(raw_79_column_dataframe)
```

---

## 10. Viva Q&A

**Q: What is a `.joblib` file?**
A serialised (saved) Python object. In our case that's the fitted preprocessing pipeline and the trained models. joblib is pickle optimised for big NumPy arrays, and it's what scikit-learn recommends.

**Q: Why not just re-run the preprocessing each time?**
Re-running wastes time, but more importantly it risks *different* fits in different places. One frozen file means identical transforms in training, evaluation, SHAP, and the UI, and it locks in the "fit on train only" rule, so there's no leakage.

**Q: What's inside `preprocessor.joblib`?**
The learned statistics from X_train (medians, 0.1%/99.5% clip bounds, means and stds, mode values, one-hot category lists, grade orders) plus the column routing. No data rows, which is why it's only ~17 KB.

**Q: Why is `QuantileClipper` in `src/transformers.py`?**
joblib saves a class's import path, not its code. A class defined in a notebook is saved as `__main__.QuantileClipper` and can't be found when the UI loads the file.

**Q: How does joblib help Analysis C?**
The size of each saved model file on disk *is* the "model size" metric. Together with training and inference times, it shows the accuracy vs cost trade-off.

**Q: Any risks?**
Two. Loading untrusted joblib/pickle files can run malicious code, so we only load our own. And files are tied to library versions, so we pin versions in `requirements.txt`.

**Q: Does the UI retrain the model?**
No. It loads the saved preprocessor and model, applies the same row-level feature engineering to the user's input, calls `transform` (never `fit`), then `predict_proba`.
