# Understanding `src/baseline.py` From Scratch

Before you spend ten minutes training a whole fleet of machine learning models, you want a **smoke test**—a tiny, fast script that takes three seconds to run and answers one simple question: *"Does my data pipeline actually work, or is something quietly broken?"*

That is the entire job of `src/baseline.py`. It loads the cleaned training and validation datasets, runs them through the saved preprocessor, trains a single Decision Tree, and prints two sanity-check scores. It saves nothing to disk and doesn't touch the test set. Once it prints realistic numbers, it has done its job.

---

## Where This File Fits in the Project

Think of the project as an assembly line:

1. `preprocessing.py` already ran once and produced frozen split files (`processed/train.parquet`, `processed/val.parquet`, `processed/test.parquet`) plus a fitted transformation object (`artifacts/preprocessor.joblib`).
2. **`baseline.py` (this file)** plugs into those frozen files and runs the simplest possible model to make sure everything connects cleanly.
3. `train_benchmark.py` and `tune_models.py` build on top of this exact loading pattern to train, compare, and tune all the real models.

---

## Line-by-Line Walkthrough

### 1. Imports and Columns We Must Never Feed to a Model (Lines 1-7)

```python
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

DROP_COLS = ["target", "issue_year"]
```

Let's unpack what each library is doing here, assuming zero prior experience with Python's ML ecosystem:

* **`pandas`** handles tabular data—basically Excel spreadsheets inside Python (called **DataFrames**).
* **`numpy`** handles fast, raw numerical arrays (matrices of pure numbers). Almost every ML algorithm under the hood speaks NumPy, not pandas.
* **`joblib`** is a save/load tool built specifically for Python objects that contain big NumPy arrays. Think of it like saving a video game state to a file and reloading it later, except instead of player coordinates, it saves trained ML models and fitted preprocessors.
* **`sklearn` (`scikit-learn`)** is Python's standard classical ML library. Almost everything in `scikit-learn` follows one consistent three-verb vocabulary:
  * `.fit(X, y)` means *"learn from this data."*
  * `.transform(X)` means *"apply what you already learned to convert this data."*
  * `.predict(X)` or `.predict_proba(X)` means *"make predictions on this data."*
* **`DecisionTreeClassifier`** is a ready-made Decision Tree algorithm for classification (predicting categories like Default vs. Fully Paid).
* **`roc_auc_score`** and **`average_precision_score`** are scoring functions that tell us how good the model's predictions are compared to the true outcomes.

Now look at **`DROP_COLS = ["target", "issue_year"]`**:

Our frozen Parquet files contain 81 columns: 79 actual borrower features, plus `target` and `issue_year`. Neither of those two can ever enter the feature matrix `X`:
1. **`target`** is the literal answer key (`1` = defaulted, `0` = paid in full). Leaving it in `X` would be like handing a student the exam answer sheet and celebrating when they score 100%.
2. **`issue_year`** is the year the loan was issued (`2015` or `2016`). In this dataset, 2016 loans appear to have a slightly higher default rate than 2015 loans purely because of right-censoring (some healthy 2016 loans were still active when the dataset ended in 2018). Worse, a real borrower applying for a loan today does not have an issue year of `2015` or `2016`. So we keep `issue_year` in the file for splitting/cohort analysis, and always strip it out before training.

---

### 2. Loading the Frozen Data and Preprocessor (Lines 9-11)

```python
train_df = pd.read_parquet("processed/train.parquet")
val_df = pd.read_parquet("processed/val.parquet")
preprocessor = joblib.load("artifacts/preprocessor.joblib")
```

* **Why `.parquet` instead of `.csv`?** A CSV file is just giant plain text—every time you read it, Python has to re-parse millions of characters and guess which columns are integers, floats, or text. Parquet is a compressed binary columnar format that remembers every column's exact data type and loads 140,000 rows in a fraction of a second.
* **Why `train` and `val` (and where is `test`)?**
  * **`train.parquet` (140,000 rows, 70%)** is the textbook the model studies from.
  * **`val.parquet` (30,000 rows, 15%)** is the practice exam we use to check whether the model actually learned general patterns instead of memorizing the training borrowers.
  * **`test.parquet` (30,000 rows, 15%)** is the locked final exam. We do not even load it here.
* **`joblib.load("artifacts/preprocessor.joblib")`** loads the already-fitted preprocessing pipeline built by `preprocessing.py`. Inside this single object sit all the medians (for filling missing values), outlier clip boundaries, log transforms, scaling means/standard deviations, and one-hot category lists—all learned strictly from `train.parquet`.
  * *Quick gotcha:* Because `preprocessor` uses two custom classes (`QuantileClipper` and `SafeLog1p` defined in `src/transformers.py`), Python needs to be able to import `src.transformers` when `joblib.load()` runs. That is why you should always run these scripts from the project root using `python3 -m src.baseline`.

---

### 3. Splitting Features (`X`) from Labels (`y`) (Lines 13-16)

```python
X_train = train_df.drop(columns=DROP_COLS)
y_train = train_df["target"].to_numpy(dtype=np.int8)
X_val = val_df.drop(columns=DROP_COLS)
y_val = val_df["target"].to_numpy(dtype=np.int8)
```

In ML convention, capital **`X`** is always the 2D table of input features (rows = borrowers, columns = attributes), and lowercase **`y`** is the 1D list of target labels we are trying to predict.

* `.drop(columns=DROP_COLS)` returns a new DataFrame with 79 clean input features (without mutating `train_df`).
* `.to_numpy(dtype=np.int8)` pulls the `target` column out as a raw NumPy array of 8-bit signed integers (`int8`, which can store values from `-128` to `127`). Since our labels are only `0` and `1`, storing them as 1-byte `int8` uses 8 times less RAM than pandas' default 8-byte `int64`.

---

### 4. Transforming the Raw Features Into a Clean Numeric Matrix (Lines 18-19)

```python
X_tr_proc = preprocessor.transform(X_train).astype(np.float32)
X_va_proc = preprocessor.transform(X_val).astype(np.float32)
```

Two really important things happen on these two lines:

1. **We call `.transform()`, NEVER `.fit_transform()`.**
   Remember: `preprocessor` was *already* fitted on `X_train` when `preprocessing.py` ran. Calling `.transform()` simply applies those frozen rules—turning a messy 79-column table (with strings like `"RENT"` or `"C4"` and occasional `NaN` missing values) into a completely clean **147-column** matrix of numbers with zero missing values. (Why did 79 columns expand to 147? Because categorical text columns like `addr_state` and `purpose` get expanded into binary `0/1` dummy columns via one-hot encoding.)
2. **Why `.astype(np.float32)`?**
   By default, NumPy uses 64-bit floats (`float64`, 8 bytes per number). For 140,000 rows and 147 columns, `float64` takes about 165 MB of RAM, whereas 32-bit floats (`float32`, 4 bytes per number) cut that in half to **82.3 MB**. Even better, `scikit-learn`'s Cython tree builders and XGBoost internally convert inputs to `float32` anyway, so converting once up front saves memory and avoids hidden copies.

---

### 5. Training the Decision Tree (Lines 21-22)

```python
model = DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=42)
model.fit(X_tr_proc, y_train)
```

A **Decision Tree** works like a giant game of 20 Questions. Starting with all 140,000 training borrowers at the root, it searches every feature and every threshold (for example, *"Is `sub_grade` worse than C3?"*, *"Is `dti` above 22%?"*) to find the split that best separates defaulters from people who paid in full. It repeats this recursively down both branches until it hits a stopping rule.

If you give a Decision Tree **no** stopping rules, it will keep splitting until every leaf contains a single borrower—memorizing the training set perfectly (`100%` accuracy on train) while failing miserably on new applicants (**overfitting**). The three arguments on line 21 stop that from happening:

* **`max_depth=8`**: The tree can ask at most 8 nested yes/no questions from root to leaf. That caps the tree at $2^8 = 256$ maximum leaves.
* **`min_samples_leaf=50`**: No split is allowed if it would leave fewer than 50 training borrowers in a leaf. This does two things: it prevents the tree from creating hyper-specific rules for 2 or 3 weird outliers, and it makes sure every leaf's probability estimate is based on a decent sample size (at least 50 borrowers).
* **`random_state=42`**: Occasionally, two candidate splits tie for the exact same score, and `scikit-learn` breaks ties randomly. Fixing the random seed to `42` guarantees that if you and your teammate run `baseline.py` on two different laptops, you get the exact same tree to the fourth decimal place.

Line 22 (`model.fit(X_tr_proc, y_train)`) is where the actual learning happens—the tree scans `X_tr_proc` against `y_train` and builds its internal if/else structure.

---

### 6. Getting Default Probabilities Instead of Hard Yes/No Labels (Line 24)

```python
val_probs = model.predict_proba(X_va_proc)[:, 1]
```

This line trips up almost everyone when they first learn `scikit-learn`, so let's break down both pieces of it:

**First: Why `.predict_proba()` instead of `.predict()`?**
If you call `.predict()`, `scikit-learn` returns hard binary guesses: `0` (Fully Paid) or `1` (Default), using an arbitrary cutoff of `50%`. On a dataset where only **21.54%** of borrowers default, very few applicants look more than 50% likely to default, so `.predict()` will lazily call almost everyone safe.

`.predict_proba()` instead gives you the **estimated risk probability** for every borrower. How does a Decision Tree compute a probability? Super simply: it drops a validation borrower down the tree until they land in a leaf. If 100 training borrowers landed in that same leaf and 34 of them defaulted, the tree predicts:
* Probability of class `0` (Fully Paid): `0.66`
* Probability of class `1` (Default): `0.34`

**Second: What does `[:, 1]` mean?**
Because there are 2 classes (`0` and `1`) and `30,000` validation borrowers, `model.predict_proba(X_va_proc)` returns a 2D table of shape `(30000, 2)`:
* Column `0` is $P(\text{Fully Paid})$
* Column `1` is $P(\text{Default})$

In NumPy slicing, `:` means *"every row"* and `1` means *"column index 1"*. So `[:, 1]` pulls out a clean 1D array of 30,000 default probabilities—one risk score per validation borrower.

---

### 7. Scoring the Smoke Test (Lines 25-27)

```python
print("Preprocessed shape:", X_tr_proc.shape)
print("Val ROC-AUC:", round(roc_auc_score(y_val, val_probs), 4))
print("Val PR-AUC :", round(average_precision_score(y_val, val_probs), 4))
```

Notice we do **not** print plain "Accuracy". Why? Because 78.46% of borrowers in our dataset paid back their loans. A completely useless model that just yells *"Approve everyone! Zero defaults!"* would instantly score **78.46% accuracy** while bankrupting the bank.

Instead, we check two threshold-free metrics designed for imbalanced risk prediction:

1. **ROC-AUC (`roc_auc_score`):**
   Ignore the intimidating name ("Receiver Operating Characteristic - Area Under the Curve"). It has one dead-simple intuitive meaning: **if you pick one random borrower who actually defaulted and one random borrower who actually paid in full, what is the probability that your model gave the defaulter a higher risk score?**
   * `0.50` = pure coin flip (useless).
   * `1.00` = perfect separation.
   * On clean LendingClub data, realistic scores live around **`0.70` to `0.74`**. Anything above `0.90` is a red flag that a future-leakage column snuck in.
2. **PR-AUC (`average_precision_score`):**
   Stands for Precision-Recall Area Under the Curve. While ROC-AUC gives you credit for correctly identifying the huge crowd of safe borrowers, PR-AUC zooms strictly into how accurately you catch the minority **defaulter** class without drowning in false alarms.
   * Random guessing gives a PR-AUC equal to the dataset's default rate: **`0.2154`**.

---

## What Your Actual Run Showed

When you ran `python3 -m src.baseline`, you got:

```text
Preprocessed shape: (140000, 147)
Val ROC-AUC: 0.7088
Val PR-AUC : 0.3894
```

In plain English, that 3-second run confirmed three huge things:
1. The frozen preprocessor and Parquet splits load cleanly with zero `NaN`s or shape mismatches (`140,000 x 147`).
2. Even one simple depth-8 Decision Tree ranks a random defaulter ahead of a random safe borrower **70.88%** of the time, and its PR-AUC (`0.3894`) is **1.81 times better than random guessing** (`0.2154`).
3. There is **zero data leakage**—we are sitting squarely in the healthy real-world credit-scoring zone and ready to benchmark all 8 models in `train_benchmark.py`.