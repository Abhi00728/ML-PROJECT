#!/usr/bin/env python
# coding: utf-8

# In[1]:


#IMPORTS AND PROPER PATH SETUP!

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

ROOT = Path(__file__).resolve().parent.parent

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


# In[2]:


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


# In[3]:


# Cell 3: Clean bad/edge-case values, merge redundant columns, add domain ratios
# (Strictly row-by-row -> zero train/test leakage)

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

# 3. Merge perfectly redundant columns (fico_range_low & fico_range_high have corr = 1.00)
if {"fico_range_low", "fico_range_high"}.issubset(df.columns):
    df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2.0
    df = df.drop(columns=["fico_range_low", "fico_range_high"])
    print("\nMerged fico_range_low + fico_range_high -> fico_avg")
df = df.drop(columns = ["num_sats"],errors = "ignore")
# Drop funded_amnt / funded_amnt_inv if still present (near-100% duplicates of loan_amnt)
for dup_col in ["funded_amnt", "funded_amnt_inv"]:
    if dup_col in df.columns and "loan_amnt" in df.columns:
        if df[dup_col].corr(df["loan_amnt"]) > 0.99:
            df = df.drop(columns=[dup_col])
            print(f"Dropped near-identical duplicate column: {dup_col}")

# 4. Create 4 underwriting ratios (NaN annual_inc safely stays NaN -> imputed in Cell 6)
df["loan_to_income"] = df["loan_amnt"] / (df["annual_inc"] + 1.0)
df["installment_to_monthly_inc"] = df["installment"] / ((df["annual_inc"] / 12.0) + 1.0)
df["revol_bal_to_income"] = df["revol_bal"] / (df["annual_inc"] + 1.0)
df["open_to_total_acc"] = df["open_acc"] / (df["total_acc"].clip(lower=0) + 1.0)

# 5. Quick safety audit: check if any remaining numeric pair is > 0.98 correlated
num_check = df.select_dtypes(include=[np.number]).drop(columns=["target", "issue_year"], errors="ignore")
corr_upper = num_check.corr().abs().where(np.triu(np.ones((num_check.shape[1], num_check.shape[1])), k=1).astype(bool))
high_pairs = [
    (r, c, round(corr_upper.loc[r, c], 4))
    for r in corr_upper.index for c in corr_upper.columns
    if corr_upper.loc[r, c] > 0.98
]
print(f"\nRemaining pairs with |corr| > 0.98: {high_pairs}")
print(f"Clean shape ready for 70/15/15 split: {df.shape} ({df.shape[1] - 2} features + target + issue_year)")


# In[4]:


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


# In[5]:


#loading my raw train,val,test dataframes into parquet files in a seperate directory!
train_df.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
val_df.to_parquet(PROCESSED_DIR / "val.parquet", index=False)
test_df.to_parquet(PROCESSED_DIR / "test.parquet", index=False)

for fname in ["train.parquet", "val.parquet", "test.parquet"]:
    size_mb = (PROCESSED_DIR / fname).stat().st_size / (1024**2)
    print(f"Saved processed/{fname} ({size_mb:.2f} MB)")


# In[6]:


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

# Keep binary 0/1 flags in their own group so they stay exact 0 and 1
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

print(f"Total input features: {total_assigned}")
print(f"  Skewed numeric -> log1p ({len(skewed_num_cols)}): {skewed_num_cols[:6]} ...")
print(f"  Regular numeric ({len(regular_num_cols)}): {regular_num_cols[:6]} ...")
print(f"  Binary 0/1 flags unscaled ({len(binary_flag_cols)}): {binary_flag_cols}")
print(f"  Ordinal ({len(ordinal_cols)}): {ordinal_cols}")
print(f"  Nominal ({len(nominal_cols)}): {nominal_cols}")


# In[7]:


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

# Verify binary flags stayed strictly 0 and 1
for col in binary_flag_cols[:3]:
    idx = feature_names.index(col)
    print(f"  Flag check '{col}': unique = {np.unique(X_train_proc[:, idx])}")


# In[8]:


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
print(pd.DataFrame(rows).to_string(index=False))

# In[9]:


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


# In[10]:


cols_to_check = ["annual_inc", "tot_cur_bal", "loan_amnt", "mths_since_last_delinq_is_missing"]
for col in cols_to_check:
    idx = feature_names.index(col)
    v = X_train_proc[:, idx]
    print(f"{col:35s} | min={v.min():6.2f}  max={v.max():6.2f}  mean={v.mean():6.3f}  std={v.std():5.3f}")

print(f"\nGlobal range across ALL 147 columns: min={X_train_proc.min():.2f}, max={X_train_proc.max():.2f}")


# In[11]:


max_per_col = X_train_proc.max(axis=0)
top_idx = np.argsort(max_per_col)[::-1][:8]
for idx in top_idx:
    print(f"{feature_names[idx]:35s} | max_z = {max_per_col[idx]:7.2f} | raw_max = {X_train[feature_names[idx]].max() if feature_names[idx] in X_train.columns else 'OHE'}")


# In[12]:


print("dti > 100 count:", (train_df["dti"] > 100).sum(), "| max dti:", train_df["dti"].max())
print("annual_inc <= 0 count:", (train_df["annual_inc"] <= 0).sum())
print("\nhome_ownership counts:\n", train_df["home_ownership"].value_counts())


