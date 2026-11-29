#!/usr/bin/env python
# coding: utf-8
"""End-to-end data cleaning, stratified splitting, and sklearn preprocessing pipeline."""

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

PROCESSED_DIR = ROOT / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"

SCHEMA_SHIFT_COLS = [
    "total_bal_il", "open_il_24m", "open_il_12m", "open_act_il",
    "open_acc_6m", "open_rv_12m", "inq_fi", "max_bal_bc",
    "inq_last_12m", "total_cu_tl", "open_rv_24m", "all_util",
    "mths_since_rcnt_il", "il_util",
]

DROP_FROM_X = ["target", "issue_year"]
ORDINAL_COLS = ["grade", "sub_grade"]
GRADE_ORDER = ["A", "B", "C", "D", "E", "F", "G"]
SUBGRADE_ORDER = [f"{g}{n}" for g in GRADE_ORDER for n in range(1, 6)]


def resolve_data_path() -> Path:
    candidates = [
        ROOT / "Data" / "lending_clean.parquet",
        ROOT / "data" / "lending_clean.parquet",
        ROOT / "lending_clean.parquet",
    ]
    data_path = next((p for p in candidates if p.exists()), None)
    assert data_path is not None, f"Put lending_clean.parquet inside {ROOT / 'Data'}"
    return data_path


def is_truly_skewed(series: pd.Series) -> bool:
    valid = series.dropna()
    if valid.nunique() <= 20 or valid.min() < 0:
        return False
    hi = valid.quantile(0.995)
    return valid.clip(upper=hi).skew() > 1.5


def clean_and_engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Row-by-row cleaning, deduplication, redundant column removal, and ratio engineering."""
    # 1. Drop Dec-2015 schema-shift columns
    df = df.drop(columns=SCHEMA_SHIFT_COLS, errors="ignore")

    # 2. Add explicit informative missingness flags (before unmasking error codes)
    for col in ["emp_length_years", "mths_since_recent_inq"]:
        if col in df.columns:
            df[f"{col}_is_missing"] = df[col].isna().astype("int8")

    # 3. Remove exact duplicate rows
    if df.duplicated().any():
        df = df.drop_duplicates().reset_index(drop=True)

    # 4. Clean text columns (strip stray whitespace & disguised null strings)
    cat_cols = df.select_dtypes(include=["object", "string", "category"]).columns
    for col in cat_cols:
        s = df[col].astype("object")
        mask = s.notna()
        s.loc[mask] = s.loc[mask].astype(str).str.strip()
        df[col] = s.replace({"": np.nan, "NA": np.nan, "N/A": np.nan, "null": np.nan, "None": np.nan})

    # Merge ultra-rare home_ownership labels
    if "home_ownership" in df.columns:
        df["home_ownership"] = df["home_ownership"].replace({"ANY": "OTHER", "NONE": "OTHER"})

    # 5. Unmask impossible / error-code numbers as NaN (imputed later from Train)
    bad_checks = [
        ("dti", lambda s: (s < 0) | (s > 100)),
        ("annual_inc", lambda s: s < 1000),
        ("revol_bal", lambda s: s < 0),
        ("revol_util", lambda s: s < 0),
        ("bc_util", lambda s: s < 0),
        ("emp_length_years", lambda s: s < 0),
        ("credit_history_months", lambda s: s < 0),
    ]
    for col, cond in bad_checks:
        if col in df.columns:
            bad_mask = cond(df[col])
            if bad_mask.any():
                df.loc[bad_mask, col] = np.nan

    # 6. Merge redundant FICO bounds & drop duplicate columns
    if {"fico_range_low", "fico_range_high"}.issubset(df.columns):
        df["fico_avg"] = (df["fico_range_low"] + df["fico_range_high"]) / 2.0
        df = df.drop(columns=["fico_range_low", "fico_range_high"])

    df = df.drop(columns=["num_sats"], errors="ignore")

    for dup_col in ["funded_amnt", "funded_amnt_inv"]:
        if dup_col in df.columns and "loan_amnt" in df.columns:
            if df[dup_col].corr(df["loan_amnt"]) > 0.99:
                df = df.drop(columns=[dup_col])

    # 7. Engineer 4 underwriting ratios
    df["loan_to_income"] = df["loan_amnt"] / (df["annual_inc"] + 1.0)
    df["installment_to_monthly_inc"] = df["installment"] / ((df["annual_inc"] / 12.0) + 1.0)
    df["revol_bal_to_income"] = df["revol_bal"] / (df["annual_inc"] + 1.0)
    df["open_to_total_acc"] = df["open_acc"] / (df["total_acc"].clip(lower=0) + 1.0)

    return df


def stratified_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """70/15/15 split stratified jointly by issue_year and target."""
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

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def build_preprocessor(X_train: pd.DataFrame) -> tuple[ColumnTransformer, dict]:
    """Group feature columns from X_train and construct the unfitted ColumnTransformer."""
    nominal_cols = [
        c for c in X_train.select_dtypes(exclude=[np.number]).columns
        if c not in ORDINAL_COLS
    ]
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    binary_flag_cols = [
        c for c in numeric_cols
        if set(X_train[c].dropna().unique()).issubset({0, 1})
    ]
    cont_num_cols = [c for c in numeric_cols if c not in binary_flag_cols]

    skewed_num_cols = [c for c in cont_num_cols if is_truly_skewed(X_train[c])]
    regular_num_cols = [c for c in cont_num_cols if c not in skewed_num_cols]

    total_assigned = (
        len(ORDINAL_COLS)
        + len(nominal_cols)
        + len(binary_flag_cols)
        + len(skewed_num_cols)
        + len(regular_num_cols)
    )
    assert total_assigned == X_train.shape[1], "Column mismatch!"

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
                categories=[GRADE_ORDER, SUBGRADE_ORDER],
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
            ("ord", ordinal_pipeline, ORDINAL_COLS),
            ("nom", nominal_pipeline, nominal_cols),
        ],
        verbose_feature_names_out=False,
    )

    col_groups = {
        "numeric_cols": numeric_cols,
        "skewed_num_cols": skewed_num_cols,
        "regular_num_cols": regular_num_cols,
        "binary_flag_cols": binary_flag_cols,
        "ordinal_cols": ORDINAL_COLS,
        "nominal_cols": nominal_cols,
    }
    return preprocessor, col_groups


def main() -> None:
    PROCESSED_DIR.mkdir(exist_ok=True)
    ARTIFACTS_DIR.mkdir(exist_ok=True)

    df = pd.read_parquet(resolve_data_path())
    df = clean_and_engineer(df)

    train_df, val_df, test_df = stratified_split(df)
    train_df.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    val_df.to_parquet(PROCESSED_DIR / "val.parquet", index=False)
    test_df.to_parquet(PROCESSED_DIR / "test.parquet", index=False)

    X_train = train_df.drop(columns=DROP_FROM_X)
    X_val = val_df.drop(columns=DROP_FROM_X)
    X_test = test_df.drop(columns=DROP_FROM_X)

    preprocessor, col_groups = build_preprocessor(X_train)

    X_train_proc = preprocessor.fit_transform(X_train).astype(np.float32)
    X_val_proc = preprocessor.transform(X_val).astype(np.float32)
    X_test_proc = preprocessor.transform(X_test).astype(np.float32)

    for name, arr in [("Train", X_train_proc), ("Val", X_val_proc), ("Test", X_test_proc)]:
        assert not np.isnan(arr).any() and not np.isinf(arr).any(), f"{name} has invalid values!"

    feature_names = preprocessor.get_feature_names_out().tolist()

    ui_defaults = {}
    for col in col_groups["numeric_cols"]:
        ui_defaults[col] = float(X_train[col].median())
    for col in col_groups["ordinal_cols"] + col_groups["nominal_cols"]:
        ui_defaults[col] = str(X_train[col].mode(dropna=True).iloc[0])

    metadata = {
        "raw_feature_cols": X_train.columns.tolist(),
        **col_groups,
        "transformed_feature_names": feature_names,
        "ui_defaults": ui_defaults,
    }

    joblib.dump(preprocessor, ARTIFACTS_DIR / "preprocessor.joblib")
    joblib.dump(metadata, ARTIFACTS_DIR / "feature_metadata.joblib")


if __name__ == "__main__":
    main()
