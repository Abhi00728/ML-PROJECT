import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

DROP_COLS = ["target", "issue_year"]

train_df = pd.read_parquet("processed/train.parquet")
val_df = pd.read_parquet("processed/val.parquet")
preprocessor = joblib.load("artifacts/preprocessor.joblib")

X_train = train_df.drop(columns=DROP_COLS)
y_train = train_df["target"].to_numpy(dtype=np.int8)
X_val = val_df.drop(columns=DROP_COLS)
y_val = val_df["target"].to_numpy(dtype=np.int8)

X_tr_proc = preprocessor.transform(X_train).astype(np.float32)
X_va_proc = preprocessor.transform(X_val).astype(np.float32)

model = DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=42)
model.fit(X_tr_proc, y_train)

val_probs = model.predict_proba(X_va_proc)[:, 1]
print("Preprocessed shape:", X_tr_proc.shape)
print("Val ROC-AUC:", round(roc_auc_score(y_val, val_probs), 4))
print("Val PR-AUC :", round(average_precision_score(y_val, val_probs), 4))