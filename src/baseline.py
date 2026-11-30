import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier

#purpose: a sanity test. ensures that the data doesn't have NaNs, and the training doesn't crash.
#also, to test if there is any data leakage in the train data.! (found from unrealistic ROC-AUC numbers..!)

#we drop these 2. target is literally our thing we plan on predicting
#"issue_year" causes data leakage.
DROP_COLS = ["target", "issue_year"]

train_df = pd.read_parquet("processed/train.parquet")
val_df = pd.read_parquet("processed/val.parquet")
preprocessor = joblib.load("artifacts/preprocessor.joblib")

#drop those 2 columns from train and val splits.
X_train = train_df.drop(columns=DROP_COLS)
X_val = val_df.drop(columns=DROP_COLS)

#convert the "target" into a 1-D numpy array, of 8-bit ints (target is binary anyway, doesnt need 64bit int)
y_train = train_df["target"].to_numpy(dtype=np.int8)
y_val = val_df["target"].to_numpy(dtype=np.int8)

#convert the vales to 32-bit floats.
X_tr_proc = preprocessor.transform(X_train).astype(np.float32)
X_va_proc = preprocessor.transform(X_val).astype(np.float32)

#fit a decision tree.
model = DecisionTreeClassifier(max_depth=8, min_samples_leaf=50, random_state=42)
model.fit(X_tr_proc, y_train)

#predict the probabilities instead of solid 0/1 ..!!
#------------------------------------------------------------
val_probs = model.predict_proba(X_va_proc)[:, 1]

print("Preprocessed shape:", X_tr_proc.shape)
print("Val ROC-AUC:", round(roc_auc_score(y_val, val_probs), 4))
print("Val PR-AUC :", round(average_precision_score(y_val, val_probs), 4))