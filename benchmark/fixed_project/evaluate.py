import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

from features import FEATURE_COLUMNS, TARGET

df_test = pd.read_csv("churn_holdout.csv")
X_test = df_test[FEATURE_COLUMNS]
y_test = df_test[TARGET]
bundle = joblib.load("model.joblib")
X_test = bundle["scaler"].transform(X_test)
print("AUC", roc_auc_score(y_test, bundle["model"].predict_proba(X_test)[:, 1]))
