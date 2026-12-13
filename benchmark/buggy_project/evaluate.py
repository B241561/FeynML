import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLUMNS, TARGET

df_test = pd.read_csv("churn_holdout.csv")
X_test = df_test[FEATURE_COLUMNS]
y_test = df_test[TARGET]
scaler = StandardScaler()
X_test = scaler.fit_transform(X_test)                              # BUG R2
model = joblib.load("model.joblib")
print("AUC", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
