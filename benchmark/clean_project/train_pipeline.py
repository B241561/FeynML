import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["age", "balance", "duration"]
CATEGORICAL = ["job", "marital"]
TARGET = "subscribed"

df = pd.read_csv("bank.csv")
X = df[NUMERIC + CATEGORICAL]
y = df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)

pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer()), ("scale", StandardScaler())]), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
])
pipe = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=200, random_state=0))])
pipe.fit(X_train, y_train)
print("test accuracy", pipe.score(X_test, y_test))
joblib.dump(pipe, "pipeline.joblib")
