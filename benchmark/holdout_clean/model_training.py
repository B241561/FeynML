import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "fraud"
df = pd.read_csv("transactions.csv")
test_size = 0.2
y = df[TARGET]
X = df.drop(columns=[TARGET, "transaction_id"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)

scaler = StandardScaler()
scaler.fit(X_train)
X_train_s = scaler.transform(X_train)
X_test_s = scaler.transform(X_test)
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_s, y_train)
print("holdout", lr.score(X_test_s, y_test))

final = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
final.fit(X, y)
joblib.dump(final, "fraud_pipeline.joblib")
