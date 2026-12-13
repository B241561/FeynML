import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLUMNS, TARGET


def main():
    df = pd.read_csv("churn.csv")
    y = df[TARGET]
    X = df[FEATURE_COLUMNS]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=7)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)
    joblib.dump({"model": model, "scaler": scaler}, "model.joblib")


if __name__ == "__main__":
    main()
