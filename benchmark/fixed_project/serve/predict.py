import joblib
import pandas as pd

bundle = joblib.load("model.joblib")


def predict(payload):
    row = bundle["scaler"].transform(pd.DataFrame([payload]))
    return float(bundle["model"].predict_proba(row)[0, 1])
