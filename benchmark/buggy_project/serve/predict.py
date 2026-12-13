import joblib
import pandas as pd

model = joblib.load("model.joblib")


def predict(payload):
    row = pd.DataFrame([payload])
    return float(model.predict_proba(row)[0, 1])                   # BUG R4
