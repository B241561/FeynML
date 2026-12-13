import joblib
import pandas as pd

pipeline = joblib.load("fraud_pipeline.joblib")


def score(txn):
    return float(pipeline.predict_proba(pd.DataFrame([txn]))[0, 1])
