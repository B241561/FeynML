import joblib
import pandas as pd
from flask import Flask, jsonify, request

app = Flask(__name__)
pipe = joblib.load("pipeline.joblib")


@app.post("/predict")
def predict():
    row = pd.DataFrame([request.get_json()])
    return jsonify(probability=float(pipe.predict_proba(row)[0, 1]))
