import pickle

import pandas as pd

with open("reg.pkl", "rb") as fh:
    reg = pickle.load(fh)


def predict_price(record):
    frame = pd.DataFrame([record])
    return float(reg.predict(frame)[0])
