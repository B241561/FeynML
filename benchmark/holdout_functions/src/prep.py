import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["sqft", "bedrooms", "age"]
CATEGORICAL = ["city"]


def load(path):
    return pd.read_csv(path)


def build_matrix(df, scaler, encoder):
    num = scaler.fit_transform(df[NUMERIC])
    cat = encoder.fit_transform(df[CATEGORICAL]).toarray()
    return pd.concat([pd.DataFrame(num), pd.DataFrame(cat)], axis=1)


def make_transformers():
    return StandardScaler(), OneHotEncoder(handle_unknown="ignore")
