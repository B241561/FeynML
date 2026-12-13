import pickle

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

from src.prep import build_matrix, load, make_transformers


def run():
    df = load("houses.csv")
    y = df["price"]
    scaler, encoder = make_transformers()
    X = build_matrix(df, scaler, encoder)
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=1)
    reg = GradientBoostingRegressor()
    reg.fit(X_train, y_train)
    with open("reg.pkl", "wb") as fh:
        pickle.dump(reg, fh)
    return reg.score(X_test, y_test)
