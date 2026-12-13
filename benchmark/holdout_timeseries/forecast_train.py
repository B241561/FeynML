import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import TargetEncoder

sales = pd.read_csv("daily_sales.csv", parse_dates=["order_date"])
sales = sales.sort_values("order_date")
target = sales["units"]
X = sales[["store_id", "promo", "dow", "temperature"]]
X_train, X_valid, y_train, y_valid = train_test_split(X, target, test_size=0.2, random_state=3)

enc = TargetEncoder()
X_train = enc.fit_transform(X_train, y_train)
X_valid = enc.fit_transform(X_valid, y_valid)

rf = RandomForestRegressor(random_state=3)
rf.fit(X_train, y_train)
print("valid R2", rf.score(X_valid, y_valid))
