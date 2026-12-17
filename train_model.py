"""Train all EV-sales models and save them in ONE file: ev_sales_model.pkl
Run:  python train_model.py   (needs train.csv in the same folder)"""
import warnings
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 42

df = pd.read_csv("train.csv", encoding="utf-8-sig")
df["Month"] = pd.to_datetime(df["Date"]).dt.month

CAT = ["Region", "Brand", "Model", "Vehicle_Type", "Customer_Segment", "Fast_Charging_Option"]
NUM = ["Battery_Capacity_kWh", "Discount_Percentage", "Month"]
FEATURES = CAT + NUM                      # inputs that do NOT include sales
FEATURES_REV = FEATURES + ["Units_Sold"]  # revenue model also sees units sold


def make_pre(num_cols):
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
        ("num", StandardScaler(), num_cols),
    ])


# ---- targets -------------------------------------------------------------
median_units = float(df["Units_Sold"].median())
q33, q66 = [float(v) for v in df["Units_Sold"].quantile([1 / 3, 2 / 3])]
y_units = df["Units_Sold"]
y_rev_log = np.log(df["Revenue"])
y_highlow = np.where(df["Units_Sold"] > median_units, "High", "Low")
y_perf = np.select([df["Units_Sold"] <= q33, df["Units_Sold"] <= q66], ["Poor", "Average"], "Excellent")

# ---- models --------------------------------------------------------------
models = {
    "units": Pipeline([("pre", make_pre(NUM)), ("m", Ridge(alpha=300))]),
    "revenue": Pipeline([("pre", make_pre(NUM + ["Units_Sold"])),
                         ("m", GradientBoostingRegressor(n_estimators=100, max_depth=2,
                                                         learning_rate=0.05, random_state=SEED))]),
    "highlow": Pipeline([("pre", make_pre(NUM)), ("m", LogisticRegression(C=0.05, max_iter=2000))]),
    "performance": Pipeline([("pre", make_pre(NUM)), ("m", LogisticRegression(C=0.05, max_iter=2000))]),
}

# ---- honest 5-fold cross-validated metrics -------------------------------
kf = KFold(5, shuffle=True, random_state=SEED)
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
metrics = {}

p = cross_val_predict(models["units"], df[FEATURES], y_units, cv=kf)
metrics["units"] = {"R2": r2_score(y_units, p), "MAE": mean_absolute_error(y_units, p),
                    "baseline_MAE": mean_absolute_error(y_units, np.full(len(df), y_units.mean()))}

p = np.exp(cross_val_predict(models["revenue"], df[FEATURES_REV], y_rev_log, cv=kf))
metrics["revenue"] = {"R2": r2_score(df["Revenue"], p), "MAE": mean_absolute_error(df["Revenue"], p),
                      "baseline_MAE": mean_absolute_error(df["Revenue"], np.full(len(df), df["Revenue"].mean()))}

for key, y in [("highlow", y_highlow), ("performance", y_perf)]:
    p = cross_val_predict(models[key], df[FEATURES], y, cv=skf)
    metrics[key] = {"accuracy": accuracy_score(y, p),
                    "baseline_accuracy": pd.Series(y).value_counts(normalize=True).max()}

# ---- fit on all data -----------------------------------------------------
models["units"].fit(df[FEATURES], y_units)
models["revenue"].fit(df[FEATURES_REV], y_rev_log)   # predicts log(revenue)
models["highlow"].fit(df[FEATURES], y_highlow)
models["performance"].fit(df[FEATURES], y_perf)

bundle = {
    "models": models,
    "features": FEATURES,
    "features_rev": FEATURES_REV,
    "cat_options": {c: sorted(df[c].unique().tolist()) for c in CAT},
    "num_ranges": {"Battery_Capacity_kWh": (int(df.Battery_Capacity_kWh.min()), int(df.Battery_Capacity_kWh.max())),
                   "Discount_Percentage": (int(df.Discount_Percentage.min()), int(df.Discount_Percentage.max())),
                   "Units_Sold": (int(df.Units_Sold.min()), int(df.Units_Sold.max()))},
    "thresholds": {"median_units": median_units, "q33": q33, "q66": q66},
    "metrics": metrics,
    "data": df.to_dict("list"),   # plain dict -> loads on any pandas version
}
joblib.dump(bundle, "ev_sales_model.pkl", compress=3)

print("Thresholds:", bundle["thresholds"])
for k, v in metrics.items():
    print(k, {a: round(float(b), 3) for a, b in v.items()})
print("Saved ev_sales_model.pkl")
