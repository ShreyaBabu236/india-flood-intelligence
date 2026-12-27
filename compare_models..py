import glob, os, json, time
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, precision_recall_curve

RUN_SVM = True     # slow on 1M rows, so it trains on a subsample

# ---------- features (same as train.py) ----------
parts = []
for f in glob.glob("weather/*.csv"):
    w = pd.read_csv(f, parse_dates=["time"]).rename(columns={"time": "date"})
    w["district"] = os.path.basename(f)[:-4]
    w["rain_1d"] = w["precipitation_sum"]
    for n in (3, 7, 15, 30):
        w[f"rain_{n}d"] = w["precipitation_sum"].rolling(n).sum()
    w["rain_max7"] = w["precipitation_sum"].rolling(7).max()
    w["soil_3d"] = w["soil_moisture_0_to_7cm_mean"].rolling(3).mean()
    clim = w.loc[w.date < "2015-01-01", "rain_7d"].mean()
    w["rain_7d_anom"] = w["rain_7d"] / (clim + 1)
    parts.append(w)
lab = pd.read_csv("labels.csv", parse_dates=["date"])
data = lab.merge(pd.concat(parts), on=["district", "date"]).dropna()
data["month"] = data["date"].dt.month
y = "flood_next_3d"

train = data[data.date < "2015-01-01"].copy()
val = data[data.date.dt.year == 2015].copy()
test = data[data.date.dt.year == 2016].copy()
rate = train.groupby("district")[y].mean()
for d in (train, val, test):
    d["dist_rate"] = d["district"].map(rate).fillna(0)

X = ["rain_1d", "rain_3d", "rain_7d", "rain_15d", "rain_30d", "rain_max7", "rain_7d_anom",
     "temperature_2m_mean", "soil_moisture_0_to_7cm_mean", "soil_3d", "month", "dist_rate"]

with open("districts.geojson", encoding="utf-8") as f:
    gj = json.load(f)
state = {ft["properties"]["shapeName"].strip().lower(): ft["properties"]["ADM1_NAME"]
         for ft in gj["features"]}
test["state"] = test["district"].map(state)

# ---------- models ----------
models = {
    "Logistic Regression": make_pipeline(StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=300)),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=50,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42),
    "Gradient Boosting": HistGradientBoostingClassifier(max_depth=6, learning_rate=0.05,
        max_iter=300, min_samples_leaf=100, class_weight="balanced", random_state=42),
}
if RUN_SVM:
    pos = train[train[y] == 1]
    neg = train[train[y] == 0].sample(20000, random_state=42)
    models["SVM (RBF, subsample)"] = (make_pipeline(StandardScaler(),
        SVC(kernel="rbf", class_weight="balanced")), pd.concat([pos, neg]))

def score(m, df):
    return m.predict_proba(df[X])[:, 1] if hasattr(m, "predict_proba") else m.decision_function(df[X])

rows = []
for name, m in models.items():
    t0 = time.time()
    fit_df = train
    if isinstance(m, tuple):
        m, fit_df = m
    m.fit(fit_df[X], fit_df[y])
    sv, st_ = score(m, val), score(m, test)
    p, r, t = precision_recall_curve(val[y], sv)
    thr = t[(2 * p * r / (p + r + 1e-9))[:-1].argmax()]
    pred = st_ >= thr
    caught = int(((pred == 1) & (test[y] == 1)).sum())
    false = int(((pred == 1) & (test[y] == 0)).sum())
    tt = test.assign(pred=pred, flood=test[y])
    def share(states):
        g = tt[(tt.state.isin(states)) & (tt.flood == 1)]
        return round(g.pred.mean(), 2)
    rows.append({"model": name,
                 "PR-AUC": round(average_precision_score(test[y], st_), 4),
                 "flood days caught": f"{caught} of {int(test[y].sum())}",
                 "false alarms": false,
                 "precision": round(caught / max(caught + false, 1), 3),
                 "Kerala+Assam caught": share(["Kerala", "Assam"]),
                 "Bihar+UP caught": share(["Bihar", "Uttar Pradesh"]),
                 "seconds": round(time.time() - t0)})
    print(rows[-1])

res = pd.DataFrame(rows)
print("\n", res.to_string(index=False))
print("\nBaselines on 2016: random", round(test[y].mean(), 4),
      "| 3-day rain", round(average_precision_score(test[y], test["rain_3d"]), 4))
res.to_csv("model_comparison.csv", index=False)