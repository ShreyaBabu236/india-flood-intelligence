import glob, os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_recall_curve

parts = []
for f in glob.glob("weather/*.csv"):
    w = pd.read_csv(f, parse_dates=["time"]).rename(columns={"time": "date"})
    w["district"] = os.path.basename(f)[:-4]
    w["rain_1d"] = w["precipitation_sum"]
    for n in (3, 7, 15, 30):
        w[f"rain_{n}d"] = w["precipitation_sum"].rolling(n).sum()
    w["rain_max7"] = w["precipitation_sum"].rolling(7).max()
    w["soil_3d"] = w["soil_moisture_0_to_7cm_mean"].rolling(3).mean()
    clim = w.loc[w.date < "2015-01-01", "rain_7d"].mean()   # this district's normal
    w["rain_7d_anom"] = w["rain_7d"] / (clim + 1)
    parts.append(w)
weather = pd.concat(parts)

lab = pd.read_csv("labels.csv", parse_dates=["date"])
data = lab.merge(weather, on=["district", "date"]).dropna()
data["month"] = data["date"].dt.month
y = "flood_next_3d"

fa = pd.read_csv("District_FloodedArea.csv")
fa["district"] = fa["Dist_Name"].str.strip().str.lower()
fa = fa.drop_duplicates("district").set_index("district")["Corrected_Percent_Flooded_Area"]
data["flooded_area"] = data["district"].map(fa).fillna(fa.median())

train = data[data.date < "2015-01-01"].copy()
val = data[data.date.dt.year == 2015].copy()
test = data[data.date.dt.year == 2016].copy()

rate = train.groupby("district")[y].mean()                 # from training years only
for d in (train, val, test):
    d["dist_rate"] = d["district"].map(rate).fillna(0)

X = ["rain_1d", "rain_3d", "rain_7d", "rain_15d", "rain_30d", "rain_max7",
     "rain_7d_anom", "temperature_2m_mean", "soil_moisture_0_to_7cm_mean",
     "soil_3d", "month", "dist_rate"]
print("Districts:", data["district"].nunique(), "| flood rate:", round(data[y].mean(), 4))
print("PR-AUC, district history only:", round(average_precision_score(test[y], test["dist_rate"]), 4))

model = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=50,
                               class_weight="balanced_subsample", n_jobs=-1, random_state=42)
model.fit(train[X], train[y])

# 5. choose the threshold on 2015, evaluate on 2016
p, r, t = precision_recall_curve(val[y], model.predict_proba(val[X])[:, 1])
best = t[(2 * p * r / (p + r + 1e-9))[:-1].argmax()]
prob = model.predict_proba(test[X])[:, 1]
pred = prob >= best

print("PR-AUC, model:        ", round(average_precision_score(test[y], prob), 4))
print("PR-AUC, 3-day rain:   ", round(average_precision_score(test[y], test["rain_3d"]), 4))
print("PR-AUC, random guess: ", round(test[y].mean(), 4))
tp = ((pred == 1) & (test[y] == 1)).sum()
print("Flood days caught:", tp, "of", test[y].sum(),
      "| false alarms:", ((pred == 1) & (test[y] == 0)).sum())

# 6. results by state
with open("districts.geojson", encoding="utf-8") as f:
    import json; gj = json.load(f)
state = {ft["properties"]["shapeName"].strip().lower(): ft["properties"]["ADM1_NAME"]
         for ft in gj["features"]}
test = test.assign(state=test["district"].map(state), pred=pred)
rows = []
for s, g in test.groupby("state"):
    if g[y].sum() >= 5:
        rows.append((s, int(g[y].sum()), round(g.loc[g[y] == 1, "pred"].mean(), 2)))
print(pd.DataFrame(rows, columns=["state", "flood_days", "share_caught"]).to_string(index=False))

import shap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

def shap_values(df):
    sv = shap.TreeExplainer(model).shap_values(df[X])
    return sv[1] if isinstance(sv, list) else (sv[:, :, 1] if sv.ndim == 3 else sv)

# overall: flood days plus an equal number of random days
flood_rows = test[test[y] == 1].sample(min(500, int(test[y].sum())), random_state=1)
other_rows = test[test[y] == 0].sample(1500, random_state=1)
sample = pd.concat([flood_rows, other_rows])
sv = shap_values(sample)
shap.summary_plot(sv, sample[X], show=False)
plt.tight_layout(); plt.savefig("shap_overall.png", dpi=130); plt.close()

imp = pd.Series(np.abs(sv).mean(0), index=X).sort_values(ascending=False)
print("\nMean |SHAP| overall:\n", imp.round(4))

# permutation importance on the held-out 2016 sample
pi = permutation_importance(model, sample[X], sample[y], scoring="average_precision",
                            n_repeats=5, random_state=0, n_jobs=-1)
print("\nPermutation importance:\n",
      pd.Series(pi.importances_mean, index=X).sort_values(ascending=False).round(4))

# why does it work in Kerala and Assam but fail in Bihar and UP?
for group, states in (("works", ["Kerala", "Assam"]), ("fails", ["Bihar", "Uttar Pradesh"])):
    g = test[(test["state"].isin(states)) & (test[y] == 1)]
    g = g.sample(min(300, len(g)), random_state=1)
    s = pd.Series(np.abs(shap_values(g)).mean(0), index=X).sort_values(ascending=False)
    print(f"\nTop features on flood days in {states} ({group}):\n", s.head(5).round(4))

shap.dependence_plot("rain_3d", sv, sample[X], show=False)
plt.savefig("shap_rain3d.png", dpi=130); plt.close()

import joblib
joblib.dump({"model": model, "features": X}, "model.joblib", compress=3)
out = test[["district", "state", "date", y] + X].copy()
out["risk"] = prob
out[X + ["risk"]] = out[X + ["risk"]].astype("float32").round(4)
out.to_csv("preds_2016.csv.gz", index=False, compression="gzip")
print("Saved model.joblib and preds_2016.csv.gz")