import glob, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from scipy.stats import norm, linregress

# ---------- district -> state (unique names only) ----------
with open("districts.geojson", encoding="utf-8") as f:
    gj = json.load(f)
names = [(ft["properties"]["shapeName"].strip().lower(), ft["properties"]["ADM1_NAME"])
         for ft in gj["features"]]
cnt = Counter(n for n, _ in names)
state = {n: s for n, s in names if cnt[n] == 1}

# ---------- monthly weather per district ----------
parts = []
for fpath in glob.glob("weather/*.csv"):
    d = os.path.basename(fpath)[:-4]
    if d not in state:
        continue
    w = pd.read_csv(fpath, parse_dates=["time"])
    m = w.set_index("time").resample("MS").agg(
        {"precipitation_sum": "sum", "temperature_2m_mean": "mean",
         "soil_moisture_0_to_7cm_mean": "mean"})
    m["district"], m["state"] = d, state[d]
    parts.append(m.reset_index())
mon = pd.concat(parts)

# ---------- trend tools ----------
def mann_kendall(x):
    x = np.asarray(x, float)
    n = len(x)
    s = sum(np.sign(x[j] - x[i]) for i in range(n - 1) for j in range(i + 1, n))
    _, c = np.unique(x, return_counts=True)
    var = (n * (n - 1) * (2 * n + 5) - sum(t * (t - 1) * (2 * t + 5) for t in c)) / 18
    z = 0 if s == 0 else (s - np.sign(s)) / np.sqrt(var)
    return 2 * (1 - norm.cdf(abs(z)))

def sen_slope(x):
    x = np.asarray(x, float)
    n = len(x)
    return np.median([(x[j] - x[i]) / (j - i) for i in range(n - 1) for j in range(i + 1, n)])

def deseasonalise(s):
    """Remove each calendar month's average, so the seasonal cycle cannot look like a trend."""
    return s - s.groupby(s.index.month).transform("mean")

def trend_row(series):
    a = deseasonalise(series)
    reg = linregress(np.arange(len(a)), a.values)
    return (sen_slope(a.values) * 12, mann_kendall(a.values), reg.slope * 12, reg.pvalue)

# ---------- trends per state ----------
vars_ = {"rain_mm": "precipitation_sum", "temp_C": "temperature_2m_mean",
         "soil": "soil_moisture_0_to_7cm_mean"}
rows = []
for st, g in mon.groupby("state"):
    ts = g.groupby("time")[list(vars_.values())].mean()      # state average per month
    ndist = g["district"].nunique()
    r = {"state": st, "districts": ndist}
    for label, col in vars_.items():
        sen, p_mk, ols, p_ols = trend_row(ts[col])
        r[f"{label}_sen_per_yr"] = round(sen, 3)
        r[f"{label}_p"] = round(p_mk, 3)
    rows.append(r)
res = pd.DataFrame(rows).sort_values("rain_mm_sen_per_yr")

# ---------- national trend ----------
nat = mon.groupby("time")[list(vars_.values())].mean()
print("=== NATIONAL (monthly average over all districts, seasonality removed) ===")
for label, col in vars_.items():
    sen, p_mk, ols, p_ols = trend_row(nat[col])
    print(f"{label}: Sen slope {sen:+.3f} per year | Mann-Kendall p={p_mk:.3f} | "
          f"regression slope {ols:+.3f} per year (p={p_ols:.3f})")

print("\n=== BY STATE (rainfall, mm per month, change per year) ===")
res["rain_significant"] = res["rain_mm_p"] < 0.05
print(res[["state", "districts", "rain_mm_sen_per_yr", "rain_mm_p", "temp_C_sen_per_yr",
           "temp_C_p", "rain_significant"]].to_string(index=False))
print("\nStates with a significant rainfall trend (p<0.05):", int(res["rain_significant"].sum()),
      "of", len(res), "| expected by chance alone:", round(0.05 * len(res), 1))

# ---------- flood frequency per year ----------
lab = pd.read_csv("labels.csv", parse_dates=["date"])
lab["state"] = lab["district"].map(state)
fy = (lab[lab["flood_next_3d"] == 1].groupby([lab["date"].dt.year, "state"]).size()
      .unstack(0).fillna(0).astype(int))
fy["total"] = fy.sum(axis=1)
print("\n=== FLOOD DAYS PER YEAR (top 10 states) ===")
print(fy.sort_values("total", ascending=False).head(10).to_string())
print("\nAll states:", fy.drop(columns="total").sum().to_dict())

res.to_csv("trends_by_state.csv", index=False)
fy.to_csv("flood_days_by_year.csv")

# ---------- plot ----------
a = deseasonalise(nat["precipitation_sum"])
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(a.index, a.values, lw=1)
reg = linregress(np.arange(len(a)), a.values)
ax[0].plot(a.index, reg.intercept + reg.slope * np.arange(len(a)), "r--")
ax[0].set_title("National rainfall anomaly (mm/month)")
yr = fy.drop(columns="total").sum()
ax[1].bar(yr.index.astype(str), yr.values)
ax[1].set_title("Flood-label days per year (all states)")
plt.tight_layout(); plt.savefig("trends.png", dpi=130)
print("\nSaved trends_by_state.csv, flood_days_by_year.csv, trends.png")