import glob, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# ---------- district centres and states ----------
with open("districts.geojson", encoding="utf-8") as f:
    gj = json.load(f)

def center(geom):
    xs, ys = [], []
    def walk(c):
        if isinstance(c[0], (int, float)):
            xs.append(c[0]); ys.append(c[1])
        else:
            for i in c:
                walk(i)
    walk(geom["coordinates"])
    return (min(ys) + max(ys)) / 2, (min(xs) + max(xs)) / 2

rows = [(ft["properties"]["shapeName"].strip().lower(), ft["properties"]["ADM1_NAME"],
         *center(ft["geometry"])) for ft in gj["features"]]
cnt = Counter(r[0] for r in rows)
info = pd.DataFrame([r for r in rows if cnt[r[0]] == 1],
                    columns=["district", "state", "lat", "lon"]).set_index("district")

# ---------- weather features ----------
parts = []
for fpath in glob.glob("weather/*.csv"):
    w = pd.read_csv(fpath, parse_dates=["time"]).rename(columns={"time": "date"})
    w["district"] = os.path.basename(fpath)[:-4]
    w["rain_1d"] = w["precipitation_sum"]
    for n in (3, 7, 30):
        w[f"rain_{n}d"] = w["precipitation_sum"].rolling(n).sum()
    parts.append(w)
wx = pd.concat(parts).dropna()
lab = pd.read_csv("labels.csv", parse_dates=["date"])
data = lab.merge(wx, on=["district", "date"])
y = "flood_next_3d"

# ================= MODULE 1: ANOMALY DETECTION =================
F = ["rain_1d", "rain_3d", "rain_7d", "rain_30d", "soil_moisture_0_to_7cm_mean"]
train = data[data.date < "2015-01-01"]
stats = train.groupby("district")[F].agg(["mean", "std"])

def zscores(d):
    z = pd.DataFrame(index=d.index)
    for c in F:   # how unusual is this day for THIS district
        m = d["district"].map(stats[(c, "mean")])
        s = d["district"].map(stats[(c, "std")]).replace(0, np.nan)
        z[c] = ((d[c] - m) / s).fillna(0)
    return z

ztr, zte = zscores(train), zscores(data[data.date.dt.year == 2016])
test = data[data.date.dt.year == 2016].copy()

iso = IsolationForest(n_estimators=200, contamination=0.02, random_state=42, n_jobs=-1)
iso.fit(ztr)
test["iso_score"] = -iso.score_samples(zte)          # higher = more unusual

lof = LocalOutlierFactor(n_neighbors=50, novelty=True, n_jobs=-1)
lof.fit(ztr.sample(50000, random_state=42).values)
test["lof_score"] = -lof.score_samples(zte.values)

print("\n=== ANOMALY DETECTION (fitted on 2013-2014, scored on 2016) ===")
base = test[y].mean()
print("Overall flood rate in 2016:", round(base, 4))
for name in ("iso_score", "lof_score"):
    flag = test[name] >= test[name].quantile(0.98)    # top 2% most unusual days
    print(f"{name}: flagged {flag.sum()} days | flood rate among flagged "
          f"{test.loc[flag, y].mean():.4f} | lift {test.loc[flag, y].mean() / base:.1f}x | "
          f"share of floods covered {test.loc[flag, y].sum() / test[y].sum():.2f}")
test["rain7_baseline"] = test["rain_7d"]
flag = test["rain7_baseline"] >= test["rain7_baseline"].quantile(0.98)
print(f"baseline (heaviest 7-day rain): lift {test.loc[flag, y].mean() / base:.1f}x")
test[["district", "date", "iso_score", "lof_score", y]].to_csv("anomalies_2016.csv", index=False)

# ================= MODULE 2: HOTSPOTS =================
yrs = data["date"].dt.year.nunique()
d = data.groupby("district").agg(
    flood_days=(y, "sum"),
    mean_rain_7d=("rain_7d", "mean"),
    p95_rain_7d=("rain_7d", lambda s: s.quantile(0.95)),
    mean_soil=("soil_moisture_0_to_7cm_mean", "mean"),
).join(info, how="inner")
d["flood_days_per_year"] = d["flood_days"] / yrs

feat = ["flood_days_per_year", "mean_rain_7d", "p95_rain_7d", "mean_soil"]
Xs = StandardScaler().fit_transform(np.log1p(d[feat].clip(lower=0)))

print("\n=== HOTSPOT CLUSTERING (all districts, 2013-2016) ===")
best = None
for k in range(2, 9):
    lbl = KMeans(k, n_init=10, random_state=42).fit_predict(Xs)
    sc = silhouette_score(Xs, lbl)
    print(f"K-Means k={k}: silhouette {sc:.3f}")
    if best is None or sc > best[1]:
        best = (k, sc, lbl)
k = 5
d["kmeans"] = KMeans(k, n_init=10, random_state=42).fit_predict(Xs)
print(f"K-Means silhouette at k={k}: {silhouette_score(Xs, d['kmeans']):.3f}")
d["hier"] = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Xs)
print(f"Chosen k={k} | hierarchical silhouette {silhouette_score(Xs, d['hier']):.3f}")

# which cluster is the 'hotspot' group: highest flood rate
order = d.groupby("kmeans")["flood_days_per_year"].mean().sort_values()
print("\nCluster profiles (K-Means):")
print(d.groupby("kmeans")[feat].mean().round(2).assign(n=d.groupby("kmeans").size()))
hot = order.index[-1]
print("\nStates in the highest-flood cluster:")
print(d[d.kmeans == hot]["state"].value_counts().head(8))

# geographic hotspots: DBSCAN on location of districts with repeated floods
fl = d[d["flood_days"] >= 5].copy()
fl["geo_cluster"] = DBSCAN(eps=0.7, min_samples=5).fit_predict(fl[["lat", "lon"]])
print("\nDBSCAN geographic hotspots (districts with 5+ flood days):")
print(fl[fl.geo_cluster >= 0].groupby("geo_cluster").agg(
    districts=("state", "size"), main_state=("state", lambda s: s.mode()[0]),
    total_flood_days=("flood_days", "sum")))
print("Isolated districts (noise):", int((fl.geo_cluster == -1).sum()))

d = d.join(fl["geo_cluster"])
d.to_csv("hotspots.csv")

fig, ax = plt.subplots(1, 2, figsize=(13, 6))
ax[0].scatter(d.lon, d.lat, c=d.kmeans, cmap="viridis", s=18)
ax[0].set_title("K-Means groups of districts"); ax[0].set_xlabel("lon"); ax[0].set_ylabel("lat")
ax[1].scatter(d.lon, d.lat, c="lightgrey", s=10)
g = fl[fl.geo_cluster >= 0]
ax[1].scatter(g.lon, g.lat, c=g.geo_cluster, cmap="tab10", s=30)
ax[1].set_title("DBSCAN flood hotspots")
plt.tight_layout(); plt.savefig("hotspots.png", dpi=130)
print("\nSaved hotspots.csv, anomalies_2016.csv, hotspots.png")