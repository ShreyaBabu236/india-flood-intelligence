import os, json, time
import requests
import pandas as pd
from collections import Counter

START, END = "2012-01-01", "2016-12-31"
PAUSE = 10          # seconds between districts
WAIT_ON_LIMIT = 600   # seconds to wait if Open-Meteo says "too many requests"
MAX_RETRIES = 6

# 1. district centres from the boundary file (no geopandas needed)
with open("districts.geojson", encoding="utf-8") as f:
    gj = json.load(f)

def center(geom):
    """Middle of the bounding box: good enough for a weather lookup."""
    xs, ys = [], []
    def walk(c):
        if isinstance(c[0], (int, float)):
            xs.append(c[0]); ys.append(c[1])
        else:
            for i in c:
                walk(i)
    walk(geom["coordinates"])
    return (min(ys) + max(ys)) / 2, (min(xs) + max(xs)) / 2

rows = [(ft["properties"]["shapeName"].strip().lower(), *center(ft["geometry"]))
        for ft in gj["features"]]
count = Counter(r[0] for r in rows)
# skip names shared by 2+ districts: the flood file has no state, so we can't tell which is which
coords = {n: (la, lo) for n, la, lo in rows if count[n] == 1}
print("Districts with a unique name:", len(coords), "of", len(rows))

# 2. order: districts with recorded floods first (most flood days first), then the rest
lab = pd.read_csv("labels.csv")
flood_days = (lab.groupby("district")["flood_next_3d"].sum()
              .sort_values(ascending=False))
flooded = [d for d in flood_days.index if flood_days[d] > 0 and d in coords]
never = [d for d in coords if d not in set(flooded)]
wanted = flooded + never
print(len(flooded), "districts with floods,", len(never), "without. Total to download:", len(wanted))
print("Top 10:", flooded[:10])

# 3. download, skipping files that already exist
os.makedirs("weather", exist_ok=True)
done = 0
for d in wanted:
    path = f"weather/{d.replace('/', '-')}.csv"
    if os.path.exists(path):
        continue
    la, lo = coords[d]
    params = {"latitude": la, "longitude": lo,
              "start_date": START, "end_date": END,
              "daily": "precipitation_sum,temperature_2m_mean,soil_moisture_0_to_7cm_mean",
              "timezone": "Asia/Kolkata"}
    for attempt in range(MAX_RETRIES):
        try:
            res = requests.get("https://archive-api.open-meteo.com/v1/archive",
                               params=params, timeout=60)
        except requests.RequestException as e:
            print("Network error:", e, "- retrying in 60s")
            time.sleep(60)
            continue
        if res.status_code == 200:
            pd.DataFrame(res.json()["daily"]).to_csv(path, index=False)
            done += 1
            print("saved", d, f"({done} new this run)")
            break
        msg = res.text[:200]
        if "Daily" in msg:
            print("Daily limit reached. Run this script again tomorrow.")
            raise SystemExit
        print("Limit or error:", msg, f"- waiting {WAIT_ON_LIMIT // 60} min")
        time.sleep(WAIT_ON_LIMIT)
    else:
        print("Giving up on", d, "- run the script again later.")
        raise SystemExit
    time.sleep(PAUSE)

print("Finished. Files in weather folder:", len(os.listdir("weather")))