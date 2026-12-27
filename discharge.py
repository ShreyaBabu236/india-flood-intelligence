import os, json, time
import requests
import pandas as pd
from collections import Counter

PAUSE, WAIT_ON_LIMIT, MAX_RETRIES = 10, 600, 6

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

rows = [(ft["properties"]["shapeName"].strip().lower(), *center(ft["geometry"]))
        for ft in gj["features"]]
count = Counter(r[0] for r in rows)
coords = {n: (la, lo) for n, la, lo in rows if count[n] == 1}

lab = pd.read_csv("labels.csv")
fd = lab.groupby("district")["flood_next_3d"].sum().sort_values(ascending=False)
wanted = [d for d in fd.index if fd[d] > 0 and d in coords]
wanted += [d for d in coords if d not in set(wanted)]

os.makedirs("discharge", exist_ok=True)
done = 0
for d in wanted:
    path = f"discharge/{d.replace('/', '-')}.csv"
    if os.path.exists(path):
        continue
    la, lo = coords[d]
    params = {"latitude": la, "longitude": lo, "daily": "river_discharge",
              "start_date": "2012-01-01", "end_date": "2016-12-31"}
    for attempt in range(MAX_RETRIES):
        try:
            res = requests.get("https://flood-api.open-meteo.com/v1/flood",
                               params=params, timeout=60)
        except requests.RequestException as e:
            print("Network error:", e)
            time.sleep(60)
            continue
        if res.status_code == 200:
            pd.DataFrame(res.json()["daily"]).to_csv(path, index=False)
            done += 1
            print("saved", d, f"({done} new this run)")
            break
        if "Daily" in res.text[:200]:
            print("Daily limit reached. Run again tomorrow.")
            raise SystemExit
        print("Limit or error:", res.text[:150])
        time.sleep(WAIT_ON_LIMIT)
    else:
        raise SystemExit
    time.sleep(PAUSE)
print("Finished:", len(os.listdir("discharge")), "files")