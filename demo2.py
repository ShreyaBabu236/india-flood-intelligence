'''import json
import pandas as pd

with open("districts.geojson", encoding="utf-8") as f:
    gj = json.load(f)
state = {ft["properties"]["shapeName"].strip().lower(): ft["properties"]["ADM1_NAME"]
         for ft in gj["features"]}

lab = pd.read_csv("labels.csv")
fd = lab[lab["flood_next_3d"] == 1].groupby("district").size()
print(fd.groupby(fd.index.map(state)).agg(["count", "sum"]).sort_values("sum", ascending=False))
print("Districts in boundary file:", len(state))
out = fd.groupby(fd.index.map(state)).agg(["count", "sum"]).sort_values("sum", ascending=False)
print(out.head(15))
print("Total flood days:", out["sum"].sum())'''

import os
files = os.listdir("weather")
print(len(files))
print(sorted(files, key=lambda f: os.path.getmtime("weather/" + f))[-5:])