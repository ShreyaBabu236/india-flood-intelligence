import json, difflib
import pandas as pd

with open("districts.geojson", encoding="utf-8") as f:
    gj = json.load(f)
names = pd.Series([ft["properties"]["shapeName"] for ft in gj["features"]])
names = names.str.strip().str.lower().drop_duplicates()
name_set = set(names)

# events: pick by ID year, then parse with an explicit format
df = pd.read_csv("flood_events.csv")
yr = pd.to_numeric(df["UEI"].str.split("-").str[-2], errors="coerce")
df = df[yr.between(2013, 2016)].copy()
df["start"] = pd.to_datetime(df["Start Date"], format="%d-%m-%Y %H:%M", errors="coerce")
df["end"] = pd.to_datetime(df["End Date"], format="%d-%m-%Y %H:%M", errors="coerce").fillna(df["start"])
df = df.dropna(subset=["start"])
print("Events 2013-2016:", len(df), "| with district:", df["Districts"].notna().sum())

ev = df.dropna(subset=["Districts"]).copy()
ev["district"] = ev["Districts"].str.split(",")
ev = ev.explode("district")
ev["district"] = ev["district"].str.strip().str.lower()
ev = ev[(ev["district"] != "") & ~ev["district"].str.startswith("parts of")]

# renamed districts (old names, as boundary files often use)
alias = {"ayodhya": "faizabad", "prayagraj": "allahabad", "ballari": "bellary",
         "beed": "bid", "kalaburagi": "gulbarga", "tumakuru": "tumkur",
         "dharashiv": "osmanabad", "belagavi": "belgaum",
         "chikkamagaluru": "chikmagalur", "pondicherry": "puducherry"}
fix = {
    "dangs": "the dangs", "kamrup metro": "kamrup metropolitan",
    "narmadapuram": "hoshangabad", "medchal malkajgiri": "medchal",
    "beedar": "bidar", "yadadri yadadri bhuvanagiri": "yadadri bhongiri",
    "khargone (khargone (west nimar))": "khargone (west nimar)",
    "sri sri muktsar sahib sahib": "muktsar",
    "ananthapuramuamu": "anantapur",
}
guess = {
    "amroha": "jyotiba phule nagar", "hathras": "mahamaya nagar",
    "kasganj": "kanshiram nagar", "hooghly": "hugli", "howrah": "haora",
    "cooch behar": "koch bihar", "mysuru": "mysore", "poonch": "punch",
    "bengaluru urban": "bangalore urban", "dahod": "dohad",
    "south 24 parganas": "south twenty four parganas", "y.s.r.": "cuddapah",
}
drop = {"jagdalpur", "north westdusar", "uttar kashi bastar kanker", "mancachar",
        "uttar kashi kashi", "raigad", "karbi anglong", "west karbi anglong"}
ev = ev[~ev["district"].isin(drop)]
ev["district"] = ev["district"].replace({**fix, **{k: v for k, v in guess.items() if v in name_set}})
mapping = {}
for n in sorted(set(ev["district"]) - name_set):
    cand = alias.get(n, n)
    if cand in name_set:
        mapping[n] = cand
    else:
        m = difflib.get_close_matches(cand, list(name_set), n=1, cutoff=0.8)
        if m:
            mapping[n] = m[0]
print("Auto-matched (check these):", mapping)
ev["district"] = ev["district"].replace(mapping)
print("Still unmatched:", sorted(set(ev["district"]) - name_set))
ev = ev[ev["district"].isin(name_set)]

panel = pd.MultiIndex.from_product(
    [names, pd.date_range("2013-01-01", "2016-12-31")],
    names=["district", "date"]).to_frame(index=False)

pos = pd.concat([ev.assign(date=ev["start"].dt.normalize() - pd.Timedelta(days=k))
                 for k in (1, 2, 3)])[["district", "date"]].drop_duplicates()
pos["flood_next_3d"] = 1
panel = panel.merge(pos, on=["district", "date"], how="left")
panel["flood_next_3d"] = panel["flood_next_3d"].fillna(0).astype(int)

ongoing = {(r.district, d) for r in ev.itertuples()
           for d in pd.date_range(r.start.normalize(), r.end.normalize())}
keys = pd.Series(list(zip(panel["district"], panel["date"])), index=panel.index)
panel = panel[~(keys.isin(ongoing) & (panel["flood_next_3d"] == 0))]

print("Rows:", len(panel), "| flood days:", panel["flood_next_3d"].sum(),
      "| flood rate:", round(panel["flood_next_3d"].mean(), 4))
panel.to_csv("labels.csv", index=False)

need = ["amroha","botad","cooch","dahod","dangs","hathras","hooghly","howrah","kamrup",
        "kasganj","bengaluru","medchal","mysuru","narmadapuram","poonch","raigad",
        "south 24","ananth","y.s.r","bidar","khargone","muktsar","yadadri","karbi"]
for n in need:
    print(n, "->", [x for x in sorted(name_set) if n[:4] in x][:6])