'''import requests, pandas as pd

res = requests.get("https://archive-api.open-meteo.com/v1/archive", params={
    "latitude": 25.6, "longitude": 85.1,
    "start_date": "2016-06-01", "end_date": "2016-06-10",
    "daily": "precipitation_sum,temperature_2m_mean,soil_moisture_0_to_7cm_mean",
    "timezone": "Asia/Kolkata"}, timeout=60)
print(res.status_code)
print(pd.DataFrame(res.json()["daily"]))'''
import os
files = os.listdir("weather")
print(len(files))
print(sorted(files, key=lambda f: os.path.getmtime("weather/" + f))[-5:])