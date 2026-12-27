# India Flood Intelligence

District-level flood risk prediction for India. For every district and day, the model estimates whether a flood will start within the next 3 days. The project also includes anomaly detection, hotspot clustering, trend analysis and SHAP explanations, all shown in an interactive Streamlit app.



## Results (2016 test year, never seen during training)

| Method | PR-AUC |
|---|---|
| Random guess | 0.006 |
| District's own flood history only | 0.016 |
| 3-day rainfall rule | 0.023 |
| **Random Forest (used in the app)** | **0.041** |

Same features, four algorithms:

| Model | PR-AUC | Flood days caught | False alarms | Alerts that were real |
|---|---|---|---|---|
| Logistic regression | 0.038 | 193 of 1,477 | 2,509 | 7.1% |
| Random Forest | 0.041 | 268 of 1,477 | 3,260 | 7.6% |
| Gradient boosting | 0.043 | 278 of 1,477 | 3,036 | 8.4% |
| SVM (RBF, trained on a sample) | 0.025 | 377 of 1,477 | 10,460 | 3.5% |

- Gradient boosting scored marginally highest, but the gaps are small and rest on one test year. Random Forest is used in the app because its predictions are explained with SHAP.
- Logistic regression comes close to the tree models, which suggests that label quality and missing river data limit performance more than the choice of algorithm does.
- The SVM raises many more alerts, which is why it catches more flood days but is the least precise.
- With Random Forest, about 18% of recorded flood days were caught. Performance varies by state: Kerala 71%, Assam 49%, Himachal Pradesh 27%, Maharashtra 25%, Bihar 4%, Uttar Pradesh 4%.

PR-AUC is used because only 0.5% of district-days have a flood, so accuracy would be meaningless.

## Modules

| Module | Methods | Finding |
|---|---|---|
| Flood risk prediction | Random Forest, gradient boosting, SVM, logistic regression | Beats a 3-day rainfall rule by about 1.8x (Random Forest) |
| Anomaly detection | Isolation Forest, Local Outlier Factor | Isolation Forest flags days with 5.7x the normal flood rate, matching a heavy-rainfall rule (5.6x). LOF did not work (0.4x) |
| Hotspots | K-Means (k=5), hierarchical, DBSCAN | Five district groups (silhouette 0.32). DBSCAN finds regional clusters in Assam, Bihar, Uttar Pradesh and Tamil Nadu |
| Trend analysis | Mann-Kendall test, Sen slope | No significant rainfall trend (2 of 36 states, about what chance gives) |
| Explainability | SHAP, permutation importance | A district's flood history is the strongest feature. Short-term rainfall adds the rest |

## Data

- **Flood events:** India Flood Inventory with Impacts (IFI-Impacts), IIT Delhi, on Zenodo. Saharia et al., *Natural Hazards*, 2021. Only 2013-2016 events name districts, so labels cover 4 years.
- **Weather:** Open-Meteo Historical Weather API (rainfall, temperature, soil moisture at each district's centre), 2012-2016. Weather data by Open-Meteo.com (CC BY 4.0).
- **District boundaries:** geoBoundaries, India ADM2.

The raw data is not included in this repository (see "Reproduce").

## Method

- **Target:** an IMD-recorded flood starts in the district within the next 1 to 3 days. Days when a flood was already under way are excluded.
- **Features:** rainfall over 1, 3, 7, 15 and 30 days, heaviest day of the past week, rain relative to the district's normal, soil moisture, temperature, month, and the district's flood rate in the training years.
- **Time-based split:** train 2013-2014, choose the alert threshold on 2015, test on 2016.
- **Matching:** flood records and boundary files spell and name districts differently, so names were matched with a manual alias table and fuzzy matching. Districts sharing a name across states were excluded.


## Reproduce

```
pip install -r requirements.txt
```

1. Download the India Flood Inventory event CSV from Zenodo and save it as `flood_events.csv`. Download the geoBoundaries India ADM2 GeoJSON and save it as `districts.geojson`.
2. `python labels.py` builds the flood labels.
3. `python weather.py` downloads the weather. It takes hours, resumes where it stopped and respects the free-tier limits.
4. `python train.py` trains the model and saves `model.joblib` and the 2016 predictions.
5. `python compare_models.py`, `python anomaly_hotspots.py` and `python trends.py` run the other analyses.
6. `streamlit run app.py` starts the app.

The repository already includes `model.joblib`, the 2016 predictions, `hotspots.csv` and `model_comparison.csv`, so step 6 works without running the others.

## Possible next steps

River discharge and terrain features, a newer inventory version covering more years, and a live version that uses the Open-Meteo forecast API.