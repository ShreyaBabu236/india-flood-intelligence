import joblib, shap
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
import streamlit as st

st.set_page_config(page_title="India Flood Intelligence", page_icon="🌊", layout="wide")

st.markdown("""<style>
.hero{padding:26px 30px;border-radius:18px;margin-bottom:18px;color:white;
 background:linear-gradient(120deg,#0f3057 0%,#1b6ca8 45%,#00a8cc 100%)}
.hero h1{margin:0;font-size:2.3rem}
.hero p{margin:6px 0 0 0;opacity:.92;font-size:1.02rem}
.card{padding:16px 18px;border-radius:14px;background:#141d33;border-left:6px solid var(--c)}
.card .big{font-size:2rem;font-weight:800;line-height:1.1}
.card .lab{opacity:.75;font-size:.85rem}
.chip{display:inline-block;padding:3px 11px;border-radius:999px;margin:2px 6px 2px 0;
 font-size:.82rem;color:white}
</style>""", unsafe_allow_html=True)

def card(col, big, label, color):
    col.markdown(f'<div class="card" style="--c:{color}"><div class="big">{big}</div>'
                 f'<div class="lab">{label}</div></div>', unsafe_allow_html=True)

FRIENDLY = {
    "rain_1d": "rain in the last 24 hours", "rain_3d": "rain in the last 3 days",
    "rain_7d": "rain in the last week", "rain_15d": "rain in the last 15 days",
    "rain_30d": "rain in the last month", "rain_max7": "the heaviest day of the past week",
    "rain_7d_anom": "rain compared with this district's normal",
    "temperature_2m_mean": "temperature", "soil_moisture_0_to_7cm_mean": "soil wetness",
    "soil_3d": "soil wetness over 3 days", "month": "time of year",
    "dist_rate": "how often this district flooded before", "flooded_area": "historically flooded area"}

# ---------------- data ----------------
@st.cache_data
def load():
    p = pd.read_csv("preds_2016.csv.gz", parse_dates=["date"])
    h = pd.read_csv("hotspots.csv")
    keep = [c for c in ["district", "lat", "lon"] if c in h.columns]
    p = p.merge(h[keep], on="district", how="left").dropna(subset=["lat", "lon"])
    return p, h

@st.cache_resource
def get_model():
    m = joblib.load("model.joblib")
    return m["model"], m["features"], shap.TreeExplainer(m["model"])

preds, hot = load()
model, X, explainer = get_model()

SCALE = float(preds.risk.quantile(0.995))      # colour scale: green (low) to red (this value and above)
HI, MED = preds.risk.quantile(0.98), preds.risk.quantile(0.90)

def risk_color(r):
    t = np.clip(np.asarray(r) / SCALE, 0, 1)
    lo = t < 0.5
    red = np.where(lo, 46 + (241 - 46) * t * 2, 241 + (231 - 241) * (t - .5) * 2)
    grn = np.where(lo, 204 + (196 - 204) * t * 2, 196 + (76 - 196) * (t - .5) * 2)
    blu = np.where(lo, 113 + (15 - 113) * t * 2, 15 + (60 - 15) * (t - .5) * 2)
    return np.stack([red, grn, blu], axis=1).astype(int).tolist()

daily = preds.groupby("date").agg(floods=("flood_next_3d", "sum"),
                                  alerts=("risk", lambda s: int((s >= HI).sum())))
peak_flood, peak_alert = daily.floods.idxmax().date(), daily.alerts.idxmax().date()
dmin, dmax = preds.date.min().date(), preds.date.max().date()

# ---------------- header ----------------
st.markdown("""<div class="hero"><h1>🌊 India Flood Intelligence</h1>
<p>Which districts are most likely to see a flood in the next 3 days? Pick a day in 2016 and see
what the model saw, what really happened, and why it scored each district the way it did.</p></div>""",
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🗺️ Risk map", "🔥 Flood hotspots", "📊 How good is it?"])

# ================= TAB 1 =================
with tab1:
    st.session_state.setdefault("day", pd.Timestamp("2016-08-01").date())
    b1, b2, b3 = st.columns([1, 1, 4])
    if b1.button("🌊 Biggest flood day"):
        st.session_state["day"] = peak_flood
    if b2.button("⚠️ Most alerts day"):
        st.session_state["day"] = peak_alert
    day = b3.slider("Date", min_value=dmin, max_value=dmax, key="day", format="DD MMM YYYY")

    d = preds[preds.date == pd.Timestamp(day)].copy()
    n_high = int((d.risk >= HI).sum())
    n_flood = int(d.flood_next_3d.sum())
    hits = int(((d.risk >= HI) & (d.flood_next_3d == 1)).sum())

    c1, c2, c3, c4 = st.columns(4)
    card(c1, n_high, "districts on high alert", "#e74c3c")
    card(c2, n_flood, "floods actually recorded (next 3 days)", "#00e5ff")
    card(c3, f"{hits}", "high-alert districts that did flood", "#f1c40f")
    card(c4, int(d.district.nunique()), "districts scored", "#2ecc71")
    st.write("")

    show_real = st.checkbox("Show where floods were actually recorded (cyan rings)", value=True)
    d["color"] = risk_color(d.risk)
    d["radius"] = 12000 + 55000 * np.clip(d.risk / SCALE, 0, 1)
    d["ring_r"] = d["radius"] + 8000
    d["score"] = d.risk.round(2)
    d["level"] = np.where(d.risk >= HI, "HIGH", np.where(d.risk >= MED, "Medium", "Low"))
    d["real"] = np.where(d.flood_next_3d == 1, "Flood recorded", "No flood recorded")

    layers = [pdk.Layer("ScatterplotLayer", data=d, get_position="[lon, lat]", get_radius="radius",
                        get_fill_color="color", opacity=0.6, pickable=True, stroked=False)]
    if show_real:
        layers.append(pdk.Layer("ScatterplotLayer", data=d[d.flood_next_3d == 1],
                                get_position="[lon, lat]", get_radius="ring_r", filled=False,
                                stroked=True, get_line_color=[0, 229, 255], line_width_min_pixels=3))
    st.pydeck_chart(pdk.Deck(
        layers=layers, map_style="dark",
        initial_view_state=pdk.ViewState(latitude=22.5, longitude=80, zoom=3.7),
        tooltip={"html": "<b>{district}</b> ({state})<br/>Risk: {level} · score {score}<br/>{real}",
                 "style": {"backgroundColor": "#141d33", "color": "white"}}))
    st.markdown('<span class="chip" style="background:#2ecc71">low risk</span>'
                '<span class="chip" style="background:#f1c40f;color:black">medium</span>'
                '<span class="chip" style="background:#e74c3c">high</span>'
                '<span class="chip" style="background:#00a8cc">ring = flood really recorded</span>',
                unsafe_allow_html=True)

    left, right = st.columns([2, 3])
    with left:
        st.markdown("#### Top 15 districts today")
        top = d.sort_values("risk", ascending=False).head(15)
        st.dataframe(top[["district", "state", "risk", "real"]].rename(
            columns={"risk": "risk score", "real": "what happened"}), hide_index=True,
            column_config={"risk score": st.column_config.ProgressColumn(
                "risk score", min_value=0.0, max_value=float(SCALE), format="%.2f")})
    with right:
        st.markdown("#### The year at a glance")
        scope = st.selectbox("Region", ["All India"] + sorted(preds.state.dropna().unique()))
        pp = preds if scope == "All India" else preds[preds.state == scope]
        dd = pp.groupby("date").agg(floods=("flood_next_3d", "sum"),
                                    alerts=("risk", lambda s: int((s >= HI).sum()))).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Bar(x=dd.date, y=dd.floods, name="floods recorded", marker_color="#00e5ff"))
        fig.add_trace(go.Scatter(x=dd.date, y=dd.alerts, name="high alerts", fill="tozeroy",
                                 line=dict(color="#ff4b6e")))
        fig.add_shape(type="line", x0=pd.Timestamp(day), x1=pd.Timestamp(day), y0=0, y1=1,
                      yref="paper", line=dict(color="white", dash="dash"))
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0),
                          legend=dict(orientation="h", y=1.15), template="plotly_dark")
        st.plotly_chart(fig)

    st.markdown("#### 🧠 Why this score?")
    pick = st.selectbox("Pick a district", top["district"])
    row = d[d.district == pick].iloc[[0]]
    sv = explainer.shap_values(row[X])
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    contrib = pd.Series(sv[0], index=X)
    up = contrib.sort_values(ascending=False).head(3)
    down = contrib.sort_values().head(2)
    up_txt = ", ".join(FRIENDLY.get(k, k) for k, v in up.items() if v > 0) or "nothing stands out"
    down_txt = ", ".join(FRIENDLY.get(k, k) for k, v in down.items() if v < 0) or "nothing stands out"
    st.info(f"**{pick.title()}** is rated **{row.level.iloc[0]}**. "
            f"Pushing the score up: {up_txt}. Holding it down: {down_txt}.")
    cs = contrib.sort_values().tail(8).reset_index()
    cs.columns = ["feature", "effect"]
    cs["feature"] = cs.feature.map(lambda k: FRIENDLY.get(k, k))
    cs["direction"] = np.where(cs.effect > 0, "raises risk", "lowers risk")
    fig2 = px.bar(cs, x="effect", y="feature", orientation="h", color="direction",
                  color_discrete_map={"raises risk": "#ff4b6e", "lowers risk": "#3498db"},
                  template="plotly_dark")
    fig2.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_title=None)
    st.plotly_chart(fig2)
    st.caption("These are feature contributions to the model's prediction (SHAP), not causes of flooding.")

# ================= TAB 2 =================
with tab2:
    st.markdown("Districts grouped by how often floods were **recorded**, how much it rains and how wet the soil is "
                "(2013-2016). These describe the past, not a forecast.")
    prof = hot.groupby("kmeans").agg(fd=("flood_days_per_year", "mean"), rain=("mean_rain_7d", "mean"))
    def name_cluster(fd, rain):
        if fd >= 5: return "Core flood hotspots"
        if fd >= 1.5: return "Recurring floods"
        if rain >= 40: return "Very wet, few records"
        if rain < 15: return "Dry, occasional floods"
        return "Low flood record"
    names = {k: name_cluster(r.fd, r.rain) for k, r in prof.iterrows()}
    COL = {"Core flood hotspots": "#e74c3c", "Recurring floods": "#f39c12",
           "Very wet, few records": "#9b59b6", "Dry, occasional floods": "#1abc9c",
           "Low flood record": "#5d6d7e"}
    h2 = hot.dropna(subset=["lat", "lon"]).copy()
    h2["group"] = h2.kmeans.map(names)
    h2["color"] = h2.group.map(lambda g: [int(COL[g][i:i + 2], 16) for i in (1, 3, 5)])
    h2["radius"] = 14000 + 4000 * h2.flood_days_per_year.clip(upper=10)
    h2["fd"] = h2.flood_days_per_year.round(1)
    st.pydeck_chart(pdk.Deck(
        layers=[pdk.Layer("ScatterplotLayer", data=h2, get_position="[lon, lat]", get_radius="radius",
                          get_fill_color="color", opacity=0.7, pickable=True, stroked=False)],
        map_style="dark", initial_view_state=pdk.ViewState(latitude=22.5, longitude=80, zoom=3.7),
        tooltip={"html": "<b>{district}</b> ({state})<br/>{group}<br/>{fd} recorded flood days / year",
                 "style": {"backgroundColor": "#141d33", "color": "white"}}))
    st.markdown("".join(f'<span class="chip" style="background:{c}">{n}</span>' for n, c in COL.items()),
                unsafe_allow_html=True)
    summary = h2.groupby("group").agg(districts=("district", "size"), flood_days_per_year=("fd", "mean"),
                                      typical_7day_rain_mm=("mean_rain_7d", "mean")).round(1)
    st.dataframe(summary.sort_values("flood_days_per_year", ascending=False))
    st.caption("Districts with no recorded floods may simply be under-reported in IMD's records.")

# ================= TAB 3 =================
with tab3:
    st.markdown("Test on **2016**, which the model never saw in training. Numbers are from our test run; "
                "update them if you retrain.")
    c1, c2, c3 = st.columns(3)
    card(c1, "7×", "better than random guessing (PR-AUC 0.041 vs 0.006)", "#2ecc71")
    card(c2, "268 of 1,477", "flood days caught", "#f1c40f")
    card(c3, "~1 in 12", "alerts turned out to be real floods", "#e74c3c")
    st.write("")
    L, R = st.columns(2)
    PR = pd.DataFrame({"method": ["Random guess", "District history only", "3-day rain rule", "This model"],
                       "pr_auc": [0.0057, 0.0163, 0.0226, 0.0405]})
    f1 = px.bar(PR, x="pr_auc", y="method", orientation="h", color="method", template="plotly_dark",
                color_discrete_sequence=["#5d6d7e", "#3498db", "#f39c12", "#2ecc71"],
                title="Ranking quality (PR-AUC, higher is better)")
    f1.update_layout(showlegend=False, height=320, yaxis_title=None)
    L.plotly_chart(f1)
    STATE = {"Kerala": (87, .71), "Assam": (216, .49), "Himachal Pradesh": (132, .27),
             "Maharashtra": (102, .25), "Karnataka": (78, .21), "Andhra Pradesh": (18, .17),
             "Jammu & Kashmir": (34, .06), "Bihar": (217, .04), "Uttar Pradesh": (216, .04),
             "Telangana": (46, .04), "Madhya Pradesh": (46, .02), "Gujarat": (66, 0),
             "Jharkhand": (63, 0), "Rajasthan": (39, 0), "Chhattisgarh": (27, 0),
             "Uttarakhand": (30, 0), "West Bengal": (24, 0)}
    S = pd.DataFrame([(k, v[0], v[1]) for k, v in STATE.items()],
                     columns=["state", "flood_days", "share_caught"]).sort_values("share_caught")
    f2 = px.bar(S, x="share_caught", y="state", orientation="h", color="share_caught",
                color_continuous_scale="RdYlGn", range_color=[0, .7], hover_data=["flood_days"],
                template="plotly_dark", title="Share of flood days caught, by state")
    f2.update_layout(height=520, coloraxis_showscale=False, yaxis_title=None)
    R.plotly_chart(f2)
    st.markdown("""
**Where it works:** rain-driven and flash floods (Kerala, Assam, Himachal Pradesh, Maharashtra).  
**Where it fails:** Bihar and Uttar Pradesh. Their floods are likely river-driven, which rainfall at the district centre cannot show.  
**Limits:** only 4 years of district-level flood labels; IMD records are uneven; no river or terrain data yet.
""")
    st.markdown("#### Which algorithm works best?")
    mc = pd.read_csv("model_comparison.csv")
    mc = mc.rename(columns={"model": "Model", "PR-AUC": "PR-AUC", "flood days caught": "Flood days caught",
                            "false alarms": "False alarms", "precision": "Alerts that were real"})
    f3 = px.bar(mc, x="PR-AUC", y="Model", orientation="h", color="Model", template="plotly_dark",
                color_discrete_sequence=["#3498db", "#2ecc71", "#f39c12", "#9b59b6"],
                title="Same features, four algorithms (2016 test year)")
    f3.update_layout(showlegend=False, height=300, yaxis_title=None)
    f3.add_vline(x=0.0226, line_dash="dash", line_color="#e74c3c",
                 annotation_text="3-day rain rule", annotation_position="top")
    st.plotly_chart(f3)
    st.dataframe(mc[["Model", "PR-AUC", "Flood days caught", "False alarms", "Alerts that were real"]],
                 hide_index=True)
    st.caption("Gradient boosting scored marginally higher, but the gaps are small and rest on one test year. "
               "Random Forest is used in this app because its predictions can be explained with SHAP. "
               "The SVM trained on a sample of quiet days and raises many more false alarms.")
    