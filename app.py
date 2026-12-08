import json
import warnings
from datetime import datetime
from io import BytesIO

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# The model was saved with an older scikit-learn; predictions are unaffected,
# so keep the version warning out of the logs.
warnings.filterwarnings("ignore", message=".*Trying to unpickle estimator.*")

st.set_page_config(
    page_title="Poverty Prediction & Audit System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =====================================================
# Design constants (one palette used by every chart)
# =====================================================
PRIMARY = "#1e3a8a"
ACCENT = "#2563eb"
RISK_COLORS = {"High Risk": "#dc2626", "Medium Risk": "#f59e0b", "Low Risk": "#16a34a"}
RISK_ORDER = ["High Risk", "Medium Risk", "Low Risk"]
HIGH_RISK_CUTOFF = 60   # score < 60  -> High Risk
MEDIUM_RISK_CUTOFF = 72  # score < 72  -> Medium Risk
RED_FLAG_THRESHOLD = 5   # |actual - predicted| > 5 -> red flag

# Comparison run from the project notebook: AdaBoost with DEFAULT settings,
# 80:20 split (6 held-out states). Reported values, not recomputed here.
COMPARISON_RUN_METRICS = {"R²": 0.9042, "MAE": 1.14, "RMSE": 1.45}

FRIENDLY = {
    "Literacy_Rate": "Literacy Rate (%)",
    "Avg_MPCE": "Avg. Monthly Per-Capita Expenditure (₹)",
    "Unemployment_Rate": "Unemployment Rate (%)",
    "IMR_Health": "Infant Mortality Rate (per 1,000 births)",
    "Secondary_Dropout": "Secondary School Dropout (%)",
    "Sanitation_Access": "Sanitation Access (%)",
    "Nutrition_Stunting": "Child Stunting (%)",
    "Bank_Account_Access": "Bank Account Access (%)",
    "SDG_Target_Score": "SDG Score",
}
SHORT = {
    "Literacy_Rate": "Literacy",
    "Avg_MPCE": "Expenditure (MPCE)",
    "Unemployment_Rate": "Unemployment",
    "IMR_Health": "Infant Mortality",
    "Secondary_Dropout": "School Dropout",
    "Sanitation_Access": "Sanitation",
    "Nutrition_Stunting": "Child Stunting",
    "Bank_Account_Access": "Bank Access",
}
# True = a higher value is better for the state
HIGHER_IS_BETTER = {
    "Literacy_Rate": True,
    "Avg_MPCE": True,
    "Unemployment_Rate": False,
    "IMR_Health": False,
    "Secondary_Dropout": False,
    "Sanitation_Access": True,
    "Nutrition_Stunting": False,
    "Bank_Account_Access": True,
}
# Simulator slider ranges: (min, max, step)
SLIDER_RANGES = {
    "Literacy_Rate": (40.0, 100.0, 0.1),
    "Avg_MPCE": (2000.0, 15000.0, 0.5),
    "Unemployment_Rate": (0.0, 15.0, 0.1),
    "IMR_Health": (0.0, 60.0, 0.5),
    "Secondary_Dropout": (0.0, 40.0, 0.1),
    "Sanitation_Access": (20.0, 100.0, 0.1),
    "Nutrition_Stunting": (10.0, 60.0, 0.1),
    "Bank_Account_Access": (40.0, 100.0, 0.1),
}
# Dataset names that differ from the names in india_states.geojson
GEO_NAME_FIX = {
    "Jammu & Kashmir": "Jammu and Kashmir",
    "Odisha": "Orissa",
    "Uttarakhand": "Uttaranchal",
}


def label(col):
    return FRIENDLY.get(col, col.replace("_", " "))


def fmt(col, value):
    if col == "Avg_MPCE":
        return f"₹{value:,.0f}"
    return f"{value:.1f}"


# =====================================================
# Styling
# =====================================================
st.markdown(
    """
<style>
@keyframes fadeUp {
    from { opacity: 0; transform: translateY(10px); }
    to   { opacity: 1; transform: translateY(0); }
}
.block-container { padding-top: 2rem; }

/* Hero banner */
.hero {
    background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
    border-radius: 18px;
    padding: 28px 34px;
    color: white;
    margin-bottom: 18px;
    box-shadow: 0 10px 30px rgba(30,58,138,0.25);
    animation: fadeUp 0.6s ease-out;
}
.hero h1 { color: white !important; font-size: 2.1rem; margin: 0 0 4px 0; padding: 0; }
.hero p  { color: #dbeafe; margin: 0; font-size: 1.02rem; }
.hero .tagline { font-weight: 600; letter-spacing: 0.5px; color: #93c5fd; margin-bottom: 8px; }

/* Metric cards */
div[data-testid="stMetric"] {
    background: white;
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 4px 14px rgba(15,23,42,0.07);
    border-left: 6px solid #2563eb;
    animation: fadeUp 0.5s ease-out;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
div[data-testid="stMetric"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 22px rgba(15,23,42,0.12);
}
[data-testid="stMetricValue"] { font-size: 30px; font-weight: 700; color: #1e3a8a; }
[data-testid="stMetricLabel"] { color: #475569; font-weight: 600; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 2px solid #e2e8f0; }
.stTabs [data-baseweb="tab"] {
    background: #f1f5f9;
    border-radius: 10px 10px 0 0;
    padding: 10px 18px;
}
.stTabs [data-baseweb="tab"] p { font-size: 1.05rem !important; font-weight: 600 !important; }
.stTabs [aria-selected="true"] { background: #1e3a8a !important; color: white !important; }
.stTabs [aria-selected="true"] p { color: white !important; }
.stTabs [data-baseweb="tab-panel"] { animation: fadeUp 0.4s ease-out; padding-top: 12px; }

/* Badges */
.badge {
    display: inline-block; padding: 4px 12px; border-radius: 999px;
    font-weight: 700; font-size: 0.85rem; margin: 2px 4px 2px 0;
}
.badge-high { background: #fee2e2; color: #b91c1c; }
.badge-medium { background: #fef3c7; color: #b45309; }
.badge-low { background: #dcfce7; color: #15803d; }
.badge-flag { background: #dc2626; color: white; }
.badge-ok { background: #e0e7ff; color: #3730a3; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e3a8a 100%);
}
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] li, section[data-testid="stSidebar"] strong {
    color: white !important;
}
.side-card {
    background: rgba(255,255,255,0.10); border: 1px solid rgba(255,255,255,0.18);
    border-radius: 12px; padding: 12px 14px; margin-top: 10px; color: white;
}
.side-card .big { font-size: 1.6rem; font-weight: 800; color: white; }
.side-card .muted { color: #bfdbfe; font-size: 0.85rem; }
div[data-baseweb="select"] * { color: black !important; }
section[data-testid="stSidebar"] .stDownloadButton button {
    background: #f59e0b; border: none; font-weight: 700;
}
section[data-testid="stSidebar"] .stDownloadButton button p { color: #0f172a !important; }

/* Section card */
.note {
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px;
    padding: 12px 16px; color: #334155; font-size: 0.93rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# =====================================================
# Load files
# =====================================================
@st.cache_data
def load_data():
    return pd.read_csv("final_master_dataset_10_attributes.csv")


@st.cache_data
def load_feature_importance():
    return pd.read_csv("feature_importance_summary.csv")


@st.cache_resource
def load_model():
    return joblib.load("adaboost_model.pkl")


@st.cache_data
def load_geojson(max_points_per_ring=250, min_ring_points=40):
    """Load india_states.geojson and thin it out so the map draws quickly."""
    with open("india_states.geojson", "r", encoding="utf-8") as f:
        geo = json.load(f)

    def thin(ring):
        step = max(1, len(ring) // max_points_per_ring)
        pts = [[round(x, 3), round(y, 3)] for x, y in ring[::step]]
        if pts[0] != pts[-1]:
            pts.append(pts[0])
        return pts

    for feat in geo["features"]:
        g = feat["geometry"]
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        largest = max(polys, key=lambda p: len(p[0]))
        kept = [p for p in polys if len(p[0]) >= min_ring_points] or [largest]
        g["type"] = "MultiPolygon"
        g["coordinates"] = [[thin(r) for r in p if len(r) >= 4] for p in kept]
    return geo


df = load_data()
importance_df = load_feature_importance()
model = load_model()
india_geojson = load_geojson()

# -----------------------------
# Detect target column
# -----------------------------
possible_target_cols = [
    "SDG_Target_Score", "SDG_score", "SDG Score", "Target_Score",
    "score", "Score", "Poverty Index (SDG)",
]
target_col = next((c for c in possible_target_cols if c in df.columns), None)
if target_col is None:
    st.error(f"Target score column not found. Available columns are: {list(df.columns)}")
    st.stop()
if "State" not in df.columns:
    st.error(f"'State' column not found. Available columns are: {list(df.columns)}")
    st.stop()

FEATURES = [c for c in df.columns if c not in ("State", target_col)]

# Feature importance sorted with the strongest driver FIRST
importance_df = importance_df.sort_values("Importance", ascending=False).reset_index(drop=True)


def assign_risk_level(score):
    if score < HIGH_RISK_CUTOFF:
        return "High Risk"
    if score < MEDIUM_RISK_CUTOFF:
        return "Medium Risk"
    return "Low Risk"


def risk_badge(risk):
    cls = {"High Risk": "badge-high", "Medium Risk": "badge-medium", "Low Risk": "badge-low"}[risk]
    return f"<span class='badge {cls}'>{risk}</span>"


def flag_badge(is_flag):
    if is_flag:
        return "<span class='badge badge-flag'>🚩 Red flag</span>"
    return "<span class='badge badge-ok'>✓ No anomaly</span>"


# -----------------------------
# Full-dataset predictions (used across tabs)
# -----------------------------
df_plot = df.copy()
df_plot["Predicted_Score"] = model.predict(df[FEATURES])
df_plot["Residual"] = df_plot[target_col] - df_plot["Predicted_Score"]
df_plot["Absolute_Residual"] = df_plot["Residual"].abs()
df_plot["Red_Flag"] = np.where(df_plot["Absolute_Residual"] > RED_FLAG_THRESHOLD, "Yes", "No")
df_plot["Risk_Level"] = df_plot[target_col].apply(assign_risk_level)
df_plot["Rank"] = df_plot[target_col].rank(ascending=False, method="min").astype(int)
df_plot["Geo_Name"] = df_plot["State"].replace(GEO_NAME_FIX)

r2 = r2_score(df_plot[target_col], df_plot["Predicted_Score"])
mae = mean_absolute_error(df_plot[target_col], df_plot["Predicted_Score"])
rmse = np.sqrt(mean_squared_error(df_plot[target_col], df_plot["Predicted_Score"]))
national_avg = df[FEATURES].mean()

# Deployed (saved) model on the same 80:20 split used in the notebook (random_state=42 -> 6 test states)
_, X_test, _, y_test = train_test_split(df[FEATURES], df[target_col], test_size=0.2, random_state=42)
_pred_test = model.predict(X_test)
test_r2 = r2_score(y_test, _pred_test)
test_mae = mean_absolute_error(y_test, _pred_test)
test_rmse = np.sqrt(mean_squared_error(y_test, _pred_test))
test_states = ", ".join(sorted(df.loc[X_test.index, "State"]))

# =====================================================
# Sidebar
# =====================================================
st.sidebar.title("📍 Dashboard Controls")
selected_state = st.sidebar.selectbox("Select an Indian State", sorted(df["State"].unique()))

state_row = df_plot[df_plot["State"] == selected_state].iloc[0]
state_data = df[df["State"] == selected_state].copy()
X_state = state_data[FEATURES]
predicted = float(model.predict(X_state)[0])
actual = float(state_row[target_col])
residual = actual - predicted
absolute_residual = abs(residual)
risk_level = assign_risk_level(actual)
is_red_flag = absolute_residual > RED_FLAG_THRESHOLD
red_flag = "Yes" if is_red_flag else "No"
national_rank = int(state_row["Rank"])
total_states = len(df)

st.sidebar.markdown(
    f"""
<div class="side-card">
  <div class="muted">Selected state</div>
  <div class="big">{selected_state}</div>
  <div style="margin-top:6px">{risk_badge(risk_level)}{flag_badge(is_red_flag)}</div>
  <div class="muted" style="margin-top:8px">Actual SDG score <b style="color:white">{actual:.0f}</b> ·
  Rank <b style="color:white">#{national_rank}</b> of {total_states}</div>
</div>
""",
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    f"""
---
**How to read this dashboard**

- Higher SDG score = **less** multidimensional poverty
- 🔴 High risk: score below {HIGH_RISK_CUTOFF}
- 🟠 Medium risk: {HIGH_RISK_CUTOFF} to {MEDIUM_RISK_CUTOFF - 1}
- 🟢 Low risk: {MEDIUM_RISK_CUTOFF} and above
- 🚩 Red flag: actual and predicted score differ by more than {RED_FLAG_THRESHOLD} points
"""
)

# =====================================================
# Header
# =====================================================
st.markdown(
    """
<div class="hero">
  <div class="tagline">PREDICT • ANALYZE • SIMULATE • VISUALIZE</div>
  <h1>Multidimensional Poverty Prediction &amp; Audit System</h1>
  <p>Machine-learning (AdaBoost) prediction of SDG poverty scores for 30 selected Indian States and UTs from 8 socio-economic
  indicators, with risk classification, anomaly audit and what-if policy simulation.</p>
</div>
""",
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("States analysed", total_states)
k2.metric("High-risk states", int((df_plot["Risk_Level"] == "High Risk").sum()))
k3.metric("Red-flagged states", int((df_plot["Red_Flag"] == "Yes").sum()))
k4.metric("Deployed model R² (all 30 states)", f"{r2:.3f}")

tab_overview, tab_state, tab_sim, tab_model = st.tabs(
    ["🗺️ National Overview", "📍 State Analysis", "🧪 Policy Simulator", "🤖 Model Insights"]
)

# =====================================================
# TAB 1: National overview
# =====================================================
with tab_overview:
    st.subheader("SDG Poverty Score Across India")
    map_mode = st.radio(
        "Colour the map by",
        ["SDG score", "Risk level", "Prediction gap (audit)"],
        horizontal=True,
    )

    all_geo_names = [f["properties"]["NAME_1"] for f in india_geojson["features"]]
    hover = (
        "<b>%{customdata[0]}</b><br>SDG score: %{customdata[1]:.0f}"
        "<br>Predicted: %{customdata[2]:.2f}<br>Gap: %{customdata[3]:+.2f}"
        "<br>%{customdata[4]} · Rank #%{customdata[5]}<extra></extra>"
    )
    custom = df_plot[["State", target_col, "Predicted_Score", "Residual", "Risk_Level", "Rank"]].values

    fig_map = go.Figure()
    # Grey base layer: regions without data (UTs etc.)
    fig_map.add_trace(go.Choropleth(
        geojson=india_geojson, featureidkey="properties.NAME_1",
        locations=all_geo_names, z=[0] * len(all_geo_names),
        colorscale=[[0, "#e5e7eb"], [1, "#e5e7eb"]], showscale=False,
        marker_line_color="white", marker_line_width=0.5, hoverinfo="skip",
    ))
    if map_mode == "SDG score":
        fig_map.add_trace(go.Choropleth(
            geojson=india_geojson, featureidkey="properties.NAME_1",
            locations=df_plot["Geo_Name"], z=df_plot[target_col],
            zmin=55, zmax=80, colorscale="RdYlGn",
            colorbar=dict(title="SDG score", thickness=14, len=0.7),
            marker_line_color="white", marker_line_width=0.6,
            customdata=custom, hovertemplate=hover,
        ))
    elif map_mode == "Risk level":
        for i, risk in enumerate(RISK_ORDER):
            sub = df_plot[df_plot["Risk_Level"] == risk]
            if sub.empty:
                continue
            c = RISK_COLORS[risk]
            fig_map.add_trace(go.Choropleth(
                geojson=india_geojson, featureidkey="properties.NAME_1",
                locations=sub["Geo_Name"], z=[i] * len(sub),
                colorscale=[[0, c], [1, c]], showscale=False, name=risk, showlegend=True,
                marker_line_color="white", marker_line_width=0.6,
                customdata=sub[["State", target_col, "Predicted_Score", "Residual", "Risk_Level", "Rank"]].values,
                hovertemplate=hover,
            ))
    else:
        fig_map.add_trace(go.Choropleth(
            geojson=india_geojson, featureidkey="properties.NAME_1",
            locations=df_plot["Geo_Name"], z=df_plot["Residual"],
            zmin=-12, zmax=12, colorscale="RdBu", zmid=0,
            colorbar=dict(title="Actual − Predicted", thickness=14, len=0.7),
            marker_line_color="white", marker_line_width=0.6,
            customdata=custom, hovertemplate=hover,
        ))
    # Outline the selected state
    fig_map.add_trace(go.Choropleth(
        geojson=india_geojson, featureidkey="properties.NAME_1",
        locations=[state_row["Geo_Name"]], z=[1],
        colorscale=[[0, "rgba(0,0,0,0)"], [1, "rgba(0,0,0,0)"]], showscale=False,
        marker_line_color="#0f172a", marker_line_width=3, hoverinfo="skip",
    ))
    fig_map.update_geos(
        visible=False, bgcolor="rgba(0,0,0,0)", projection_type="mercator",
        lonaxis_range=[67.5, 98.0], lataxis_range=[6.0, 37.5],
    )
    fig_map.update_layout(
        height=620, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.02, x=0.5, xanchor="center", title=None),
    )

    map_col, side_col = st.columns([3, 2])
    with map_col:
        st.plotly_chart(fig_map, width="stretch", config={"displayModeBar": False})
        st.caption(
            f"Hover over a state for details. **{selected_state}** is outlined. "
            "Grey regions are not part of the 30-state dataset."
        )
    with side_col:
        c1, c2 = st.columns(2)
        c1.metric("Total States / UTs", total_states)
        c2.metric("National avg. score", f"{df_plot[target_col].mean():.1f}")
        c3, c4, c5 = st.columns(3)
        c3.metric("🔴 High", int((df_plot["Risk_Level"] == "High Risk").sum()))
        c4.metric("🟠 Medium", int((df_plot["Risk_Level"] == "Medium Risk").sum()))
        c5.metric("🟢 Low", int((df_plot["Risk_Level"] == "Low Risk").sum()))

        risk_counts = (
            df_plot["Risk_Level"].value_counts().reindex(RISK_ORDER, fill_value=0)
            .rename_axis("Risk Level").reset_index(name="States")
        )
        fig_risk = px.bar(
            risk_counts, x="States", y="Risk Level", orientation="h", color="Risk Level",
            text="States", color_discrete_map=RISK_COLORS,
        )
        fig_risk.update_traces(textposition="outside", cliponaxis=False)
        fig_risk.update_layout(
            title="Risk distribution across states", height=260, showlegend=False,
            plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=30, t=40, b=10),
            yaxis=dict(categoryorder="array", categoryarray=RISK_ORDER[::-1], title=None),
            xaxis=dict(showgrid=False, title=None),
        )
        st.plotly_chart(fig_risk, width="stretch", config={"displayModeBar": False})

    st.markdown("---")
    st.subheader("State Performance Ranking")
    best_col, worst_col = st.columns(2)

    def ranking_chart(data, title):
        fig = px.bar(
            data, x=target_col, y="State", orientation="h", color="Risk_Level",
            color_discrete_map=RISK_COLORS, text=target_col,
            labels={target_col: "SDG score", "Risk_Level": "Risk"},
        )
        fig.update_traces(texttemplate="%{text:.0f}", textposition="outside", cliponaxis=False)
        fig.update_layout(
            title=title, height=430, plot_bgcolor="white", paper_bgcolor="white",
            yaxis=dict(categoryorder="array", categoryarray=list(data["State"])[::-1], title=None),
            xaxis=dict(range=[0, 90], showgrid=False),
            legend=dict(orientation="h", y=-0.15, title=None), margin=dict(l=10, r=20, t=50, b=10),
        )
        return fig

    with best_col:
        best = df_plot.sort_values(target_col, ascending=False).head(10)
        st.plotly_chart(ranking_chart(best, "🟢 Top 10 best-performing states"), width="stretch")
    with worst_col:
        worst = df_plot.sort_values(target_col, ascending=True).head(10)
        st.plotly_chart(ranking_chart(worst, "🔴 10 most at-risk states"), width="stretch")

    st.subheader("Top High-Risk States")
    high_risk_states = df_plot[df_plot["Risk_Level"] == "High Risk"].sort_values(target_col)
    if high_risk_states.empty:
        st.info("No states are currently classified as High Risk.")
    else:
        st.dataframe(
            high_risk_states[["State", target_col, "Predicted_Score", "Red_Flag"]].head(5).rename(
                columns={target_col: "Actual SDG score", "Predicted_Score": "Predicted score", "Red_Flag": "Red flag"}
            ),
            width="stretch", hide_index=True,
            column_config={"Predicted score": st.column_config.NumberColumn(format="%.2f")},
        )

# =====================================================
# TAB 2: State analysis
# =====================================================
recommendations = []
row = state_data.iloc[0]
if row["Bank_Account_Access"] < 80:
    recommendations.append("Improve financial inclusion through bank account access and digital payment adoption.")
if row["Nutrition_Stunting"] > 30:
    recommendations.append("Strengthen nutrition and child welfare programs to reduce stunting.")
if row["Sanitation_Access"] < 85:
    recommendations.append("Increase investment in sanitation infrastructure and rural hygiene programs.")
if row["Secondary_Dropout"] > 15:
    recommendations.append("Reduce school dropout rates through targeted education retention programs.")
if row["IMR_Health"] > 25:
    recommendations.append("Improve maternal and child healthcare services to reduce infant mortality.")
if row["Unemployment_Rate"] > 6:
    recommendations.append("Promote employment generation schemes and local skill development initiatives.")
if row["Literacy_Rate"] < 75:
    recommendations.append("Expand literacy and adult education initiatives in vulnerable regions.")
if row["Avg_MPCE"] < 6000:
    recommendations.append("Support income growth through livelihood enhancement and welfare support schemes.")

with tab_state:
    st.markdown(
        f"### {selected_state} &nbsp; {risk_badge(risk_level)} {flag_badge(is_red_flag)}",
        unsafe_allow_html=True,
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Predicted Score", f"{predicted:.2f}")
    m2.metric("Actual Score", f"{actual:.2f}", delta=f"{residual:+.2f} vs predicted", delta_color="off")
    m3.metric("National Rank", f"#{national_rank} / {total_states}")
    m4.metric("Prediction Gap", f"{absolute_residual:.2f}",
              delta="Red flag" if is_red_flag else "Within threshold",
              delta_color="inverse" if is_red_flag else "normal")

    g_col, info_col = st.columns([1, 1])
    with g_col:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=predicted,
            number={"valueformat": ".1f", "font": {"size": 46, "color": PRIMARY}},
            domain={"x": [0, 1], "y": [0, 0.9]},
            title={"text": "Predicted SDG score (0–100)<br><span style='font-size:12px;color:#64748b'>"
                           "black line = actual score</span>", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickvals": [0, 20, 40, HIGH_RISK_CUTOFF, MEDIUM_RISK_CUTOFF, 100]},
                "bar": {"color": PRIMARY, "thickness": 0.3},
                "steps": [
                    {"range": [0, HIGH_RISK_CUTOFF], "color": "#fecaca"},
                    {"range": [HIGH_RISK_CUTOFF, MEDIUM_RISK_CUTOFF], "color": "#fde68a"},
                    {"range": [MEDIUM_RISK_CUTOFF, 100], "color": "#bbf7d0"},
                ],
                "threshold": {"line": {"color": "#0f172a", "width": 4}, "thickness": 0.9, "value": actual},
            },
        ))
        gauge.update_layout(height=320, margin=dict(l=30, r=30, t=70, b=10), paper_bgcolor="white")
        st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})
        st.caption(f"Bands: red < {HIGH_RISK_CUTOFF} (High risk) · amber {HIGH_RISK_CUTOFF}–{MEDIUM_RISK_CUTOFF} "
                   f"(Medium) · green ≥ {MEDIUM_RISK_CUTOFF} (Low)")
    with info_col:
        if is_red_flag:
            st.error(
                f"🚩 **Anomaly detected for {selected_state}.** Actual score ({actual:.0f}) differs from the "
                f"model's prediction ({predicted:.2f}) by **{absolute_residual:.2f}** points, above the "
                f"threshold of {RED_FLAG_THRESHOLD}. The indicators suggest a better outcome than recorded, "
                "so this state is flagged for policy audit."
            )
        else:
            st.success(
                f"✅ No major anomaly for {selected_state}. Prediction gap is {absolute_residual:.2f} "
                f"(threshold {RED_FLAG_THRESHOLD})."
            )
        st.info(f"🏅 National ranking: **#{national_rank}** of **{total_states}** states by actual SDG score.")

        st.markdown("**Key poverty drivers for this state** (top 3 model features)")
        drivers = importance_df.head(3).copy()
        for _, d in drivers.iterrows():
            f = d["Feature"]
            val, avg = row[f], national_avg[f]
            better = (val >= avg) if HIGHER_IS_BETTER[f] else (val <= avg)
            icon = "✅" if better else "⚠️"
            st.markdown(
                f"{icon} **{label(f)}**: {fmt(f, val)} (national avg {fmt(f, avg)}) · "
                f"importance {d['Importance']:.3f}"
            )

    st.markdown("---")
    st.subheader("Socio-Economic Indicators vs National Average")
    ind = pd.DataFrame({
        "Indicator": [label(f) for f in FEATURES],
        "State value": [row[f] for f in FEATURES],
        "National average": [national_avg[f] for f in FEATURES],
        "Status": [
            "✅ Better than average"
            if ((row[f] >= national_avg[f]) if HIGHER_IS_BETTER[f] else (row[f] <= national_avg[f]))
            else "⚠️ Worse than average"
            for f in FEATURES
        ],
    })
    st.dataframe(
        ind, width="stretch", hide_index=True,
        column_config={
            "State value": st.column_config.NumberColumn(format="%.1f"),
            "National average": st.column_config.NumberColumn(format="%.1f"),
        },
    )

    st.subheader("Policy Recommendations & Insights")
    if recommendations:
        for rec in recommendations:
            st.success(rec)
    else:
        st.success("No major policy intervention is suggested based on the current indicator thresholds.")
    st.caption("Recommendations are rule-based, triggered when an indicator crosses a policy threshold "
               "(e.g. bank access < 80%, sanitation < 85%, dropout > 15%, IMR > 25).")

# =====================================================
# TAB 3: Policy simulator
# =====================================================
def slider_key(feat):
    return f"sim_{selected_state}_{feat}"


with tab_sim:
    st.subheader(f"Policy Simulation Engine: {selected_state}")
    st.markdown(
        "<div class='note'>Move the sliders to simulate a policy intervention. Sliders start at the "
        "state's <b>real</b> values, so the prediction only changes when you change an indicator. "
        "AdaBoost is a tree-based model, so the score moves in steps: small changes may not cross a "
        "decision boundary.</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    if st.button("↺ Reset to actual values"):
        for f in FEATURES:
            st.session_state.pop(slider_key(f), None)
        st.rerun()

    sim_values = {}
    ordered = [f for f in importance_df["Feature"] if f in FEATURES]
    left, right = st.columns(2)
    for i, f in enumerate(ordered):
        lo, hi, step = SLIDER_RANGES.get(f, (0.0, 100.0, 0.1))
        base = float(row[f])
        lo, hi = min(lo, base), max(hi, base)
        col = left if i % 2 == 0 else right
        imp = importance_df.loc[importance_df["Feature"] == f, "Importance"].iloc[0]
        sim_values[f] = col.slider(
            f"{label(f)}  ·  importance {imp:.3f}",
            min_value=float(lo), max_value=float(hi), value=base, step=float(step),
            key=slider_key(f),
        )

    sim_data = state_data.copy()
    for f, v in sim_values.items():
        sim_data[f] = v
    new_prediction = float(model.predict(sim_data[FEATURES])[0])
    score_change = new_prediction - predicted
    new_risk = assign_risk_level(new_prediction)

    st.markdown("---")
    r1, r2c, r3 = st.columns(3)
    r1.metric("Current predicted score", f"{predicted:.2f}")
    has_change = abs(score_change) > 0.005
    r2c.metric("Simulated predicted score", f"{new_prediction:.2f}",
               delta=f"{score_change:+.2f}" if has_change else None)
    old_band = assign_risk_level(predicted).replace(" Risk", "")
    new_band = new_risk.replace(" Risk", "")
    r3.metric("Risk band of simulated score", new_band,
              delta=(f"was {old_band}" if new_band != old_band else "unchanged"), delta_color="off")

    if score_change > 0.005:
        st.success(f"📈 Predicted score improves by **{score_change:.2f}** points under the simulated policy.")
    elif score_change < -0.005:
        st.warning(f"📉 Predicted score decreases by **{abs(score_change):.2f}** points under the simulated policy.")
    else:
        st.info("No change in predicted score yet. Move a slider to simulate an intervention.")

    changed = [f for f in FEATURES if abs(sim_values[f] - float(row[f])) > 1e-9]
    bc1, bc2 = st.columns([1, 2])
    with bc1:
        fig_score = go.Figure(go.Bar(
            x=["Before", "After"], y=[predicted, new_prediction],
            marker_color=["#94a3b8", RISK_COLORS[new_risk]],
            text=[f"{predicted:.2f}", f"{new_prediction:.2f}"], textposition="outside", cliponaxis=False,
        ))
        fig_score.update_layout(
            title="Predicted SDG score", height=360, plot_bgcolor="white", paper_bgcolor="white",
            yaxis=dict(range=[0, 100], showgrid=False), margin=dict(l=10, r=10, t=50, b=10),
        )
        fig_score.add_hline(y=HIGH_RISK_CUTOFF, line_dash="dot", line_color=RISK_COLORS["High Risk"])
        fig_score.add_hline(y=MEDIUM_RISK_CUTOFF, line_dash="dot", line_color=RISK_COLORS["Medium Risk"])
        st.plotly_chart(fig_score, width="stretch", config={"displayModeBar": False})
    with bc2:
        pct_feats = [f for f in ordered if f != "Avg_MPCE"]
        before_after = pd.DataFrame({
            "Indicator": [SHORT[f] for f in pct_feats] * 2,
            "Value": [float(row[f]) for f in pct_feats] + [sim_values[f] for f in pct_feats],
            "Scenario": ["Before"] * len(pct_feats) + ["After"] * len(pct_feats),
        })
        fig_ba = px.bar(
            before_after, x="Value", y="Indicator", color="Scenario", barmode="group", orientation="h",
            color_discrete_map={"Before": "#94a3b8", "After": ACCENT},
        )
        fig_ba.update_layout(
            title="Indicators before vs after (rates, %; IMR per 1,000)", height=360,
            plot_bgcolor="white", paper_bgcolor="white", margin=dict(l=10, r=10, t=50, b=10),
            yaxis=dict(categoryorder="array", categoryarray=[SHORT[f] for f in pct_feats][::-1], title=None),
            xaxis=dict(showgrid=False, title=None), legend=dict(orientation="h", y=1.08, title=None),
        )
        st.plotly_chart(fig_ba, width="stretch", config={"displayModeBar": False})
        if "Avg_MPCE" in changed:
            st.caption(f"Expenditure (MPCE): ₹{row['Avg_MPCE']:,.0f} → ₹{sim_values['Avg_MPCE']:,.0f}")

    if changed:
        st.markdown("**Changes applied in this scenario**")
        st.dataframe(
            pd.DataFrame({
                "Indicator": [label(f) for f in changed],
                "Actual": [float(row[f]) for f in changed],
                "Simulated": [sim_values[f] for f in changed],
                "Change": [sim_values[f] - float(row[f]) for f in changed],
            }),
            width="stretch", hide_index=True,
            column_config={
                "Actual": st.column_config.NumberColumn(format="%.1f"),
                "Simulated": st.column_config.NumberColumn(format="%.1f"),
                "Change": st.column_config.NumberColumn(format="%+.1f"),
            },
        )

# =====================================================
# TAB 4: Model insights
# =====================================================
with tab_model:
    st.subheader("Model Performance (AdaBoost Regressor)")
    st.markdown(
        "<div class='note'>Three evaluations are shown separately because they use <b>different model "
        "configurations or data</b> and should not be read interchangeably. The deployed model is "
        f"AdaBoost (n_estimators = {model.get_params().get('n_estimators')}, learning rate = "
        f"{model.get_params().get('learning_rate')}, random_state = 42) trained on the raw 8 indicators.</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    st.markdown("**① Comparison run: default AdaBoost settings, 6 held-out test states** "
                "(80:20 split, from the model-comparison notebook)")
    t1, t2, t3 = st.columns(3)
    t1.metric("R² (comparison run)", f"{COMPARISON_RUN_METRICS['R²']:.4f}")
    t2.metric("MAE (comparison run)", f"{COMPARISON_RUN_METRICS['MAE']:.2f}")
    t3.metric("RMSE (comparison run)", f"{COMPARISON_RUN_METRICS['RMSE']:.2f}")

    st.markdown("**② Deployed model (learning rate 0.05), same 6 held-out test states** "
                "(computed live from adaboost_model.pkl)")
    d1, d2, d3 = st.columns(3)
    d1.metric("R² (deployed, test)", f"{test_r2:.2f}")
    d2.metric("MAE (deployed, test)", f"{test_mae:.2f}")
    d3.metric("RMSE (deployed, test)", f"{test_rmse:.2f}")
    st.caption(f"Test states: {test_states}. Uttar Pradesh (the audit red flag, gap 11) is one of only six "
               "test states, so it weighs heavily on these figures.")

    st.markdown("**③ Deployed model (learning rate 0.05), all 30 states** (computed live from adaboost_model.pkl)")
    f1, f2, f3 = st.columns(3)
    f1.metric("R² (deployed, all 30)", f"{r2:.3f}")
    f2.metric("MAE (deployed, all 30)", f"{mae:.2f}")
    f3.metric("RMSE (deployed, all 30)", f"{rmse:.2f}")

    st.dataframe(
        pd.DataFrame({
            "Evaluation": ["① Comparison run (default AdaBoost)", "② Deployed model", "③ Deployed model"],
            "Configuration": ["Default settings", "learning rate 0.05", "learning rate 0.05"],
            "Data": ["6 held-out test states", "Same 6 held-out test states", "All 30 states"],
            "R²": [COMPARISON_RUN_METRICS["R²"], test_r2, r2],
            "MAE": [COMPARISON_RUN_METRICS["MAE"], test_mae, mae],
            "RMSE": [COMPARISON_RUN_METRICS["RMSE"], test_rmse, rmse],
        }),
        width="stretch", hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.4f" if c == "R²" else "%.2f")
                       for c in ["R²", "MAE", "RMSE"]},
    )
    st.caption("R² = share of variance explained, MAE = average absolute error, RMSE = error that penalises "
               "large misses. ③ includes the training states, so it is not a measure of accuracy on unseen data.")

    st.markdown("---")
    st.subheader("Feature Importance Analysis")
    imp_plot = importance_df.assign(Label=importance_df["Feature"].map(lambda f: SHORT.get(f, f)))
    fig_imp = px.bar(
        imp_plot, x="Importance", y="Label", orientation="h", text="Importance",
        color="Importance", color_continuous_scale=[[0, "#bfdbfe"], [1, PRIMARY]],
    )
    fig_imp.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
    fig_imp.update_layout(
        title="Most influential indicators in the poverty prediction", height=450,
        plot_bgcolor="white", paper_bgcolor="white", coloraxis_showscale=False,
        yaxis=dict(categoryorder="array", categoryarray=list(imp_plot["Label"])[::-1], title=None),
        xaxis=dict(showgrid=False, range=[0, imp_plot["Importance"].max() * 1.15]),
        margin=dict(l=10, r=30, t=50, b=10),
    )
    st.plotly_chart(fig_imp, width="stretch")

    st.subheader("Actual vs Predicted Score Analysis")
    fig_sc = px.scatter(
        df_plot, x=target_col, y="Predicted_Score", color="Risk_Level", hover_name="State",
        hover_data={target_col: ":.0f", "Predicted_Score": ":.2f", "Absolute_Residual": ":.2f",
                    "Risk_Level": False, "Red_Flag": True},
        color_discrete_map=RISK_COLORS, category_orders={"Risk_Level": RISK_ORDER},
        labels={target_col: "Actual SDG score", "Predicted_Score": "Predicted SDG score",
                "Risk_Level": "Risk", "Red_Flag": "Red flag", "Absolute_Residual": "Gap"},
    )
    fig_sc.update_traces(marker=dict(size=12, line=dict(width=1, color="white")))
    lo_v = min(df_plot[target_col].min(), df_plot["Predicted_Score"].min()) - 2
    hi_v = max(df_plot[target_col].max(), df_plot["Predicted_Score"].max()) + 2
    fig_sc.add_shape(type="line", x0=lo_v, y0=lo_v, x1=hi_v, y1=hi_v, line=dict(color="#64748b", dash="dash"))
    for _, fr in df_plot[df_plot["Red_Flag"] == "Yes"].iterrows():
        fig_sc.add_annotation(x=fr[target_col], y=fr["Predicted_Score"], text=f"🚩 {fr['State']}",
                              showarrow=True, arrowhead=2, ax=50, ay=-30)
    fig_sc.update_layout(
        height=560, plot_bgcolor="white", paper_bgcolor="white",
        xaxis=dict(range=[lo_v, hi_v], gridcolor="#f1f5f9"), yaxis=dict(range=[lo_v, hi_v], gridcolor="#f1f5f9"),
        legend=dict(orientation="h", y=1.06, title=None),
    )
    st.plotly_chart(fig_sc, width="stretch")
    st.caption("Points on the dashed line are predicted perfectly. Points far from it are audit red flags.")

    st.subheader("Red Flag Summary")
    st.dataframe(
        df_plot[["State", target_col, "Predicted_Score", "Absolute_Residual", "Red_Flag"]]
        .sort_values(by=["Red_Flag", "Absolute_Residual"], ascending=[False, False])
        .rename(columns={target_col: "Actual SDG score", "Predicted_Score": "Predicted score",
                         "Absolute_Residual": "Gap", "Red_Flag": "Red flag"}),
        width="stretch", hide_index=True,
        column_config={
            "Predicted score": st.column_config.NumberColumn(format="%.2f"),
            "Gap": st.column_config.ProgressColumn(format="%.2f", min_value=0,
                                                   max_value=float(max(12, df_plot["Absolute_Residual"].max()))),
        },
    )

    st.subheader("Historical Red Flag Analysis")
    try:
        red_flag_df = pd.read_csv("red_flag_states.csv")
        st.dataframe(red_flag_df, width="stretch", hide_index=True)
    except FileNotFoundError:
        st.info("red_flag_states.csv not found in the folder.")

    st.subheader("Key Insights")
    top_feature = importance_df.iloc[0]["Feature"]
    top_value = importance_df.iloc[0]["Importance"]
    second = importance_df.iloc[1]
    flagged = ", ".join(df_plot.loc[df_plot["Red_Flag"] == "Yes", "State"]) or "none"
    st.markdown(
        f"""
- **{label(top_feature)}** is the strongest predictor in the model (importance **{top_value:.3f}**), followed by
  **{label(second['Feature'])}** ({second['Importance']:.3f}).
- States are classified into **High (< {HIGH_RISK_CUTOFF}), Medium ({HIGH_RISK_CUTOFF}–{MEDIUM_RISK_CUTOFF - 1}) and
  Low (≥ {MEDIUM_RISK_CUTOFF}) risk** from their actual SDG score.
- States whose actual and predicted scores differ by more than {RED_FLAG_THRESHOLD} points are flagged for
  **policy audit**: {flagged}.
- The policy simulator estimates how changes in any of the 8 indicators may influence the predicted score.
- The system supports **poverty monitoring, anomaly detection, policy analytics and what-if governance planning**.
"""
    )


# =====================================================
# PDF report
# =====================================================
def generate_pdf_report():
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleC", parent=styles["Title"], alignment=TA_CENTER, fontSize=22, spaceAfter=20)
    heading = ParagraphStyle("HeadingC", parent=styles["Heading2"], spaceAfter=10)

    story = [
        Paragraph("Multidimensional Poverty Prediction &amp; Audit Report", title_style),
        Paragraph(f"<b>Report Generated:</b> {datetime.now().strftime('%d %B %Y | %I:%M %p')}", styles["Normal"]),
        Spacer(1, 15),
        Paragraph("Executive Summary", heading),
        Paragraph(
            f"This report presents a machine learning-based assessment of multidimensional poverty for "
            f"<b>{selected_state}</b>. It summarizes the actual and predicted poverty scores, evaluates the "
            "state's risk level, detects anomalies, and assesses the impact of simulated policy interventions "
            "using socio-economic indicators.",
            styles["BodyText"],
        ),
        Spacer(1, 20),
    ]
    for text in [
        f"<b>State:</b> {selected_state}",
        f"<b>Actual Score:</b> {actual:.2f}",
        f"<b>Predicted Score:</b> {predicted:.2f}",
        f"<b>National Rank:</b> #{national_rank} of {total_states}",
        f"<b>Risk Level:</b> {risk_level}",
        f"<b>Red Flag Status:</b> {red_flag} (gap {absolute_residual:.2f}, threshold {RED_FLAG_THRESHOLD})",
        f"<b>Simulated Score:</b> {new_prediction:.2f}",
        f"<b>Score Change:</b> {score_change:+.2f}",
    ]:
        story.append(Paragraph(text, styles["Normal"]))

    if changed:
        story += [Spacer(1, 12), Paragraph("Simulated Policy Changes", heading)]
        for f in changed:
            story.append(Paragraph(f"• {label(f)}: {fmt(f, float(row[f]))} → {fmt(f, sim_values[f])}",
                                   styles["Normal"]))

    story += [Spacer(1, 12), Paragraph("Socio-Economic Indicators", heading)]
    for f in FEATURES:
        story.append(Paragraph(f"• {label(f)}: {fmt(f, float(row[f]))} "
                               f"(national average {fmt(f, national_avg[f])})", styles["Normal"]))

    story += [Spacer(1, 12), Paragraph("Policy Recommendations", heading)]
    if recommendations:
        for rec in recommendations:
            story.append(Paragraph(f"• {rec}", styles["Normal"]))
    else:
        story.append(Paragraph("No major policy intervention is recommended based on the current "
                               "socio-economic indicators.", styles["Normal"]))

    story += [
        Spacer(1, 20),
        Paragraph("<b>Developed by</b>", heading),
        Paragraph("Prince Raj", styles["Normal"]),
        Paragraph("Punjab Engineering College, Chandigarh", styles["Normal"]),
        Paragraph("Civil Engineering | Data Science Minor", styles["Normal"]),
        Spacer(1, 10),
        Paragraph("<i>This report has been automatically generated by the Multidimensional Poverty Prediction "
                  "&amp; Audit System for educational and analytical purposes.</i>", styles["Italic"]),
    ]
    doc.build(story)
    buffer.seek(0)
    return buffer


st.sidebar.markdown("---")
st.sidebar.markdown("**📄 Export Analysis Report**")
st.sidebar.download_button(
    label="Download PDF Report",
    data=generate_pdf_report(),
    file_name=f"{selected_state.replace(' ', '_')}_poverty_report.pdf",
    mime="application/pdf",
    width="stretch",
)
st.sidebar.caption("Includes the state summary, indicators, recommendations and your current simulation.")

# =====================================================
# Footer
# =====================================================
st.markdown("---")
st.markdown(
    """
<div style='text-align:center;color:gray'>
<b>Developed by Prince Raj</b><br>
Punjab Engineering College, Chandigarh<br>
Civil Engineering | Data Science Minor
</div>
""",
    unsafe_allow_html=True,
)
