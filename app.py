import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import json
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np
from io import BytesIO
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from datetime import datetime

st.set_page_config(
    page_title="Poverty Prediction & Audit System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>

/* Main Background */
.main {
    background-color: #f8fafc;
}

/* Headings */
h1 {
    color: #0f172a;
    font-weight: 700;
}

h2, h3 {
    color: #1e293b;
}

/* Metric Cards */
div[data-testid="stMetric"] {
    background-color: white;
    border-radius: 15px;
    padding: 18px;
    box-shadow: 0px 4px 12px rgba(0,0,0,0.08);
    border-left: 6px solid #2563eb;
}

/* Metric Values */
[data-testid="stMetricValue"] {
    font-size: 34px;
    font-weight: bold;
    color: #2563eb;
}

/* Metric Labels */
[data-testid="stMetricLabel"] {
    color: #475569;
    font-size: 15px;
    font-weight: 600;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e3a8a 100%);
}

/* Sidebar Text */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div,
section[data-testid="stSidebar"] li,
section[data-testid="stSidebar"] strong {
    color: white !important;
}

/* Dropdown text */
div[data-baseweb="select"] * {
    color: black !important;
}

/* Dropdown text */
div[data-baseweb="select"] * {
    color: black !important;
}

/* Tables */
thead tr th {
    background-color: #2563eb !important;
    color: white !important;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load files
# -----------------------------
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
def load_geojson():
    with open("india_states.geojson", "r", encoding="utf-8") as f:
        return json.load(f)

df = load_data()
importance_df = load_feature_importance()
model = load_model()
india_geojson = load_geojson()

# -----------------------------
# Detect target column automatically
# -----------------------------
possible_target_cols = [
    "SDG_Target_Score",
    "SDG_score",
    "SDG Score",
    "Target_Score",
    "score",
    "Score",
    "Poverty Index (SDG)"
]

target_col = None
for col in possible_target_cols:
    if col in df.columns:
        target_col = col
        break

if target_col is None:
    st.error(f"Target score column not found. Available columns are: {list(df.columns)}")
    st.stop()

# -----------------------------
# Detect state column safely
# -----------------------------
if "State" not in df.columns:
    st.error(f"'State' column not found. Available columns are: {list(df.columns)}")
    st.stop()

# -----------------------------
# Title
# -----------------------------
st.title("Multidimensional Poverty Prediction & Audit System")

st.markdown("""
### Predict • Analyze • Simulate • Visualize

**Project Objective**

This dashboard predicts multidimensional poverty across Indian states using Machine Learning and socio-economic indicators. It supports evidence-based policymaking through poverty prediction, anomaly detection, risk assessment, policy simulation, and interactive visual analytics.

It enables policymakers and researchers to:

- Predict Poverty Scores
- Detect High-Risk States
- Identify Anomalies
- Understand Feature Importance
- Simulate Policy Interventions

---
""")
# -----------------------------
# Sidebar
# -----------------------------
st.sidebar.title("📍 Dashboard Controls")

st.sidebar.markdown("""
Welcome to the **Multidimensional Poverty Prediction & Audit System**.

Use the controls below to explore poverty trends and simulate policy interventions.

### Available Features
-  State-wise Poverty Analysis
-  ML-Based Predictions
-  Risk Classification
-  Anomaly Detection
-  Policy Simulation
-  AI Policy Recommendations

---
""")
selected_state = st.sidebar.selectbox(
    "Select an Indian State",
    sorted(df["State"].unique())
)

# -----------------------------
# Risk logic
# -----------------------------
def assign_risk_level(score):
    if score < 60:
        return "High Risk"
    elif score < 72:
        return "Medium Risk"
    else:
        return "Low Risk"

# -----------------------------
# State data
# -----------------------------
state_data = df[df["State"] == selected_state].copy()

# Features for prediction
X_state = state_data.drop(columns=["State", target_col])

predicted = model.predict(X_state)[0]
actual = state_data[target_col].values[0]

residual = actual - predicted
absolute_residual = abs(residual)

threshold = 5
risk_level = assign_risk_level(actual)
red_flag = "Yes" if absolute_residual > threshold else "No"
# National Ranking
ranking_df = df.sort_values(by=target_col, ascending=False).reset_index(drop=True)
national_rank = ranking_df[ranking_df["State"] == selected_state].index[0] + 1
total_states = len(df)
# -----------------------------
# Dashboard Metrics
# -----------------------------

st.markdown("## Dashboard Summary")

col1, col2, col3, col4 = st.columns(4)

# Prediction
col1.metric(
    label="Predicted Score",
    value=f"{predicted:.2f}"
)

# Actual
col2.metric(
    label="Actual Score",
    value=f"{actual:.2f}",
    delta=f"{actual-predicted:+.2f}"
)

# Risk
risk_icon = {
    "Low Risk": "🟢",
    "Medium Risk": "🟠",
    "High Risk": "🔴"
}

col3.metric(
    label="Risk Level",
    value=f"{risk_icon[risk_level]} {risk_level}"
)

# Red Flag
flag_icon = "🚩" if red_flag == "Yes" else "✅"

col4.metric(
    label="Audit Status",
    value=f"{flag_icon} {red_flag}"
)
st.subheader("Predicted Poverty Score")

gauge = go.Figure(go.Indicator(
    mode="gauge+number",
    value=predicted,

    number={'suffix': "/100"},

    title={'text': "Overall Poverty Score"},

    gauge={
        'axis': {'range': [0, 100]},

        'bar': {'color': "#2563eb"},

        'steps': [

            {'range': [0, 60], 'color': "#fecaca"},

            {'range': [60, 72], 'color': "#fde68a"},

            {'range': [72, 100], 'color': "#bbf7d0"}

        ]
    }
))

gauge.update_layout(height=300)

st.plotly_chart(gauge, use_container_width=True)
if red_flag == "Yes":
    st.error(
        f"Anomaly detected for {selected_state}: prediction gap is {absolute_residual:.2f}, which exceeds threshold {threshold}."
    )
else:
    st.success(
        f"No major anomaly detected for {selected_state}. Prediction gap is {absolute_residual:.2f}."
    )
st.info(
    f"National Ranking: **#{national_rank}** out of **{total_states}** Indian States/UTs based on the actual poverty score."
)
# -----------------------------
# State indicators
# -----------------------------
st.subheader("Socio-Economic Indicators")
state_display = state_data.T.reset_index()
state_display.columns = ["Indicator", "Value"]
st.dataframe(
    state_display,
    use_container_width=True,
    hide_index=True
)

# -----------------------------
# Policy Simulation
# -----------------------------
st.subheader("Policy Simulation Engine")

st.info(
    "Adjust the socio-economic indicators below to simulate policy interventions and evaluate their impact on the predicted poverty score."
)

literacy = st.slider(
    "Literacy Rate",
    40, 100,
    int(state_data["Literacy_Rate"].values[0])
)

sanitation = st.slider(
    "Sanitation Access",
    40, 100,
    int(state_data["Sanitation_Access"].values[0])
)

bank = st.slider(
    "Bank Account Access",
    40, 100,
    int(state_data["Bank_Account_Access"].values[0])
)

sim_data = state_data.copy()
sim_data["Literacy_Rate"] = literacy
sim_data["Sanitation_Access"] = sanitation
sim_data["Bank_Account_Access"] = bank

X_sim = sim_data.drop(columns=["State", target_col])
new_prediction = model.predict(X_sim)[0]
score_change = new_prediction - predicted

sim_col1, sim_col2 = st.columns(2)
sim_col1.metric("New Predicted Score After Policy Change", f"{new_prediction:.2f}")
sim_col2.metric("Change in Predicted Score", f"{score_change:.2f}")
# Progress Indicator
improvement = max(0, min(new_prediction / 100, 1))

st.progress(improvement)

st.caption(f"Predicted Development Score: {new_prediction:.2f}/100")

if score_change > 0:
    st.success(f"Predicted score improves by {score_change:.2f} points under the simulated policy changes.")
elif score_change < 0:
    st.warning(f"Predicted score decreases by {abs(score_change):.2f} points under the simulated policy changes.")
else:
    st.info("No change in predicted score under the current simulation.")
    st.markdown("---")



# -----------------------------
# Feature importance
# -----------------------------
st.subheader(" Feature Importance Analysis")

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=True
)

fig = px.bar(
    importance_df,
    x="Importance",
    y="Feature",
    orientation="h",
    color="Importance",
    color_continuous_scale="Blues",
    text="Importance",
    title="Most Influential Features in Poverty Prediction"
)

fig.update_traces(
    texttemplate="%{text:.3f}",
    textposition="outside"
)

fig.update_layout(
    title_x=0.5,
    height=550,
    plot_bgcolor="white",
    paper_bgcolor="white",
    coloraxis_showscale=False,
    margin=dict(l=20, r=20, t=60, b=20),
    font=dict(size=14)
)

st.plotly_chart(fig, use_container_width=True)

# -----------------------------
# Top Drivers for Selected State
# -----------------------------
st.subheader("Key Poverty Drivers")

top_features = importance_df.head(3).copy()
top_features["State Value"] = [
    state_data.iloc[0][feat] if feat in state_data.columns else "N/A"
    for feat in top_features["Feature"]
]

st.write(f"Top contributing indicators for **{selected_state}**:")
st.dataframe(top_features[["Feature", "Importance", "State Value"]], use_container_width=True)

# -----------------------------
# Policy Recommendation Engine
# -----------------------------
st.subheader("Policy Recommendations & Insights")

recommendations = []
row = state_data.iloc[0]

if "Bank_Account_Access" in row.index and row["Bank_Account_Access"] < 80:
    recommendations.append("Improve financial inclusion through bank account access and digital payment adoption.")

if "Nutrition_Stunting" in row.index and row["Nutrition_Stunting"] > 30:
    recommendations.append("Strengthen nutrition and child welfare programs to reduce stunting.")

if "Sanitation_Access" in row.index and row["Sanitation_Access"] < 85:
    recommendations.append("Increase investment in sanitation infrastructure and rural hygiene programs.")

if "Secondary_Dropout" in row.index and row["Secondary_Dropout"] > 15:
    recommendations.append("Reduce school dropout rates through targeted education retention programs.")

if "IMR_Health" in row.index and row["IMR_Health"] > 25:
    recommendations.append("Improve maternal and child healthcare services to reduce infant mortality.")

if "Unemployment_Rate" in row.index and row["Unemployment_Rate"] > 6:
    recommendations.append("Promote employment generation schemes and local skill development initiatives.")

if "Literacy_Rate" in row.index and row["Literacy_Rate"] < 75:
    recommendations.append("Expand literacy and adult education initiatives in vulnerable regions.")

if "Avg_MPCE" in row.index and row["Avg_MPCE"] < 6000:
    recommendations.append("Support income growth through livelihood enhancement and welfare support schemes.")

if recommendations:
    for rec in recommendations:
        st.success(rec)
else:
    st.success("No major policy intervention is suggested based on the current indicator thresholds.")
# ---------------------------------------------------
# PDF Report Generator
# ---------------------------------------------------

def generate_pdf_report():

    buffer = BytesIO()

    doc = SimpleDocTemplate(buffer)

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "Title",
        parent=styles["Title"],
        alignment=TA_CENTER,
        fontSize=22,
        spaceAfter=20
    )

    heading = ParagraphStyle(
        "Heading",
        parent=styles["Heading2"],
        spaceAfter=10
    )

    story = []

    # -----------------------------
    # Title
    # -----------------------------
    story.append(
        Paragraph(
            "Multidimensional Poverty Prediction & Audit Report",
            title_style
        )
    )

    story.append(
        Paragraph(
            f"<b>Report Generated:</b> {datetime.now().strftime('%d %B %Y | %I:%M %p')}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 15))

    # -----------------------------
    # Executive Summary
    # -----------------------------
    story.append(
        Paragraph(
            "Executive Summary",
            heading
        )
    )

    story.append(
        Paragraph(
            f"""
This report presents a machine learning-based assessment of multidimensional
poverty for <b>{selected_state}</b>. It summarizes the actual and predicted
poverty scores, evaluates the state's risk level, detects anomalies, and
assesses the impact of simulated policy interventions using socio-economic
indicators.
            """,
            styles["BodyText"]
        )
    )

    story.append(Spacer(1, 20))

    # -----------------------------
    # State Details
    # -----------------------------
    story.append(
        Paragraph(f"<b>State:</b> {selected_state}", styles["Normal"])
    )

    story.append(
        Paragraph(f"<b>Actual Score:</b> {actual:.2f}", styles["Normal"])
    )

    story.append(
        Paragraph(f"<b>Predicted Score:</b> {predicted:.2f}", styles["Normal"])
    )

    story.append(
        Paragraph(f"<b>Simulated Score:</b> {new_prediction:.2f}", styles["Normal"])
    )

    story.append(
        Paragraph(f"<b>Score Change:</b> {score_change:.2f}", styles["Normal"])
    )

    story.append(
        Paragraph(f"<b>Risk Level:</b> {risk_level}", styles["Normal"])
    )

    story.append(
        Paragraph(f"<b>Red Flag Status:</b> {red_flag}", styles["Normal"])
    )

    story.append(Spacer(1, 20))

    # -----------------------------
    # Policy Recommendations
    # -----------------------------
    story.append(
        Paragraph(
            "Policy Recommendations",
            heading
        )
    )

    if recommendations:

        for rec in recommendations:

            story.append(
                Paragraph(f"• {rec}", styles["Normal"])
            )

    else:

        story.append(
            Paragraph(
                "No major policy intervention is recommended based on the current socio-economic indicators.",
                styles["Normal"]
            )
        )

    story.append(Spacer(1, 20))

    # -----------------------------
    # Footer
    # -----------------------------
    story.append(
        Paragraph(
            "<b>Developed by</b>",
            heading
        )
    )

    story.append(
        Paragraph(
            "Prince Raj",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            "Punjab Engineering College, Chandigarh",
            styles["Normal"]
        )
    )

    story.append(
        Paragraph(
            "Civil Engineering | Data Science Minor",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            "<i>This report has been automatically generated by the Multidimensional Poverty Prediction & Audit System for educational and analytical purposes.</i>",
            styles["Italic"]
        )
    )

    doc.build(story)

    buffer.seek(0)

    return buffer
# -----------------------------
# Export Report
# -----------------------------
st.markdown("---")
st.subheader("Export Analysis Report")

pdf = generate_pdf_report()

st.download_button(
    label="📄 Download PDF Report",
    data=pdf,
    file_name=f"{selected_state}_poverty_report.pdf",
    mime="application/pdf"
)
# -----------------------------
# Full prediction / audit table
# -----------------------------
X_full = df.drop(columns=["State", target_col]).copy()

df_plot = df.copy()
df_plot["Predicted_Score"] = model.predict(X_full)
# -----------------------------
# Model Performance
# -----------------------------

r2 = r2_score(df_plot[target_col], df_plot["Predicted_Score"])

mae = mean_absolute_error(
    df_plot[target_col],
    df_plot["Predicted_Score"]
)

rmse = np.sqrt(
    mean_squared_error(
        df_plot[target_col],
        df_plot["Predicted_Score"]
    )
)
df_plot["Residual"] = df_plot[target_col] - df_plot["Predicted_Score"]
df_plot["Absolute_Residual"] = df_plot["Residual"].abs()
df_plot["Red_Flag"] = df_plot["Absolute_Residual"].apply(lambda x: "Yes" if x > threshold else "No")
df_plot["Risk_Level"] = df_plot[target_col].apply(assign_risk_level)

# -----------------------------
# Actual vs Predicted plot
# -----------------------------
st.subheader(" Model Performance")

m1, m2, m3 = st.columns(3)

m1.metric(
    "R² Score",
    f"{r2:.3f}"
)

m2.metric(
    "MAE",
    f"{mae:.2f}"
)

m3.metric(
    "RMSE",
    f"{rmse:.2f}"
)
st.caption(
    "R² measures model fit, MAE represents the average prediction error, and RMSE gives higher weight to larger prediction errors."
)
st.markdown("---")
st.subheader(" Actual vs Predicted Score Analysis")

fig2 = px.scatter(
    df_plot,
    x=target_col,
    y="Predicted_Score",
    color="Risk_Level",
    hover_name="State",
    hover_data={
        target_col:":.2f",
        "Predicted_Score":":.2f",
        "Absolute_Residual":":.2f"
    },
    color_discrete_map={
        "Low Risk":"green",
        "Medium Risk":"orange",
        "High Risk":"red"
    },
    title="Actual vs Predicted Poverty Scores"
)

fig2.add_shape(
    type="line",
    x0=df_plot[target_col].min(),
    y0=df_plot[target_col].min(),
    x1=df_plot[target_col].max(),
    y1=df_plot[target_col].max(),
    line=dict(color="black", dash="dash")
)

fig2.update_layout(
    title_x=0.5,
    height=650,
    plot_bgcolor="white",
    paper_bgcolor="white"
)

st.plotly_chart(fig2, use_container_width=True)

# -----------------------------
# Risk Distribution Across States
# -----------------------------
st.subheader(" Poverty Risk Distribution")

risk_counts = (
    df_plot["Risk_Level"]
    .value_counts()
    .reset_index()
)

risk_counts.columns = ["Risk Level", "States"]

fig3 = px.bar(
    risk_counts,
    x="Risk Level",
    y="States",
    color="Risk Level",
    text="States",
    color_discrete_map={
        "Low Risk": "#22c55e",
        "Medium Risk": "#f59e0b",
        "High Risk": "#ef4444"
    }
)

fig3.update_traces(textposition="outside")

fig3.update_layout(
    title="Distribution of Poverty Risk Across States",
    title_x=0.5,
    height=450,
    plot_bgcolor="white",
    paper_bgcolor="white",
    showlegend=False
)

st.plotly_chart(fig3, use_container_width=True)

# -----------------------------
# State Performance Dashboard
# -----------------------------

st.subheader(" State Performance Dashboard")

col1, col2 = st.columns(2)

# Top Performing States
with col1:
    st.markdown("### 🟢 Top 10 Best Performing States")

    top_states = (
        df_plot.sort_values(by=target_col, ascending=False)
        [["State", target_col]]
        .head(10)
    )

    fig_top = px.bar(
        top_states,
        x=target_col,
        y="State",
        orientation="h",
        color=target_col,
        color_continuous_scale="Greens",
        text=target_col
    )

    fig_top.update_layout(
        height=500,
        title="Highest Poverty Scores",
        title_x=0.5,
        plot_bgcolor="white",
        paper_bgcolor="white",
        coloraxis_showscale=False
    )

    fig_top.update_traces(texttemplate="%{text:.2f}")

    st.plotly_chart(fig_top, use_container_width=True)


# Worst Performing States
with col2:
    st.markdown("### 🔴 Top 10 High-Risk States")

    worst_states = (
        df_plot.sort_values(by=target_col)
        [["State", target_col]]
        .head(10)
    )

    fig_bottom = px.bar(
        worst_states,
        x=target_col,
        y="State",
        orientation="h",
        color=target_col,
        color_continuous_scale="Reds",
        text=target_col
    )

    fig_bottom.update_layout(
        height=500,
        title="Lowest Poverty Scores",
        title_x=0.5,
        plot_bgcolor="white",
        paper_bgcolor="white",
        coloraxis_showscale=False
    )

    fig_bottom.update_traces(texttemplate="%{text:.2f}")

    st.plotly_chart(fig_bottom, use_container_width=True)


# -----------------------------
# National Summary
# -----------------------------

st.markdown("---")

st.subheader(" National Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Total States / UTs",
    len(df_plot)
)

c2.metric(
    "High Risk",
    (df_plot["Risk_Level"] == "High Risk").sum()
)

c3.metric(
    "Medium Risk",
    (df_plot["Risk_Level"] == "Medium Risk").sum()
)

c4.metric(
    "Low Risk",
    (df_plot["Risk_Level"] == "Low Risk").sum()
)

# -----------------------------
# Top High-Risk States
# -----------------------------
st.subheader("Top High-Risk States")

high_risk_states = df_plot[df_plot["Risk_Level"] == "High Risk"][
    ["State", target_col, "Predicted_Score", "Red_Flag"]
]

if not high_risk_states.empty:
    st.dataframe(
        high_risk_states.sort_values(by=target_col, ascending=True).head(5),
        use_container_width=True
    )
else:
    st.info("No states currently classified as High Risk.")

# -----------------------------
# Red Flag Summary
# -----------------------------
st.subheader("Red Flag Summary")
st.dataframe(
    df_plot[["State", target_col, "Predicted_Score", "Absolute_Residual", "Red_Flag"]]
    .sort_values(by=["Red_Flag", "Absolute_Residual"], ascending=[False, False]),
    use_container_width=True
)

# -----------------------------
# Saved Red Flag States File
# -----------------------------
st.subheader("Historical Red Flag Analysis")

try:
    red_flag_df = pd.read_csv("red_flag_states.csv")
    st.dataframe(red_flag_df, use_container_width=True)
except FileNotFoundError:
    st.info("red_flag_states.csv not found in the folder.")

# -----------------------------
# Key insights
# -----------------------------
st.subheader("Key Insights")

top_feature = importance_df.iloc[0]["Feature"]
top_value = importance_df.iloc[0]["Importance"]

st.markdown(
    f"""
- **{top_feature}** is the strongest predictor in the model with importance score **{top_value:.3f}**.
- The dashboard classifies states into **High, Medium, and Low Risk** categories.
- States with large differences between actual and predicted scores are flagged for **further policy review**.
- The policy simulator helps estimate how improvements in literacy, sanitation, and financial inclusion may influence poverty-related outcomes.
- This system can support **poverty monitoring, anomaly detection, policy analytics, and what-if governance planning**.
"""
)
st.markdown("---")

st.markdown("""
<div style='text-align:center;color:gray'>
<b>Developed by Prince Raj</b><br>
Punjab Engineering College, Chandigarh<br>
Civil Engineering | Data Science Minor
</div>
""", unsafe_allow_html=True)