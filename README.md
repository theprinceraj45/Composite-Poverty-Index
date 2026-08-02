# Multidimensional Poverty Prediction & Policy Simulation Dashboard

A Machine Learning and Data Visualization project that analyzes multidimensional poverty across Indian states using socio-economic indicators.

The system predicts Sustainable Development Goal (SDG) poverty scores, identifies anomalous regions, and provides an interactive policy simulation dashboard to support data-driven decision-making.

---

## Project Overview

Poverty is a multidimensional challenge influenced by education, healthcare, financial inclusion, sanitation, employment, and living standards.

This project combines Machine Learning and Interactive Data Visualization to:

- Predict poverty-related SDG scores for Indian states
- Detect anomalies between actual and predicted outcomes
- Classify states into poverty risk categories
- Simulate the impact of policy interventions
- Visualize poverty risk geographically across India

---

## Dataset

The model is trained using socio-economic indicators collected for Indian states.

### Features

- Literacy Rate
- Average Monthly Per Capita Consumption Expenditure (MPCE)
- Unemployment Rate
- Infant Mortality Rate (IMR)
- Secondary School Dropout Rate
- Sanitation Access
- Nutrition Stunting
- Bank Account Access

### Target Variable

- SDG Poverty Target Score

---

## Machine Learning Model

**Model Used**

- AdaBoost Regressor

The model predicts multidimensional poverty scores using socio-economic indicators and evaluates prediction errors to identify states requiring policy attention.

---

## Dashboard Features

### State-Level Poverty Analysis

The dashboard allows users to explore:

- Actual Poverty Score
- Predicted Poverty Score
- Poverty Risk Classification
- Anomaly Detection

---

### Policy Simulation Engine

Users can simulate improvements in key development indicators such as:

- Literacy Rate
- Sanitation Access
- Bank Account Access

The dashboard instantly predicts the potential improvement in poverty scores.

---

### Feature Importance Analysis

The model highlights the socio-economic indicators with the greatest influence on poverty prediction.

Key influencing factors include:

- Financial Inclusion
- Infant Mortality Rate
- Consumption Expenditure
- Literacy Rate

---

### Poverty Risk Map

An interactive choropleth map visualizes poverty risk across Indian states by categorizing them into:

- High Risk
- Medium Risk
- Low Risk

This enables quick geographical analysis for policy planning.

---

### Anomaly Detection

States showing significant differences between actual and predicted poverty scores are automatically flagged for further investigation.

---

## Technologies Used

- Python
- Streamlit
- Scikit-learn
- Pandas
- Matplotlib
- Plotly

---

## Project Structure

```
Composite-Poverty-Index
│
├── app.py
├── requirements.txt
├── adaboost_model.pkl
├── final_master_dataset_10_attributes.csv
├── feature_importance_summary.csv
├── india_states.geojson
├── red_flag_states.csv
└── README.md
```

---

## Installation

### Clone the Repository

```bash
git clone https://github.com/theprinceraj45/Composite-Poverty-Index.git
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

---

## Future Enhancements

- District-level poverty prediction
- Integration with real-time government datasets
- Explainable AI (XAI) for model interpretation
- Advanced policy impact simulations
- Time-series poverty forecasting

---

## Author

**Prince Raj**

B.Tech, Civil Engineering  
Minor Specialization: Data Science  
Punjab Engineering College (Deemed to be University), Chandigarh

GitHub: https://github.com/theprinceraj45

---

## Disclaimer

This project was developed as an academic Machine Learning and Data Analytics project to demonstrate the application of AI for socio-economic policy analysis. The predictions are intended for educational and research purposes only.