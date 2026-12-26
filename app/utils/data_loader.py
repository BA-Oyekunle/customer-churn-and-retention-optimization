from pathlib import Path
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "data" / "processed"


@st.cache_data
def load_cleaned_data():
    return pd.read_csv(DATA_PATH / "telco_customer_churn_cleaned.csv")


@st.cache_data
def load_customer_segments():
    return pd.read_csv(DATA_PATH / "customer_segments.csv")


@st.cache_data
def load_prediction_economics():
    return pd.read_csv(DATA_PATH / "churn_prediction_economics.csv")


@st.cache_data
def load_intervention_recommendations():
    return pd.read_csv(DATA_PATH / "customer_intervention_recommendations.csv")


@st.cache_data
def load_budget_optimization():
    return pd.read_csv(DATA_PATH / "retention_budget_optimization.csv")


@st.cache_data
def load_segment_allocation():
    return pd.read_csv(DATA_PATH / "retention_segment_allocation.csv")


@st.cache_data
def load_feature_importance():
    return pd.read_csv(DATA_PATH / "churn_feature_importance.csv")


@st.cache_data
def load_shap_importance():
    return pd.read_csv(DATA_PATH / "churn_shap_feature_importance.csv")


@st.cache_data
def load_shap_values():
    return pd.read_csv(DATA_PATH / "customer_shap_values.csv")