import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
    
import streamlit as st
import pandas as pd

from app.utils.data_loader import (
    load_cleaned_data,
    load_intervention_recommendations,
    load_budget_optimization
)

from app.utils.metrics import calculate_executive_metrics


st.set_page_config(
    page_title="Customer Churn and Retention Optimization",
    page_icon="📊",
    layout="wide"
)


@st.cache_data
def get_dashboard_data():
    cleaned_data = load_cleaned_data()
    recommendations = load_intervention_recommendations()
    budget_data = load_budget_optimization()

    return cleaned_data, recommendations, budget_data


cleaned_data, recommendations, budget_data = get_dashboard_data()

metrics = calculate_executive_metrics(
    cleaned_data,
    recommendations
)


st.title("Customer Churn and Retention Optimization")

st.markdown(
    """
    ### Executive Overview

    Monitor customer retention, understand churn exposure,
    and evaluate the financial implications of retention interventions.
    """
)

st.divider()

st.subheader("Historical Customer Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Historical Customers",
        f"{metrics['total_customers']:,}"
    )

with col2:
    st.metric(
        "Historical Churn Rate",
        f"{metrics['historical_churn_rate']:.2f}%"
    )

with col3:
    st.metric(
        "Average Monthly Customer Charge",
        f"${metrics['average_monthly_revenue']:,.2f}"
    )


st.divider()

st.subheader("Customer Retention Intelligence")

col4, col5, col6 = st.columns(3)

with col4:
    st.metric(
        "High Risk Customers",
        f"{metrics['predicted_high_risk_customers']:,}"
    )

with col5:
    st.metric(
        "Average Estimated Customer Value",
        f"${metrics['average_customer_value']:,.2f}"
    )

with col6:
    st.metric(
        "Estimated Retention Budget",
        f"${metrics['estimated_retention_budget']:,.2f}"
    )


st.caption(
    "Important: Historical performance metrics cover all 7,043 customers. "
    "Churn risk, estimated customer value, and retention budget metrics "
    "are based on the 1,127 customer validation cohort."
)


st.divider()

st.subheader("Customer Churn Distribution")

churn_distribution = (
    cleaned_data["Churn"]
    .value_counts()
    .rename_axis("Customer Status")
    .reset_index(name="Customer Count")
)

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.markdown("**Historical Customer Distribution**")

    st.bar_chart(
        churn_distribution.set_index("Customer Status")
    )

with chart_col2:
    st.markdown("**Retention Budget Scenarios**")

    budget_chart = budget_data[
        ["Budget_Scenario", "Expected_Net_Value"]
    ].set_index("Budget_Scenario")

    st.bar_chart(budget_chart)


st.divider()

st.subheader("Customer Retention Insights")

risk_distribution = (
    recommendations["Risk_Category"]
    .value_counts()
    .reindex(["Low", "Moderate", "High"], fill_value=0)
    .rename_axis("Risk Category")
    .reset_index(name="Customer Count")
)

eligible_customers = recommendations[
    "Intervention_Eligible"
].sum()

validation_customers = len(recommendations)

insight_col1, insight_col2 = st.columns(2)

with insight_col1:
    st.markdown("**Churn Risk Distribution**")

    st.bar_chart(
        risk_distribution.set_index("Risk Category")
    )

with insight_col2:
    st.markdown("**Intervention Eligibility**")

    eligibility_data = pd.DataFrame(
        {
            "Customer Count": [
                eligible_customers,
                validation_customers - eligible_customers
            ]
        },
        index=["Eligible", "Not Eligible"]
    )

    st.bar_chart(eligibility_data)


st.caption(
    f"Intervention eligibility: {eligible_customers:,} of "
    f"{validation_customers:,} validation cohort customers."
)

st.divider()

st.markdown(
    """
    **About this application**

    This application combines historical customer analytics,
    calibrated churn prediction, customer segmentation,
    retention intervention optimization, and model explainability.

    Financial outputs are illustrative estimates, Retention experiment
    outcomes are also simulated not observed campaign results.
    """
)
