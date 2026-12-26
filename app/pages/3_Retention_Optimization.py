
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd


from app.utils.data_loader import (
    load_intervention_recommendations,
    load_segment_allocation
)


st.set_page_config(
    page_title="Retention Optimization",
    page_icon="🎯",
    layout="wide"
)


@st.cache_data
def get_retention_data():
    recommendations = load_intervention_recommendations()
    segment_allocation = load_segment_allocation()

    return recommendations, segment_allocation


recommendations, segment_allocation = get_retention_data()


SEGMENT_NAMES = {
    0: "Basic Service, Low-Churn Customers",
    1: "High Risk, Short-Tenure Customers",
    2: "Established, High-Value Customers"
}


st.title("Retention Optimization")

st.markdown(
    """
    Translate churn intelligence into targeted retention actions.
    Evaluate intervention eligibility, customer priority, and
    estimated financial outcomes to support retention decisions.
    """
)

st.divider()


# Executive retention metrics

st.subheader("Retention Performance Overview")

total_customers = len(recommendations)

eligible_customers = recommendations[
    recommendations["Intervention_Eligible"]
]

eligible_count = len(eligible_customers)

eligibility_rate = eligible_count / total_customers * 100

estimated_intervention_cost = eligible_customers[
    "Intervention_Cost"
].sum()

estimated_net_value = eligible_customers[
    "Consensus_Expected_Net_Value"
].sum()

col1, col2, col3 = st.columns(3)

col1.metric(
    "Customers Assessed",
    f"{total_customers:,}"
)

col2.metric(
    "Intervention Eligible Customers",
    f"{eligible_count:,}",
    f"{eligibility_rate:.2f}% of cohort"
)

col3.metric(
    "Estimated Intervention Spend",
    f"${estimated_intervention_cost:,.2f}"
)


col4, col5, col6 = st.columns(3)

col4.metric(
    "Estimated Expected Net Value",
    f"${estimated_net_value:,.2f}"
)

col5.metric(
    "Average Eligible Customer Value",
    f"${eligible_customers['Consensus_Expected_Net_Value'].mean():,.2f}"
    if eligible_count else "N/A"
)

col6.metric(
    "Customers Not Eligible",
    f"{total_customers - eligible_count:,}"
)


st.caption(
    "All retention estimates are based on the 1,127-customer "
    "validation cohort and illustrative financial assumptions."
)


st.divider()


# Intervention distribution

st.subheader("Recommended Intervention Distribution")

intervention_distribution = (
    recommendations["Recommended_Intervention"]
    .value_counts()
    .rename_axis("Intervention")
    .reset_index(name="Customer_Count")
)

chart_col1, chart_col2 = st.columns(2)

with chart_col1:

    st.markdown("**Customers by Recommended Intervention**")

    st.bar_chart(
        intervention_distribution.set_index("Intervention")
    )

with chart_col2:

    st.markdown("**Intervention Eligibility**")

    eligibility_distribution = pd.DataFrame(
        {
            "Customers": [
                eligible_count,
                total_customers - eligible_count
            ]
        },
        index=["Eligible", "Not Eligible"]
    )

    st.bar_chart(eligibility_distribution)


st.divider()


# Risk and eligibility

st.subheader("Retention Eligibility by Customer Segment")

segment_eligibility = (
    recommendations.groupby("Customer_Segment")
    .agg(
        Total_Customers=("customerID", "nunique"),
        Eligible_Customers=("Intervention_Eligible", "sum"),
        Average_Churn_Probability=("Consensus_Churn_Probability", "mean"),
        Expected_Net_Value=("Consensus_Expected_Net_Value", "sum")
    )
    .reset_index()
)

segment_eligibility["Eligibility_Rate"] = (
    segment_eligibility["Eligible_Customers"]
    / segment_eligibility["Total_Customers"] * 100
)

st.dataframe(
    segment_eligibility.style.format({
        "Average_Churn_Probability": "{:.2%}",
        "Expected_Net_Value": "${:,.2f}",
        "Eligibility_Rate": "{:.2f}%"
    }),
    use_container_width=True,
    hide_index=True
)


st.divider()


# Intervention financial evaluation

st.subheader("Intervention Financial Evaluation")

financial_data = recommendations[
    recommendations["Intervention_Eligible"]
].copy()

intervention_financials = (
    financial_data.groupby("Recommended_Intervention")
    .agg(
        Customer_Count=("customerID", "nunique"),
        Total_Intervention_Cost=("Intervention_Cost", "sum"),
        Expected_Net_Value=("Consensus_Expected_Net_Value", "sum"),
        Average_Expected_Net_Value=("Consensus_Expected_Net_Value", "mean")
    )
    .reset_index()
)

st.dataframe(
    intervention_financials.style.format({
        "Total_Intervention_Cost": "${:,.2f}",
        "Expected_Net_Value": "${:,.2f}",
        "Average_Expected_Net_Value": "${:,.2f}"
    }),
    use_container_width=True,
    hide_index=True
)


st.divider()


# Customer-level lookup

st.subheader("Individual Retention Assessment")

search_id = st.text_input(
    "Search customer ID",
    placeholder="Enter a customer ID, e.g. 7590-VHVEG"
)

if search_id.strip():

    matching_customers = recommendations[
        recommendations["customerID"].str.contains(
            search_id.strip(),
            case=False,
            regex=False
        )
    ]

else:

    matching_customers = recommendations


if matching_customers.empty:

    st.warning("No matching customer was found in the validation cohort.")

else:

    selected_id = st.selectbox(
        "Select customer",
        matching_customers["customerID"].tolist()
    )

    customer = recommendations.loc[
        recommendations["customerID"] == selected_id
    ].iloc[0]

    st.markdown(f"**Customer ID:** {selected_id}")

    customer_col1, customer_col2, customer_col3 = st.columns(3)

    customer_col1.metric(
        "Churn Probability",
        f"{customer['Consensus_Churn_Probability']:.2%}"
    )

    customer_col2.metric(
        "Risk Category",
        customer["Risk_Category"]
    )

    customer_col3.metric(
        "Intervention Eligibility",
        "Eligible" if customer["Intervention_Eligible"] else "Not Eligible"
    )

    st.markdown("#### Recommended Action")

    st.info(customer["Recommended_Intervention"])

    detail_col1, detail_col2 = st.columns(2)

    detail_col1.metric(
        "Intervention Cost",
        f"${customer['Intervention_Cost']:,.2f}"
    )

    detail_col2.metric(
        "Estimated Expected Net Value",
        f"${customer['Consensus_Expected_Net_Value']:,.2f}"
    )

    st.markdown("#### Customer Segment")

    st.write(customer["Customer_Segment"])

    st.caption(
        "Expected net value is a model based estimate under the "
        "project's assumed retention success rate, contribution "
        "margin, customer lifetime, and intervention cost."
    )


st.divider()


# Prioritized retention actions

st.subheader("Prioritized Retention Action List")

priority_data = recommendations[
    recommendations["Intervention_Eligible"]
].sort_values(
    "Consensus_Expected_Net_Value",
    ascending=False
)

priority_columns = [
    "customerID",
    "Customer_Segment",
    "Risk_Category",
    "Consensus_Churn_Probability",
    "Recommended_Intervention",
    "Intervention_Cost",
    "Consensus_Expected_Net_Value"
]

st.dataframe(
    priority_data[priority_columns].style.format({
        "Consensus_Churn_Probability": "{:.2%}",
        "Intervention_Cost": "${:,.2f}",
        "Consensus_Expected_Net_Value": "${:,.2f}"
    }),
    use_container_width=True,
    hide_index=True
)


st.caption(
    "Customers are ranked by estimated expected net value. "
    "This is a decision support ranking, not evidence that an "
    "intervention will cause the estimated financial outcome."
)


st.divider()


# Methodology

st.markdown(
    """
    **Retention optimization methodology**

    - Customers are assessed using consensus churn probabilities
      and estimated expected net values.
    - Customers with positive expected net value are classified
      as intervention eligible.
    - Recommended actions are determined using customer risk,
      segment membership, and tenure.
    - Financial estimates use the project's stated economic assumptions.

    **Important limitation:** Retention success rates and financial
    benefits are assumptions, not measured effects.
    The A/B testing section of this project uses simulated outcomes.
    """
)
