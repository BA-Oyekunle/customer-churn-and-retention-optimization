
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd

from app.utils.data_loader import load_customer_segments
from app.utils.metrics import calculate_segment_metrics


st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="👥",
    layout="wide"
)


@st.cache_data
def get_segmentation_data():
    return load_customer_segments()


customer_segments = get_segmentation_data()

segment_metrics = calculate_segment_metrics(customer_segments)


SEGMENT_NAMES = {
    0: "Basic Service, Low-Churn Customers",
    1: "High Risk, Short-Tenure Customers",
    2: "Established, High-Value Customers"
}

segment_metrics["Segment_Name"] = (
    segment_metrics["Cluster"].map(SEGMENT_NAMES)
)


st.title("Customer Segmentation")

st.markdown(
    """
    Understanding customer groups through behavioural and financial
    characteristics. Use these segments to support differentiated
    retention strategies and customer relationship management.
    """
)

st.divider()


# Executive metrics

st.subheader("Segmentation Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Total Customers Segmented",
    f"{customer_segments['customerID'].nunique():,}"
)

col2.metric(
    "Number of Customer Segments",
    f"{customer_segments['Cluster'].nunique()}"
)

col3.metric(
    "Average Monthly Charges",
    f"${customer_segments['MonthlyCharges'].mean():,.2f}"
)


st.divider()


# Segment population

st.subheader("Customer Distribution by Segment")

segment_distribution = (
    customer_segments.groupby("Cluster")
    .agg(Customer_Count=("customerID", "nunique"))
    .reset_index()
)

segment_distribution["Segment_Name"] = (
    segment_distribution["Cluster"].map(SEGMENT_NAMES)
)

segment_distribution["Customer_Percentage"] = (
    segment_distribution["Customer_Count"]
    / len(customer_segments) * 100
)

distribution_col1, distribution_col2 = st.columns(2)

with distribution_col1:
    st.markdown("**Segment Population**")

    st.bar_chart(
        segment_distribution.set_index("Segment_Name")[
            "Customer_Count"
        ]
    )

with distribution_col2:
    st.markdown("**Segment Percentage**")

    st.bar_chart(
        segment_distribution.set_index("Segment_Name")[
            "Customer_Percentage"
        ]
    )


st.divider()


# Segment performance

st.subheader("Segment Performance")

display_metrics = segment_metrics[
    [
        "Segment_Name",
        "Customer_Count",
        "Average_Tenure",
        "Average_Monthly_Charges",
        "Average_Total_Charges",
        "Churn_Rate"
    ]
].copy()

display_metrics["Churn_Rate"] *= 100

st.dataframe(
    display_metrics.style.format({
        "Average_Tenure": "{:.1f} months",
        "Average_Monthly_Charges": "${:,.2f}",
        "Average_Total_Charges": "${:,.2f}",
        "Churn_Rate": "{:.2f}%"
    }),
    use_container_width=True,
    hide_index=True
)


st.divider()


# Segment comparison

st.subheader("Customer Segment Comparison")

comparison_col1, comparison_col2 = st.columns(2)

with comparison_col1:
    st.markdown("**Average Monthly Charges by Segment**")

    st.bar_chart(
        segment_metrics.set_index("Segment_Name")[
            "Average_Monthly_Charges"
        ]
    )

with comparison_col2:
    st.markdown("**Historical Churn Rate by Segment**")

    churn_chart = segment_metrics.set_index("Segment_Name")[
        "Churn_Rate"
    ] * 100

    st.bar_chart(churn_chart)


st.divider()


# Business interpretation

st.subheader("Segment Characteristics and Business Implications")

segment_descriptions = {
    0: {
        "name": "Basic Service, Low-Churn Customers",
        "characteristics": (
            "Lower monthly charges, shorter service bundles, "
            "and the lowest historical churn rate."
        ),
        "strategy": (
            "Focus on service satisfaction and relevant product "
            "education. Avoid unnecessary paid retention incentives."
        )
    },
    1: {
        "name": "High Risk, Short-Tenure Customers",
        "characteristics": (
            "Shorter customer tenure, predominantly month-to-month "
            "contracts, and the highest historical churn rate."
        ),
        "strategy": (
            "Prioritize onboarding, proactive support, service "
            "engagement, and suitable retention offers."
        )
    },
    2: {
        "name": "Established, High-Value Customers",
        "characteristics": (
            "Longer tenure, higher monthly charges, higher cumulative "
            "charges, and moderate historical churn."
        ),
        "strategy": (
            "Protect customer relationships through loyalty initiatives, "
            "service reviews, and targeted retention engagement."
        )
    }
}

for cluster_id, description in segment_descriptions.items():

    with st.expander(description["name"]):

        st.markdown("**Customer Characteristics**")

        st.write(description["characteristics"])

        st.markdown("**Business Implications**")

        st.write(description["strategy"])


st.divider()


# Customer lookup

st.subheader("Customer Segment Lookup")

search_id = st.text_input(
    "Search customer ID",
    placeholder="Enter a customer ID, e.g. 7590-VHVEG"
)

if search_id.strip():

    matching_customers = customer_segments[
        customer_segments["customerID"].str.contains(
            search_id.strip(),
            case=False,
            regex=False
        )
    ]

    if matching_customers.empty:

        st.warning("No matching customer was found.")

    else:

        selected_id = st.selectbox(
            "Select customer",
            matching_customers["customerID"].tolist()
        )

        customer = customer_segments.loc[
            customer_segments["customerID"] == selected_id
        ].iloc[0]

        cluster_id = int(customer["Cluster"])

        st.markdown(f"**Customer ID:** {selected_id}")

        st.metric(
            "Customer Segment",
            SEGMENT_NAMES[cluster_id]
        )

        col4, col5, col6 = st.columns(3)

        col4.metric(
            "Customer Tenure",
            f"{customer['tenure']} months"
        )

        col5.metric(
            "Monthly Charges",
            f"${customer['MonthlyCharges']:,.2f}"
        )

        col6.metric(
            "Historical Churn Status",
            customer["Churn"]
        )

        st.caption(
            "Historical churn status is the recorded outcome in the "
            "dataset, not a prediction of churn."
        )


st.divider()

st.markdown(
    """
    **Methodology**

    Customer segments were developed using KMeans clustering with
    three clusters. Customer identifiers and historical churn labels
    were excluded from the clustering features.

    Segment descriptions are based on observed customer profiles.
    They are descriptive groups, not causal customer classifications.
    """
)
