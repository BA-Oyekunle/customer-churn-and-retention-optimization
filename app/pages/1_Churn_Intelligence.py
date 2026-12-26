
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd


from app.utils.data_loader import (
    load_cleaned_data,
    load_intervention_recommendations
)


st.set_page_config(
    page_title="Churn Intelligence",
    page_icon="🔍",
    layout="wide"
)


@st.cache_data
def get_churn_data():
    cleaned = load_cleaned_data()
    recommendations = load_intervention_recommendations()

    return cleaned, recommendations


cleaned_data, recommendations = get_churn_data()


st.title("Churn Intelligence")

st.markdown(
    """
    Explore customer level churn predictions, compare model estimates,
    and identify customers requiring retention attention.
    """
)

st.divider()


# Model performance

st.subheader("Model Performance")

performance = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting"
    ],
    "ROC-AUC": [0.8483, 0.8412, 0.8508],
    "PR-AUC": [0.6661, 0.6440, 0.6680]
})

st.dataframe(
    performance.style.format({
        "ROC-AUC": "{:.4f}",
        "PR-AUC": "{:.4f}"
    }),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Performance figures are from the validation cohort. "
    
)

st.divider()


# Risk distribution

st.subheader("Churn Risk Distribution")

risk_distribution = (
    recommendations["Risk_Category"]
    .value_counts()
    .reindex(["Low", "Moderate", "High"], fill_value=0)
)

risk_col1, risk_col2, risk_col3 = st.columns(3)

risk_col1.metric("Low Risk", f"{risk_distribution['Low']:,}")
risk_col2.metric("Moderate Risk", f"{risk_distribution['Moderate']:,}")
risk_col3.metric("High Risk", f"{risk_distribution['High']:,}")

st.bar_chart(risk_distribution)


st.divider()


# Customer search

st.subheader("Individual Customer Investigation")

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
    st.warning("No matching customer was found in the prediction cohort.")

else:
    selected_customer_id = st.selectbox(
        "Select customer",
        matching_customers["customerID"].tolist()
    )

    customer = recommendations.loc[
        recommendations["customerID"] == selected_customer_id
    ].iloc[0]

    customer_profile = cleaned_data.loc[
        cleaned_data["customerID"] == selected_customer_id
    ].iloc[0]

    st.markdown(f"**Customer ID:** {selected_customer_id}")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Consensus Churn Probability",
        f"{customer['Consensus_Churn_Probability']:.2%}"
    )

    col2.metric(
        "Risk Classification",
        customer["Risk_Category"]
    )

    col3.metric(
        "Customer Segment",
        customer["Customer_Segment"]
    )

    st.markdown("#### Model-specific churn probabilities")

    probability_data = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest",
            "Gradient Boosting"
        ],
        "Churn Probability": [
            customer["Logistic Regression_Churn_Probability"],
            customer["Random Forest_Churn_Probability"],
            customer["Gradient Boosting_Churn_Probability"]
        ]
    })

    st.bar_chart(
        probability_data.set_index("Model")
    )

    st.markdown("#### Customer Profile")

    profile_columns = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
        "Contract",
        "InternetService",
        "PaymentMethod",
        "OnlineSecurity",
        "TechSupport",
        "MonthlyCharges",
        "TotalCharges"
    ]

    profile = customer_profile[profile_columns].to_frame(
        name="Customer Value"
    )

    st.dataframe(profile, use_container_width=True)

    st.markdown("#### Retention Assessment")

    col4, col5 = st.columns(2)

    col4.metric(
        "Recommended Intervention",
        customer["Recommended_Intervention"]
    )

    col5.metric(
        "Intervention Priority",
        customer["Intervention_Priority"]
    )

    col6, col7 = st.columns(2)

    col6.metric(
        "Estimated Expected Net Value",
        f"${customer['Consensus_Expected_Net_Value']:,.2f}"
    )

    col7.metric(
        "Intervention Cost",
        f"${customer['Intervention_Cost']:,.2f}"
    )

    st.caption(
        "Financial values are illustrative estimates based on "
        "the project's retention assumptions."
    )


st.divider()


# Customer prioritization

st.subheader("Customer Prioritization")

priority_customers = recommendations.sort_values(
    "Consensus_Expected_Net_Value",
    ascending=False
)

display_columns = [
    "customerID",
    "Consensus_Churn_Probability",
    "Risk_Category",
    "Customer_Segment",
    "Recommended_Intervention",
    "Intervention_Cost",
    "Consensus_Expected_Net_Value"
]

st.dataframe(
    priority_customers[display_columns].style.format({
        "Consensus_Churn_Probability": "{:.2%}",
        "Intervention_Cost": "${:,.2f}",
        "Consensus_Expected_Net_Value": "${:,.2f}"
    }),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Customer prioritization is based on estimated expected net value, "
    "not churn probability alone. Only the 1,127 validation "
    "customers are included."
)
