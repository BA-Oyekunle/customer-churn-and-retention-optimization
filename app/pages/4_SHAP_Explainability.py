
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from app.utils.data_loader import (
    load_shap_importance,
    load_shap_values,
    load_feature_importance,
    load_intervention_recommendations
)


st.set_page_config(
    page_title="SHAP Explainability",
    page_icon="🧠",
    layout="wide"
)


@st.cache_data
def get_explainability_data():
    shap_importance = load_shap_importance()
    shap_values = load_shap_values()
    permutation_importance = load_feature_importance()
    recommendations = load_intervention_recommendations()

    return (
        shap_importance,
        shap_values,
        permutation_importance,
        recommendations
    )


(
    shap_importance,
    shap_values,
    permutation_importance,
    recommendations
) = get_explainability_data()


st.title("SHAP Explainability")

st.markdown(
    """
    Understand how customer characteristics influence churn model
    predictions through global feature importance and individual
    customer level explanations.
    """
)

st.caption(
    "SHAP explanations are based on the Gradient Boosting model "
    "and its uncalibrated decision function. They explain the model's "
    "raw output, not calibrated churn probabilities directly."
)

st.divider()


# Global SHAP importance

st.subheader("Global Feature Importance")

top_n = st.slider(
    "Number of features to display",
    min_value=5,
    max_value=30,
    value=15
)

global_importance = shap_importance.sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
).head(top_n)

st.bar_chart(
    global_importance.set_index("Feature")[
        "Mean_Absolute_SHAP"
    ]
)

st.dataframe(
    global_importance.style.format({
        "Mean_Absolute_SHAP": "{:.5f}"
    }),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Mean absolute SHAP values measure the average magnitude of "
    "feature contributions. Larger values indicate greater influence "
    "on the model's raw output."
)


st.divider()


# Permutation importance

st.subheader("Permutation Feature Importance")

available_models = sorted(
    permutation_importance["Model"].unique().tolist()
)

selected_model = st.selectbox(
    "Select model",
    available_models
)

model_importance = permutation_importance[
    permutation_importance["Model"] == selected_model
].sort_values(
    "Importance_Mean",
    ascending=False
).head(top_n)

st.bar_chart(
    model_importance.set_index("Feature")[
        "Importance_Mean"
    ]
)

st.dataframe(
    model_importance.style.format({
        "Importance_Mean": "{:.5f}",
        "Importance_Std": "{:.5f}"
    }),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Permutation importance measures the reduction in validation "
    "Average Precision when a feature is shuffled. It complements "
    "SHAP by evaluating predictive performance sensitivity."
)


st.divider()


# Individual customer explanation

st.subheader("Individual Customer Explanation")

search_id = st.text_input(
    "Search customer ID",
    placeholder="Enter a customer ID, e.g. 0107-YHINA"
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

    st.warning(
        "No matching customer was found in the validation cohort."
    )

else:

    selected_customer = st.selectbox(
        "Select customer",
        matching_customers["customerID"].tolist()
    )

    customer = recommendations.loc[
        recommendations["customerID"] == selected_customer
    ].iloc[0]

    shap_customer = shap_values.loc[
        shap_values["customerID"] == selected_customer
    ]

    if shap_customer.empty:

        st.warning("SHAP explanation is unavailable for this customer.")

    else:

        customer_shap = shap_customer.drop(
            columns=["customerID"]
        ).iloc[0]

        individual_importance = (
            customer_shap.abs()
            .sort_values(ascending=False)
            .head(top_n)
        )

        explanation_col1, explanation_col2 = st.columns(2)

        with explanation_col1:

            st.metric(
                "Calibrated Churn Probability",
                f"{customer['Gradient Boosting_Churn_Probability']:.2%}"
            )

        with explanation_col2:

            st.metric(
                "Consensus Churn Probability",
                f"{customer['Consensus_Churn_Probability']:.2%}"
            )

        st.markdown("#### Strongest Individual Feature Contributions")

        individual_chart = pd.DataFrame({
            "Feature": individual_importance.index,
            "Absolute SHAP Value": individual_importance.values
        })

        st.bar_chart(
            individual_chart.set_index("Feature")
        )

        st.markdown("#### Direction of Feature Contributions")

        contribution_data = pd.DataFrame({
            "Feature": customer_shap.index,
            "SHAP Value": customer_shap.values
        })

        contribution_data["Direction"] = contribution_data[
            "SHAP Value"
        ].apply(
            lambda value: (
                "Increases model output"
                if value > 0
                else "Decreases model output"
                if value < 0
                else "No contribution"
            )
        )

        contribution_data["Absolute Value"] = (
            contribution_data["SHAP Value"].abs()
        )

        contribution_data = contribution_data.sort_values(
            "Absolute Value",
            ascending=False
        )

        st.dataframe(
            contribution_data[
                ["Feature", "SHAP Value", "Direction"]
            ].style.format({
                "SHAP Value": "{:+.5f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Positive SHAP contributions increase the Gradient Boosting "
            "model's raw output, while negative contributions decrease it. "
            "They are not percentage-point changes in calibrated churn risk."
        )


st.divider()


# Saved SHAP figures

st.subheader("Saved SHAP Analysis Visualizations")

FIGURE_PATH = PROJECT_ROOT / "reports" / "figures"

figure_files = {
    "Global SHAP Summary": "global_shap_summary.png",
    "SHAP Feature Importance": "shap_feature_importance.png",
    "Individual Customer Explanation": "individual_customer_shap.png"
}

for title, filename in figure_files.items():

    figure_file = FIGURE_PATH / filename

    if figure_file.exists():

        with st.expander(title):

            st.image(
                str(figure_file),
                use_container_width=True
            )

    else:

        st.warning(f"Figure not found: {filename}")


st.divider()


st.markdown(
    """
    **Interpretation and limitations**

    - SHAP explains feature contributions to the Gradient Boosting
      model's raw output.
    - The calibrated churn probability is displayed separately.
    - Permutation importance compares feature dependence across models.
    - Feature contributions describe model behaviour, not causal
      relationships.
    - Correlated features may share or redistribute importance.
    - The explanations are available for the 1,127 validation-cohort
      customers, not the entire historical dataset.
    """
)
