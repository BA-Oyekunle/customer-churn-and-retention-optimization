
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.utils.data_loader import (
    load_budget_optimization,
    load_segment_allocation,
)


st.set_page_config(
    page_title="Budget Optimization",
    page_icon="💰",
    layout="wide",
)

st.title("Budget Optimization")
st.caption(
    "Evaluate retention intervention capacity, estimated financial returns, "
    "and customer segment allocation."
)

st.info(
    "Scope: These scenarios are based on the 1,127 customer validation cohort. "
    "Financial values are model based estimates under the project's stated "
    "retention and contribution assumptions, not realized campaign results."
)


@st.cache_data
def prepare_budget_data():
    budget = load_budget_optimization().copy()
    allocation = load_segment_allocation().copy()

    budget["Budget_Scenario"] = budget["Budget_Scenario"].astype(str)
    allocation["Budget_Scenario"] = allocation[
        "Budget_Scenario"
    ].astype(str)

    return budget, allocation


budget_data, allocation_data = prepare_budget_data()


# Validate the expected data structure.
required_budget_columns = {
    "Budget_Scenario",
    "Customer_Capacity",
    "Selected_Customers",
    "Intervention_Spend",
    "Expected_Contribution_Value",
    "Expected_Net_Value",
    "Unused_Capacity",
    "Net_Value_Per_Spend",
}

required_allocation_columns = {
    "Customer_Segment",
    "Selected_Customers",
    "Expected_Net_Value",
    "Budget_Scenario",
}

missing_budget = required_budget_columns - set(budget_data.columns)
missing_allocation = required_allocation_columns - set(
    allocation_data.columns
)

if missing_budget or missing_allocation:
    st.error(
        f"Missing budget columns: {sorted(missing_budget)}. "
        f"Missing allocation columns: {sorted(missing_allocation)}."
    )
    st.stop()

if budget_data.empty:
    st.warning("No budget optimization results are available.")
    st.stop()


# Scenario selection.
scenario_options = budget_data["Budget_Scenario"].tolist()

selected_scenario = st.selectbox(
    "Select intervention capacity scenario",
    options=scenario_options,
    index=len(scenario_options) - 1,
)

scenario = budget_data.loc[
    budget_data["Budget_Scenario"] == selected_scenario
].iloc[0]


st.subheader("Selected Scenario")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Selected Customers",
    f"{int(scenario['Selected_Customers']):,}",
)

col2.metric(
    "Intervention Spend",
    f"${scenario['Intervention_Spend']:,.2f}",
)

col3.metric(
    "Expected Contribution",
    f"${scenario['Expected_Contribution_Value']:,.2f}",
)

col4.metric(
    "Expected Net Value",
    f"${scenario['Expected_Net_Value']:,.2f}",
)


st.divider()


# Overall scenario comparison.
st.subheader("Retention Budget Scenario Comparison")

comparison_columns = [
    "Budget_Scenario",
    "Customer_Capacity",
    "Selected_Customers",
    "Intervention_Spend",
    "Expected_Contribution_Value",
    "Expected_Net_Value",
    "Unused_Capacity",
    "Net_Value_Per_Spend",
]

comparison = budget_data[comparison_columns].copy()

comparison = comparison.rename(
    columns={
        "Budget_Scenario": "Scenario",
        "Customer_Capacity": "Capacity",
        "Selected_Customers": "Selected Customers",
        "Intervention_Spend": "Intervention Spend",
        "Expected_Contribution_Value": "Expected Contribution",
        "Expected_Net_Value": "Expected Net Value",
        "Unused_Capacity": "Unused Capacity",
        "Net_Value_Per_Spend": "Net Value per Dollar Spent",
    }
)

st.dataframe(
    comparison.style.format(
        {
            "Capacity": "{:,.0f}",
            "Selected Customers": "{:,.0f}",
            "Intervention Spend": "${:,.2f}",
            "Expected Contribution": "${:,.2f}",
            "Expected Net Value": "${:,.2f}",
            "Unused Capacity": "{:,.0f}",
            "Net Value per Dollar Spent": "${:.3f}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)


# Compare financial outcomes.
left, right = st.columns(2)

with left:
    st.markdown("**Expected Net Value by Scenario**")

    net_value_chart = px.bar(
        budget_data,
        x="Budget_Scenario",
        y="Expected_Net_Value",
        labels={
            "Budget_Scenario": "Capacity Scenario",
            "Expected_Net_Value": "Expected Net Value ($)",
        },
        text_auto=".2s",
    )

    net_value_chart.update_layout(
        showlegend=False,
        xaxis_title="Capacity Scenario",
        yaxis_title="Expected Net Value ($)",
    )

    st.plotly_chart(net_value_chart, use_container_width=True)

with right:
    st.markdown("**Intervention Spend vs Expected Contribution**")

    financial_comparison = budget_data.melt(
        id_vars="Budget_Scenario",
        value_vars=[
            "Intervention_Spend",
            "Expected_Contribution_Value",
        ],
        var_name="Financial_Metric",
        value_name="Amount",
    )

    financial_comparison["Financial_Metric"] = (
        financial_comparison["Financial_Metric"].replace(
            {
                "Intervention_Spend": "Intervention Spend",
                "Expected_Contribution_Value": "Expected Contribution",
            }
        )
    )

    financial_chart = px.bar(
        financial_comparison,
        x="Budget_Scenario",
        y="Amount",
        color="Financial_Metric",
        barmode="group",
        labels={
            "Budget_Scenario": "Capacity Scenario",
            "Amount": "Amount ($)",
            "Financial_Metric": "Metric",
        },
        text_auto=".2s",
    )

    financial_chart.update_layout(
        xaxis_title="Capacity Scenario",
        yaxis_title="Amount ($)",
        legend_title="Financial Metric",
    )

    st.plotly_chart(financial_chart, use_container_width=True)


st.divider()


# Return efficiency.
st.subheader("Retention Investment Efficiency")

efficiency_chart = px.bar(
    budget_data,
    x="Budget_Scenario",
    y="Net_Value_Per_Spend",
    labels={
        "Budget_Scenario": "Capacity Scenario",
        "Net_Value_Per_Spend": "Net Value per Dollar Spent",
    },
    text_auto=".3f",
)

efficiency_chart.update_layout(
    showlegend=False,
    xaxis_title="Capacity Scenario",
    yaxis_title="Net Value per Dollar Spent",
)

st.plotly_chart(efficiency_chart, use_container_width=True)

st.caption(
    "Net value per dollar spent is calculated as expected net value divided "
    "by intervention spend. It measures estimated net return relative to "
    "the intervention budget."
)


# Marginal value between scenarios.
st.subheader("Marginal Budget Expansion Analysis")

ordered_budget = budget_data.sort_values(
    "Customer_Capacity"
).reset_index(drop=True)

if len(ordered_budget) > 1:
    marginal_rows = []

    for index in range(1, len(ordered_budget)):
        previous = ordered_budget.iloc[index - 1]
        current = ordered_budget.iloc[index]

        additional_customers = (
            current["Selected_Customers"]
            - previous["Selected_Customers"]
        )

        additional_spend = (
            current["Intervention_Spend"]
            - previous["Intervention_Spend"]
        )

        additional_net_value = (
            current["Expected_Net_Value"]
            - previous["Expected_Net_Value"]
        )

        marginal_rows.append(
            {
                "Expansion": (
                    f"{previous['Budget_Scenario']} to "
                    f"{current['Budget_Scenario']}"
                ),
                "Additional Customers": additional_customers,
                "Additional Spend": additional_spend,
                "Additional Expected Net Value": additional_net_value,
                "Net Value per Additional Dollar": (
                    additional_net_value / additional_spend
                    if additional_spend != 0
                    else 0
                ),
            }
        )

    marginal_analysis = pd.DataFrame(marginal_rows)

    st.dataframe(
        marginal_analysis.style.format(
            {
                "Additional Customers": "{:,.0f}",
                "Additional Spend": "${:,.2f}",
                "Additional Expected Net Value": "${:,.2f}",
                "Net Value per Additional Dollar": "${:.3f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Marginal analysis measures the incremental estimated financial "
        "value associated with moving from one capacity scenario to the next."
    )


st.divider()


# Customer segment allocation.
st.subheader("Customer Segment Allocation")

scenario_allocation = allocation_data.loc[
    allocation_data["Budget_Scenario"] == selected_scenario
].copy()

if scenario_allocation.empty:
    st.warning(
        "No segment allocation records are available for this scenario."
    )
else:
    segment_left, segment_right = st.columns(2)

    with segment_left:
        allocation_chart = px.bar(
            scenario_allocation,
            x="Customer_Segment",
            y="Selected_Customers",
            labels={
                "Customer_Segment": "Customer Segment",
                "Selected_Customers": "Selected Customers",
            },
            text_auto=True,
        )

        allocation_chart.update_layout(
            showlegend=False,
            xaxis_title="Customer Segment",
            yaxis_title="Selected Customers",
        )

        st.plotly_chart(
            allocation_chart,
            use_container_width=True,
        )

    with segment_right:
        segment_value_chart = px.bar(
            scenario_allocation,
            x="Customer_Segment",
            y="Expected_Net_Value",
            labels={
                "Customer_Segment": "Customer Segment",
                "Expected_Net_Value": "Expected Net Value ($)",
            },
            text_auto=".2s",
        )

        segment_value_chart.update_layout(
            showlegend=False,
            xaxis_title="Customer Segment",
            yaxis_title="Expected Net Value ($)",
        )

        st.plotly_chart(
            segment_value_chart,
            use_container_width=True,
        )

    st.dataframe(
        scenario_allocation.rename(
            columns={
                "Customer_Segment": "Customer Segment",
                "Selected_Customers": "Selected Customers",
                "Expected_Net_Value": "Expected Net Value",
            }
        ).style.format(
            {
                "Selected Customers": "{:,.0f}",
                "Expected Net Value": "${:,.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )


st.divider()


# Business interpretation.
st.subheader("Business Interpretation")

best_efficiency = budget_data.loc[
    budget_data["Net_Value_Per_Spend"].idxmax()
]

best_net_value = budget_data.loc[
    budget_data["Expected_Net_Value"].idxmax()
]

st.markdown(
    f"""
- **Highest investment efficiency:** {best_efficiency['Budget_Scenario']} 
    capacity scenario, with approximately 
    ${best_efficiency['Net_Value_Per_Spend']:.3f} in estimated net value 
    per dollar spent.
- **Highest total expected net value:** {best_net_value['Budget_Scenario']} 
    capacity scenario, generating an estimated 
    ${best_net_value['Expected_Net_Value']:,.2f}.
- **Capacity utilization:** The selected scenario uses 
    {int(scenario['Selected_Customers']):,} customer slots, with 
    {int(scenario['Unused_Capacity']):,} unused slots.
"""
)

st.warning(
    "Interpretation: The scenario with the highest total expected net value "
    "may differ from the scenario with the highest return per dollar spent. "
    "The appropriate capacity decision depends on available budget, risk "
    "tolerance, and the reliability of the underlying assumptions."
)


with st.expander("Financial assumptions and limitations"):
    st.markdown(
        """
        - Retention success probability: 20%.
        - Intervention cost: $30 per selected customer.
        - Remaining customer lifetime assumption: 12 months.
        - Contribution margin: 40%.
        - Expected contribution is model-based, not observed revenue.
        - Historical churn labels are retrospective and do not establish
          future retention outcomes.
        - The experimentation results in this project are simulated.
        - The analysis covers the validation cohort, not all 7,043 customers.
        - Different intervention types are evaluated using shared economic
          assumptions. Their actual costs and effectiveness may differ.
        """
    )

st.caption(
    "Customer Churn and Retention Optimization | Budget Optimization"
)
