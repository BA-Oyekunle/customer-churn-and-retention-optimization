def calculate_executive_metrics(cleaned_data, recommendations):
    total_customers = len(cleaned_data)

    churn_rate = (
        cleaned_data["Churn"].eq("Yes").mean() * 100
    )

    average_monthly_revenue = cleaned_data["MonthlyCharges"].mean()

    predicted_high_risk = (
        recommendations["Risk_Category"].eq("High").sum()
    )

    average_customer_value = (
        recommendations["Customer_Contribution_Value"].mean()
    )

    retention_budget = recommendations.loc[
        recommendations["Intervention_Eligible"],
        "Intervention_Cost"
    ].sum()

    return {
        "total_customers": total_customers,
        "historical_churn_rate": churn_rate,
        "predicted_high_risk_customers": predicted_high_risk,
        "average_monthly_revenue": average_monthly_revenue,
        "average_customer_value": average_customer_value,
        "estimated_retention_budget": retention_budget
    }


def calculate_segment_metrics(customer_segments):
    return (
        customer_segments.groupby("Cluster")
        .agg(
            Customer_Count=("customerID", "nunique"),
            Average_Tenure=("tenure", "mean"),
            Average_Monthly_Charges=("MonthlyCharges", "mean"),
            Average_Total_Charges=("TotalCharges", "mean"),
            Churn_Rate=("Churn_Flag", "mean")
        )
        .reset_index()
    )