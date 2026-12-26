from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"


def audit_data_quality():
    df = pd.read_csv(DATA_FILE)

    print("=" * 65)
    print("DATA QUALITY AUDIT")
    print("=" * 65)

    # Check TotalCharges for blank or whitespace-only values.
    total_charges = df["TotalCharges"].astype("string")
    blank_mask = total_charges.str.strip().eq("")

    print("\n1. TOTAL CHARGES INSPECTION")
    print(f"Original data type: {df['TotalCharges'].dtype}")
    print(f"Blank or whitespace values: {blank_mask.sum()}")

    # Test numeric conversion without modifying the original dataset.
    numeric_charges = pd.to_numeric(
        total_charges.str.strip(),
        errors="coerce"
    )

    invalid_mask = numeric_charges.isna()

    print(f"Values that cannot be converted to numbers: {invalid_mask.sum()}")

    if invalid_mask.any():
        print("\nAffected records:")
        print(
            df.loc[
                invalid_mask,
                ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
            ].to_string(index=False)
        )

    # Examine zero-tenure customers.
    zero_tenure = df["tenure"].eq(0)

    print("\n2. ZERO-TENURE CUSTOMERS")
    print(f"Number of zero-tenure customers: {zero_tenure.sum()}")

    if zero_tenure.any():
        print(
            df.loc[
                zero_tenure,
                ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
            ].to_string(index=False)
        )

    # Check unique customer identifiers.
    print("\n3. CUSTOMER IDENTIFIER CHECK")
    print(f"Unique customer IDs: {df['customerID'].nunique()}")
    print(f"Duplicate customer IDs: {df['customerID'].duplicated().sum()}")

    # Check categorical values.
    print("\n4. CATEGORICAL VALUE COUNTS")

    categorical_columns = [
        "gender",
        "Partner",
        "Dependents",
        "InternetService",
        "Contract",
        "PaymentMethod",
        "Churn",
    ]

    for column in categorical_columns:
        print(f"\n{column}:")
        print(df[column].value_counts(dropna=False).to_string())

    # Check numerical ranges.
    print("\n5. NUMERICAL VARIABLE SUMMARY")
    print(
        df[["SeniorCitizen", "tenure", "MonthlyCharges"]]
        .describe()
        .round(2)
        .to_string()
    )

    print("\n" + "=" * 65)
    print("DATA QUALITY AUDIT COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    audit_data_quality()
