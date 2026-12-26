from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
PROCESSED_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "telco_customer_churn_cleaned.csv"
)


def validate_dataset():
    raw_df = pd.read_csv(RAW_FILE)
    df = pd.read_csv(PROCESSED_FILE)

    print("=" * 65)
    print("PROCESSED DATASET VALIDATION")
    print("=" * 65)

    checks = {
        "Processed file exists": PROCESSED_FILE.exists(),
        "Expected row count": len(df) == 7043,
        "Expected column count": len(df.columns) == 21,
        "No duplicate customer IDs": df["customerID"].is_unique,
        "No missing values": not df.isna().any().any(),
        "TotalCharges is numeric": pd.api.types.is_numeric_dtype(
            df["TotalCharges"]
        ),
        "All original customer IDs preserved": set(
            raw_df["customerID"]
        ) == set(df["customerID"]),
        "All zero-tenure charges are zero": (
            df.loc[df["tenure"].eq(0), "TotalCharges"].eq(0).all()
        ),
    }

    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        print(f"{status}: {name}")

    print("\nDATASET SUMMARY")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Churned customers: {(df['Churn'] == 'Yes').sum():,}")
    print(f"Retained customers: {(df['Churn'] == 'No').sum():,}")
    print(f"Churn rate: {(df['Churn'] == 'Yes').mean() * 100:.2f}%")

    failed_checks = [name for name, passed in checks.items() if not passed]

    print("\n" + "=" * 65)

    if failed_checks:
        raise AssertionError(
            "Validation failed: " + ", ".join(failed_checks)
        )

    print("ALL VALIDATION CHECKS PASSED")
    print("=" * 65)


if __name__ == "__main__":
    validate_dataset()
