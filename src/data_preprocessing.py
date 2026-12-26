from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_FILE = PROCESSED_DIR / "telco_customer_churn_cleaned.csv"


def preprocess_data():
    print("=" * 65)
    print("CUSTOMER CHURN DATA PREPROCESSING")
    print("=" * 65)

    df = pd.read_csv(RAW_FILE)

    original_rows = len(df)

    # Convert TotalCharges to numeric.
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"].astype("string").str.strip(),
        errors="coerce"
    )

    # Only impute missing TotalCharges for zero-tenure customers.
    zero_tenure_missing = (
        df["tenure"].eq(0) & df["TotalCharges"].isna()
    )

    df.loc[zero_tenure_missing, "TotalCharges"] = 0.0

    # Validate the imputation.
    print("\n1. IMPUTATION SUMMARY")
    print(f"Values imputed: {zero_tenure_missing.sum()}")
    print("Imputation value: 0.0")
    print("Reason: Customers have zero recorded tenure.")

    # Check for remaining missing values.
    print("\n2. MISSING VALUE CHECK")
    missing_values = df.isna().sum()
    missing_values = missing_values[missing_values > 0]

    if missing_values.empty:
        print("No missing values remain.")
    else:
        print(missing_values.to_string())
        raise ValueError("Unexpected missing values remain.")

    # Check data types.
    print("\n3. DATA TYPE CHECK")
    print(f"TotalCharges: {df['TotalCharges'].dtype}")

    # Confirm records were preserved.
    print("\n4. RECORD PRESERVATION")
    print(f"Original records: {original_rows:,}")
    print(f"Processed records: {len(df):,}")

    if len(df) != original_rows:
        raise ValueError("The preprocessing process changed row count.")

    # Save processed dataset.
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("\n5. OUTPUT")
    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Processed dataset shape: {df.shape}")

    print("\nPREPROCESSING COMPLETED SUCCESSFULLY")


if __name__ == "__main__":
    preprocess_data()
