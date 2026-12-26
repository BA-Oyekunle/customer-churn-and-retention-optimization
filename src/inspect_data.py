from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = PROJECT_ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"


def inspect_dataset():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    df = pd.read_csv(DATA_FILE)

    print("=" * 65)
    print("CUSTOMER CHURN DATASET INSPECTION")
    print("=" * 65)

    print("\n1. DATASET DIMENSIONS")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")

    print("\n2. COLUMN NAMES")
    for column in df.columns:
        print(f"- {column}")

    print("\n3. DATA TYPES")
    print(df.dtypes.to_string())

    print("\n4. FIRST FIVE RECORDS")
    print(df.head().to_string(index=False))

    print("\n5. MISSING VALUES")
    missing = df.isna().sum()
    missing = missing[missing > 0]

    if missing.empty:
        print("No missing values detected by pandas.")
    else:
        print(missing.to_string())

    print("\n6. DUPLICATE RECORDS")
    print(f"Duplicate rows: {df.duplicated().sum():,}")

    print("\n7. CHURN DISTRIBUTION")
    print(df["Churn"].value_counts(dropna=False).to_string())

    print("\nCHURN PERCENTAGES")
    print(
        (df["Churn"].value_counts(normalize=True, dropna=False) * 100)
        .round(2)
        .to_string()
    )

    print("\n" + "=" * 65)
    print("INSPECTION COMPLETE")
    print("=" * 65)


if __name__ == "__main__":
    inspect_dataset()
