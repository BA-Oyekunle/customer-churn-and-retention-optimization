from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_FILE = DATA_DIR / "Telco-Customer-Churn.csv"

DATA_URL = (
    "https://raw.githubusercontent.com/IBM/"
    "telco-customer-churn-on-icp4d/master/data/"
    "Telco-Customer-Churn.csv"
)


def download_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        print(f"Dataset already exists: {OUTPUT_FILE}")
        print("No file was overwritten.")
        return

    temporary_file = OUTPUT_FILE.with_suffix(".tmp")

    try:
        print("Downloading IBM Telco Customer Churn dataset...")

        request = Request(
            DATA_URL,
            headers={"User-Agent": "Customer-Churn-Portfolio-Project"},
        )

        with urlopen(request, timeout=60) as response:
            content = response.read()

        temporary_file.write_bytes(content)

        df = pd.read_csv(temporary_file)

        if df.shape != (7043, 21):
            raise ValueError(
                f"Unexpected dataset shape: {df.shape}. "
                "Expected 7043 rows and 21 columns."
            )

        if "Churn" not in df.columns:
            raise ValueError("The required Churn column is missing.")

        temporary_file.replace(OUTPUT_FILE)

        print("\nDataset downloaded and validated successfully.")
        print(f"Location: {OUTPUT_FILE}")
        print(f"Rows: {df.shape[0]:,}")
        print(f"Columns: {df.shape[1]}")
        print(f"File size: {OUTPUT_FILE.stat().st_size:,} bytes")

    except Exception as error:
        if temporary_file.exists():
            temporary_file.unlink()

        print(f"\nDataset download failed: {error}")
        raise


if __name__ == "__main__":
    download_dataset()
