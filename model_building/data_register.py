import os
import sys
import pandas as pd

DATA_PATH = "data/tourism.csv"

EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome"
]

def register_and_validate_data(path: str):
    if not os.path.exists(path):
        print(f"ERROR: Dataset not found at {path}")
        sys.exit(1)

    df = pd.read_csv(path)
    print("=== DATA REGISTRATION & VALIDATION SUMMARY ===")
    print(f"File Path       : {path}")
    print(f"Dataset Shape   : {df.shape[0]} rows x {df.shape[1]} columns")

    # Validate expected columns
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    extra_cols = [col for col in df.columns if col not in EXPECTED_COLUMNS]

    if missing_cols:
        print(f"ERROR: Missing expected columns: {missing_cols}")
        sys.exit(1)
    else:
        print("Schema Check    : PASSED (All expected columns are present)")

    if extra_cols:
        print(f"Extra Columns   : {extra_cols} (will be handled in Data Preparation)")

    # Data quality summary
    print(f"Missing Values  : {df.isnull().sum().sum()}")
    print(f"Duplicate Rows  : {df.duplicated().sum()}")
    print("\nTarget Variable Distribution (ProdTaken):")
    print(df["ProdTaken"].value_counts(normalize=True).round(4).to_string())
    print("\nCategorical Columns Unique Values:")
    for col in df.select_dtypes(include="object").columns:
        print(f"  - {col}: {df[col].unique().tolist()}")
    print("==============================================")

if __name__ == "__main__":
    register_and_validate_data(DATA_PATH)
