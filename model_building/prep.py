import os
import pandas as pd
from sklearn.model_selection import train_test_split

RAW_DATA_PATH = "data/tourism.csv"
OUTPUT_DIR = "data"
TARGET_COL = "ProdTaken"

def prepare_data():
    df = pd.read_csv(RAW_DATA_PATH)
    print(f"Loaded raw dataset: {df.shape}")

    cols_to_drop = [col for col in ["Unnamed: 0", "CustomerID"] if col in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)
    print(f"Dropped unnecessary columns: {cols_to_drop}")

    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
    if "MaritalStatus" in df.columns:
        df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})
    if "Occupation" in df.columns:
        df["Occupation"] = df["Occupation"].replace({"Free Lancer": "Freelancer"})

    # Handle any future missing values defensively (for CI/CD robustness)
    for col in df.select_dtypes(include=["int64", "float64"]).columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].median(), inplace=True)
    for col in df.select_dtypes(include=["object"]).columns:
        if df[col].isnull().any():
            df[col].fillna(df[col].mode()[0], inplace=True)

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    X_train.to_csv(os.path.join(OUTPUT_DIR, "Xtrain.csv"), index=False)
    X_test.to_csv(os.path.join(OUTPUT_DIR, "Xtest.csv"), index=False)
    y_train.to_csv(os.path.join(OUTPUT_DIR, "ytrain.csv"), index=False)
    y_test.to_csv(os.path.join(OUTPUT_DIR, "ytest.csv"), index=False)

    print("Data preparation complete. Saved splits:")
    print(f"  - Xtrain: {X_train.shape}, ytrain: {y_train.shape}")
    print(f"  - Xtest : {X_test.shape}, ytest : {y_test.shape}")

if __name__ == "__main__":
    prepare_data()
