"""Preprocess the synthetic financial transactions dataset.

Steps performed:
1. Load CSV dataset
2. Handle missing values and fix dtypes
3. Encode categorical features:
   - One-hot encode `type`
   - Ordinal encode account IDs (nameOrig, nameDest)
4. Scale numerical features with StandardScaler
5. Split data into train / val / test (stratified by `isFraud`)
6. Persist processed splits as Parquet files for efficient downstream use

Run:
$ python preprocess_data.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

DATA_PATH = Path("data/Synthetic_Financial_datasets_log.csv")
OUTPUT_DIR = Path("data")
RANDOM_STATE = 42
TEST_SIZE = 0.2  # 80/20 initial split; val/test = 10% each after second split


def load_dataset(path: Path) -> pd.DataFrame:
    """Load the raw CSV dataset and perform initial inspection."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path.absolute()}")
    df = pd.read_csv(path)
    print("Loaded dataset with shape", df.shape)
    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values and coerce correct dtypes."""
    # Numeric columns that may contain NaNs
    numeric_cols = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]

    # Fill numeric NaNs with zeros (dataset uses 0 to denote missing balances)
    df[numeric_cols] = df[numeric_cols].fillna(0.0)

    # Ensure numeric dtype
    df[numeric_cols] = df[numeric_cols].astype(float)

    # Targets to integer
    df["isFraud"] = df["isFraud"].astype(int)
    df["isFlaggedFraud"] = df["isFlaggedFraud"].astype(int)

    return df


def build_preprocessing_pipeline(df: pd.DataFrame) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer that preprocesses the dataset."""
    categorical_low_card = ["type"]
    categorical_high_card = ["nameOrig", "nameDest"]
    numeric_cols = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat_low",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_low_card,
            ),
            (
                "cat_high",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical_high_card,
            ),
            ("num", StandardScaler(), numeric_cols),
        ],
        remainder="drop",
    )
    preprocessor.fit(df)
    return preprocessor


def apply_preprocessing(preprocessor: ColumnTransformer, df: pd.DataFrame) -> pd.DataFrame:
    """Apply fitted preprocessing pipeline and return a DataFrame."""
    # ColumnTransformer outputs numpy array; get feature names for low-card OHE
    low_card_names = preprocessor.named_transformers_["cat_low"].get_feature_names_out(["type"])
    high_card_names = ["nameOrig_enc", "nameDest_enc"]
    numeric_cols = [
        "amount_scaled",
        "oldbalanceOrg_scaled",
        "newbalanceOrig_scaled",
        "oldbalanceDest_scaled",
        "newbalanceDest_scaled",
    ]

    columns_out = list(low_card_names) + high_card_names + numeric_cols
    X_transformed = preprocessor.transform(df)
    X_df = pd.DataFrame(X_transformed, columns=columns_out, index=df.index)
    X_df["isFraud"] = df["isFraud"].values  # append target for convenience
    return X_df


def split_and_save(df: pd.DataFrame, out_dir: Path) -> None:
    """Split into train/val/test and write to Parquet files."""
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df, temp_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["isFraud"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, random_state=RANDOM_STATE, stratify=temp_df["isFraud"]
    )

    train_df.to_parquet(out_dir / "train.parquet", index=False)
    val_df.to_parquet(out_dir / "val.parquet", index=False)
    test_df.to_parquet(out_dir / "test.parquet", index=False)

    print("Saved preprocessed splits to", out_dir.resolve())


def main() -> None:
    df_raw = load_dataset(DATA_PATH)
    df_clean = clean_dataframe(df_raw)
    preprocessor = build_preprocessing_pipeline(df_clean)
    df_processed = apply_preprocessing(preprocessor, df_clean)
    split_and_save(df_processed, OUTPUT_DIR)


if __name__ == "__main__":
    main()
