import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler


def prepare_anomaly_data(df, exclude_columns=None):
    """
    Prepare numerical dataset features
    for machine learning anomaly detection.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    exclude_columns = exclude_columns or []

    # Select numerical features
    numeric_df = df.select_dtypes(
        include="number"
    ).copy()

    # Exclude target variables and identifiers
    numeric_df = numeric_df.drop(
        columns=exclude_columns,
        errors="ignore"
    )

    # Replace infinite values
    numeric_df = numeric_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove completely missing columns
    numeric_df = numeric_df.dropna(
        axis=1,
        how="all"
    )

    # Remove constant features
    constant_columns = [
        column
        for column in numeric_df.columns
        if numeric_df[column].nunique() <= 1
    ]

    numeric_df = numeric_df.drop(
        columns=constant_columns
    )

    if numeric_df.shape[1] == 0:
        raise ValueError(
            "No suitable numerical features available."
        )

    if len(numeric_df) < 5:
        raise ValueError(
            "At least 5 records are required."
        )

    # Handle missing values
    imputer = SimpleImputer(strategy="median")

    imputed_data = imputer.fit_transform(
        numeric_df
    )

    # Scale features
    scaler = RobustScaler()

    scaled_data = scaler.fit_transform(
        imputed_data
    )

    return {
        "processed_data": scaled_data,
        "feature_names": numeric_df.columns.tolist(),
        "original_index": df.index.tolist(),
        "removed_constant_columns": constant_columns,
        "imputer": imputer,
        "scaler": scaler
    }