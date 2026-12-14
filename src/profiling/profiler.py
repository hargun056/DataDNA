import pandas as pd
import numpy as np


def detect_column_type(series):
    """
    Determine a high-level semantic type for a column.
    """

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    unique_ratio = series.nunique(dropna=True) / max(len(series), 1)

    if unique_ratio < 0.05:
        return "categorical"

    return "text"


def profile_dataset(df):
    """
    Generate a structured profile of the dataset.
    """

    rows, columns = df.shape

    missing_cells = int(df.isna().sum().sum())
    total_cells = rows * columns

    missing_percentage = (
        (missing_cells / total_cells) * 100
        if total_cells > 0
        else 0
    )

    duplicate_rows = int(df.duplicated().sum())

    column_profiles = []

    for column in df.columns:

        series = df[column]

        column_profiles.append({
            "column": column,
            "dtype": str(series.dtype),
            "semantic_type": detect_column_type(series),
            "missing_count": int(series.isna().sum()),
            "missing_percentage": round(
                series.isna().mean() * 100, 2
            ),
            "unique_values": int(series.nunique(dropna=True)),
            "duplicate_values": int(
                series.duplicated().sum()
            ),
            "constant": series.nunique(dropna=False) <= 1
        })

    profile = {
        "rows": rows,
        "columns": columns,
        "missing_cells": missing_cells,
        "missing_percentage": round(missing_percentage, 2),
        "duplicate_rows": duplicate_rows,
        "column_profiles": column_profiles
    }

    return profile