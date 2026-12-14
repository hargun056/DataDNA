import pandas as pd
import numpy as np


def analyze_missingness(df):
    """
    Analyze missing values across a dataset.

    Returns detailed column-level missingness information.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty or len(df.columns) == 0:
        raise ValueError("Dataset is empty.")

    results = []

    for column in df.columns:

        missing_count = int(df[column].isna().sum())

        total_rows = len(df)

        missing_percentage = (
            missing_count / total_rows
        ) * 100

        if missing_percentage == 0:
            severity = "NONE"

        elif missing_percentage < 5:
            severity = "LOW"

        elif missing_percentage < 20:
            severity = "MEDIUM"

        elif missing_percentage < 50:
            severity = "HIGH"

        else:
            severity = "CRITICAL"

        if missing_percentage == 100:
            recommendation = "Consider removing the completely empty column."

        elif missing_percentage >= 50:
            recommendation = "Investigate the missingness before deciding whether to remove or impute."

        elif missing_percentage >= 20:
            recommendation = "Consider appropriate imputation after analyzing missingness patterns."

        elif missing_percentage > 0:
            recommendation = "Evaluate suitable imputation methods."

        else:
            recommendation = "No missing-value treatment required."

        results.append({
            "column": column,
            "missing_count": missing_count,
            "missing_percentage": round(missing_percentage, 2),
            "severity": severity,
            "recommendation": recommendation
        })

    return pd.DataFrame(results)


def analyze_missingness_patterns(df):
    """
    Identify combinations of missing values across columns.
    """

    missing_matrix = df.isna()

    patterns = (
        missing_matrix
        .value_counts()
        .reset_index(name="record_count")
    )

    patterns["missing_columns"] = patterns.apply(
        lambda row: [
            column
            for column in df.columns
            if row[column]
        ],
        axis=1
    )

    patterns = patterns[
        patterns["record_count"] > 0
    ]

    return patterns[["missing_columns", "record_count"]]