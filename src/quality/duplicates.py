import pandas as pd


def analyze_duplicates(df):
    """
    Analyze exact duplicate records and
    repeated values within individual columns.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    total_rows = len(df)

    # Exact duplicate rows (excluding first occurrence)
    duplicate_mask = df.duplicated()

    duplicate_count = int(duplicate_mask.sum())

    duplicate_percentage = (
        duplicate_count / total_rows
    ) * 100

    # Severity classification
    if duplicate_percentage == 0:
        severity = "NONE"

    elif duplicate_percentage < 2:
        severity = "LOW"

    elif duplicate_percentage < 10:
        severity = "MEDIUM"

    elif duplicate_percentage < 25:
        severity = "HIGH"

    else:
        severity = "CRITICAL"

    # Column-level repeated values
    column_results = []

    for column in df.columns:

        repeated_count = int(
            df[column].duplicated().sum()
        )

        column_results.append({
            "column": column,
            "repeated_values": repeated_count,
            "unique_values": int(
                df[column].nunique(dropna=True)
            )
        })

    # Recommendations
    if duplicate_count == 0:
        recommendation = "No exact duplicate rows detected."

    elif duplicate_percentage >= 10:
        recommendation = (
            "Investigate duplicate records before "
            "using the dataset for machine learning."
        )

    else:
        recommendation = (
            "Review duplicate records and remove "
            "only confirmed unwanted duplicates."
        )

    return {
        "total_rows": total_rows,
        "duplicate_count": duplicate_count,
        "duplicate_percentage": round(
            duplicate_percentage, 2
        ),
        "severity": severity,
        "duplicate_records": df[duplicate_mask],
        "column_analysis": pd.DataFrame(column_results),
        "recommendation": recommendation
    }