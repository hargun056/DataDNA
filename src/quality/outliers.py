import pandas as pd
import numpy as np


def analyze_outliers(df):
    """
    Detect statistical outliers in numerical columns
    using IQR and Z-score methods.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    numerical_df = df.select_dtypes(include=np.number)

    results = []
    outlier_details = {}

    if numerical_df.empty:
        return {
            "summary": pd.DataFrame(),
            "outlier_details": {},
            "message": "No numerical columns found."
        }

    for column in numerical_df.columns:

        series = numerical_df[column].dropna()

        if len(series) < 3:
            continue

        # IQR Method
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)

        IQR = Q3 - Q1

        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR

        iqr_mask = (
            (series < lower_bound) |
            (series > upper_bound)
        )

        iqr_outliers = series[iqr_mask]

        # Z-Score Method
        mean = series.mean()
        std = series.std()

        if std == 0:
            z_scores = pd.Series(
                0.0, index=series.index
            )
        else:
            z_scores = (series - mean) / std

        z_mask = z_scores.abs() > 3

        z_outliers = series[z_mask]

        # Combined unique outlier count
        combined_mask = iqr_mask | z_mask

        outlier_count = int(combined_mask.sum())

        outlier_percentage = (
            outlier_count / len(series)
        ) * 100

        # Severity classification
        if outlier_percentage == 0:
            severity = "NONE"

        elif outlier_percentage < 2:
            severity = "LOW"

        elif outlier_percentage < 5:
            severity = "MEDIUM"

        elif outlier_percentage < 10:
            severity = "HIGH"

        else:
            severity = "CRITICAL"

        # Recommendation
        if outlier_count == 0:
            recommendation = "No statistical outliers detected."

        else:
            recommendation = (
                "Investigate flagged observations. "
                "Do not remove outliers without understanding "
                "their real-world meaning."
            )

        results.append({

            "column": column,

            "total_values": len(series),

            "iqr_outliers": int(iqr_mask.sum()),

            "zscore_outliers": int(z_mask.sum()),

            "combined_outliers": outlier_count,

            "outlier_percentage": round(
                outlier_percentage, 2
            ),

            "severity": severity,

            "lower_bound": round(float(lower_bound), 3),

            "upper_bound": round(float(upper_bound), 3),

            "recommendation": recommendation

        })

        outlier_details[column] = {

            "iqr_values": iqr_outliers.tolist(),

            "zscore_values": z_outliers.tolist(),

            "combined_values": series[combined_mask].tolist()

        }

    return {

        "summary": pd.DataFrame(results),

        "outlier_details": outlier_details,

        "message": "Outlier analysis completed."

    }