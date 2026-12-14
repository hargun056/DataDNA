import numpy as np
import pandas as pd


def detect_robust_zscore(
    df,
    threshold=3.5,
    exclude_columns=None
):
    """
    Detect anomalies using Modified Z-Scores.
    This serves as a statistical baseline.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Threshold must be positive.")

    exclude_columns = exclude_columns or []

    numeric_df = df.select_dtypes(
        include="number"
    ).copy()

    numeric_df = numeric_df.drop(
        columns=exclude_columns,
        errors="ignore"
    )

    numeric_df = numeric_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Calculate robust statistics
    medians = numeric_df.median()

    mad = (
        numeric_df - medians
    ).abs().median()

    # Select valid features
    valid_features = mad[
        mad.notna() & (mad > 0)
    ].index.tolist()

    if not valid_features:
        raise ValueError(
            "No suitable features for Robust Z-Score."
        )

    # Calculate modified Z-scores
    z_scores = (
        0.6745
        * (
            numeric_df[valid_features]
            - medians[valid_features]
        )
        / mad[valid_features]
    )

    absolute_scores = z_scores.abs()

    # Maximum deviation across features
    anomaly_scores = absolute_scores.max(axis=1)

    # Records without usable values remain unscored
    scorable = anomaly_scores.notna()

    anomaly_flags = (
        scorable
        & (anomaly_scores >= threshold)
    )

    results = pd.DataFrame({
        "row_position": range(len(df)),
        "row_index": df.index.tolist(),
        "anomaly_score": anomaly_scores.to_numpy(),
        "is_scorable": scorable.to_numpy(),
        "is_anomaly": anomaly_flags.to_numpy()
    })

    results = results.sort_values(
        "anomaly_score",
        ascending=False,
        na_position="last"
    ).reset_index(drop=True)

    anomaly_count = int(
        results["is_anomaly"].sum()
    )

    return {
        "algorithm": "Robust Z-Score",
        "total_records": len(df),
        "anomaly_count": anomaly_count,
        "anomaly_percentage": round(
            anomaly_count / len(df) * 100, 2
        ),
        "unscored_count": int((~scorable).sum()),
        "features_used": valid_features,
        "threshold": threshold,
        "feature_scores": z_scores,
        "results": results
    }