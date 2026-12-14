import pandas as pd

from sklearn.neighbors import LocalOutlierFactor

from src.anomaly.preprocessing import (
    prepare_anomaly_data
)


def detect_lof(
    df,
    contamination=0.05,
    n_neighbors=20,
    exclude_columns=None
):
    """
    Detect multivariate anomalies using
    Local Outlier Factor (LOF).
    """

    if not 0 < contamination <= 0.5:
        raise ValueError(
            "Contamination must be between 0 and 0.5."
        )

    if not isinstance(n_neighbors, int) or n_neighbors < 2:
        raise ValueError(
            "n_neighbors must be an integer of at least 2."
        )

    # 1. Prepare dataset
    prepared = prepare_anomaly_data(
        df,
        exclude_columns=exclude_columns
    )

    X = prepared["processed_data"]

    # 2. Adjust neighbors for small datasets
    effective_neighbors = min(
        n_neighbors,
        len(X) - 1
    )

    # 3. Initialize LOF model
    model = LocalOutlierFactor(
        n_neighbors=effective_neighbors,
        contamination=contamination,
        metric="euclidean",
        n_jobs=-1
    )

    # 4. Generate predictions
    predictions = model.fit_predict(X)

    # 5. Convert scores
    # Higher score means more anomalous
    anomaly_scores = (
        -model.negative_outlier_factor_
    )

    # 6. Create row-level results
    results = pd.DataFrame({
        "row_position": range(len(df)),
        "row_index": prepared["original_index"],
        "anomaly_score": anomaly_scores,
        "is_anomaly": predictions == -1
    })

    # 7. Rank suspicious records
    results = results.sort_values(
        "anomaly_score",
        ascending=False
    ).reset_index(drop=True)

    anomaly_count = int(
        results["is_anomaly"].sum()
    )

    anomaly_percentage = (
        anomaly_count / len(df)
    ) * 100

    # 8. Return structured report
    return {
        "algorithm": "Local Outlier Factor",
        "total_records": len(df),
        "anomaly_count": anomaly_count,
        "anomaly_percentage": round(
            anomaly_percentage, 2
        ),
        "features_used": prepared["feature_names"],
        "n_neighbors": effective_neighbors,
        "results": results,
        "model": model
    }