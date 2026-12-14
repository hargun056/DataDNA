import pandas as pd

from sklearn.ensemble import IsolationForest

from src.anomaly.preprocessing import (
    prepare_anomaly_data
)


def detect_isolation_forest(
    df,
    contamination=0.05,
    exclude_columns=None
):
    """
    Detect multivariate anomalies
    using Isolation Forest.
    """

    if not 0 < contamination <= 0.5:
        raise ValueError(
            "Contamination must be between 0 and 0.5."
        )

    # Prepare dataset
    prepared = prepare_anomaly_data(
        df,
        exclude_columns=exclude_columns
    )

    X = prepared["processed_data"]

    # Initialize model
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=42,
        n_jobs=-1
    )

    # Train model and generate predictions
    predictions = model.fit_predict(X)

    # Higher score means more unusual
    anomaly_scores = -model.score_samples(X)

    # Build row-level results
    results = pd.DataFrame({
        "row_position": range(len(df)),
        "row_index": prepared["original_index"],
        "anomaly_score": anomaly_scores,
        "is_anomaly": predictions == -1
    })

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

    return {
        "algorithm": "Isolation Forest",
        "total_records": len(df),
        "anomaly_count": anomaly_count,
        "anomaly_percentage": round(
            anomaly_percentage, 2
        ),
        "features_used": prepared["feature_names"],
        "results": results,
        "model": model
    }