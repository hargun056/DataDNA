import numpy as np
import pandas as pd


def explain_anomalies(
    df,
    anomaly_results,
    feature_names=None,
    top_features=3,
    threshold=3.5
):
    """
    Generate feature-level statistical explanations
    for suspicious records.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a DataFrame.")

    if top_features < 1:
        raise ValueError("top_features must be positive.")

    if threshold <= 0:
        raise ValueError("Threshold must be positive.")

    # Select numerical features
    numeric_df = df.select_dtypes(
        include="number"
    ).copy()

    if feature_names is not None:
        numeric_df = numeric_df[
            [
                col for col in feature_names
                if col in numeric_df.columns
            ]
        ]

    numeric_df = numeric_df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Calculate robust feature statistics
    medians = numeric_df.median()

    mad = (
        numeric_df - medians
    ).abs().median()

    # Avoid division by zero
    valid_features = mad[
        mad.notna() & (mad > 0)
    ].index.tolist()

    # Select flagged records
    suspicious_records = anomaly_results[
        anomaly_results["is_anomaly"]
    ]

    explanations = []

    for _, record in suspicious_records.iterrows():

        row_position = int(record["row_position"])

        feature_details = []

        for column in valid_features:

            value = numeric_df.iloc[
                row_position
            ][column]

            if pd.isna(value):
                continue

            median = medians[column]

            modified_z = (
                0.6745 * (value - median)
                / mad[column]
            )

            direction = (
                "above median"
                if modified_z > 0
                else "below median"
                if modified_z < 0
                else "at median"
            )

            feature_details.append({
                "feature": column,
                "observed_value": float(value),
                "median_value": float(median),
                "modified_z_score": float(modified_z),
                "deviation_score": abs(float(modified_z)),
                "direction": direction
            })

        # Rank features by deviation
        feature_details.sort(
            key=lambda item: item["deviation_score"],
            reverse=True
        )

        selected_features = feature_details[
            :top_features
        ]

        strong_deviations = [
            item for item in selected_features
            if item["deviation_score"] >= threshold
        ]

        # Generate explanation
        if strong_deviations:

            reasons = [
                (
                    f"{item['feature']} is "
                    f"{item['direction']} "
                    f"(modified Z-score: "
                    f"{item['modified_z_score']:.2f})"
                )
                for item in strong_deviations
            ]

            explanation = "; ".join(reasons)

        else:

            explanation = (
                "No strong individual feature deviation "
                "was identified. The anomaly may involve "
                "feature relationships, local density, "
                "or limitations of this explanation method."
            )

        explanations.append({
            "row_position": row_position,

            "row_index": record["row_index"],

            "ensemble_score": float(
                record["ensemble_score"]
            ),

            "priority": record["priority"],

            "top_features": ", ".join(
                item["feature"]
                for item in selected_features
            ),

            "explanation": explanation,

            "feature_details": selected_features,

            "recommendation": (
                "Review the original record before "
                "modifying or removing it."
            )
        })

    columns = [
        "row_position",
        "row_index",
        "ensemble_score",
        "priority",
        "top_features",
        "explanation",
        "feature_details",
        "recommendation"
    ]

    return pd.DataFrame(
        explanations,
        columns=columns
    )