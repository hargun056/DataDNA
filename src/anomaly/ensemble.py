import numpy as np
import pandas as pd


def normalize_scores(scores):
    """
    Convert raw anomaly scores into
    percentile-rank scores between 0 and 1.
    """

    scores = pd.Series(scores, dtype=float)

    if scores.empty:
        raise ValueError("Scores cannot be empty.")

    if not np.isfinite(scores).all():
        raise ValueError("Scores must be finite.")

    if scores.nunique() == 1:
        return pd.Series(0.5, index=scores.index)

    ranks = scores.rank(method="average")

    normalized = (ranks - 1) / (len(scores) - 1)

    return normalized


def combine_anomaly_results(
    isolation_report,
    lof_report,
    isolation_weight=0.5,
    lof_weight=0.5
):
    """
    Combine Isolation Forest and LOF results
    into a unified anomaly report.
    """

    weights = np.array([
        isolation_weight,
        lof_weight
    ], dtype=float)

    if not np.isfinite(weights).all():
        raise ValueError("Weights must be finite.")

    if (weights < 0).any():
        raise ValueError("Weights cannot be negative.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Weights must sum to 1.")

    # 1. Extract Isolation Forest results
    isolation = isolation_report["results"][
        [
            "row_position",
            "row_index",
            "anomaly_score",
            "is_anomaly"
        ]
    ].copy()

    isolation = isolation.rename(columns={
        "anomaly_score": "isolation_score",
        "is_anomaly": "isolation_flag"
    })

    # 2. Extract LOF results
    lof = lof_report["results"][
        [
            "row_position",
            "anomaly_score",
            "is_anomaly"
        ]
    ].copy()

    lof = lof.rename(columns={
        "anomaly_score": "lof_score",
        "is_anomaly": "lof_flag"
    })

    # 3. Merge by original row position
    results = isolation.merge(
        lof,
        on="row_position",
        how="outer",
        validate="one_to_one",
        indicator=True
    )

    if not results["_merge"].eq("both").all():
        raise ValueError(
            "Algorithm reports contain different records."
        )

    results = results.drop(columns="_merge")

    # 4. Normalize anomaly scores
    results["isolation_normalized"] = normalize_scores(
        results["isolation_score"]
    )

    results["lof_normalized"] = normalize_scores(
        results["lof_score"]
    )

    # 5. Calculate ensemble score
    results["ensemble_score"] = (
        isolation_weight
        * results["isolation_normalized"]
        +
        lof_weight
        * results["lof_normalized"]
    )

    # 6. Count algorithm votes
    results["algorithm_votes"] = (
        results["isolation_flag"].astype(int)
        +
        results["lof_flag"].astype(int)
    )

    # 7. Measure algorithm agreement
    results["agreement"] = np.select(
        [
            results["algorithm_votes"] == 2,
            results["algorithm_votes"] == 1
        ],
        [
            "Both algorithms",
            "One algorithm"
        ],
        default="Neither algorithm"
    )

    # 8. Assign review priority
    results["priority"] = np.select(
        [
            results["algorithm_votes"] == 2,
            results["algorithm_votes"] == 1
        ],
        [
            "HIGH",
            "MEDIUM"
        ],
        default="NORMAL"
    )

    # Flag records detected by at least one model
    results["is_anomaly"] = (
        results["algorithm_votes"] >= 1
    )

    # 9. Rank suspicious records
    results = results.sort_values(
        ["algorithm_votes", "ensemble_score"],
        ascending=[False, False]
    ).reset_index(drop=True)

    results.insert(
        0,
        "rank",
        range(1, len(results) + 1)
    )

    # 10. Generate summary
    total_records = len(results)

    anomaly_count = int(
        results["is_anomaly"].sum()
    )

    consensus_count = int(
        (results["algorithm_votes"] == 2).sum()
    )

    disagreement_count = int(
        (results["algorithm_votes"] == 1).sum()
    )

    return {
        "total_records": total_records,
        "anomaly_count": anomaly_count,

        "anomaly_percentage": round(
            anomaly_count / total_records * 100, 2
        ) if total_records else 0,

        "consensus_count": consensus_count,

        "disagreement_count": disagreement_count,

        "normal_count": total_records - anomaly_count,

        "agreement_percentage": round(
            (
                results["isolation_flag"]
                == results["lof_flag"]
            ).mean() * 100, 2
        ) if total_records else 0,

        "weights": {
            "isolation_forest": isolation_weight,
            "lof": lof_weight
        },

        "results": results
    }