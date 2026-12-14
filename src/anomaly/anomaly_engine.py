from src.anomaly.isolation_forest import (
    detect_isolation_forest
)

from src.anomaly.lof import detect_lof

from src.anomaly.ensemble import (
    combine_anomaly_results
)

from src.anomaly.explainer import explain_anomalies

def run_anomaly_analysis(
    df,
    contamination=0.05,
    n_neighbors=20,
    exclude_columns=None,
    isolation_weight=0.5,
    lof_weight=0.5
):
    """
    Execute the complete ML anomaly
    detection pipeline.
    """

    # 1. Isolation Forest
    isolation_report = detect_isolation_forest(
        df,
        contamination=contamination,
        exclude_columns=exclude_columns
    )

    # 2. Local Outlier Factor
    lof_report = detect_lof(
        df,
        contamination=contamination,
        n_neighbors=n_neighbors,
        exclude_columns=exclude_columns
    )

    # 3. Ensemble detection
    ensemble_report = combine_anomaly_results(
        isolation_report,
        lof_report,
        isolation_weight=isolation_weight,
        lof_weight=lof_weight
    )

    # 4. Algorithm comparison
    comparison = {
        "Isolation Forest": {
            "anomaly_count":
                isolation_report["anomaly_count"],

            "anomaly_percentage":
                isolation_report["anomaly_percentage"]
        },

        "Local Outlier Factor": {
            "anomaly_count":
                lof_report["anomaly_count"],

            "anomaly_percentage":
                lof_report["anomaly_percentage"]
        },

        "Ensemble": {
            "anomaly_count":
                ensemble_report["anomaly_count"],

            "anomaly_percentage":
                ensemble_report["anomaly_percentage"]
        }
    }

        # Generate anomaly explanations
    explanations = explain_anomalies(
        df,
        ensemble_report["results"],
        feature_names=isolation_report["features_used"]
    )

    # 5. Unified report
    return {
        "total_records": len(df),

        "features_used":
            isolation_report["features_used"],

        "isolation_forest": isolation_report,

        "lof": lof_report,

        "ensemble": ensemble_report,

        "algorithm_comparison": comparison,

        "explanations": explanations
    }