import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

from src.anomaly.anomaly_engine import (
    run_anomaly_analysis
)

from src.anomaly.robust_zscore import (
    detect_robust_zscore
)


def generate_benchmark_dataset(
    scenario="global",
    n_normal=500,
    n_anomalies=25,
    random_state=42
):
    """
    Generate labelled synthetic anomaly datasets.
    """

    if n_normal < 10 or n_anomalies < 1:
        raise ValueError("Invalid dataset size.")

    rng = np.random.default_rng(random_state)

    if scenario == "global":

        normal = rng.normal(
            0, 1, size=(n_normal, 3)
        )

        anomalies = rng.normal(
            7, 1, size=(n_anomalies, 3)
        )

    elif scenario == "local":

        first_cluster = n_normal // 2

        dense_cluster = rng.normal(
            0, 0.2,
            size=(first_cluster, 3)
        )

        sparse_cluster = rng.normal(
            5, 1.5,
            size=(n_normal - first_cluster, 3)
        )

        normal = np.vstack([
            dense_cluster,
            sparse_cluster
        ])

        # Unusual observations near the dense cluster
        anomalies = rng.normal(
            0, 0.1,
            size=(n_anomalies, 3)
        )

        directions = rng.normal(
            size=(n_anomalies, 3)
        )

        directions /= np.linalg.norm(
            directions, axis=1, keepdims=True
        )

        anomalies += directions * 0.9

    elif scenario == "relationship":

        x = rng.normal(0, 1, n_normal)

        normal = np.column_stack([
            x,
            2 * x + rng.normal(0, 0.15, n_normal),
            rng.normal(0, 1, n_normal)
        ])

        anomaly_x = rng.uniform(
            0.8, 1.8, n_anomalies
        )

        anomaly_x *= rng.choice(
            [-1, 1], size=n_anomalies
        )

        anomalies = np.column_stack([
            anomaly_x,
            -2 * anomaly_x,
            rng.normal(0, 1, n_anomalies)
        ])

    else:
        raise ValueError("Unknown benchmark scenario.")

    data = np.vstack([
        normal,
        anomalies
    ])

    labels = np.array(
        [0] * n_normal
        + [1] * n_anomalies
    )

    # Shuffle records and labels together
    permutation = rng.permutation(len(data))

    df = pd.DataFrame(
        data[permutation],
        columns=[
            "Feature_1",
            "Feature_2",
            "Feature_3"
        ]
    )

    return df, labels[permutation]
def evaluate_anomaly_methods(
    df,
    y_true,
    contamination=0.05
):
    """
    Evaluate statistical and ML anomaly detectors
    against known anomaly labels.
    """

    y_true = np.asarray(y_true)

    if len(df) != len(y_true):
        raise ValueError(
            "Dataset and labels must have equal length."
        )

    if set(np.unique(y_true)) != {0, 1}:
        raise ValueError(
            "Labels must contain both classes: 0 and 1."
        )

    # Run ML anomaly engine
    ml_report = run_anomaly_analysis(
        df,
        contamination=contamination
    )

    # Run statistical baseline
    baseline_report = detect_robust_zscore(df)

    methods = {
        "Robust Z-Score":
            baseline_report["results"],

        "Isolation Forest":
            ml_report["isolation_forest"]["results"],

        "Local Outlier Factor":
            ml_report["lof"]["results"],

        "DataDNA Ensemble":
            ml_report["ensemble"]["results"]
    }

    evaluation = []

    for algorithm, results in methods.items():

        ordered = results.sort_values(
            "row_position"
        )

        y_pred = ordered[
            "is_anomaly"
        ].astype(int).to_numpy()

        score_column = (
            "ensemble_score"
            if algorithm == "DataDNA Ensemble"
            else "anomaly_score"
        )

        scores = ordered[
            score_column
        ].to_numpy()

        if not np.isfinite(scores).all():
            raise ValueError(
                f"{algorithm} contains unscored records."
            )

        true_positives = int(
            ((y_true == 1) & (y_pred == 1)).sum()
        )

        false_positives = int(
            ((y_true == 0) & (y_pred == 1)).sum()
        )

        false_negatives = int(
            ((y_true == 1) & (y_pred == 0)).sum()
        )

        evaluation.append({
            "Algorithm": algorithm,

            "Precision": precision_score(
                y_true, y_pred, zero_division=0
            ),

            "Recall": recall_score(
                y_true, y_pred, zero_division=0
            ),

            "F1 Score": f1_score(
                y_true, y_pred, zero_division=0
            ),

            "Average Precision":
                average_precision_score(
                    y_true, scores
                ),

            "True Positives": true_positives,

            "False Positives": false_positives,

            "False Negatives": false_negatives,

            "Flagged Records": int(y_pred.sum())
        })

    return pd.DataFrame(evaluation)
def run_benchmark(
    random_seeds=(42, 43, 44, 45, 46),
    contamination=0.05
):
    """
    Run repeated anomaly detection experiments
    across multiple synthetic scenarios.
    """

    scenarios = [
        "global",
        "local",
        "relationship"
    ]

    all_results = []

    for scenario in scenarios:

        for seed in random_seeds:

            df, y_true = generate_benchmark_dataset(
                scenario=scenario,
                random_state=seed
            )

            evaluation = evaluate_anomaly_methods(
                df,
                y_true,
                contamination=contamination
            )

            evaluation.insert(
                0, "Scenario", scenario
            )

            evaluation.insert(
                1, "Random Seed", seed
            )

            all_results.append(evaluation)

    detailed_results = pd.concat(
        all_results,
        ignore_index=True
    )

    summary = detailed_results.groupby(
        ["Scenario", "Algorithm"],
        as_index=False
    ).agg(
        Mean_Precision=("Precision", "mean"),
        Mean_Recall=("Recall", "mean"),
        Mean_F1=("F1 Score", "mean"),
        Std_F1=("F1 Score", "std"),
        Mean_AP=("Average Precision", "mean")
    )

    return {
        "detailed_results": detailed_results,
        "summary": summary
    }