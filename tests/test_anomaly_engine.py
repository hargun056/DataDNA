import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np
import pandas as pd

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

from src.anomaly.anomaly_engine import (
    run_anomaly_analysis
)


# Reproducible synthetic dataset
rng = np.random.default_rng(42)

normal_data = pd.DataFrame({
    "Age": rng.normal(30, 4, 200),
    "Income": rng.normal(50000, 5000, 200),
    "Experience": rng.normal(5, 2, 200)
})

anomalies = pd.DataFrame({
    "Age": [95, 18, 110],
    "Income": [500000, 900000, 1000],
    "Experience": [60, 40, 75]
})

df = pd.concat(
    [normal_data, anomalies],
    ignore_index=True
)

# Known anomaly labels
y_true = np.array(
    [0] * 200 + [1] * 3
)

# Run complete anomaly engine
report = run_anomaly_analysis(
    df,
    contamination=0.03
)

ensemble = report["ensemble"]

print("\n===== DATADNA ANOMALY ENGINE =====")

print("Total Records:", report["total_records"])

print("Features Used:", report["features_used"])

print("Ensemble Anomalies:", ensemble["anomaly_count"])

print("Consensus Anomalies:", ensemble["consensus_count"])

print("Disagreements:", ensemble["disagreement_count"])

print(
    "Agreement Percentage:",
    ensemble["agreement_percentage"]
)

print("\n===== ALGORITHM COMPARISON =====")

comparison = pd.DataFrame(
    report["algorithm_comparison"]
).T

print(comparison)

print("\n===== TOP SUSPICIOUS RECORDS =====")

print(
    ensemble["results"].head(10).to_string(
        index=False
    )
)

# Evaluate all three approaches
evaluation = []

for name, key in [
    ("Isolation Forest", "isolation_forest"),
    ("LOF", "lof"),
    ("Ensemble", "ensemble")
]:

    results = report[key]["results"]

    ordered = results.sort_values(
        "row_position"
    )

    y_pred = ordered["is_anomaly"].astype(int)

    evaluation.append({
        "Algorithm": name,

        "Precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "F1 Score": f1_score(
            y_true, y_pred, zero_division=0
        )
    })

evaluation_df = pd.DataFrame(evaluation)

print("\n===== EVALUATION METRICS =====")

print(
    evaluation_df.round(3).to_string(index=False)
)

# Validate integrated results
assert report["total_records"] == 203

assert len(ensemble["results"]) == 203

assert ensemble["results"]["row_position"].is_unique

assert ensemble["results"]["ensemble_score"].between(
    0, 1
).all()

assert ensemble["anomaly_count"] == (
    ensemble["consensus_count"]
    + ensemble["disagreement_count"]
)

assert ensemble["anomaly_count"] + (
    ensemble["normal_count"]
) == 203

assert ensemble["anomaly_count"] >= max(
    report["isolation_forest"]["anomaly_count"],
    report["lof"]["anomaly_count"]
)

assert evaluation_df["Recall"].iloc[2] == 1.0

print("\nANOMALY ENGINE TEST PASSED!")