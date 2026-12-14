import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np
import pandas as pd

from src.anomaly.lof import detect_lof


# Reproducible random dataset
rng = np.random.default_rng(42)

# Generate normal records
normal_data = pd.DataFrame({
    "Age": rng.normal(30, 4, 200),
    "Income": rng.normal(50000, 5000, 200),
    "Experience": rng.normal(5, 2, 200)
})

# Inject known anomalies
anomalies = pd.DataFrame({
    "Age": [95, 18, 110],
    "Income": [500000, 900000, 1000],
    "Experience": [60, 40, 75]
})

df = pd.concat(
    [normal_data, anomalies],
    ignore_index=True
)

# Run LOF
report = detect_lof(
    df,
    contamination=0.03,
    n_neighbors=20
)

print("\n===== LOCAL OUTLIER FACTOR REPORT =====")

print("Algorithm:", report["algorithm"])

print("Total records:", report["total_records"])

print("Neighbors:", report["n_neighbors"])

print("Anomalies detected:", report["anomaly_count"])

print(
    "Anomaly percentage:",
    report["anomaly_percentage"]
)

print("\nFeatures used:")

print(report["features_used"])

print("\nTop suspicious records:")

print(report["results"].head(10))


# Evaluate injected anomalies
known_anomalies = {200, 201, 202}

detected_anomalies = set(
    report["results"].loc[
        report["results"]["is_anomaly"],
        "row_position"
    ]
)

true_positives = len(
    known_anomalies & detected_anomalies
)

false_positives = len(
    detected_anomalies - known_anomalies
)

false_negatives = len(
    known_anomalies - detected_anomalies
)

precision = (
    true_positives / len(detected_anomalies)
    if detected_anomalies
    else 0
)

recall = true_positives / len(known_anomalies)

f1_score = (
    2 * precision * recall / (precision + recall)
    if precision + recall > 0
    else 0
)

print("\n===== EVALUATION METRICS =====")

print("True Positives:", true_positives)
print("False Positives:", false_positives)
print("False Negatives:", false_negatives)

print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1 Score:", round(f1_score, 3))


# Validate results
assert report["total_records"] == 203

assert len(report["results"]) == 203

assert report["anomaly_count"] == len(
    detected_anomalies
)

assert report["n_neighbors"] == 20

assert report["results"]["row_position"].is_unique

assert np.isfinite(
    report["results"]["anomaly_score"]
).all()

assert true_positives == 3

print("\nLOF TEST PASSED!")