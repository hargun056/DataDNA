import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np
import pandas as pd

from src.anomaly.isolation_forest import (
    detect_isolation_forest
)


# Reproducible random dataset
rng = np.random.default_rng(42)

# Generate 200 normal records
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

report = detect_isolation_forest(
    df,
    contamination=0.03
)

print("\n===== ISOLATION FOREST REPORT =====")

print("Algorithm:", report["algorithm"])

print("Total records:", report["total_records"])

print("Anomalies detected:", report["anomaly_count"])

print(
    "Anomaly percentage:",
    report["anomaly_percentage"]
)

print("\nFeatures used:")

print(report["features_used"])

print("\nTop suspicious records:")

print(report["results"].head(10))

# Verify report structure
assert report["total_records"] == 203

assert len(report["results"]) == 203

assert report["anomaly_count"] > 0

# Evaluate known injected anomalies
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

recall = true_positives / len(known_anomalies)

precision = true_positives / len(detected_anomalies)

print("\nInjected anomalies detected:", true_positives)

print("Precision:", round(precision, 3))

print("Recall:", round(recall, 3))

assert true_positives == 3

print("\nISOLATION FOREST TEST PASSED!")