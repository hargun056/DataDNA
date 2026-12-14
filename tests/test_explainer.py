import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np
import pandas as pd

from src.anomaly.anomaly_engine import (
    run_anomaly_analysis
)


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

# Run complete engine
report = run_anomaly_analysis(
    df,
    contamination=0.03
)

explanations = report["explanations"]

print("\n===== DATADNA EXPLANATION ENGINE =====")

print(
    "\nTotal explained records:",
    len(explanations)
)

print("\n===== ANOMALY EXPLANATIONS =====")

for _, row in explanations.iterrows():

    print("\nRecord:", row["row_position"])

    print("Priority:", row["priority"])

    print(
        "Ensemble Score:",
        round(row["ensemble_score"], 4)
    )

    print("Top Features:", row["top_features"])

    print("Explanation:", row["explanation"])

    print("\nFeature-level evidence:")

    for feature in row["feature_details"]:

        print(
            feature["feature"],
            "| Observed:",
            round(feature["observed_value"], 2),
            "| Median:",
            round(feature["median_value"], 2),
            "| Modified Z:",
            round(feature["modified_z_score"], 2)
        )


# Validate explanation results
assert not explanations.empty

assert len(explanations) == (
    report["ensemble"]["anomaly_count"]
)

assert explanations["row_position"].is_unique

assert explanations["explanation"].str.len().gt(0).all()

assert explanations["ensemble_score"].between(
    0, 1
).all()

# Verify known injected anomalies
known_anomalies = {200, 201, 202}

explained_records = set(
    explanations["row_position"]
)

assert known_anomalies.issubset(
    explained_records
)

# Verify strong deviations in injected anomalies
for _, row in explanations.iterrows():

    if row["row_position"] in known_anomalies:

        assert any(
            feature["deviation_score"] >= 3.5
            for feature in row["feature_details"]
        )

print("\nEXPLANATION ENGINE TEST PASSED!")