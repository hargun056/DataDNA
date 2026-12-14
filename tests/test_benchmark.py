import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import numpy as np

from src.anomaly.benchmark import (
    run_benchmark
)


print("\n===== DATADNA BENCHMARK EVALUATION =====")

print("\nRunning repeated experiments...")

report = run_benchmark()

detailed = report["detailed_results"]

summary = report["summary"]

print("\n===== BENCHMARK SUMMARY =====")

print(
    summary.round(4).to_string(index=False)
)

# Validate benchmark structure
assert len(detailed) == 60

assert len(summary) == 12

assert detailed["Algorithm"].nunique() == 4

assert detailed["Scenario"].nunique() == 3

assert detailed["Random Seed"].nunique() == 5

# Validate evaluation metrics with floating-point tolerance
tolerance = 1e-9

for metric in [
    "Precision",
    "Recall",
    "F1 Score",
    "Average Precision"
]:

    values = detailed[metric]

    assert np.isfinite(values).all(), (
        f"{metric} contains non-finite values."
    )

    valid_range = values.between(
        -tolerance,
        1 + tolerance
    )

    if not valid_range.all():
        print("\nInvalid metric values:")
        print(
            detailed.loc[
                ~valid_range,
                ["Scenario", "Algorithm", "Random Seed", metric]
            ].to_string(index=False)
        )

    assert valid_range.all(), (
        f"{metric} contains out-of-range values."
    )

assert (
    detailed["True Positives"]
    + detailed["False Negatives"]
).eq(25).all()

# Create output directory
output_dir = (
    Path(__file__).resolve().parents[1]
    / "reports"
    / "benchmarks"
)

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

# Export detailed experimental results
detailed.to_csv(
    output_dir / "anomaly_benchmark_detailed.csv",
    index=False
)

# Export aggregated results
summary.to_csv(
    output_dir / "anomaly_benchmark_summary.csv",
    index=False
)

print("\nResults saved to:", output_dir)

print("\nBENCHMARK TEST PASSED!")