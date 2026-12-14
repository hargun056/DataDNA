import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import pandas as pd

from src.quality.quality_engine import run_quality_analysis


# Create a dataset with intentional quality issues
data = {
    "Name": [
        "Alice", "Bob", "Charlie", "alice ",
        "David", "Bob", "Emma", "Frank"
    ],

    "Age": [
        25, 30, None, 25,
        28, 30, 150, 22
    ],

    "Income": [
        35000, 45000, 52000, 35000,
        None, 45000, 950000, 28000
    ],

    "City": [
        "Delhi", "Mumbai", "Delhi", "delhi",
        "Chandigarh", "Mumbai", "Delhi", "Ludhiana"
    ]
}

df = pd.DataFrame(data)


# Run integrated quality analysis
report = run_quality_analysis(df)


print("\n========== DATADNA QUALITY REPORT ==========")

print("\nDataset Rows:", report["dataset_rows"])

print("Dataset Columns:", report["dataset_columns"])

print("Total Issues:", report["total_issues"])

print("\n--- SEVERITY SUMMARY ---")

print(report["severity_summary"])

print("\n--- UNIFIED FINDINGS ---")

print(
    report["findings"].to_string(index=False)
)


# Validate expected results
assert report["dataset_rows"] == 8

assert report["dataset_columns"] == 4

assert report["total_issues"] > 0

assert report["duplicates"]["duplicate_count"] == 1

categories = set(report["findings"]["category"])

assert "Missingness" in categories

assert "Duplicates" in categories

assert "Consistency" in categories

assert "Outliers" in categories

assert report["total_issues"] == len(report["findings"])

assert sum(report["severity_summary"].values()) == report["total_issues"]


print("\nALL QUALITY ENGINE TESTS PASSED!")