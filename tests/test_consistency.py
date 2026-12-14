import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.quality.consistency import analyze_categorical_consistency


# Create sample dataset
data = {
    "City": [
        "Delhi",
        " delhi ",
        "DELHI",
        "Mumbai",
        "Mumbai",
        "Mumb ai",
        "Pune",
        "Pune",
        "Pune",
        None
    ],

    "Department": [
        "Sales",
        "Sales",
        "Marketing",
        "Marketing",
        "Finance",
        "Finance",
        "HR",
        "HR",
        "HR",
        "Sales"
    ]
}

df = pd.DataFrame(data)


# Run consistency analysis
summary, details = analyze_categorical_consistency(df)


# Display results
print("\n--- CATEGORICAL CONSISTENCY SUMMARY ---")
print(summary.to_string(index=False))

print("\n--- DETAILED FINDINGS ---")

for column, findings in details.items():
    print(f"\nColumn: {column}")

    for issue, result in findings.items():
        print(f"{issue}: {result}")


# Basic validation
assert "City" in details
assert "Department" in details

assert len(details["City"]["whitespace_values"]) > 0
assert len(details["City"]["case_variations"]) > 0

print("\nAll consistency tests passed!")