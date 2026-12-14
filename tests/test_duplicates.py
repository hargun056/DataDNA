import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import pandas as pd

from src.quality.duplicates import analyze_duplicates


data = {
    "Customer": [
        "Rahul",
        "Priya",
        "Rahul",
        "Aman",
        "Priya"
    ],

    "Age": [
        22,
        25,
        22,
        30,
        25
    ],

    "City": [
        "Delhi",
        "Mumbai",
        "Delhi",
        "Jaipur",
        "Mumbai"
    ]
}

df = pd.DataFrame(data)


print("\n--- DUPLICATE INTELLIGENCE ---")

result = analyze_duplicates(df)

print("\nTotal Rows:", result["total_rows"])

print("Duplicate Rows:", result["duplicate_count"])

print(
    "Duplicate Percentage:",
    result["duplicate_percentage"], "%"
)

print("Severity:", result["severity"])

print("\n--- DUPLICATE RECORDS ---")

print(
    result["duplicate_records"].to_string(index=False)
)

print("\n--- COLUMN ANALYSIS ---")

print(
    result["column_analysis"].to_string(index=False)
)

print("\nRecommendation:")
print(result["recommendation"])

print("\nTEST COMPLETED SUCCESSFULLY!")