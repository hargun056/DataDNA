import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

import pandas as pd

from src.quality.outliers import analyze_outliers


data = {

    "Age": [
        22, 23, 24, 25, 26,
        27, 28, 29, 30, 100
    ],

    "Salary": [
        30000, 32000, 31000, 33000, 34000,
        35000, 36000, 37000, 38000, 200000
    ],

    "Experience": [
        1, 2, 3, 4, 5,
        6, 7, 8, 9, 10
    ]

}

df = pd.DataFrame(data)


print("\n--- DATADNA OUTLIER INTELLIGENCE ---")

result = analyze_outliers(df)


print("\n--- OUTLIER SUMMARY ---")

print(
    result["summary"].to_string(index=False)
)


print("\n--- OUTLIER DETAILS ---")

for column, details in result["outlier_details"].items():

    print(f"\nColumn: {column}")

    print("IQR Outliers:", details["iqr_values"])

    print("Z-Score Outliers:", details["zscore_values"])

    print("Combined Outliers:", details["combined_values"])


print("\n", result["message"])

print("\nTEST COMPLETED SUCCESSFULLY!")