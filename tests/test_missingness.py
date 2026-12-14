import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.quality.missingness import (
    analyze_missingness,
    analyze_missingness_patterns
)

data = {
    "Age": [25, 30, None, 40, 35],
    "Income": [50000, None, None, 70000, 60000],
    "Gender": ["M", "F", "M", "F", "M"]
}

df = pd.DataFrame(data)


print("\n--- MISSINGNESS ANALYSIS ---")

result = analyze_missingness(df)

print(result.to_string(index=False))


print("\n--- MISSINGNESS PATTERNS ---")

patterns = analyze_missingness_patterns(df)

print(patterns.to_string(index=False))


print("\nTEST COMPLETED SUCCESSFULLY!")