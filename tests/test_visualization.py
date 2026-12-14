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

from src.anomaly.visualization import (
    generate_pca_projection,
    create_anomaly_plot
)


rng = np.random.default_rng(42)

# Generate normal records
normal_data = pd.DataFrame({
    "Age": rng.normal(30, 4, 200),
    "Income": rng.normal(50000, 5000, 200),
    "Experience": rng.normal(5, 2, 200)
})

# Inject anomalies
anomalies = pd.DataFrame({
    "Age": [95, 18, 110],
    "Income": [500000, 900000, 1000],
    "Experience": [60, 40, 75]
})

df = pd.concat(
    [normal_data, anomalies],
    ignore_index=True
)

# Run anomaly detection
report = run_anomaly_analysis(
    df,
    contamination=0.03
)

# Generate PCA projection
pca_report = generate_pca_projection(
    df,
    report["ensemble"]["results"]
)

projection = pca_report["projection"]

print("\n===== DATADNA PCA REPORT =====")

print("\nProjection Shape:")

print(projection.shape)

print("\nExplained Variance:")

print(pca_report["explained_variance"])

print("\nFeature Loadings:")

print(pca_report["feature_loadings"])

print("\nAnomaly Categories:")

print(projection["category"].value_counts())

print("\nProjection Preview:")

print(projection.head())


# Validate PCA results
assert len(projection) == len(df)

assert projection["row_position"].is_unique

assert projection["PC1"].notna().all()

assert projection["PC2"].notna().all()

assert np.isfinite(
    projection[["PC1", "PC2"]].to_numpy()
).all()

assert 0 <= (
    pca_report["explained_variance"]["total"]
) <= 100.000001

assert projection["is_anomaly"].sum() == (
    report["ensemble"]["anomaly_count"]
)

# Generate interactive visualization
fig = create_anomaly_plot(pca_report)

# Save chart as a standalone HTML file
output_path = (
    Path(__file__).resolve().parents[1]
    / "anomaly_visualization.html"
)

fig.write_html(
    str(output_path),
    auto_open=True
)

print("\nVisualization saved to:", output_path)

print("\nPCA VISUALIZATION TEST PASSED!")