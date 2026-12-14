# DataDNA

Intelligent Dataset Quality and Anomaly Detection System

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-7C3AED?style=for-the-badge&logo=streamlit&logoColor=white)](https://datadna.streamlit.app/)

## Overview

DataDNA is a Python-based application designed to analyze
datasets before machine learning model development.

It helps users understand dataset structure, identify data
quality issues, detect unusual records and obtain
recommendations for improving data quality.

The application provides an interactive dashboard built
using Streamlit.

## Application Preview

### Home

![DataDNA Home](screenshots/home.png)

### Dataset Overview

![Dataset Overview](screenshots/overview.png)

### Data Quality Analysis

![Data Quality Analysis](screenshots/quality.png)

### Machine Learning Anomaly Detection

![Anomaly Detection](screenshots/anomaly.png)

### PCA Visualization

![PCA Visualization](screenshots/pca.png)

### Dataset Readiness and Reports

![Readiness Assessment](screenshots/readiness.png)

## Features

- CSV and Excel file support
- Dataset profiling and statistical analysis
- Missing value detection
- Duplicate record detection
- Categorical consistency analysis
- Statistical outlier detection
- Machine learning-based anomaly detection
- Ensemble anomaly detection
- PCA-based anomaly visualization
- Anomaly explainability
- Dataset quality scoring
- Quality-based readiness assessment
- Recommendations and downloadable reports

## Algorithms Used

### Isolation Forest

Identifies anomalous records by isolating observations
using randomly generated decision trees.

### Local Outlier Factor (LOF)

Detects unusual observations by comparing their local
density with neighboring observations.

### Robust Z-Score

Identifies extreme numerical values using the median
and median absolute deviation.

### Ensemble Detection

Combines the results of Isolation Forest and LOF
to provide a combined anomaly ranking.

### Principal Component Analysis (PCA)

Reduces numerical features into two dimensions for
visualizing normal and anomalous observations.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Plotly
- Openpyxl
- HTML and CSS

## Project Structure

```text
DataDNA/
├── .streamlit/
│   └── config.toml
├── reports/
├── src/
│   ├── anomaly/
│   ├── dashboard/
│   ├── ingestion/
│   ├── profiling/
│   └── quality/
├── tests/
├── app.py
├── sample.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Application

```bash
python -m streamlit run app.py
```

Open the local Streamlit address displayed in the terminal.

## Usage

1. Upload a CSV or Excel dataset.
2. Review the dataset overview.
3. Explore detected data quality issues.
4. Configure anomaly detection parameters.
5. Exclude identifiers and target columns where necessary.
6. Review anomaly rankings and visualizations.
7. View recommendations and download reports.

## Datasets Used for Testing

| Dataset | Testing Purpose |
|---------|-----------------|
| Titanic | Missing values and categorical consistency |
| Iris | Dataset profiling and quality assessment |
| Red Wine Quality | Numerical outlier detection |
| Credit Card Fraud | Large-scale anomaly detection |

## Testing

The tests directory contains standalone Python scripts
for validating individual project components.

Example:

```bash
python -m tests.test_quality_engine
python -m tests.test_anomaly_engine
python -m tests.test_benchmark
```

## Limitations

- Machine learning anomaly detection uses numerical features.
- Results depend on selected features and model parameters.
- Large datasets may require additional processing time.
- Detected anomalies are not necessarily incorrect records.
- The readiness score does not guarantee model performance.

## Future Scope

- Support for additional dataset formats.
- Improved categorical anomaly detection.
- Performance optimization for large datasets.
- Optional automated data cleaning.

## Version

DataDNA v1.0