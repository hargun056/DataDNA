import pandas as pd

from src.quality.missingness import (
    analyze_missingness,
    analyze_missingness_patterns
)

from src.quality.duplicates import analyze_duplicates

from src.quality.consistency import (
    analyze_categorical_consistency
)

from src.quality.outliers import analyze_outliers

from src.quality.issue_detector import detect_quality_issues


def calculate_quality_score(profile):
    """
    Calculate an initial dataset quality score.
    """

    score = 100.0

    missing_penalty = min(
        profile["missing_percentage"] * 0.8,
        30
    )

    duplicate_percentage = (
        profile["duplicate_rows"] / profile["rows"] * 100
        if profile["rows"] > 0
        else 0
    )

    duplicate_penalty = min(
        duplicate_percentage * 0.5,
        15
    )

    constant_columns = sum(
        1
        for column in profile["column_profiles"]
        if column["constant"]
    )

    constant_penalty = min(
        constant_columns * 2,
        10
    )

    score -= (
        missing_penalty
        + duplicate_penalty
        + constant_penalty
    )

    return round(max(score, 0), 2)


def run_quality_analysis(df):
    """
    Run all data quality analysis modules
    and generate a unified quality report.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    # 1. Missingness Analysis
    missingness_results = analyze_missingness(df)

    missingness_patterns = analyze_missingness_patterns(df)

    # 2. Duplicate Analysis
    duplicate_results = analyze_duplicates(df)

    # 3. Consistency Analysis
    consistency_results = analyze_categorical_consistency(df)

    # 4. Outlier Analysis
    outlier_results = analyze_outliers(df)

    # 5. Unified Issue Detection
    findings = detect_quality_issues(
        missingness_results,
        duplicate_results,
        consistency_results,
        outlier_results
    )

    # 6. Overall Summary
    total_issues = len(findings)

    severity_counts = (
        findings["severity"].value_counts().to_dict()
        if not findings.empty
        else {}
    )

    quality_report = {
        "dataset_rows": len(df),
        "dataset_columns": len(df.columns),
        "total_issues": total_issues,
        "severity_summary": severity_counts,
        "missingness": missingness_results,
        "missingness_patterns": missingness_patterns,
        "duplicates": duplicate_results,
        "consistency": {
            "summary": consistency_results[0],
            "details": consistency_results[1]
        },
        "outliers": outlier_results,
        "findings": findings
    }

    return quality_report