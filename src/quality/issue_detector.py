import pandas as pd


def detect_quality_issues(
    missingness_results,
    duplicate_results,
    consistency_results,
    outlier_results
):
    """
    Combine individual data quality analysis results
    into a standardized collection of findings.
    """

    findings = []

    # 1. Missing value issues
    for _, row in missingness_results.iterrows():

        if row["missing_count"] > 0:

            findings.append({
                "category": "Missingness",
                "column": row["column"],
                "issue": "Missing values detected",
                "severity": row["severity"],
                "evidence": (
                    f"{row['missing_count']} missing values "
                    f"({row['missing_percentage']}%)"
                ),
                "recommendation": row["recommendation"]
            })

    # 2. Duplicate issues
    if duplicate_results["duplicate_count"] > 0:

        findings.append({
            "category": "Duplicates",
            "column": "Dataset",
            "issue": "Exact duplicate records",
            "severity": duplicate_results["severity"],
            "evidence": (
                f"{duplicate_results['duplicate_count']} "
                "duplicate rows detected "
                f"({duplicate_results['duplicate_percentage']}%)"
            ),
            "recommendation": duplicate_results["recommendation"]
        })

    # 3. Categorical consistency issues
    consistency_summary, consistency_details = consistency_results

    for _, row in consistency_summary.iterrows():

        column = row["column"]

        if row["whitespace_issues"] > 0:

            findings.append({
                "category": "Consistency",
                "column": column,
                "issue": "Whitespace inconsistency",
                "severity": "LOW",
                "evidence": (
                    f"{row['whitespace_issues']} distinct values "
                    "contain extra whitespace."
                ),
                "recommendation": (
                    "Review and normalize unnecessary whitespace."
                )
            })

        if row["case_inconsistencies"] > 0:

            findings.append({
                "category": "Consistency",
                "column": column,
                "issue": "Capitalization inconsistency",
                "severity": "MEDIUM",
                "evidence": (
                    f"{row['case_inconsistencies']} groups "
                    "contain capitalization or whitespace variations."
                ),
                "recommendation": (
                    "Standardize category capitalization "
                    "after validating their meaning."
                )
            })

        if row["spelling_candidates"] > 0:

            findings.append({
                "category": "Consistency",
                "column": column,
                "issue": "Potential spelling inconsistency",
                "severity": "MEDIUM",
                "evidence": (
                    f"{row['spelling_candidates']} pairs "
                    "of similar category values detected."
                ),
                "recommendation": (
                    "Manually review similar categories "
                    "before merging them."
                )
            })

        if row["high_cardinality"]:

            findings.append({
                "category": "Feature Quality",
                "column": column,
                "issue": "High cardinality",
                "severity": "LOW",
                "evidence": (
                    f"Cardinality ratio: "
                    f"{row['cardinality_ratio']}"
                ),
                "recommendation": (
                    "Check whether this feature is an identifier "
                    "or requires specialized encoding."
                )
            })

    # 4. Statistical outlier issues
    outlier_summary = outlier_results["summary"]

    for _, row in outlier_summary.iterrows():

        if row["combined_outliers"] > 0:

            findings.append({
                "category": "Outliers",
                "column": row["column"],
                "issue": "Potential statistical outliers",
                "severity": row["severity"],
                "evidence": (
                    f"{row['combined_outliers']} unusual values "
                    f"({row['outlier_percentage']}%)"
                ),
                "recommendation": row["recommendation"]
            })

    # Standardized report structure
    columns = [
        "category",
        "column",
        "issue",
        "severity",
        "evidence",
        "recommendation"
    ]

    findings_df = pd.DataFrame(
        findings,
        columns=columns
    )

    # Sort findings by severity
    if not findings_df.empty:

        severity_order = {
            "CRITICAL": 0,
            "HIGH": 1,
            "MEDIUM": 2,
            "LOW": 3,
            "NONE": 4
        }

        findings_df["_priority"] = (
            findings_df["severity"].map(severity_order)
        )

        findings_df = (
            findings_df
            .sort_values("_priority")
            .drop(columns="_priority")
            .reset_index(drop=True)
        )

    return findings_df