import pandas as pd
from difflib import SequenceMatcher
from itertools import combinations


def analyze_categorical_consistency(
    df,
    rare_threshold=0.01,
    high_cardinality_threshold=0.5
):
    """
    Analyze categorical columns for consistency issues.

    Returns:
        summary: DataFrame containing issue counts for each column.
        details: Dictionary containing detailed findings.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if not 0 <= rare_threshold <= 1:
        raise ValueError("rare_threshold must be between 0 and 1.")

    if not 0 <= high_cardinality_threshold <= 1:
        raise ValueError(
            "high_cardinality_threshold must be between 0 and 1."
        )

    categorical_columns = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    summary = []
    details = {}

    for column in categorical_columns:

        series = df[column].dropna().astype(str)

        if series.empty:
            continue

        total_values = len(series)
        unique_values = series.nunique()

        # 1. Detect leading/trailing whitespace
        whitespace_values = series[
            series != series.str.strip()
        ].unique().tolist()

        # 2. Detect capitalization inconsistencies
        normalized = series.str.strip().str.casefold()

        temp = pd.DataFrame({
            "original": series,
            "normalized": normalized
        })

        case_variations = {}

        for normalized_value, group in temp.groupby("normalized"):
            original_values = group["original"].unique().tolist()

            if len(original_values) > 1:
                case_variations[normalized_value] = original_values

        # 3. Detect potential spelling variations
        unique_categories = series.unique().tolist()
        spelling_candidates = []

        # Limit comparisons to avoid expensive pairwise processing
        if len(unique_categories) <= 200:

            normalized_categories = {
                value: str(value).strip().casefold()
                for value in unique_categories
            }

            for value1, value2 in combinations(unique_categories, 2):

                text1 = normalized_categories[value1]
                text2 = normalized_categories[value2]

                if len(text1) < 4 or len(text2) < 4:
                    continue

                similarity = SequenceMatcher(
                    None, text1, text2
                ).ratio()

                if 0.85 <= similarity < 1.0:
                    spelling_candidates.append({
                        "value_1": value1,
                        "value_2": value2,
                        "similarity": round(similarity, 2)
                    })

        # 4. Detect rare categories
        value_counts = series.value_counts()

        rare_categories = value_counts[
            (value_counts / total_values) < rare_threshold
        ].to_dict()

        # 5. Detect high-cardinality columns
        cardinality_ratio = unique_values / total_values

        high_cardinality = (
            cardinality_ratio >= high_cardinality_threshold
        )

        # Store summary
        summary.append({
            "column": column,
            "total_values": total_values,
            "unique_categories": unique_values,
            "whitespace_issues": len(whitespace_values),
            "case_inconsistencies": len(case_variations),
            "spelling_candidates": len(spelling_candidates),
            "rare_categories": len(rare_categories),
            "cardinality_ratio": round(cardinality_ratio, 3),
            "high_cardinality": high_cardinality
        })

        # Store detailed findings
        details[column] = {
            "whitespace_values": whitespace_values,
            "case_variations": case_variations,
            "spelling_candidates": spelling_candidates,
            "rare_categories": rare_categories,
            "high_cardinality": high_cardinality,
            "recommendation": (
                "Review this column for inconsistent or suspicious "
                "categories. Do not merge values without validation."
            )
        }

    summary_df = pd.DataFrame(summary)

    return summary_df, details