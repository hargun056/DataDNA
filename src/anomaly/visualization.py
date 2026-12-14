import numpy as np
import pandas as pd

from sklearn.decomposition import PCA

from src.anomaly.preprocessing import (
    prepare_anomaly_data
)

import plotly.express as px

def generate_pca_projection(
    df,
    anomaly_results,
    exclude_columns=None
):
    """
    Generate a two-dimensional PCA projection
    for anomaly visualization.
    """

    # 1. Prepare numerical features
    prepared = prepare_anomaly_data(
        df,
        exclude_columns=exclude_columns
    )

    X = prepared["processed_data"]

    if X.shape[1] < 2:
        raise ValueError(
            "PCA visualization requires at least "
            "two suitable numerical features."
        )

    # 2. Initialize PCA
    pca = PCA(
        n_components=2,
        random_state=42
    )

    # 3. Reduce dimensionality
    projected_data = pca.fit_transform(X)

    # 4. Create projection dataframe
    projection = pd.DataFrame({
        "row_position": range(len(df)),
        "PC1": projected_data[:, 0],
        "PC2": projected_data[:, 1]
    })

    # 5. Attach anomaly information
    selected_columns = [
        "row_position",
        "row_index",
        "ensemble_score",
        "algorithm_votes",
        "priority",
        "is_anomaly"
    ]

    projection = projection.merge(
        anomaly_results[selected_columns],
        on="row_position",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    if (
        len(anomaly_results) != len(df)
        or not projection["_merge"].eq("both").all()
    ):
        raise ValueError(
            "Anomaly results do not match dataset rows."
        )

    projection = projection.drop(columns="_merge")

    # 6. Create visualization categories
    projection["category"] = np.select(
        [
            projection["algorithm_votes"] == 2,
            projection["algorithm_votes"] == 1
        ],
        [
            "Consensus Anomaly",
            "Single Algorithm Anomaly"
        ],
        default="Normal"
    )

    # 7. Calculate explained variance
    variance = pca.explained_variance_ratio_

    explained_variance = {
        "PC1": float(variance[0] * 100),
        "PC2": float(variance[1] * 100),
        "total": float(variance.sum() * 100)
    }

    # 8. Calculate feature loadings
    loadings = pd.DataFrame(
        pca.components_.T,
        index=prepared["feature_names"],
        columns=["PC1", "PC2"]
    )

    return {
        "projection": projection,
        "explained_variance": explained_variance,
        "feature_loadings": loadings,
        "features_used": prepared["feature_names"],
        "model": pca
    }
def create_anomaly_plot(pca_report):
    """
    Create an interactive anomaly scatter plot.
    """

    projection = pca_report["projection"]

    variance = pca_report["explained_variance"]

    fig = px.scatter(
        projection,

        x="PC1",
        y="PC2",

        color="category",

        color_discrete_map={
            "Normal": "#3B82F6",
            "Single Algorithm Anomaly": "#F59E0B",
            "Consensus Anomaly": "#EF4444"
        },

        hover_data=[
            "row_position",
            "row_index",
            "ensemble_score",
            "algorithm_votes",
            "priority"
        ],

        title="DataDNA Multivariate Anomaly Map",

        labels={
            "PC1": (
                f"PC1 ({variance['PC1']:.2f}% variance)"
            ),
            "PC2": (
                f"PC2 ({variance['PC2']:.2f}% variance)"
            ),
            "category": "Anomaly Category"
        }
    )

    fig.update_traces(
        marker={
            "size": 8,
            "opacity": 0.75
        }
    )

    fig.update_layout(
        height=550,
        legend_title="Detection Status"
    )

    return fig