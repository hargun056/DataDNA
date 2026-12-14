import streamlit as st
import pandas as pd
import plotly.express as px

from pathlib import Path

from src.anomaly.anomaly_engine import (
    run_anomaly_analysis
)

from src.anomaly.visualization import (
    generate_pca_projection,
    create_anomaly_plot
)

from src.anomaly.robust_zscore import (
    detect_robust_zscore
)


@st.cache_data(show_spinner=False)
def get_anomaly_report(
    df,
    contamination,
    n_neighbors,
    excluded_columns,
    isolation_weight
):

    return run_anomaly_analysis(
        df,
        contamination=contamination,
        n_neighbors=n_neighbors,
        exclude_columns=list(excluded_columns),
        isolation_weight=isolation_weight,
        lof_weight=1 - isolation_weight
    )


def render_anomaly_dashboard(df):

    st.header("ML Anomaly Intelligence")

    st.caption(
        "Detect, rank, visualize and investigate "
        "suspicious dataset records using machine learning."
    )

    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if not numeric_columns:
        st.warning(
            "Anomaly detection requires numerical features."
        )
        return

    if len(df) < 5:
        st.warning(
            "At least five records are required."
        )
        return

    # ==========================================
    # CONFIGURATION
    # ==========================================

    with st.expander(
        "Anomaly Detection Configuration",
        expanded=True
    ):

        col1, col2 = st.columns(2)

        with col1:

            contamination = st.slider(
                "Contamination",
                min_value=0.01,
                max_value=0.30,
                value=0.05,
                step=0.01,
                help="Expected anomaly proportion per ML detector."
            )

            n_neighbors = st.slider(
                "LOF Neighbors",
                min_value=2,
                max_value=50,
                value=20
            )

        with col2:

            isolation_weight = st.slider(
                "Isolation Forest Score Weight",
                min_value=0.0,
                max_value=1.0,
                value=0.5,
                step=0.05
            )

            st.caption(
                f"LOF Score Weight: "
                f"{1 - isolation_weight:.2f}"
            )

        excluded_columns = st.multiselect(
            "Exclude numerical columns",
            options=numeric_columns,
            help=(
                "Exclude identifiers, target variables "
                "and irrelevant numerical features."
            )
        )

    # ==========================================
    # RUN ANOMALY ANALYSIS
    # ==========================================

    try:

        with st.spinner(
            "Running ML anomaly analysis..."
        ):

            report = get_anomaly_report(
                df,
                contamination,
                n_neighbors,
                tuple(excluded_columns),
                isolation_weight
            )

    except ValueError as error:

        st.warning(str(error))
        return

    ensemble = report["ensemble"]

    results = ensemble["results"]

    explanations = report["explanations"]

    # ==========================================
    # SUMMARY METRICS
    # ==========================================

    m1, m2, m3, m4 = st.columns(4)

    m1.metric(
        "Records Analyzed",
        report["total_records"]
    )

    m2.metric(
        "Suspicious Records",
        ensemble["anomaly_count"]
    )

    m3.metric(
        "Consensus Anomalies",
        ensemble["consensus_count"]
    )

    m4.metric(
        "Algorithm Agreement",
        f"{ensemble['agreement_percentage']:.2f}%"
    )

    st.caption(
        "Features used: "
        + ", ".join(
            map(str, report["features_used"])
        )
    )

    st.info(
        "Anomaly flags indicate records requiring review. "
        "They do not prove that a record is incorrect."
    )

    # ==========================================
    # DASHBOARD TABS
    # ==========================================

    (
        overview_tab,
        visualization_tab,
        rankings_tab,
        explanation_tab,
        benchmark_tab
    ) = st.tabs([
        "Overview",
        "Anomaly Map",
        "Rankings",
        "Explainability",
        "Benchmarks"
    ])

    # ==========================================
    # TAB 1: OVERVIEW
    # ==========================================

    with overview_tab:

        st.subheader("Algorithm Comparison")

        comparison = pd.DataFrame(
            report["algorithm_comparison"]
        ).T.reset_index()

        comparison = comparison.rename(
            columns={"index": "Algorithm"}
        )

        try:

            baseline = detect_robust_zscore(
                df,
                exclude_columns=excluded_columns
            )

            baseline_row = pd.DataFrame([{
                "Algorithm": "Robust Z-Score",
                "anomaly_count":
                    baseline["anomaly_count"],
                "anomaly_percentage":
                    baseline["anomaly_percentage"]
            }])

            comparison = pd.concat(
                [comparison, baseline_row],
                ignore_index=True
            )

            if baseline["unscored_count"] > 0:

                st.caption(
                    f"Robust Z-Score could not score "
                    f"{baseline['unscored_count']} records."
                )

        except ValueError as error:

            st.caption(
                f"Statistical baseline unavailable: {error}"
            )

        st.dataframe(
            comparison,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            comparison,
            x="Algorithm",
            y="anomaly_count",
            color="Algorithm",
            text="anomaly_count",
            title="Detected Records by Algorithm"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Algorithm Agreement")

        agreement_df = pd.DataFrame({
            "Category": [
                "Consensus Anomalies",
                "Single Algorithm Anomalies",
                "Neither Algorithm"
            ],

            "Records": [
                ensemble["consensus_count"],
                ensemble["disagreement_count"],
                ensemble["normal_count"]
            ]
        })

        agreement_fig = px.pie(
            agreement_df,
            names="Category",
            values="Records",
            hole=0.5,

            color="Category",

            color_discrete_map={
                "Consensus Anomalies": "#EF4444",
                "Single Algorithm Anomalies": "#F59E0B",
                "Neither Algorithm": "#3B82F6"
            }
        )

        st.plotly_chart(
            agreement_fig,
            use_container_width=True
        )

    # ==========================================
    # TAB 2: ANOMALY MAP
    # ==========================================

    with visualization_tab:

        st.subheader("Multivariate Anomaly Map")

        try:

            pca_report = generate_pca_projection(
                df,
                results,
                exclude_columns=excluded_columns
            )

            variance = pca_report[
                "explained_variance"
            ]

            v1, v2, v3 = st.columns(3)

            v1.metric(
                "PC1 Variance",
                f"{variance['PC1']:.2f}%"
            )

            v2.metric(
                "PC2 Variance",
                f"{variance['PC2']:.2f}%"
            )

            v3.metric(
                "Total Variance Retained",
                f"{variance['total']:.2f}%"
            )

            fig = create_anomaly_plot(
                pca_report
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.caption(
                "PCA is a reduced-dimensional view. "
                "Some anomalies may overlap with normal records."
            )

            with st.expander(
                "Principal Component Coefficients"
            ):

                st.dataframe(
                    pca_report["feature_loadings"],
                    use_container_width=True
                )

        except ValueError as error:

            st.warning(str(error))

    # ==========================================
    # TAB 3: ANOMALY RANKINGS
    # ==========================================

    with rankings_tab:

        st.subheader("Suspicious Record Rankings")

        priority_filter = st.selectbox(
            "Filter by priority",
            [
                "All Suspicious Records",
                "HIGH",
                "MEDIUM",
                "NORMAL"
            ]
        )

        if priority_filter == "All Suspicious Records":

            filtered = results[
                results["is_anomaly"]
            ]

        else:

            filtered = results[
                results["priority"] == priority_filter
            ]

        st.caption(
            f"Showing {len(filtered)} records"
        )

        display_columns = [
            "rank",
            "row_position",
            "row_index",
            "ensemble_score",
            "isolation_normalized",
            "lof_normalized",
            "algorithm_votes",
            "priority"
        ]

        st.dataframe(
            filtered[display_columns],
            use_container_width=True,
            hide_index=True
        )

        if not filtered.empty:

            st.subheader("Inspect Original Record")

            selected_position = st.selectbox(
                "Select record position",
                filtered["row_position"].tolist(),
                key="anomaly_record_selector"
            )

            st.dataframe(
                df.iloc[[int(selected_position)]],
                use_container_width=True
            )

        st.download_button(
            label="Download Anomaly Report",

            data=filtered.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="datadna_anomaly_report.csv",

            mime="text/csv"
        )

    # ==========================================
    # TAB 4: EXPLAINABILITY
    # ==========================================

    with explanation_tab:

        st.subheader("Explainable Anomaly Intelligence")

        if explanations.empty:

            st.success(
                "No flagged records to explain."
            )

        else:

            selected_record = st.selectbox(
                "Select suspicious record",

                explanations[
                    "row_position"
                ].tolist(),

                key="explanation_record_selector"
            )

            explanation = explanations[
                explanations["row_position"]
                == selected_record
            ].iloc[0]

            e1, e2 = st.columns(2)

            e1.metric(
                "Ensemble Score",
                f"{explanation['ensemble_score']:.4f}"
            )

            e2.metric(
                "Review Priority",
                explanation["priority"]
            )

            st.markdown("#### Statistical Explanation")

            st.write(
                explanation["explanation"]
            )

            feature_details = pd.DataFrame(
                explanation["feature_details"]
            )

            if not feature_details.empty:

                fig = px.bar(
                    feature_details,
                    x="deviation_score",
                    y="feature",
                    orientation="h",
                    color="deviation_score",

                    title="Feature-Level Deviations",

                    labels={
                        "deviation_score":
                            "Absolute Modified Z-Score",
                        "feature": "Feature"
                    },

                    color_continuous_scale="Oranges"
                )

                fig.add_vline(
                    x=3.5,
                    line_dash="dash",
                    annotation_text="Review threshold"
                )

                fig.update_layout(
                    yaxis={
                        "categoryorder": "total ascending"
                    }
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                st.dataframe(
                    feature_details,
                    use_container_width=True,
                    hide_index=True
                )

            st.markdown("#### Recommendation")

            st.info(
                explanation["recommendation"]
            )

            st.caption(
                "These are statistical explanations, "
                "not direct model feature attributions."
            )

            export_explanations = explanations.drop(
                columns=["feature_details"]
            )

            st.download_button(
                label="Download Anomaly Explanations",

                data=export_explanations.to_csv(
                    index=False
                ).encode("utf-8"),

                file_name="datadna_explanations.csv",

                mime="text/csv"
            )

    # ==========================================
    # TAB 5: BENCHMARK RESULTS
    # ==========================================

    with benchmark_tab:

        st.subheader("Experimental Benchmark Results")

        st.caption(
            "Results from repeated synthetic experiments. "
            "These are not measurements on the uploaded dataset."
        )

        benchmark_path = (
            Path(__file__).resolve().parents[2]
            / "reports"
            / "benchmarks"
            / "anomaly_benchmark_summary.csv"
        )

        if not benchmark_path.exists():

            st.warning(
                "Benchmark report not found. "
                "Run python tests/test_benchmark.py"
            )

        else:

            benchmark_df = pd.read_csv(
                benchmark_path
            )

            st.dataframe(
                benchmark_df.round(4),
                use_container_width=True,
                hide_index=True
            )

            selected_metric = st.selectbox(
                "Evaluation Metric",
                [
                    "Mean_Precision",
                    "Mean_Recall",
                    "Mean_F1",
                    "Mean_AP"
                ],
                index=2
            )

            benchmark_fig = px.bar(
                benchmark_df,

                x="Scenario",
                y=selected_metric,
                color="Algorithm",

                barmode="group",

                title=(
                    f"Algorithm Comparison: "
                    f"{selected_metric}"
                )
            )

            st.plotly_chart(
                benchmark_fig,
                use_container_width=True
            )

            st.download_button(
                label="Download Benchmark Summary",

                data=benchmark_df.to_csv(
                    index=False
                ).encode("utf-8"),

                file_name="anomaly_benchmark_summary.csv",

                mime="text/csv"
            )