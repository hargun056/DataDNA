import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.io as pio

from src.profiling.profiler import profile_dataset
from src.quality.quality_engine import (
    calculate_quality_score,
    run_quality_analysis
)
from src.dashboard.anomaly_dashboard import render_anomaly_dashboard


st.set_page_config(
    page_title="DataDNA",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

pio.templates.default = "plotly_dark"


# UI styling

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(
            ellipse at 10% 20%,
            rgba(124, 58, 237, 0.25),
            transparent 45%
        ),
        radial-gradient(
            ellipse at 90% 15%,
            rgba(6, 182, 212, 0.18),
            transparent 40%
        ),
        radial-gradient(
            ellipse at 70% 90%,
            rgba(79, 70, 229, 0.25),
            transparent 45%
        ),
        #0B1020;

    background-size: 150% 150%;
    animation: backgroundMove 20s ease infinite;
}

@keyframes backgroundMove {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1450px;
}

[data-testid="stMain"] {
    background-image:
        linear-gradient(
            rgba(148,163,184,0.035) 1px,
            transparent 1px
        ),
        linear-gradient(
            90deg,
            rgba(148,163,184,0.035) 1px,
            transparent 1px
        );

    background-size: 35px 35px;
}

[data-testid="stHeader"] {
    background: rgba(11,16,32,0.75);
    backdrop-filter: blur(12px);
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #11162B,
        #1B1635,
        #101827
    );

    border-right: 1px solid rgba(167,139,250,0.2);
}

.dna-header {
    background: linear-gradient(
        120deg,
        #171B38,
        #312E81,
        #164E63
    );

    background-size: 200% 200%;
    animation: backgroundMove 15s ease infinite;

    padding: 35px;
    border-radius: 20px;
    border: 1px solid rgba(167,139,250,0.4);
    margin-bottom: 25px;

    box-shadow: 0 8px 30px rgba(0,0,0,0.2);
}

.dna-header h1 {
    font-size: 48px;
    color: #FFFFFF;
    margin: 5px 0;
}

.dna-header p {
    color: #CBD5E1;
    font-size: 16px;
}

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.055);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(167,139,250,0.22);
    border-radius: 16px;
    padding: 20px;
    transition: all 0.25s ease;
}

[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    border-color: #A78BFA;
    box-shadow: 0 8px 25px rgba(139,92,246,0.2);
}

[data-testid="stMetricValue"] {
    color: #C4B5FD;
    font-weight: 600;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1;
}

.feature-card {
    background: linear-gradient(
        135deg,
        rgba(139,92,246,0.12),
        rgba(6,182,212,0.05)
    );

    border: 1px solid rgba(167,139,250,0.25);
    border-radius: 18px;
    padding: 25px;
    min-height: 200px;
    transition: all 0.3s ease;
}

.feature-card:hover {
    transform: translateY(-5px);
    border-color: #A78BFA;
    box-shadow: 0 8px 25px rgba(139,92,246,0.18);
}

.feature-card h3 {
    color: #C4B5FD;
    font-size: 21px;
}

.feature-card p {
    color: #CBD5E1;
    font-size: 15px;
    line-height: 1.7;
}

.feature-number {
    color: #67E8F9;
    font-size: 30px;
    font-weight: 600;
    margin-bottom: 10px;
}

.stTabs [data-baseweb="tab-list"] {
    gap: 10px;
    flex-wrap: wrap;
}

.stTabs [data-baseweb="tab"] {
    background: rgba(255,255,255,0.045);
    border: 1px solid rgba(167,139,250,0.15);
    border-radius: 10px;
    padding: 12px 20px;
    transition: all 0.25s ease;
}

.stTabs [data-baseweb="tab"]:hover {
    background: rgba(139,92,246,0.15);
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(
        135deg,
        #6D28D9,
        #4338CA
    ) !important;

    color: white !important;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(
        135deg,
        #7C3AED,
        #4F46E5
    );

    color: white;
    border: 1px solid #A78BFA;
    border-radius: 10px;
    padding: 10px 20px;
    transition: all 0.25s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 0 20px rgba(139,92,246,0.35);
    color: white;
}

[data-testid="stFileUploaderDropzone"] {
    background: rgba(139,92,246,0.08);
    border: 2px dashed rgba(167,139,250,0.4);
    border-radius: 14px;
    transition: all 0.25s ease;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #A78BFA;
    background: rgba(139,92,246,0.15);
}

[data-testid="stDataFrame"] {
    border: 1px solid rgba(167,139,250,0.2);
    border-radius: 12px;
    overflow: hidden;
}

[data-testid="stExpander"] {
    background: rgba(255,255,255,0.035);
    border: 1px solid rgba(167,139,250,0.18);
    border-radius: 12px;
}

[data-testid="stPlotlyChart"] {
    background: rgba(255,255,255,0.025);
    border: 1px solid rgba(167,139,250,0.15);
    border-radius: 14px;
    padding: 10px;
}

h1, h2, h3 {
    color: #F1F5F9;
}

hr {
    border-color: rgba(167,139,250,0.15);
}

::-webkit-scrollbar {
    width: 8px;
}

::-webkit-scrollbar-track {
    background: #0B1020;
}

::-webkit-scrollbar-thumb {
    background: #51438A;
    border-radius: 10px;
}

@media (prefers-reduced-motion: reduce) {
    .stApp, .dna-header {
        animation: none;
    }

    * {
        transition: none !important;
    }
}

</style>
""", unsafe_allow_html=True)


# Header

st.markdown("""
<div class="dna-header">
<p style="color:#A5B4FC;font-size:12px;letter-spacing:3px;">DATA ANALYTICS PLATFORM</p>
<h1>🧬 DataDNA</h1>
<p>Dataset Quality Analysis &amp; Anomaly Detection</p>
<span style="color:#67E8F9;font-size:13px;">Explore your data. Identify problems. Improve quality.</span>
</div>
""", unsafe_allow_html=True)


def display_chart(fig):

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E2E8F0",
        margin=dict(l=20, r=20, t=45, b=20)
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None
    )


def show_footer():

    st.divider()

    st.markdown("""
<div style="text-align:center;padding:15px;color:#94A3B8;font-size:13px;">
DataDNA &nbsp; | &nbsp; Dataset Quality and Anomaly Detection &nbsp; | &nbsp; v1.0
</div>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def analyze_dataset(df):

    profile = profile_dataset(df)

    score = float(calculate_quality_score(profile))
    score = min(max(score, 0), 100)

    report = run_quality_analysis(df)

    return score, report


# Sidebar

with st.sidebar:

    st.title("🧬 DataDNA")
    st.caption("Dataset Analysis Workspace")

    st.divider()

    st.subheader("Upload Dataset")

    uploaded_file = st.file_uploader(
        "Select a CSV or Excel file",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        st.success("File uploaded")

        st.write(uploaded_file.name)

        st.caption(
            f"File size: {uploaded_file.size / 1024:.2f} KB"
        )

    st.divider()

    st.subheader("Modules")

    st.markdown("""
- Dataset Profiling
- Data Quality Analysis
- Anomaly Detection
- Readiness Assessment
- Reports
""")

    st.divider()

    with st.expander("Algorithms"):

        st.markdown("""
**Isolation Forest**

Identifies unusual records using random trees.

**Local Outlier Factor**

Detects anomalies based on local data density.
""")

    with st.expander("About DataDNA"):

        st.write(
            "DataDNA analyzes datasets to identify "
            "quality issues and unusual records "
            "before machine learning."
        )

        st.caption("Supported formats: CSV and XLSX")

    st.divider()

    st.caption("DataDNA v1.0")


# Welcome page

if uploaded_file is None:

    st.header("Dataset Analysis")

    st.write(
        "Upload a dataset to explore its structure, "
        "check data quality and detect unusual records."
    )

    c1, c2, c3 = st.columns(3)

    with c1:

        st.markdown("""
<div class="feature-card">
<div class="feature-number">01</div>
<h3>Data Profiling</h3>
<p>Explore column types, statistical summaries, missing values and dataset distributions.</p>
</div>
""", unsafe_allow_html=True)

    with c2:

        st.markdown("""
<div class="feature-card">
<div class="feature-number">02</div>
<h3>Anomaly Detection</h3>
<p>Identify unusual data points using Isolation Forest and Local Outlier Factor.</p>
</div>
""", unsafe_allow_html=True)

    with c3:

        st.markdown("""
<div class="feature-card">
<div class="feature-number">03</div>
<h3>Quality Assessment</h3>
<p>Review dataset quality, suggested improvements and downloadable analysis reports.</p>
</div>
""", unsafe_allow_html=True)

    st.divider()

    st.subheader("Getting Started")

    a, b, c, d = st.columns(4)

    with a:
        st.markdown("### 01")
        st.write("Upload dataset")

    with b:
        st.markdown("### 02")
        st.write("Review quality")

    with c:
        st.markdown("### 03")
        st.write("Detect anomalies")

    with d:
        st.markdown("### 04")
        st.write("Export results")

    st.info("Select a dataset from the sidebar to begin.")

    show_footer()

    st.stop()


# Load and analyze dataset

try:

    if uploaded_file.name.lower().endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    if df.empty:
        st.warning("The uploaded dataset is empty.")
        st.stop()

    with st.spinner("Analyzing dataset..."):
        quality_score, report = analyze_dataset(df)

    missing_count = int(df.isna().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    findings = report["findings"]

    st.success(f"Dataset loaded: {uploaded_file.name}")


    # Summary metrics

    st.header("Dataset Summary")

    a, b, c, d, e = st.columns(5)

    a.metric("Rows", f"{len(df):,}")
    b.metric("Columns", len(df.columns))
    c.metric("Missing Values", f"{missing_count:,}")
    d.metric("Duplicates", f"{duplicate_count:,}")
    e.metric("Quality Score", f"{quality_score:.1f}/100")

    st.divider()


    # Navigation

    overview, quality, anomalies, readiness = st.tabs([
        "Overview",
        "Data Quality",
        "Anomaly Detection",
        "Readiness & Reports"
    ])


    # Dataset overview

    with overview:

        st.header("Dataset Overview")

        st.subheader("Data Preview")

        preview_rows = st.slider(
            "Rows to display",
            min_value=5,
            max_value=100,
            value=20,
            step=5
        )

        st.dataframe(
            df.head(preview_rows),
            use_container_width=True
        )

        st.subheader("Column Information")

        column_info = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing Values": df.isna().sum().values,
            "Unique Values": df.nunique().values
        })

        st.dataframe(
            column_info,
            use_container_width=True
        )

        st.divider()

        left, right = st.columns(2)

        with left:

            st.subheader("Data Types")

            type_counts = (
                df.dtypes.astype(str)
                .value_counts()
                .rename_axis("Data Type")
                .reset_index(name="Count")
            )

            fig = px.pie(
                type_counts,
                names="Data Type",
                values="Count",
                hole=0.55,
                color_discrete_sequence=[
                    "#A78BFA",
                    "#22D3EE",
                    "#818CF8",
                    "#34D399",
                    "#F472B6"
                ]
            )

            fig.update_layout(height=350)

            display_chart(fig)

        with right:

            st.subheader("Data Completeness")

            completeness = pd.DataFrame({
                "Status": ["Available", "Missing"],
                "Count": [
                    df.size - missing_count,
                    missing_count
                ]
            })

            fig = px.pie(
                completeness,
                names="Status",
                values="Count",
                hole=0.55,
                color="Status",
                color_discrete_map={
                    "Available": "#34D399",
                    "Missing": "#FB7185"
                }
            )

            fig.update_layout(height=350)

            display_chart(fig)

        st.subheader("Statistical Summary")

        st.dataframe(
            df.describe(include="all"),
            use_container_width=True
        )


    # Data quality analysis

    with quality:

        st.header("Data Quality Analysis")

        missing_tab, duplicate_tab, consistency_tab, outlier_tab, findings_tab = st.tabs([
            "Missing Values",
            "Duplicates",
            "Consistency",
            "Outliers",
            "Findings"
        ])

        with missing_tab:

            st.subheader("Missing Values")

            m1, m2 = st.columns(2)

            m1.metric("Missing Values", missing_count)

            m2.metric(
                "Missing Percentage",
                f"{missing_count / df.size * 100:.2f}%"
            )

            missing = pd.DataFrame({
                "Column": df.columns,
                "Missing Count": df.isna().sum().values,
                "Missing Percentage": df.isna().mean().values * 100
            })

            missing = missing[
                missing["Missing Count"] > 0
            ]

            if missing.empty:

                st.success("No missing values found.")

            else:

                st.dataframe(
                    missing,
                    use_container_width=True
                )

                fig = px.bar(
                    missing,
                    x="Column",
                    y="Missing Percentage",
                    color="Missing Percentage",
                    color_continuous_scale="Purples",
                    title="Missing Values by Column"
                )

                display_chart(fig)

            with st.expander("Missingness Patterns"):
                st.write(report["missingness_patterns"])


        with duplicate_tab:

            st.subheader("Duplicate Records")

            d1, d2 = st.columns(2)

            d1.metric("Duplicate Rows", duplicate_count)

            d2.metric(
                "Duplicate Percentage",
                f"{duplicate_count / len(df) * 100:.2f}%"
            )

            duplicates = df[df.duplicated(keep=False)]

            if duplicates.empty:

                st.success("No duplicate records found.")

            else:

                st.warning(
                    "Review duplicate records before removing them."
                )

                st.dataframe(
                    duplicates,
                    use_container_width=True
                )


        with consistency_tab:

            st.subheader("Categorical Consistency")

            st.write(report["consistency"]["summary"])

            with st.expander("Detailed Findings", expanded=True):

                st.write(report["consistency"]["details"])


        with outlier_tab:

            st.subheader("Statistical Outliers")

            st.write(report["outliers"]["summary"])

            numeric_columns = df.select_dtypes(
                include="number"
            ).columns.tolist()

            if numeric_columns:

                selected = st.selectbox(
                    "Select a numerical column",
                    numeric_columns,
                    key="outlier_column"
                )

                left, right = st.columns(2)

                with left:

                    fig = px.box(
                        df,
                        y=selected,
                        points="outliers",
                        title=f"Box Plot: {selected}",
                        color_discrete_sequence=["#A78BFA"]
                    )

                    display_chart(fig)

                with right:

                    fig = px.histogram(
                        df,
                        x=selected,
                        nbins=30,
                        title=f"Distribution: {selected}",
                        color_discrete_sequence=["#22D3EE"]
                    )

                    display_chart(fig)

            else:

                st.info("No numerical columns available.")


        with findings_tab:

            st.subheader("Quality Findings")

            st.metric(
                "Detected Issues",
                report["total_issues"]
            )

            if findings.empty:

                st.success(
                    "No quality issues found by the current checks."
                )

            else:

                severity_options = (
                    findings["severity"].unique().tolist()
                )

                selected_severity = st.multiselect(
                    "Filter by severity",
                    severity_options,
                    default=severity_options
                )

                filtered = findings[
                    findings["severity"].isin(selected_severity)
                ]

                st.dataframe(
                    filtered,
                    use_container_width=True
                )

                severity_counts = (
                    findings["severity"]
                    .value_counts()
                    .rename_axis("Severity")
                    .reset_index(name="Count")
                )

                fig = px.bar(
                    severity_counts,
                    x="Severity",
                    y="Count",
                    color="Severity",
                    title="Issue Severity",
                    color_discrete_map={
                        "CRITICAL": "#DC2626",
                        "HIGH": "#FB7185",
                        "MEDIUM": "#FBBF24",
                        "LOW": "#34D399"
                    }
                )

                display_chart(fig)


    # Machine learning anomaly detection

    with anomalies:

        try:

            render_anomaly_dashboard(df)

        except Exception as error:

            st.error(f"Anomaly analysis failed: {error}")


    # Readiness assessment and reports

    with readiness:

        st.header("Dataset Readiness")

        readiness_score = quality_score

        if readiness_score >= 90:
            level = "Excellent"

        elif readiness_score >= 75:
            level = "Good"

        elif readiness_score >= 60:
            level = "Moderate"

        else:
            level = "Needs Improvement"

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Readiness Score",
            f"{readiness_score:.1f}/100"
        )

        r2.metric("Dataset Status", level)

        r3.metric(
            "Detected Issues",
            report["total_issues"]
        )

        st.progress(readiness_score / 100)

        if readiness_score >= 75:

            st.success(
                "The dataset has good overall quality "
                "according to the current checks."
            )

        elif readiness_score >= 60:

            st.warning(
                "Some data quality improvements are recommended."
            )

        else:

            st.error(
                "Review the detected issues before model training."
            )

        st.caption(
            "Readiness is based on the dataset quality score "
            "and does not guarantee model performance."
        )

        st.divider()

        st.subheader("Recommendations")

        if findings.empty:

            st.success("No quality issues requiring action were found.")

        else:

            recommendations = findings[
                [
                    "column",
                    "severity",
                    "issue",
                    "recommendation"
                ]
            ].copy()

            st.dataframe(
                recommendations,
                use_container_width=True
            )

            for index, (_, row) in enumerate(
                recommendations.iterrows(),
                start=1
            ):

                with st.expander(
                    f"{index}. {row['severity']} - {row['column']}"
                ):

                    st.write("**Issue:**", row["issue"])

                    st.write(
                        "**Recommendation:**",
                        row["recommendation"]
                    )

        st.divider()

        st.subheader("Export Reports")

        summary = pd.DataFrame([{
            "Dataset": uploaded_file.name,
            "Rows": len(df),
            "Columns": len(df.columns),
            "Missing Values": missing_count,
            "Duplicate Rows": duplicate_count,
            "Quality Score": quality_score,
            "Readiness Score": readiness_score,
            "Status": level,
            "Detected Issues": report["total_issues"]
        }])

        left, right = st.columns(2)

        with left:

            st.download_button(
                "Download Quality Report",
                data=findings.to_csv(index=False).encode("utf-8"),
                file_name="datadna_quality_report.csv",
                mime="text/csv"
            )

        with right:

            st.download_button(
                "Download Dataset Summary",
                data=summary.to_csv(index=False).encode("utf-8"),
                file_name="datadna_summary.csv",
                mime="text/csv"
            )


except Exception as error:

    st.error(f"Dataset analysis failed: {error}")


show_footer()