
import streamlit as st
import pandas as pd

from src.segmentation.engine import run_segmentation
from src.segmentation.profiler import generate_cluster_profiles


def render_segmentation(cleaned_df):

    # --------------------------------------------------
    # 1. PAGE HEADER
    # --------------------------------------------------

    st.title("Customer Segmentation")

    st.caption(
        "Discover meaningful customer groups using "
        "unsupervised machine learning and K-Means clustering."
    )

    st.divider()

    if cleaned_df is None or cleaned_df.empty:
        st.warning("No approved dataset available.")
        return

    # --------------------------------------------------
    # 2. CONFIGURATION
    # --------------------------------------------------

    st.subheader("Segmentation Configuration")

    # Automatically exclude identifiers, dates and target labels
    default_exclusions = [
        column for column in cleaned_df.columns
        if any(
            keyword in column.lower()
            for keyword in [
                "id", "name", "date", "time",
                "phone", "email", "address",
                "churn", "target", "label"
            ]
        )
    ]

    excluded_columns = st.multiselect(
        "Columns to exclude from clustering",
        options=cleaned_df.columns.tolist(),
        default=default_exclusions,
        key="segmentation_exclusions"
    )

    col1, col2 = st.columns(2)

    with col1:
        cluster_mode = st.radio(
            "Cluster selection",
            ["Automatic", "Manual"],
            horizontal=True
        )

    with col2:
        if cluster_mode == "Manual":
            selected_k = st.number_input(
                "Number of clusters",
                min_value=2,
                max_value=min(10, len(cleaned_df) - 1),
                value=5
            )
        else:
            selected_k = None
            st.info("Cognivis will select a cluster count using Silhouette Score.")

    # --------------------------------------------------
    # 3. RUN SEGMENTATION
    # --------------------------------------------------

    if st.button(
        "Run Customer Segmentation",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Analyzing customer patterns and generating clusters..."
            ):

                results = run_segmentation(
                    df=cleaned_df,
                    n_clusters=selected_k,
                    exclude_columns=excluded_columns
                )

                profiles = generate_cluster_profiles(
                    segmented_df=results["segmented_data"],
                    feature_columns=results["feature_columns"]
                )

                st.session_state["segmentation_results"] = {
                    "results": results,
                    "profiles": profiles
                }

                st.success(
                    "Customer segmentation completed successfully!"
                )

        except Exception as error:

            st.error(
                f"Segmentation failed: {error}"
            )

    # --------------------------------------------------
    # 4. LOAD RESULTS
    # --------------------------------------------------

    saved_results = st.session_state.get(
        "segmentation_results"
    )

    if saved_results is None:
        st.info(
            "Configure your segmentation settings and run the analysis."
        )
        return

    results = saved_results["results"]
    profiles = saved_results["profiles"]

    # --------------------------------------------------
    # 5. SEGMENTATION OVERVIEW
    # --------------------------------------------------

    st.divider()

    st.header("Segmentation Overview")

    segmented_df = results["segmented_data"]

    total_customers = len(segmented_df)
    total_clusters = results["selected_clusters"]

    silhouette = results["silhouette_score"]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Customers",
        total_customers
    )

    col2.metric(
        "Customer Segments",
        total_clusters
    )

    col3.metric(
        "Silhouette Score",
        f"{silhouette:.3f}"
    )

    st.caption(
        "Silhouette scores closer to 1 generally indicate better-separated "
        "clusters. Low or negative scores suggest overlapping or poorly "
        "separated segments."
    )

    # --------------------------------------------------
    # 6. CLUSTER EVALUATION
    # --------------------------------------------------

    st.divider()

    st.header("Cluster Evaluation")

    evaluation_df = results["evaluation_results"]

    st.subheader("Elbow Method")

    st.line_chart(
        evaluation_df.set_index("clusters")["inertia"]
    )

    st.subheader("Silhouette Score Comparison")

    st.line_chart(
        evaluation_df.set_index("clusters")["silhouette_score"]
    )

    st.dataframe(
        evaluation_df,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        f"Suggested cluster count: {results['optimal_clusters']} | "
        f"Selected cluster count: {results['selected_clusters']}"
    )

    # --------------------------------------------------
    # 7. CUSTOMER DISTRIBUTION
    # --------------------------------------------------

    st.divider()

    st.header("Customer Segment Distribution")

    cluster_summary = profiles["cluster_summary"]

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Customer Count")

        st.bar_chart(
            cluster_summary.set_index("cluster")["customer_count"]
        )

    with col2:
        st.subheader("Segment Percentage")

        st.bar_chart(
            cluster_summary.set_index("cluster")["percentage"]
        )

    st.dataframe(
        cluster_summary,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # 8. NUMERICAL PROFILES
    # --------------------------------------------------

    st.divider()

    st.header("Cluster Profiles")

    st.subheader("Numerical Characteristics")

    if not profiles["numerical_profiles"].empty:

        st.dataframe(
            profiles["numerical_profiles"],
            use_container_width=True
        )

    else:

        st.info("No numerical features available.")

    # --------------------------------------------------
    # 9. CATEGORICAL PROFILES
    # --------------------------------------------------

    st.subheader("Categorical Characteristics")

    if not profiles["categorical_profiles"].empty:

        st.dataframe(
            profiles["categorical_profiles"],
            use_container_width=True
        )

    else:

        st.info("No categorical features available.")

    # --------------------------------------------------
    # 10. CLUSTER DESCRIPTIONS
    # --------------------------------------------------

    st.divider()

    st.header("Understanding Customer Segments")

    descriptions = profiles["cluster_descriptions"]

    for _, row in descriptions.iterrows():

        cluster_id = row["cluster"]

        cluster_info = cluster_summary[
            cluster_summary["cluster"] == cluster_id
        ].iloc[0]

        with st.container(border=True):

            st.markdown(
                f"### Customer Segment {cluster_id}"
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "Customers",
                int(cluster_info["customer_count"])
            )

            col2.metric(
                "Customer Share",
                f"{cluster_info['percentage']:.1f}%"
            )

            st.write(
                row["description"]
            )

    # --------------------------------------------------
    # 11. CUSTOMER-LEVEL SEGMENT ASSIGNMENTS
    # --------------------------------------------------

    st.divider()

    st.header("Customer Segment Assignments")

    st.dataframe(
        segmented_df,
        use_container_width=True,
        hide_index=True
    )

    # --------------------------------------------------
    # 12. DOWNLOAD RESULTS
    # --------------------------------------------------

    csv_data = segmented_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Segmented Customer Data",
        data=csv_data,
        file_name="cognivis_customer_segments.csv",
        mime="text/csv",
        use_container_width=True
    )

    st.divider()

    st.caption(
        "COGNIVIS | Customer Intelligence"
    )
