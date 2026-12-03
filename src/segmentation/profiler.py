
import pandas as pd


def generate_cluster_profiles(
    segmented_df,
    feature_columns,
    cluster_column="cluster"
):
    """
    Generate cluster profiles using only features selected
    by the segmentation engine.
    """

    if cluster_column not in segmented_df.columns:
        raise ValueError(
            f"'{cluster_column}' column not found."
        )

    if segmented_df.empty:
        raise ValueError(
            "Cannot profile an empty dataset."
        )

    # Validate selected features
    available_features = [
        col for col in feature_columns
        if col in segmented_df.columns
        and col != cluster_column
    ]

    if not available_features:
        raise ValueError(
            "No valid segmentation features available."
        )

    df = segmented_df[
        available_features + [cluster_column]
    ].copy()

    # --------------------------------------------------
    # 1. IDENTIFY FEATURE TYPES
    # --------------------------------------------------

    numerical_columns = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_columns = [
        col for col in numerical_columns
        if col != cluster_column
    ]

    categorical_columns = [
        col for col in categorical_columns
        if col != cluster_column
    ]

    # --------------------------------------------------
    # 2. CLUSTER SUMMARY
    # --------------------------------------------------

    cluster_summary = (
        df.groupby(cluster_column)
        .size()
        .reset_index(name="customer_count")
    )

    total_customers = len(df)

    cluster_summary["percentage"] = (
        cluster_summary["customer_count"]
        / total_customers
    ) * 100

    # --------------------------------------------------
    # 3. NUMERICAL PROFILES
    # --------------------------------------------------

    if numerical_columns:

        numerical_profiles = (
            df.groupby(cluster_column)[numerical_columns]
            .mean()
            .round(2)
        )

    else:

        numerical_profiles = pd.DataFrame()

    # --------------------------------------------------
    # 4. CATEGORICAL PROFILES
    # --------------------------------------------------

    categorical_data = {}

    for column in categorical_columns:

        modes = (
            df.groupby(cluster_column)[column]
            .agg(
                lambda values: (
                    values.mode().iloc[0]
                    if not values.mode().empty
                    else None
                )
            )
        )

        categorical_data[column] = modes

    if categorical_data:

        categorical_profiles = pd.DataFrame(
            categorical_data
        )

    else:

        categorical_profiles = pd.DataFrame(
            index=cluster_summary[cluster_column]
        )

    categorical_profiles.index.name = cluster_column

    # --------------------------------------------------
    # 5. CLUSTER CHARACTERISTICS
    # --------------------------------------------------

    descriptions = []

    for cluster_id in cluster_summary[cluster_column]:

        cluster_data = df[
            df[cluster_column] == cluster_id
        ]

        characteristics = []

        for column in numerical_columns:

            global_mean = df[column].mean()
            cluster_mean = cluster_data[column].mean()

            if pd.isna(global_mean) or pd.isna(cluster_mean):
                continue

            if global_mean == 0:
                continue

            difference = (
                (cluster_mean - global_mean)
                / abs(global_mean)
            ) * 100

            if difference >= 20:

                characteristics.append(
                    f"Higher {column.replace('_', ' ')}"
                )

            elif difference <= -20:

                characteristics.append(
                    f"Lower {column.replace('_', ' ')}"
                )

        description = (
            ", ".join(characteristics[:3])
            if characteristics
            else "No strong numerical differences identified"
        )

        descriptions.append({
            cluster_column: cluster_id,
            "description": description
        })

    cluster_descriptions = pd.DataFrame(
        descriptions
    )

    # --------------------------------------------------
    # 6. RETURN RESULTS
    # --------------------------------------------------

    return {
        "cluster_summary": cluster_summary,
        "numerical_profiles": numerical_profiles,
        "categorical_profiles": categorical_profiles,
        "cluster_descriptions": cluster_descriptions,
        "feature_columns": available_features
    }
