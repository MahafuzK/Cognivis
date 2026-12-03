
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def prepare_features(df, exclude_columns=None):
    """
    Prepare numerical and categorical features for clustering.
    """

    exclude_columns = exclude_columns or []

    data = df.drop(
        columns=exclude_columns,
        errors="ignore"
    ).copy()

    # Remove identifier-like columns
    identifier_keywords = [
        "id", "name", "phone", "email",
        "address", "account_number"
    ]

    for column in data.columns:
        if any(
            keyword in column.lower()
            for keyword in identifier_keywords
        ):
            data = data.drop(columns=[column])

    # Remove columns with only one unique value
    data = data.loc[
        :,
        data.nunique(dropna=True) > 1
    ]

    # Remove completely empty columns
    data = data.dropna(axis=1, how="all")

    if data.empty:
        raise ValueError(
            "No suitable features available for segmentation."
        )

    numerical_columns = data.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = data.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    if not numerical_columns and not categorical_columns:
        raise ValueError(
            "No numerical or categorical features found."
        )

    transformers = []

    if numerical_columns:
        numerical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ])

        transformers.append((
            "numerical",
            numerical_pipeline,
            numerical_columns
        ))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_columns
        ))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    X = preprocessor.fit_transform(data)

    return X, preprocessor, data.columns.tolist()


def find_optimal_clusters(
    X,
    min_clusters=2,
    max_clusters=10
):
    """
    Evaluate different cluster counts using:
    - Inertia (Elbow Method)
    - Silhouette Score
    """

    n_samples = X.shape[0]

    if n_samples < 3:
        raise ValueError(
            "At least 3 records are required for segmentation."
        )

    max_clusters = min(
        max_clusters,
        n_samples - 1
    )

    min_clusters = max(2, min_clusters)

    if min_clusters > max_clusters:
        raise ValueError(
            "Not enough records for the requested cluster range."
        )

    results = []

    for k in range(min_clusters, max_clusters + 1):

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(X)

        # Silhouette requires at least 2 distinct clusters
        unique_labels = len(set(labels))

        if unique_labels < 2 or unique_labels >= n_samples:
            continue

        score = silhouette_score(
            X,
            labels
        )

        results.append({
            "clusters": k,
            "inertia": model.inertia_,
            "silhouette_score": score
        })

    if not results:
        raise ValueError(
            "Unable to calculate valid clustering scores."
        )

    results_df = pd.DataFrame(results)

    optimal_k = int(
        results_df.loc[
            results_df["silhouette_score"].idxmax(),
            "clusters"
        ]
    )

    return results_df, optimal_k


def train_kmeans(X, n_clusters):
    """
    Train the final K-Means clustering model.
    """

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X)

    return model, labels


def run_segmentation(
    df,
    n_clusters=None,
    exclude_columns=None
):
    """
    Complete customer segmentation pipeline.
    """

    X, preprocessor, feature_columns = prepare_features(
        df,
        exclude_columns=exclude_columns
    )

    if X.shape[0] < 3:
        raise ValueError(
            "At least 3 records are required."
        )

    # Find suitable cluster count
    evaluation_results, optimal_k = find_optimal_clusters(
        X
    )

    # Use user-selected cluster count if provided
    selected_k = (
        optimal_k
        if n_clusters is None
        else int(n_clusters)
    )

    if selected_k < 2 or selected_k >= X.shape[0]:
        raise ValueError(
            "Cluster count must be between 2 and number of records - 1."
        )

    model, labels = train_kmeans(
        X,
        selected_k
    )

    segmented_df = df.copy()

    segmented_df["cluster"] = labels

    return {
        "model": model,
        "preprocessor": preprocessor,
        "segmented_data": segmented_df,
        "evaluation_results": evaluation_results,
        "optimal_clusters": optimal_k,
        "selected_clusters": selected_k,
        "feature_columns": feature_columns,
        "silhouette_score": float(
            silhouette_score(X, labels)
        ),
        "inertia": float(model.inertia_)
    }
