
import pandas as pd

from src.segmentation.engine import run_segmentation


def main():

    df = pd.read_csv(
        "data/raw/telecom_customers.csv"
    )

    results = run_segmentation(
        df,
        exclude_columns=[
            "customer_id",
            "customer_name",
            "churn",
            "last_recharge_date"
        ]
    )

    print("\nSEGMENTATION TEST RESULTS")
    print("-" * 40)

    print(
        "Optimal clusters:",
        results["optimal_clusters"]
    )

    print(
        "Selected clusters:",
        results["selected_clusters"]
    )

    print(
        "Silhouette Score:",
        round(results["silhouette_score"], 4)
    )

    print("\nCluster Evaluation:")
    print(results["evaluation_results"])

    print("\nCustomer Distribution:")
    print(
        results["segmented_data"]["cluster"]
        .value_counts()
        .sort_index()
    )

    print("\nTest completed successfully!")


if __name__ == "__main__":
    main()
