
import pandas as pd

from src.segmentation.engine import run_segmentation
from src.segmentation.profiler import generate_cluster_profiles


def main():

    df = pd.read_csv(
        "data/raw/telecom_customers.csv"
    )

    # Run segmentation
    results = run_segmentation(
        df,
        exclude_columns=[
            "customer_id",
            "customer_name",
            "churn",
            "last_recharge_date"
        ]
    )

    segmented_df = results["segmented_data"]

    # Generate cluster profiles
    profiles = generate_cluster_profiles(
        segmented_df
    )

    print("\nCLUSTER SUMMARY")
    print("-" * 50)
    print(profiles["cluster_summary"])

    print("\nNUMERICAL PROFILES")
    print("-" * 50)
    print(profiles["numerical_profiles"])

    print("\nCATEGORICAL PROFILES")
    print("-" * 50)
    print(profiles["categorical_profiles"])

    print("\nCLUSTER DESCRIPTIONS")
    print("-" * 50)
    print(profiles["cluster_descriptions"])

    print("\nCluster profiling test completed successfully!")


if __name__ == "__main__":
    main()
