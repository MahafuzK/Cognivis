
from src.ingestion.loader import load_dataset
from src.ingestion.cleaner import clean_dataset

from src.ml.preprocessor import prepare_features
from src.ml.trainer import train_classification_model
from src.ml.evaluator import evaluate_classification_model


# 1. Load and clean the real dataset
df = load_dataset("data/raw/telecom_customers.csv")
cleaned_df, cleaning_report = clean_dataset(df)

print("Cleaned records:", len(cleaned_df))
print("Duplicates removed:", cleaning_report["duplicates_removed"])


# 2. Prepare features and target
X, y, preprocessor = prepare_features(
    cleaned_df,
    target_column="churn",
    exclude_columns=[
        "customer_id",
        "customer_name",
        "last_recharge_date"
    ]
)

print("\nFeatures selected:", X.columns.tolist())
print("Target distribution:")
print(y.value_counts())


# 3. Train and evaluate both models
for model_name in ["logistic_regression", "random_forest"]:

    model, X_train, X_test, y_train, y_test = (
        train_classification_model(
            X, y, preprocessor, model_name
        )
    )

    results = evaluate_classification_model(
        model, X_test, y_test
    )

    print(f"\n{'=' * 40}")
    print(model_name.upper())
    print(f"{'=' * 40}")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    for metric, value in results.items():
        print(f"{metric}: {value}")
