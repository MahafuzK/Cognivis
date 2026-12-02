
import pandas as pd

from src.ml.preprocessor import prepare_features
from src.ml.trainer import (
    train_logistic_regression,
    train_random_forest
)
from src.ml.evaluator import evaluate_classification_model


df = pd.DataFrame({
    "age": [22, 25, 28, 30, 32, 35, 38, 40, 42, 45,
            24, 27, 29, 31, 34, 36, 39, 41, 43, 46],
    "monthly_bill": [200, 250, 300, 350, 400, 450, 500, 550, 600, 650,
                     220, 270, 320, 370, 420, 470, 520, 570, 620, 670],
    "contract_type": ["monthly", "yearly"] * 10,
    "city": ["Mumbai", "Delhi", "Pune", "Mumbai", "Delhi"] * 4,
    "churn": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
              1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
})

X, y, preprocessor = prepare_features(df, "churn")

# Train both models
lr_model, X_train, X_test, y_train, y_test = (
    train_logistic_regression(X, y, preprocessor)
)

rf_model, _, _, _, _ = train_random_forest(X, y, preprocessor)

# Evaluate both models
lr_results = evaluate_classification_model(
    lr_model, X_test, y_test
)

rf_results = evaluate_classification_model(
    rf_model, X_test, y_test
)

# Compare results
comparison = pd.DataFrame({
    "Logistic Regression": lr_results,
    "Random Forest": rf_results
})

print("\nMODEL COMPARISON")
print("================")
print(comparison)
