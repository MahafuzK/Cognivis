
import pandas as pd

from src.ml.preprocessor import prepare_features
from src.ml.trainer import train_logistic_regression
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

model, X_train, X_test, y_train, y_test = train_logistic_regression(
    X, y, preprocessor
)

results = evaluate_classification_model(model, X_test, y_test)

print("\nMODEL EVALUATION RESULTS")
print("------------------------")

for metric, value in results.items():
    print(f"{metric}: {value}")
