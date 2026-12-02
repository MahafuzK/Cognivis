
from src.llm.feedback_interpreter import interpret_rejection_feedback


feedback = """
The last_recharge_date column is incorrectly classified
as usage. It should be a date column.
Also, missing dates should be preserved instead of
being automatically filled.
"""

available_columns = [
    "customer_id",
    "monthly_bill",
    "tenure",
    "last_recharge_date"
]

current_classifications = {
    "customer_id": "customer_id",
    "monthly_bill": "billing",
    "tenure": "tenure",
    "last_recharge_date": "usage"
}


result = interpret_rejection_feedback(
    rejection_reason=feedback,
    available_columns=available_columns,
    current_classifications=current_classifications
)

print("\nNLP INTERPRETATION")
print("------------------")

print("Summary:", result["summary"])

print("\nIdentified Issues:")

for issue in result["issues"]:
    print(issue)
