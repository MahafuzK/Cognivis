import os
import requests

API_BASE_URL = os.getenv(
    "API_BASE_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


def upload_dataset(file):
    response = requests.post(
        f"{API_BASE_URL}/api/ingestion/upload",
        files={
            "file": (
                file.name,
                file.getvalue(),
                file.type
            )
        },
        timeout=120
    )
    response.raise_for_status()
    return response.json()


def analyze_dataset():
    response = requests.post(
        f"{API_BASE_URL}/api/analytics/analyze",
        timeout=120
    )
    response.raise_for_status()
    return response.json()


def train_models(target_column, model_names, exclude_columns=None):
    response = requests.post(
        f"{API_BASE_URL}/api/ml/train",
        json={
            "target_column": target_column,
            "model_names": model_names,
            "exclude_columns": exclude_columns or []
        },
        timeout=300
    )
    response.raise_for_status()
    return response.json()


def run_segmentation(n_clusters=None, exclude_columns=None):
    response = requests.post(
        f"{API_BASE_URL}/api/segmentation/run",
        json={
            "n_clusters": n_clusters,
            "exclude_columns": exclude_columns or []
        },
        timeout=300
    )
    response.raise_for_status()
    return response.json()


def ask_assistant(question):
    response = requests.post(
        f"{API_BASE_URL}/api/assistant/ask",
        json={"question": question},
        timeout=120
    )
    response.raise_for_status()
    return response.json()


def reset_assistant():
    response = requests.post(
        f"{API_BASE_URL}/api/assistant/reset",
        timeout=30
    )
    response.raise_for_status()
    return response.json()


def generate_explanation(model_name, customer_index):
    response = requests.post(
        f"{API_BASE_URL}/api/explainability/generate",
        json={
            "model_name": model_name,
            "customer_index": int(customer_index)
        },
        timeout=300
    )
    response.raise_for_status()
    return response.json()
