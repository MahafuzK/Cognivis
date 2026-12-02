
import json
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4


FEEDBACK_FILE = Path("data/feedback/rejections.json")


def save_rejection_feedback(
    dataset_name,
    industry,
    rejection_reason
):
    """
    Save a user's dataset rejection feedback permanently.
    """

    # Create the feedback directory if it doesn't exist
    FEEDBACK_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Prepare the feedback record
    feedback = {
        "feedback_id": str(uuid4()),
        "dataset_name": dataset_name,
        "industry": industry,
        "rejection_reason": rejection_reason,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "pending"
    }

    # Load existing feedback records
    if FEEDBACK_FILE.exists():

        with open(FEEDBACK_FILE, "r", encoding="utf-8") as file:
            records = json.load(file)

    else:
        records = []

    # Add the new record
    records.append(feedback)

    # Save all records
    with open(FEEDBACK_FILE, "w", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            indent=4,
            ensure_ascii=False
        )

    return feedback


def get_all_feedback():

    if not FEEDBACK_FILE.exists():
        return []

    with open(FEEDBACK_FILE, "r", encoding="utf-8") as file:
        return json.load(file)
