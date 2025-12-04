# database/history_ops.py
# Handles saving and retrieving model prediction history in MongoDB.

from datetime import datetime
from database.mongo_connection import get_db
from config import HISTORY_COLLECTION


def save_prediction(entry: dict) -> None:
    """
    Saves a prediction document to MongoDB.

    entry example:
    {
        "text": "sample news",
        "prediction": "Fake News",
        "confidence": 0.98,
        "reliability": 0.75
    }
    """
    db = get_db()
    if db is None:
        print("[History] No DB available. Skipping save.")
        return

    entry_to_save = entry.copy()
    entry_to_save["timestamp"] = datetime.utcnow()

    try:
        db[HISTORY_COLLECTION].insert_one(entry_to_save)
        print("[History] Saved prediction to DB.")
    except Exception as e:
        print(f"[History] Failed to save: {e}")


def get_recent_predictions(limit: int = 20):
    """
    Returns recent prediction logs from MongoDB.
    """
    db = get_db()
    if db is None:
        return []

    try:
        return list(
            db[HISTORY_COLLECTION].find().sort("timestamp", -1).limit(limit)
        )
    except Exception as e:
        print(f"[History] Failed to fetch: {e}")
        return []