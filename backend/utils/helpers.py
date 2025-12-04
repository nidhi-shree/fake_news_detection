# utils/helpers.py
# Common helper functions used across the backend.

import re
import json
from datetime import datetime


def is_json(data: str) -> bool:
    """
    Checks if a string is valid JSON.
    """
    try:
        json.loads(data)
        return True
    except Exception:
        return False


def timestamp() -> str:
    """
    Returns a formatted UTC timestamp string.
    """
    return datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")


def strip_html(text: str) -> str:
    """
    Removes HTML tags from text.
    """
    return re.sub(r"<.*?>", "", text)


def truncate_text(text: str, limit: int = 200) -> str:
    """
    Truncates long text for logging or summaries.
    """
    if len(text) <= limit:
        return text
    return text[:limit] + "..."