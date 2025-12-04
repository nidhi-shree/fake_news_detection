# modules/extractor.py
# Utility functions for extracting metadata from URLs, domains, and text.

import re
from urllib.parse import urlparse


def extract_domain(url: str) -> str:
    """
    Extracts domain from a full URL.
    Example: https://www.bbc.com/news -> bbc.com
    """
    if not url:
        return ""

    if not url.startswith("http"):
        url = "http://" + url

    try:
        parsed = urlparse(url)
        domain = parsed.netloc.lower()

        # Remove common prefixes
        domain = re.sub(r"^www\.", "", domain)
        return domain
    except Exception:
        return ""


def extract_title_from_text(text: str) -> str:
    """
    Extracts a "possible title" from raw text.
    Optional helper for reliability or summarization.
    """
    if not isinstance(text, str):
        return ""

    # Heuristic: first sentence or first 12 words
    text = text.strip()
    if not text:
        return ""

    # Try to get the first sentence
    sentence_end = re.search(r"[.!?]", text)
    if sentence_end:
        return text[:sentence_end.start() + 1]

    # Otherwise first 12 words
    return " ".join(text.split()[:12])