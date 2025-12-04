# modules/preprocess.py
# Text preprocessing utilities for the Fake News Detection system.

import re
import string
import emoji

# Basic stopwords list (you may extend or replace with NLTK)
STOPWORDS = set([
    "the", "a", "an", "is", "are", "was", "were", "and", "or", "on", "in", "to", "of",
    "for", "with", "that", "this", "it", "as", "by", "from", "at", "be", "has", "have"
])

def clean_text(text: str) -> str:
    """
    Performs lightweight preprocessing: remove URLs, emojis, punctuation,
    convert to lowercase. Avoid aggressive cleaning since BERT performs best
    with mostly raw text.
    """
    if not isinstance(text, str):
        return ""

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", "", text)

    # Remove emojis
    text = emoji.replace_emoji(text, replace="")

    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text

def remove_stopwords(text: str) -> str:
    tokens = text.split()
    filtered = [w for w in tokens if w not in STOPWORDS]
    return " ".join(filtered)

def preprocess_text(text: str) -> str:
    """
    Combined preprocessing function.
    """
    text = clean_text(text)
    text = remove_stopwords(text)
    return text
