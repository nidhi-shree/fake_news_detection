# utils/constants.py
# Stores constant values used across the backend.

# Generic labels
FAKE_LABEL = "Fake News"
REAL_LABEL = "Real News"

LABEL_MAP = {
    0: FAKE_LABEL,
    1: REAL_LABEL
}

# Default reliability score for unknown domains
DEFAULT_RELIABILITY = 0.5

# Maximum text length for BERT
MAX_TEXT_LENGTH = 256

# API Response Keys
RESPONSE_PREDICTION = "prediction"
RESPONSE_CONFIDENCE = "confidence"
RESPONSE_RELIABILITY = "reliability_score"
RESPONSE_EXPLANATION = "explanation"

# Logging levels
LOG_INFO = "INFO"
LOG_WARN = "WARN"
LOG_ERROR = "ERROR"
