# utils/logger.py
# Simple custom logger for the Fake News Detection backend.

import logging
from config import LOG_LEVEL

# Create logger
logger = logging.getLogger("FakeNewsLogger")
logger.setLevel(LOG_LEVEL)

# Formatter
formatter = logging.Formatter(
    "[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

# Console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# Example usage:
# logger.info("Server started")
# logger.error("Something went wrong")

__all__ = ["logger"]
