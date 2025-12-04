# config.py
# Central configuration for the backend.

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Base directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Model directory (absolute path)
MODEL_DIR = os.path.join(BASE_DIR, "models", "distilbert_model")

# Flask
FLASK_HOST = os.getenv("FLASK_HOST", "0.0.0.0")
FLASK_PORT = int(os.getenv("FLASK_PORT", 5000))
DEBUG = os.getenv("DEBUG", "True").lower() in ("true", "1", "yes")

# MongoDB Atlas
# CRITICAL: Do not add a default value here that contains real passwords!
MONGO_URI = os.getenv("MONGO_URI") 

if not MONGO_URI:
    raise ValueError("No MONGO_URI found in environment variables. Please check your .env file.")

MONGO_DB = os.getenv("MONGO_DB", "fake_news_db")
HISTORY_COLLECTION = os.getenv("HISTORY_COLLECTION", "predictions")

# Tokenization/training defaults
MAX_TOKEN_LENGTH = int(os.getenv("MAX_TOKEN_LENGTH", 256))

# Reliability scoring options
USE_SIMILARWEB = os.getenv("USE_SIMILARWEB", "False").lower() in ("true", "1", "yes")
SIMILARWEB_API_KEY = os.getenv("SIMILARWEB_API_KEY", "")

# Export config
CFG = {
    "MODEL_DIR": MODEL_DIR,
    "MONGO_URI": MONGO_URI,
    "MONGO_DB": MONGO_DB,
    "MAX_TOKEN_LENGTH": MAX_TOKEN_LENGTH,
}