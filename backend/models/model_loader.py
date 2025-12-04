# models/model_loader.py
import os
import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification
from config import MODEL_DIR

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    """
    Loads tokenizer and model from MODEL_DIR.
    """
    if not os.path.isdir(MODEL_DIR):
        raise FileNotFoundError(f"MODEL_DIR not found: {MODEL_DIR}")

    tokenizer_path = MODEL_DIR
    try:
        tokenizer = DistilBertTokenizerFast.from_pretrained(tokenizer_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load tokenizer from {tokenizer_path}: {e}")

    try:
        # --- FIX IS HERE: Add attn_implementation="eager" ---
        model = DistilBertForSequenceClassification.from_pretrained(
            MODEL_DIR,
            attn_implementation="eager" 
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load model from {MODEL_DIR}: {e}")

    model.to(device)
    model.eval()
    return tokenizer, model, device

# initialize global variables for quick import
try:
    tokenizer, model, device = load_model()
    print("[Model Loader] Model and tokenizer loaded successfully.")
except Exception as e:
    print("[Model Loader] Failed to load model:", e)
    tokenizer = None
    model = None
    device = torch.device("cpu")