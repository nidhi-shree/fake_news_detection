# modules/predict.py
from models.model_loader import tokenizer, model, device
import torch
from config import MAX_TOKEN_LENGTH
from utils.constants import LABEL_MAP

def predict_text(text: str) -> dict:
    """
    Fast prediction function. Does NOT run explainability.
    Returns: {"prediction": str, "confidence": float}
    """
    if tokenizer is None or model is None:
        raise RuntimeError("Model or tokenizer not loaded.")

    # Tokenize and run (batched single example)
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_TOKEN_LENGTH
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    pred_class = int(probs.argmax())
    confidence = float(probs.max())
    label = LABEL_MAP.get(pred_class, str(pred_class))

    return {"prediction": label, "confidence": round(confidence, 4)}
