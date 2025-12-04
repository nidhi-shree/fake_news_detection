# modules/explain_gradients.py
import torch
import numpy as np
from models.model_loader import model, tokenizer, device
from config import MAX_TOKEN_LENGTH


def explain_gradients(text: str):
    """
    Gradient-based saliency for token importance.
    Uses gradient of predicted-class logit w.r.t input embeddings.
    """

    # Tokenize input
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_TOKEN_LENGTH
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    # ---- IMPORTANT ----
    # We DO NOT use encoded["input_ids"].grad (token IDs cannot have gradients).
    # We compute gradients for the *embeddings* instead.
    # --------------------

    input_ids = encoded["input_ids"]

    # Run through embedding layer first
    embedding_layer = model.get_input_embeddings()
    embeds = embedding_layer(input_ids)
    embeds.retain_grad()   # <-- KEY FIX: enables .grad for non-leaf tensor

    model.zero_grad()
    model.eval()

    # Forward pass using embeds instead of input_ids
    outputs = model(inputs_embeds=embeds, attention_mask=encoded["attention_mask"])
    logits = outputs.logits

    # Class with highest probability
    pred_class = torch.argmax(logits, dim=1).item()

    # Backprop for predicted class logit
    logits[0, pred_class].backward()

    # ---- Get Saliency From Embedding Gradients ----
    grad = embeds.grad.detach().cpu().numpy()[0]  # shape: (num_tokens, hidden_dim)

    # Saliency = L2 norm of gradient
    saliency = np.linalg.norm(grad, axis=1)

    # Tokens
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())

    return {
        "tokens": tokens,
        "saliency": saliency.tolist(),
        "predicted_class": int(pred_class)
    }
