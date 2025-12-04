# modules/explain_attention.py
"""
Get averaged attention scores for input text from DistilBERT.
This returns per-token aggregated attention across layers/heads.
"""

import numpy as np
import torch
from models.model_loader import tokenizer, model, device
from config import MAX_TOKEN_LENGTH

def attention_scores(text: str):
    if model is None or tokenizer is None:
        raise RuntimeError("Model or tokenizer not loaded.")

    # Tokenize with return_tensors + return attention masks, ensure outputs include attentions
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=MAX_TOKEN_LENGTH
    ).to(device)

    # Forward with output_attentions=True
    model.to(device)
    model.eval()
    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)
        # outputs.attentions is a tuple: (layer_count,) each shape (batch, heads, seq_len, seq_len)
        attentions = outputs.attentions  # tuple
        # Convert to numpy (stack)
        attn_arr = torch.stack(attentions).cpu().numpy()  # layers x batch x heads x L x L

    # Reduce: average heads and layers -> average attention from token i to token j
    # We'll compute a per-token importance by averaging attention *to* token (column mean)
    # attn_arr shape: layers x 1 x heads x L x L
    avg = np.mean(attn_arr, axis=(0,2,1))  # shape (L, L) ? careful: do step by step
    # Actually do: mean over layers and heads:
    mean_over_layers_heads = np.mean(attn_arr, axis=(0,2))  # shape (batch, seq_len, seq_len)
    mean_attn = mean_over_layers_heads[0]  # seq_len x seq_len

    # Importance per token = mean of attention *to* that token across all source tokens
    token_importance = np.mean(mean_attn, axis=0).tolist()

    # Human tokens
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])

    return {
        "tokens": tokens,
        "token_importance": token_importance
    }
