# modules/explain_lime.py
import numpy as np
import torch
from lime.lime_text import LimeTextExplainer
from models.model_loader import tokenizer, model, device
from config import MAX_TOKEN_LENGTH

LABELS = ["Fake News", "Real News"]

def lime_predict(texts):
    """
    LIME classifier function: returns Nx2 array of probabilities.
    """
    outputs = []
    for text in texts:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=MAX_TOKEN_LENGTH
        ).to(device)

        with torch.no_grad():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        outputs.append(probs)
    return np.array(outputs)

def merge_subwords(word_list):
    """
    Merge BPE/subword tokens like '##ing' or '▁' depending on tokenizer.
    Produces human-friendly words.
    """
    merged = []
    buffer = ""
    for tok in word_list:
        # DistilBert tokenizer uses '##' for subwords (WordPiece)
        if tok.startswith("##"):
            buffer += tok[2:]
        else:
            if buffer:
                merged.append(buffer)
            buffer = tok
    if buffer:
        merged.append(buffer)
    # fallback: filter tiny tokens
    merged = [w for w in merged if len(w.strip()) > 0]
    return merged

def explain_text(text: str, num_features: int = 10, num_samples: int = 200):
    """
    Generates a LIME explanation for the given text.
    num_samples: number of perturbed samples LIME generates (lower = faster, but less accurate).
    Returns a dict with 'words' and 'weights' and optionally top positive/negative tokens.
    """
    explainer = LimeTextExplainer(class_names=LABELS)

    explanation = explainer.explain_instance(
        text,
        classifier_fn=lime_predict,
        num_features=num_features,
        num_samples=num_samples,
        labels=(0, 1)
    )

    # prefer showing explanation for the predicted class: pick label with top score
    # But for simplicity return the "Real" class explanation (label=1) and "Fake" (label=0) as well.
    exp_pos = explanation.as_list(label=1) if 1 in explanation.available_labels() else []
    exp_neg = explanation.as_list(label=0) if 0 in explanation.available_labels() else []

    # format output: merge subwords if necessary
    words_pos = [w for w, _ in exp_pos]
    weights_pos = [float(score) for _, score in exp_pos]

    words_neg = [w for w, _ in exp_neg]
    weights_neg = [float(score) for _, score in exp_neg]

    return {
        "positive": {"words": words_pos, "weights": weights_pos},
        "negative": {"words": words_neg, "weights": weights_neg}
    }
