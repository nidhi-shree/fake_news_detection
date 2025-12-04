# utils/explain_utils.py
# helpers for formatting explanation outputs and creating color scores

def merge_subword_tokens(tokens):
    """
    Merge WordPiece '##' tokens for nicer display.
    """
    merged = []
    buffer = ""
    for t in tokens:
        if t.startswith("##"):
            buffer = buffer + t[2:]
        else:
            if buffer:
                merged.append(buffer)
            buffer = t
    if buffer:
        merged.append(buffer)
    # remove special tokens like [CLS] [SEP]
    merged = [w for w in merged if w and w not in ("[CLS]","[SEP]","[PAD]")]
    return merged

def to_color(score, vmin=-0.5, vmax=0.5):
    """
    Map score to a color: negative -> red, positive -> green.
    score is typically shap value (positive = supports 'real').
    Returns hex color string.
    """
    # normalize between -1 and 1
    if vmax == vmin:
        ratio = 0.0
    else:
        ratio = (score - vmin) / (vmax - vmin)
    # ratio 0 -> negative red, 0.5 -> neutral, 1 -> positive green
    # convert to RGB interpolation
    if score >= 0:
        # green scale
        g = int(160 + 95 * ratio)
        r = int(50 - 30 * ratio)
        b = int(80 - 30 * ratio)
    else:
        r = int(160 + 95 * (1-ratio))
        g = int(60 - 40 * (1-ratio))
        b = int(60 - 30 * (1-ratio))
    return f"rgb({r},{g},{b})"
