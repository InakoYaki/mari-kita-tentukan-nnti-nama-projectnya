"""
Inference helpers for the masking gateway: Detect -> Mask -> Unmask (no training code).

In Colab (after cloning the repo, same folder as train_ner.py):

    from infer import load, predict_long, mask, unmask
    tok, model, id2label, device = load("/content/drive/MyDrive/masking-thesis/runs/xlmr/best")
    ents = predict_long(text, tok, model, id2label, device)
    masked, mapping = mask(text, ents)          # keep `mapping` in memory only
    restored, stats = unmask(masked, mapping)   # stats says what could not be restored

Fixes over the first experimental cell:
  * predict_long slides a window over the WHOLE text. The old cell used max_length=128
    with truncation, so everything after ~128 tokens was silently never scanned.
  * mask() gives typed, numbered placeholders ([PERSON_1]) and returns the mapping, so the
    LLM can still tell entities apart and unmask() can restore them.
  * unmask() tolerates small changes an LLM may make ([person_1], PERSON 1, no brackets)
    and reports which placeholders could not be restored (your future unmask-success metric).

Note: the same value (ignoring case/extra spaces) gets the same placeholder, and is restored
with the spelling of its FIRST occurrence.
"""
import re

from train_ner import decode


# ---------------------------------------------------------------- pure functions
def merge_windows(n, win, stride, predict_window):
    """predict_window(start, end) -> tag ids for tokens start..end-1.
    Every token keeps the prediction from the window where it sits farthest from an edge."""
    tags, margin = [0] * n, [-1] * n      # tag id 0 is "O"
    start = 0
    while start < n:
        end = min(start + win, n)
        preds = predict_window(start, end)
        for j, p in enumerate(preds):
            m = min(j, len(preds) - 1 - j)
            if m > margin[start + j]:
                margin[start + j], tags[start + j] = m, p
        if end == n:
            break
        start += stride
    return tags


def mask(text, entities):
    """Replace each entity with a typed, numbered placeholder. Returns (masked_text, mapping)."""
    counters, seen, mapping, plan = {}, {}, {}, []
    for ent in sorted(entities, key=lambda e: e["start"]):
        value = text[ent["start"]:ent["end"]]
        key = (ent["label"], " ".join(value.split()).casefold())
        if key not in seen:
            counters[ent["label"]] = counters.get(ent["label"], 0) + 1
            seen[key] = f"[{ent['label']}_{counters[ent['label']]}]"
            mapping[seen[key]] = value
        plan.append((ent["start"], ent["end"], seen[key]))
    out = text
    for s, e, ph in sorted(plan, reverse=True):      # right to left keeps positions valid
        out = out[:s] + ph + out[e:]
    return out, mapping


def _fuzzy(ph):
    label, num = ph.strip("[]").rsplit("_", 1)
    core = r"[_\s-]*".join(re.escape(p) for p in label.split("_")) + r"[_\s-]*" + num
    # bracketed form may contain spaces inside; the bare form must not touch neighbouring spaces
    return re.compile(r"\[\s*" + core + r"\s*\]|(?<![A-Za-z0-9])" + core + r"(?!\d)", re.IGNORECASE)


def unmask(text, mapping):
    """Put real values back. Exact match first, then a tolerant match. Returns (text, stats)."""
    out, restored = text, []
    for ph, value in mapping.items():
        if ph in out:
            out = out.replace(ph, value)
            restored.append(ph)
    missing = []
    for ph, value in mapping.items():
        if ph in restored:
            continue
        new, n = _fuzzy(ph).subn(lambda m: value, out)
        if n:
            out = new
            restored.append(ph)
        else:
            missing.append(ph)
    return out, {"restored": restored, "not_restored": missing}


# ------------------------------------------------------------ model-dependent code
def load(model_path):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    return tok, model, id2label, device


def predict_long(text, tok, model, id2label, device, win=110, stride=70):
    """Detect entities in text of any length (windows of `win` tokens, overlapping)."""
    import torch
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    if not ids:
        return []

    def run(start, end):
        window = [tok.cls_token_id] + ids[start:end] + [tok.sep_token_id]
        x = torch.tensor([window], device=device)
        with torch.no_grad():
            logits = model(input_ids=x, attention_mask=torch.ones_like(x)).logits[0]
        return logits.argmax(-1).tolist()[1:-1]

    return decode(text, offsets, merge_windows(len(ids), win, stride, run), id2label)
