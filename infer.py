"""
Inference helpers for the masking gateway: Detect -> Mask -> Unmask (no training code).

In Colab (after cloning the repo, same folder as train_ner.py):

    from infer import load, predict_long, mask, unmask
    tok, model, id2label, device = load("/content/drive/MyDrive/masking-thesis/runs/xlmr/best")
    ents = predict_long(text, tok, model, id2label, device)
    masked, mapping = mask(text, ents)          # keep `mapping` in memory only
    restored, stats = unmask(masked, mapping)   # stats says what could not be restored

predict_long(..., clean_up=True) also runs clean(): a rule layer on top of the model (hybrid detector, v1).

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



# ------------------------------------------------------------- hybrid clean-up layer
# The model works on word pieces, so on real text it can (a) cut words in the middle,
# (b) split one long number into two spans with different labels, and (c) call dates,
# amounts or invoice numbers sensitive. These rules fix that with plain checks.
FAMILY16 = {"NIK", "KK", "NPWP_NIK", "SIM_NIK"}                       # all 16 digits
DIGIT_LABELS = FAMILY16 | {"NPWP_15", "BPJS", "STNK_SERIAL", "SIM_LEGACY", "BANK_ACCOUNT",
                           "CREDIT_CARD", "PHONE_ID", "PHONE"}        # must contain no letters
_CUES16 = [("npwp", "NPWP_NIK"), ("sim", "SIM_NIK"), ("kk", "KK"), ("nik", "NIK"), ("ktp", "NIK")]


def _wordchar(c):
    return c.isalnum() or c in "-_@"


def _digits(v):
    return re.sub(r"\D", "", v)


def _valid(label, v):
    d = _digits(v)
    if label in DIGIT_LABELS and re.search(r"[A-Za-z]", v):
        return False
    if label == "IP_ADDRESS":
        m = re.fullmatch(r"(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})", v)
        return bool(m) and all(int(x) <= 255 for x in m.groups())
    if label == "EMAIL":
        return re.fullmatch(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", v) is not None
    if label in FAMILY16 or label == "CREDIT_CARD":
        return len(d) == 16
    if label == "NPWP_15":
        return len(d) == 15
    if label == "BPJS":
        return len(d) == 13
    if label == "STNK_SERIAL":
        return len(d) == 8
    if label == "SIM_LEGACY":
        return len(d) in (12, 14)
    if label == "BANK_ACCOUNT":
        return 8 <= len(d) <= 16
    if label == "PHONE_ID":
        return 9 <= len(d) <= 14
    if label == "AKTA_LAHIR":
        return re.fullmatch(r"\d{4}-(?:LU|LT)-\d{8}-\d{4}", v) is not None
    if label == "PASSPORT":
        return re.fullmatch(r"[A-Z]\d{7}", v) is not None
    if label == "PERSON":
        return len(v.strip()) >= 2
    if label in ("ADDRESS_ID", "ADDRESS", "USERNAME"):
        return len(v.strip()) >= 3
    return True


def _detect_rule_entities(text):
    """Detect Indonesian formats and credentials missed by the model."""
    found = []
    patterns = (
        ("EMAIL", r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
        ("API_KEY_TOKEN", r"(?:sk-[A-Za-z0-9]{32}|ghp_[A-Za-z0-9]{36}|AKIA[A-Z0-9]{16})"),
        ("AKTA_LAHIR", r"\b\d{4}-(?:LU|LT)-\d{8}-\d{4}\b"),
        ("IP_ADDRESS", r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
        ("PHONE", r"\(\d{3}\) \d{3}-\d{4}"),
        ("NPWP_15", r"\b\d{2}\.(?:\d{3}\.){2}\d-(?:\d{3}\.)\d{3}\b|\b\d{15}\b"),
        ("PHONE_ID", r"(?<![\d+])(?:\+62|62|0)\s?8\d{2}[\s-]?\d{3,4}[\s-]?\d{3,5}(?!\d)"),
        ("PASSPORT", r"(?<![A-Za-z0-9])[A-Z]\d{7}(?![A-Za-z0-9])"),
    )
    for label, pattern in patterns:
        for m in re.finditer(pattern, text):
            found.append({"label": label, "start": m.start(), "end": m.end()})

    cue_patterns = (
        ("BPJS", r"(?i)\bbpjs(?:\s+(?:gue|saya|kesehatan))?\s*(?:=|:)?\s*([\d\s-]{13,20})"),
        ("STNK_SERIAL", r"(?i)\b(?:no(?:mor)?(?:\s+seri)?\s+)?stnk\b[^\d]*(\d{8})"),
        ("BANK_ACCOUNT", r"(?i)\b(?:rekening|rek|account(?:\s+number)?|nomor\s+rekening)\b[^\d]*(\d{10,12})"),
        ("PASSWORD", r"(?i)\b(?:password|pass)\b\s*(?:=|:|to)?\s*'?([^\s',]+)'?"),
        ("USERNAME", r"(?i)\b(?:username|user)\b\s*(?:=|:)\s*([\w.@]+)"),
        ("CREDIT_CARD", r"(?i)\b(?:kartu\s+kredit|credit\s+card|cc|card\s+number)\b[^\d]*((?:\d[ -]?){16})"),
        ("PERSON", r"(?i)\b(?:atas\s+nama|nama(?:\s+(?:gue|saya|nya))?|namanya|a\.n\.|name)\b\s*:?[ \t]+([A-Z][A-Za-z]+(?:[ \t]+[A-Z][A-Za-z]+)?)"),
        ("PERSON", r"(?i)\b(?:Pak|Bu|Mas|Mbak)\s+([A-Z][A-Za-z]+(?:[ \t]+[A-Z][A-Za-z]+)?)"),
    )
    for label, pattern in cue_patterns:
        for m in re.finditer(pattern, text):
            value = m.group(1)
            if label in ("BPJS", "STNK_SERIAL", "BANK_ACCOUNT"):
                digits = re.sub(r"\D", "", value)
                start = m.start(1) + value.find(digits) if digits else m.start(1)
                found.append({"label": label, "start": start, "end": start + len(digits)})
            else:
                found.append({"label": label, "start": m.start(1), "end": m.end(1)})

    for m in re.finditer(r"\b\d{16}\b", text):
        back = text[max(0, m.start() - 25):m.start()].lower()
        if re.search(r"\b(?:kartu\s+kredit|credit\s+card|cc|card\s+number)\b", back):
            continue
        label = "NIK"
        for word, lab in (("npwp", "NPWP_NIK"), ("sim", "SIM_NIK"), ("kk", "KK"), ("nik", "NIK"), ("ktp", "NIK")):
            if re.search(rf"\b{word}\b", back):
                label = lab
                break
        found.append({"label": label, "start": m.start(), "end": m.end()})

    return found


def clean(text, entities):
    """Merge split numbers, trim punctuation, add rule detections missed by the model,
    and use cue words (npwp / sim / kk / nik) to label 16-digit numbers."""
    ents = sorted([dict(e) for e in entities] + _detect_rule_entities(text),
                  key=lambda e: (e["start"], -(e["end"] - e["start"])))
    merged = []
    for e in ents:                                    # 1) join touching digit-like spans
        if (merged and e["label"] in DIGIT_LABELS and merged[-1]["label"] in DIGIT_LABELS
                and merged[-1]["end"] == e["start"]):
            merged[-1]["end"] = e["end"]
            merged[-1]["label"] = merged[-1]["label"] if merged[-1]["label"] in FAMILY16 else e["label"]
        else:
            merged.append(e)
    out = []
    for e in merged:
        s, t = e["start"], e["end"]
        if e["label"] in DIGIT_LABELS or e["label"] == "EMAIL":   # 2) drop trailing punctuation
            while t > s and text[t - 1] in ".,;:":
                t -= 1
        if s >= t:
            continue
        if (s > 0 and _wordchar(text[s - 1]) and _wordchar(text[s])) or \
           (t < len(text) and _wordchar(text[t - 1]) and _wordchar(text[t])):
            continue                                  # 3) starts or ends inside a word
        label, value = e["label"], text[s:t]
        back = text[max(0, s - 25):s].lower()
        if label in FAMILY16 and len(_digits(value)) == 16:       # 4) label by cue word
            for word, lab in _CUES16:
                if re.search(rf"\b{word}\b", back):
                    label = lab
                    break
        cue_required = (
            (label in FAMILY16 and not any(re.search(rf"\b{word}\b", back)
                                           for word, _ in _CUES16))
            or (label == "BPJS" and not re.search(r"\bbpjs\b", back))
            or (label == "STNK_SERIAL" and not re.search(r"\bstnk\b", back))
            or (label == "BANK_ACCOUNT" and not re.search(r"\b(?:rekening|rek|account)\b", back))
        )
        if cue_required:
            continue
        if _valid(label, value):                      # 5) validators
            if out and s < out[-1]["end"] and t > out[-1]["start"]:
                continue
            out.append({"label": label, "start": s, "end": t})
    return out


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


def predict_long(text, tok, model, id2label, device, win=110, stride=70, clean_up=True):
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

    ents = decode(text, offsets, merge_windows(len(ids), win, stride, run), id2label)
    return clean(text, ents) if clean_up else ents
