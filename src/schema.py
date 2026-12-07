"""Single source of truth for the Jargon Slayer annotation schema.

Used by: dataset builder, training prompt, inference, evaluation.
Schema v1 -- five keys, ALWAYS all present. Missing information is JSON null.
"""
import json
import re

KEYS = ("item", "quantity", "unit", "color", "intent")

# Closed intent set. When several apply, take the FIRST in this priority order.
INTENT_PRIORITY = (
    "complaint_return",    # defect / wrong shade / return / claim / credit note
    "delivery_status",     # where is my order / dispatch / tracking
    "price_check",         # asks rate / price / bhaav (wins over order: "500m chahiye, rate?")
    "sample_request",      # sample / swatch / shade card
    "availability_check",  # is it in stock / do you have / milega?
    "order",               # states a need or asks to send/confirm goods, no price question
    "unclear",             # greeting, acknowledgement, no business request
)
INTENTS = INTENT_PRIORITY

# Units are normalised to these strings. NO numeric conversion between units
# (250 yards stays 250 yards). gaj -> yards. than/taka -> thaan.
UNITS = ("meters", "yards", "kg", "pieces", "rolls", "thaan")


def validate_record(rec):
    """Return a list of schema errors ([] == valid). Strict: no extra / missing keys."""
    errs = []
    if not isinstance(rec, dict):
        return ["not_an_object"]
    missing = [k for k in KEYS if k not in rec]
    extra = [k for k in rec if k not in KEYS]
    if missing:
        errs.append(f"missing_keys:{missing}")
    if extra:
        errs.append(f"extra_keys:{extra}")
    if errs:
        return errs

    for k in ("item", "color"):
        v = rec[k]
        if v is not None and (not isinstance(v, str) or not v.strip()):
            errs.append(f"{k}_must_be_nonempty_string_or_null")
    q = rec["quantity"]
    if q is not None and (isinstance(q, bool) or not isinstance(q, (int, float)) or q <= 0):
        errs.append("quantity_must_be_positive_number_or_null")
    if rec["unit"] is not None and rec["unit"] not in UNITS:
        errs.append(f"unit_not_allowed:{rec['unit']}")
    if rec["intent"] not in INTENTS:          # intent is NEVER null
        errs.append(f"intent_not_allowed:{rec['intent']}")
    if rec["unit"] is not None and rec["quantity"] is None:
        errs.append("unit_without_quantity")
    return errs


def parse_model_output(text):
    """Extract the first JSON object from raw model text.
    Returns (obj_or_None, status) with status in {ok, no_json, invalid_json, not_object}."""
    t = re.sub(r"```(?:json)?", "", text).strip()
    start = t.find("{")
    if start < 0:
        return None, "no_json"
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[start:])
    except json.JSONDecodeError:
        return None, "invalid_json"
    return (obj, "ok") if isinstance(obj, dict) else (None, "not_object")


def _norm(v):
    if isinstance(v, str):
        return v.strip().lower()
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    return v


def exact_match(gold, pred):
    """Official scoring rule: invalid JSON / schema error => 0. Key order & spacing ignored.
    Strings compared after strip()+lower(); numbers compared numerically (500 == 500.0)."""
    if pred is None or validate_record(pred):
        return False
    return all(_norm(gold[k]) == _norm(pred[k]) for k in KEYS)
