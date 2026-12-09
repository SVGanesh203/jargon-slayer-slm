"""Reusable extraction app: WhatsApp message -> validated structured record, using the pinned base model + LoRA adapter.

    from inference import extract_order
    extract_order("Bhai 500m blue cotton chahiye")      # -> {"item": ..., "quantity": ..., "unit": ..., "color": ..., "intent": ...} or None

    python src/inference.py "Bhai 500m blue cotton chahiye"             # adapted model, with diagnostics
    python src/inference.py "Bhai 500m blue cotton chahiye" --compare    # base vs adapted on the same input

Safety: output is parsed with schema.parse_model_output and checked with schema.validate_record. If it is not valid,
extract_order returns None (never a half-valid record); extract_with_diagnostics returns the raw text and the errors.
Same frozen prompt, chat template and greedy decoding as the evaluation.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import config as C, infer_utils as U
from schema import parse_model_output, validate_record

ADAPTER_DIR = C.ROOT / "models" / "jargon_slayer_lora"
MAX_CHARS = 2000
_state = {}


def _load(adapter_dir=ADAPTER_DIR):
    if "pm" in _state:
        return _state
    from peft import PeftModel
    tok, model, dtypes = U.load_model_and_tokenizer(C.MODEL_ID, C.MODEL_REVISION)
    assert set(dtypes) == {"torch.float16"}, dtypes
    pm = PeftModel.from_pretrained(model, str(adapter_dir)); pm.eval(); model.config.use_cache = True
    system, tpl, _ = C.load_prompt()
    _state.update(pm=pm, tok=tok, gen_cfg=C.make_generation_config(model), system=system, tpl=tpl)
    return _state


def extract_with_diagnostics(message, use_adapter=True):
    """Returns {"record", "valid", "errors", "raw_output", "parse_status", "strict_format", "model"}."""
    if not isinstance(message, str) or not message.strip():
        return {"record": None, "valid": False, "errors": ["empty_message"], "raw_output": None, "parse_status": None, "strict_format": False, "model": None}
    if len(message) > MAX_CHARS:
        return {"record": None, "valid": False, "errors": [f"message_longer_than_{MAX_CHARS}_chars"], "raw_output": None, "parse_status": None, "strict_format": False, "model": None}
    s = _load()
    msgs = C.build_messages(message.strip(), s["system"], s["tpl"])
    try:
        if use_adapter:
            raw, _, _ = U.generate_raw(s["pm"], s["tok"], msgs, s["gen_cfg"])
        else:
            with s["pm"].disable_adapter():
                raw, _, _ = U.generate_raw(s["pm"], s["tok"], msgs, s["gen_cfg"])
    except Exception as ex:                                   # noqa: BLE001  (never crash the caller)
        return {"record": None, "valid": False, "errors": [f"generation_error: {ex!r}"], "raw_output": None, "parse_status": None, "strict_format": False, "model": None}
    parsed, status = parse_model_output(raw)
    errs = validate_record(parsed) if parsed is not None else ["no_parseable_json_object"]
    return {"record": parsed if not errs else None, "valid": not errs, "errors": errs, "raw_output": raw, "parse_status": status,
            "strict_format": U.is_strict_format(raw), "model": "adapted" if use_adapter else "base"}


def extract_order(message, use_adapter=True):
    """The validated 5-key record, or None if the message is empty/too long or the model output is not schema-valid."""
    return extract_with_diagnostics(message, use_adapter)["record"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("message"); ap.add_argument("--compare", action="store_true")
    a = ap.parse_args()
    for use in ([False, True] if a.compare else [True]):
        r = extract_with_diagnostics(a.message, use_adapter=use)
        print(f"[{r['model']}] valid={r['valid']} strict_format={r['strict_format']}")
        print("  raw   :", r["raw_output"]); print("  record:", json.dumps(r["record"], ensure_ascii=False))
        if r["errors"]:
            print("  errors:", r["errors"])
