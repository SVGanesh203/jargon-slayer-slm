"""Scoring + reporting shared by base and adapted runs. Reuses schema.py; adds no second schema."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from infer_utils import is_strict_format, wilson_interval
from schema import KEYS, _norm, exact_match, parse_model_output, validate_record

DEVANAGARI = re.compile("[\u0900-\u097f]")


def field_correct(key, gold, pred):
    """Per-field correctness. Unparseable / missing key => False. Item & colour: case-insensitive;
    unit & intent: case-sensitive (mirrors schema behaviour); quantity: numeric, bool rejected."""
    if not isinstance(pred, dict) or key not in pred:
        return False
    g, p = gold[key], pred[key]
    if key in ("unit", "intent"):
        return type(g) is type(p) and g == p
    if key == "quantity" and isinstance(p, bool):
        return False
    return _norm(g) == _norm(p)


def score_record(rec, raw, n_tokens=None, hit_limit=None, error=None):
    gold = rec["label"]
    if error is not None:
        parsed, status = None, "inference_error"
    else:
        parsed, status = parse_model_output(raw)
    errs = ["inference_error"] if error else (validate_record(parsed) if parsed is not None else ["no_parseable_json_object"])
    return {
        "id": rec["id"], "message": rec["message"], "gold": gold, "raw_output": raw,
        "parsed_prediction": parsed, "parse_status": status,
        "schema_valid": parsed is not None and not errs, "schema_errors": errs,
        "strict_format": is_strict_format(raw), "exact_match": int(exact_match(gold, parsed)),
        "field_correct": {k: field_correct(k, gold, parsed) for k in KEYS},
        "n_generated_tokens": n_tokens, "hit_max_new_tokens": hit_limit, "inference_error": error,
    }


def summarise(entries):
    n = len(entries)
    pct = lambda c: round(100 * c / n, 2)
    em = sum(e["exact_match"] for e in entries)
    parse_ok = sum(e["parse_status"] == "ok" for e in entries)
    sv = sum(e["schema_valid"] for e in entries)
    strict = sum(e["strict_format"] for e in entries)
    fc = {k: sum(e["field_correct"][k] for e in entries) for k in KEYS}
    return {
        "n_records": n, "exact_match_count": em, "exact_match_pct": pct(em),
        "json_parseable_count": parse_ok, "json_parseable_pct": pct(parse_ok),
        "schema_valid_count": sv, "schema_valid_pct": pct(sv),
        "strict_format_count": strict, "strict_format_pct": pct(strict),
        "lenient_parse_ok_but_strict_fail": sum(e["parse_status"] == "ok" and not e["strict_format"] for e in entries),
        "invalid_json_count": sum(e["parse_status"] in ("no_json", "invalid_json", "not_object") for e in entries),
        "inference_error_count": sum(e["parse_status"] == "inference_error" for e in entries),
        "missing_key_count": sum(any(x.startswith("missing_keys") for x in e["schema_errors"]) for e in entries),
        "extra_key_count": sum(any(x.startswith("extra_keys") for x in e["schema_errors"]) for e in entries),
        "parsed_but_schema_invalid_count": sum(e["parse_status"] == "ok" and not e["schema_valid"] for e in entries),
        "truncated_at_max_new_tokens_count": sum(bool(e["hit_max_new_tokens"]) for e in entries),
        "field_correct_counts": fc, "field_accuracy_pct_denominator_n": {k: pct(v) for k, v in fc.items()},
        "wilson_95_exact_match": wilson_interval(em, n),
    }


def family_breakdown(entries, recs):
    fam = {r["id"]: r["family"] for r in recs}
    agg = defaultdict(lambda: [0, 0])
    for e in entries:
        agg[fam[e["id"]]][0] += e["exact_match"]
        agg[fam[e["id"]]][1] += 1
    return {f: {"exact_match": a, "n": b} for f, (a, b) in sorted(agg.items())}


def write_csv(entries, path):
    cols = ["id", "message"] + [f"{p}_{k}" for k in KEYS for p in ("gold", "pred")] + \
           ["parse_status", "schema_valid", "strict_format", "exact_match"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for e in entries:
            pr = e["parsed_prediction"] if isinstance(e["parsed_prediction"], dict) else {}
            row = [e["id"], e["message"]]
            for k in KEYS:
                row += [("" if e["gold"][k] is None else e["gold"][k]),
                        ("" if pr.get(k) is None else pr.get(k))]
            w.writerow(row + [e["parse_status"], e["schema_valid"], e["strict_format"], e["exact_match"]])


def error_analysis_draft(entries, recs, title):
    """MECHANICAL tables only (flags derived from saved outputs). Interpretation is written by a human."""
    fam = {r["id"]: r["family"] for r in recs}
    L = [f"# {title}", "", "_Sections 1-3 are generated mechanically from the saved predictions. "
         "Section 4 (interpretation) is written after reading them. n = 20: descriptive only._", ""]
    cats = Counter()
    for e in entries:
        p = e["parsed_prediction"] if isinstance(e["parsed_prediction"], dict) else None
        if e["parse_status"] != "ok":
            cats["invalid_json_or_no_json"] += 1
        elif not e["strict_format"]:
            cats["extra_prose_or_fences (lenient parse ok)"] += 1
        if any(x.startswith("missing_keys") for x in e["schema_errors"]):
            cats["missing_keys"] += 1
        if any(x.startswith("extra_keys") for x in e["schema_errors"]):
            cats["extra_keys"] += 1
        if p:
            for k in KEYS:
                if not e["field_correct"][k]:
                    cats[f"wrong_{k}"] += 1
            for k in ("item", "quantity", "unit", "color"):
                if e["gold"][k] is None and p.get(k) is not None:
                    cats[f"unsupported_value_{k} (gold null, pred non-null)"] += 1
            if p.get("unit") is not None and p.get("quantity") is None:
                cats["unit_without_quantity"] += 1
        if DEVANAGARI.search(e["message"]) and not e["exact_match"]:
            cats["failed_on_devanagari_message"] += 1
    L += ["## 1. Failure-category counts (records can fall in several)", "", "| Category | Records |", "|---|---|"]
    L += [f"| {c} | {v} |" for c, v in sorted(cats.items())] or ["| none | 0 |"]
    L += ["", "## 2. Per-test-family exact match", "", "| Family | EM | n |", "|---|---|---|"]
    for f, d in family_breakdown(entries, recs).items():
        L.append(f"| {f} | {d['exact_match']} | {d['n']} |")
    L += ["", "## 3. Every record that is not an exact match", ""]
    for e in entries:
        if e["exact_match"]:
            continue
        raw = (e["raw_output"] or "")
        L += [f"### {e['id']}  ({fam[e['id']]})", f"- Message: `{e['message']}`",
              f"- Gold: `{json.dumps(e['gold'], ensure_ascii=False)}`",
              f"- Parsed: `{json.dumps(e['parsed_prediction'], ensure_ascii=False)}`  | parse: {e['parse_status']} | "
              f"schema errors: {e['schema_errors']} | strict_format: {e['strict_format']}",
              f"- Wrong fields: {[k for k in KEYS if not e['field_correct'][k]]}",
              "- Raw output" + (" (truncated to 800 chars; full text in the predictions JSON)" if len(raw) > 800 else "") + ":",
              "```", raw[:800], "```", ""]
    L += ["## 4. Interpretation", "", "_To be completed after review._", ""]
    return "\n".join(L)
