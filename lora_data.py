"""Phase 3 data construction + loss-mask verification. TOKENIZER ONLY: no model, no GPU, never reads data/test.json.

    python src/lora_data.py
Training text = frozen system prompt + frozen user template (config.build_messages) + gold label as JSON.
Loss is on the assistant JSON and its <|im_end|> only; everything else is -100.
"""
import hashlib, json, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import config as C
from schema import KEYS, validate_record

IM_END = "<|im_end|>"


def load_train():
    p = C.ROOT / "data" / "train.json"
    assert hashlib.sha256(p.read_bytes()).hexdigest() == C.TRAIN_SHA256, "train.json hash differs from frozen"
    recs = json.loads(p.read_text(encoding="utf-8"))
    assert len(recs) == 180
    for r in recs:
        assert not validate_record(r["label"]) and list(r["label"]) == list(KEYS), r["id"]
    return recs


def serialize_label(label):
    return json.dumps({k: label[k] for k in KEYS}, ensure_ascii=False)   # same style as model outputs


def build_example(tok, system, user_tpl, message, label):
    """Returns (input_ids, labels). Uses ONLY message and label."""
    msgs = C.build_messages(message, system, user_tpl)
    target = serialize_label(label)
    prompt_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    full_text = tok.apply_chat_template(msgs + [{"role": "assistant", "content": target}], tokenize=False)
    assert full_text.startswith(prompt_text), "chat template: prompt text is not a prefix of the full text"
    assert full_text[len(prompt_text):] == target + IM_END + "\n", "unexpected assistant rendering"
    p_ids = tok(prompt_text, add_special_tokens=False)["input_ids"]
    f_ids = tok(full_text, add_special_tokens=False)["input_ids"]
    assert f_ids[:len(p_ids)] == p_ids, "TOKEN prefix check failed (boundary merge?)"
    end_id = tok.convert_tokens_to_ids(IM_END)
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    cut = len(p_ids) + f_ids[len(p_ids):].index(end_id) + 1           # keep <|im_end|>, mask the trailing newline
    labels[cut:] = [-100] * (len(labels) - cut)
    assert any(l != -100 for l in labels) and labels[cut - 1] == end_id
    return f_ids, labels


def build_all(tok, records):
    system, user_tpl, _ = C.load_prompt()
    out = []
    for r in records:
        ids, lab = build_example(tok, system, user_tpl, r["message"], r["label"])
        out.append({"id": r["id"], "cv_fold": r["cv_fold"], "input_ids": ids, "labels": lab})  # meta is NOT a model input
    return out


def report(tok, records, examples):
    lens = [len(e["input_ids"]) for e in examples]
    tgt = [sum(l != -100 for l in e["labels"]) for e in examples]
    srt = sorted(lens)
    stats = {"n": len(examples), "len_min": min(lens), "len_mean": round(statistics.mean(lens), 1), "len_p95": srt[int(.95 * len(srt)) - 1],
             "len_max": max(lens), "target_tokens_min": min(tgt), "target_tokens_max": max(tgt),
             "prompt_fraction_masked_mean": round(1 - statistics.mean(t / l for t, l in zip(tgt, lens)), 4),
             "suggested_max_len": ((max(lens) + 63) // 64) * 64, "truncated_examples": 0,
             "im_end_id": tok.convert_tokens_to_ids(IM_END), "model_revision": C.MODEL_REVISION}
    e0 = examples[0]
    print("example 0 message:", records[0]["message"])
    print("TRAINED-ON text :", repr(tok.decode([t for t in e0["labels"] if t != -100])))
    print("MASKED head     :", repr(tok.decode(e0["input_ids"][:25])), "...")
    return stats


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, trust_remote_code=False)
    recs = load_train()
    ex = build_all(tok, recs)
    stats = report(tok, recs, ex)
    assert stats["im_end_id"] == 151645, "im_end id differs from generation eos"
    out = C.ROOT / "outputs" / "training"; out.mkdir(parents=True, exist_ok=True)
    (out / "data_check.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2)); print("DATA CHECK PASSED")
