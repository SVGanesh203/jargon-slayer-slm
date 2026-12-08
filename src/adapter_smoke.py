"""Phase 3 adapter verification. Loads the saved adapter onto the pinned base, checks recorded base id/revision,
generates for NEW messages (asserted absent from train and test), with the adapter ON and OFF (= untouched base).
NEVER reads data/test.json records for generation; test.json is only opened to assert the smoke messages are not in it.
    python src/adapter_smoke.py
"""
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import torch
from peft import PeftModel
import config as C, infer_utils as U
from schema import parse_model_output, validate_record

ADAPTER = C.ROOT / "models" / "jargon_slayer_lora"
MSGS = ["Bhai 250 meter cotton ka rate batao, blue colour available hai kya?",
        "bhaiya 90 gaj georgette maroon bhej dena kal tak",
        "theek hai bhai, kal milte hain"]

seen = {r["message"].strip().lower() for f in ("train", "test") for r in json.loads((C.ROOT / "data" / f"{f}.json").read_text(encoding="utf-8"))}
for m in MSGS:
    assert m.strip().lower() not in seen, f"smoke message is in a dataset: {m}"

cfg = json.loads((ADAPTER / "adapter_config.json").read_text())
meta = json.loads((ADAPTER / "training_metadata.json").read_text())
rev, src = (cfg.get("revision"), "adapter_config.json") if cfg.get("revision") else (meta.get("base_revision"), "training_metadata.json")
assert cfg["base_model_name_or_path"] == C.MODEL_ID, cfg["base_model_name_or_path"]
assert rev == C.MODEL_REVISION, (rev, src)
print(f"adapter records base={cfg['base_model_name_or_path']} revision={rev} (from {src}) r={cfg['r']} alpha={cfg['lora_alpha']} targets={cfg['target_modules']}")

tok, model, dtypes = U.load_model_and_tokenizer(C.MODEL_ID, C.MODEL_REVISION)
assert set(dtypes) == {"torch.float16"}
pm = PeftModel.from_pretrained(model, str(ADAPTER)); pm.eval(); model.config.use_cache = True
gen_cfg = C.make_generation_config(model)
system, tpl, ph = C.load_prompt(); assert ph == C.PROMPT_SHA256

rows = []
for m in MSGS:
    msgs = C.build_messages(m, system, tpl)
    raw_a, _, _ = U.generate_raw(pm, tok, msgs, gen_cfg)
    with pm.disable_adapter():
        raw_b, _, _ = U.generate_raw(pm, tok, msgs, gen_cfg)
    row = {"message": m}
    for tag, raw in (("adapter", raw_a), ("base_adapter_disabled", raw_b)):
        parsed, status = parse_model_output(raw)
        row[tag] = {"raw_output": raw, "parsed": parsed, "parse_status": status,
                    "schema_errors": validate_record(parsed) if parsed is not None else ["no_parseable_json_object"],
                    "strict_format": U.is_strict_format(raw)}
    rows.append(row)
    print("\nMESSAGE:", m)
    for tag in ("adapter", "base_adapter_disabled"):
        print(f"  {tag:22s}", row[tag]["raw_output"], "| schema errors:", row[tag]["schema_errors"])

out = {"adapter_path": "models/jargon_slayer_lora", "adapter_sha256": hashlib.sha256((ADAPTER / "adapter_model.safetensors").read_bytes()).hexdigest(),
       "adapter_bytes": (ADAPTER / "adapter_model.safetensors").stat().st_size, "base_model": C.MODEL_ID, "base_revision": rev, "revision_source": src,
       "prompt_sha256": ph, "generation_config_effective": gen_cfg.to_dict(), "results": rows, "env": U.environment_info()}
(C.ROOT / "outputs" / "training" / "adapter_smoke.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
print("\nADAPTER SMOKE DONE | adapter bytes:", out["adapter_bytes"], "| sha256:", out["adapter_sha256"][:16])
