"""Stage C evidence.  python src/stage_c_smoke.py   (run AFTER python src/verify_model.py)
Loads the pinned model in FP16, runs ONE message that is in neither dataset, writes
outputs/smoke_test.json and reports/stage_c_environment.md. Never uses a held-out test message."""
import datetime, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import config as C, infer_utils as U
from schema import exact_match, parse_model_output, validate_record

MSG = "Bhai 250 meter cotton ka rate batao, blue colour available hai kya?"
EXPECTED = {"item": "cotton", "quantity": 250, "unit": "meters", "color": "blue", "intent": "price_check"}  # smoke only

data = [r["message"].strip().lower() for f in ("train", "test")
        for r in json.loads((C.ROOT / "data" / f"{f}.json").read_text(encoding="utf-8"))]
assert MSG.strip().lower() not in data, "smoke message is in the datasets; choose another"
env = U.environment_info(); assert env["cuda_available"], "no CUDA: stop"
system, tpl, ph = C.load_prompt(); assert ph == C.PROMPT_SHA256, "prompt hash differs from frozen"
tok, model, dtypes = U.load_model_and_tokenizer(C.MODEL_ID, C.MODEL_REVISION)
assert set(dtypes) == {"torch.float16"}, f"unexpected parameter dtypes {dtypes}"
loaded = U.loaded_commit_hash(model)
assert loaded in (None, C.MODEL_REVISION), f"loaded {loaded} != pinned"
cfg = C.make_generation_config(model)
raw, n, hit = U.generate_raw(model, tok, C.build_messages(MSG, system, tpl), cfg)
parsed, status = parse_model_output(raw)
errs = validate_record(parsed) if parsed is not None else ["No parseable JSON object"]
schema_ok = parsed is not None and not errs
semantic = bool(schema_ok and exact_match(EXPECTED, parsed))
res = {"model_repository": C.MODEL_ID, "model_revision": C.MODEL_REVISION, "loaded_commit_hash": loaded,
       "prompt_path": "prompts/extraction_prompt.txt", "prompt_sha256": ph, "smoke_message": MSG,
       "expected_for_smoke_only": EXPECTED, "raw_output": raw, "parsed_output": parsed, "parser_status": status,
       "schema_validation_errors": errs, "strict_format": U.is_strict_format(raw), "n_generated_tokens": n,
       "generation_config_effective": cfg.to_dict(), "parameter_dtypes": dtypes, "runtime": env,
       "pipeline_functional": isinstance(raw, str) and len(raw) > 0,   # FP16 load + generation + decode ran
       "schema_valid": schema_ok, "semantic_match": semantic,
       "smoke_test_success": schema_ok and semantic}                  # strict definition: parse + schema + correct answer
(C.ROOT / "outputs").mkdir(exist_ok=True); (C.ROOT / "reports").mkdir(exist_ok=True)
(C.ROOT / "outputs" / "smoke_test.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
(C.ROOT / "reports" / "stage_c_environment.md").write_text("\n".join([
    "# Stage C environment",
    f"- Executed (UTC): {datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')}",
    f"- GPU: {env.get('gpu_name')} ({env.get('gpu_memory_gb')} GB) | CUDA {env['torch_cuda_version']} | bf16 supported (diagnostic only): {env.get('bf16_supported_diagnostic_only')}",
    f"- Python {env['python']} | torch {env['torch']} | packages {json.dumps(env['packages'])}",
    f"- Model {C.MODEL_ID} @ {C.MODEL_REVISION}; loaded commit {loaded}; parameter dtypes {dtypes}",
    f"- Effective generation config: {json.dumps(cfg.to_dict())}",
    f"- Pipeline functional: {res['pipeline_functional']} | schema_valid: {schema_ok} | semantic_match: {semantic} | "
    f"smoke_test_success: {res['smoke_test_success']} | strict_format: {res['strict_format']}",
    f"- Raw output: {raw!r}", "- No held-out test message was used."]) + "\n", encoding="utf-8")
print(json.dumps({k: res[k] for k in ("raw_output", "parsed_output", "parser_status", "schema_validation_errors",
      "strict_format", "pipeline_functional", "schema_valid", "semantic_match", "smoke_test_success", "loaded_commit_hash")},
      ensure_ascii=False, indent=2))
