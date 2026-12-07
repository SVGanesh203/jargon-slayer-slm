"""Stage D: formal baseline of the UNTOUCHED base model on the frozen 20-record test set.

    python src/run_baseline.py        # runs ONCE. There is deliberately no --force flag.

Never edits data/test.json. Never loads an adapter. Never trains.
"""
import datetime
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import config as C                                   # noqa: E402
import evaluate as E                                 # noqa: E402
import infer_utils as U                              # noqa: E402
from schema import KEYS, validate_record             # noqa: E402

OUT, REP = C.ROOT / "outputs", C.ROOT / "reports"
FORMAL_OUTPUTS = ["baseline_predictions.json", "baseline_summary.json", "baseline_results.csv"]


def sha256_file(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def preflight():
    lines, ok, licence = [], True, None

    def chk(name, passed, detail=""):
        nonlocal ok
        lines.append(f"[{'PASS' if passed else 'FAIL'}] {name} {detail}".rstrip())
        ok &= bool(passed)

    def note(level, text):
        lines.append(f"[{level}] {text}")

    tp, trp = C.ROOT / "data" / "test.json", C.ROOT / "data" / "train.json"
    chk("data/test.json exists", tp.exists())
    chk("data/train.json exists", trp.exists())
    if not (tp.exists() and trp.exists()):
        return lines, False, None, None
    recs = json.loads(tp.read_text(encoding="utf-8"))
    chk("exactly 20 test records", len(recs) == 20, f"(found {len(recs)})")
    th, trh = sha256_file(tp), sha256_file(trp)
    chk("test.json sha256 equals frozen hash", th == C.TEST_SHA256, f"({th[:16]}…)")
    chk("train.json sha256 equals frozen hash", trh == C.TRAIN_SHA256, f"({trh[:16]}…)")
    chk("unique record ids", len({r["id"] for r in recs}) == len(recs))
    bad = [r["id"] for r in recs if validate_record(r["label"])]
    chk("all gold labels pass validate_record", not bad, str(bad) if bad else "")
    chk("all five keys in every gold label", all(set(r["label"]) == set(KEYS) for r in recs))
    sh = sha256_file(C.ROOT / "src" / "schema.py")
    chk("schema.py sha256 equals frozen hash", sh == C.SCHEMA_SHA256, f"({sh[:16]}…)")

    _, _, ph = C.load_prompt()
    chk("prompt sha256 equals frozen hash", ph == C.PROMPT_SHA256, f"({ph[:16]}…)")

    sc, env, mv = OUT / "smoke_test.json", REP / "stage_c_environment.md", REP / "model_card_verification.md"
    for p in (sc, env, mv):
        chk(f"Stage C evidence exists: {p.name}", p.exists())
    if mv.exists():
        t = mv.read_text(encoding="utf-8")
        chk("model_card_verification.md records pinned SHA and a live match", C.MODEL_REVISION in t and "match: True" in t)
    if sc.exists():
        txt = sc.read_text(encoding="utf-8")
        d = json.loads(txt)
        chk("smoke_test.json records the pinned SHA", C.MODEL_REVISION in txt)
        chk("smoke_test.json records the frozen prompt hash", C.PROMPT_SHA256 in txt)
        chk("smoke test pipeline functional (FP16 load + generation ran)", d.get("pipeline_functional") is True)
        # A wrong smoke answer is a MODEL finding, not a pipeline fault: warn, never block the baseline.
        note("PASS" if d.get("smoke_test_success") else "WARN",
             f"smoke semantic result: schema_valid={d.get('schema_valid')} semantic_match={d.get('semantic_match')} "
             "(informational; a base-model miss does not block the baseline)")

    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(C.MODEL_ID, revision=C.MODEL_REVISION)
        chk("pinned revision resolves to the approved full SHA", info.sha == C.MODEL_REVISION, f"({info.sha})")
        licence = (info.card_data.to_dict().get("license") if info.card_data else None)
        chk("licence metadata present", licence is not None, f"({licence})")
    except Exception as e:                                           # noqa: BLE001
        chk("pinned revision resolves via HfApi", False, repr(e))

    import torch
    chk("CUDA available", torch.cuda.is_available())
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        note("PASS" if "T4" in name else "WARN", f"GPU = {name}" + ("" if "T4" in name else "  (not a T4: recorded as is)"))
    return lines, ok, recs, licence


def main():
    OUT.mkdir(exist_ok=True); REP.mkdir(exist_ok=True)
    existing = [f for f in FORMAL_OUTPUTS if (OUT / f).exists()]
    if existing:
        sys.exit(f"Formal baseline outputs already exist: {existing}. The baseline runs once. If a run was "
                 "interrupted, move those files into outputs/partial_run_<date>/ by hand first and tell your "
                 "supervisor/reader; there is no override flag.")

    lines, ok, recs, licence = preflight()
    print("PRE-RUN INTEGRITY REPORT\n" + "\n".join(lines))
    if not ok:
        sys.exit("\nPre-run checks FAILED. No model was loaded and nothing was run.")

    t0 = time.time()
    env = U.environment_info()
    system, user_tpl, prompt_hash = C.load_prompt()
    tok, model, dtypes = U.load_model_and_tokenizer(C.MODEL_ID, C.MODEL_REVISION)
    print("parameter dtypes:", dtypes)
    if set(dtypes) != {"torch.float16"}:
        sys.exit(f"Unexpected parameter dtypes {dtypes}: stopping (no silent precision change).")
    loaded = U.loaded_commit_hash(model)
    print("loaded commit hash:", loaded)
    if loaded is not None and loaded != C.MODEL_REVISION:
        sys.exit(f"Loaded commit {loaded} != pinned {C.MODEL_REVISION}: stopping.")
    gen_cfg = C.make_generation_config(model)
    print("effective generation config:", gen_cfg.to_dict())

    entries = []
    for i, r in enumerate(recs, 1):                    # ONLY id / message / label are used
        msgs = C.build_messages(r["message"], system, user_tpl)
        try:
            raw, n_tok, hit = U.generate_raw(model, tok, msgs, gen_cfg)
            entries.append(E.score_record(r, raw, n_tok, hit))
        except Exception as ex:                        # noqa: BLE001  (recorded, never dropped)
            entries.append(E.score_record(r, None, error=repr(ex)))
        e = entries[-1]
        print(f"{i:2d}/20 {r['id']}  EM={e['exact_match']}  parse={e['parse_status']}  strict={e['strict_format']}")
    assert len(entries) == 20 and [e["id"] for e in entries] == [r["id"] for r in recs]

    metrics = E.summarise(entries)
    ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    summary = {
        "experiment": "qwen25_1.5b_base_baseline", "run_timestamp_utc": ts,
        "model": {"repository": C.MODEL_ID, "revision": C.MODEL_REVISION, "loaded_commit_hash": loaded,
                  "licence": licence, "precision": "float16", "parameter_dtypes": dtypes},
        "prompt": {"path": "prompts/extraction_prompt.txt", "sha256": prompt_hash},
        "test_file": {"path": "data/test.json", "sha256": sha256_file(C.ROOT / "data" / "test.json"), "n_records": len(recs)},
        "train_file": {"path": "data/train.json", "sha256": sha256_file(C.ROOT / "data" / "train.json")},
        "schema_file": {"path": "src/schema.py", "sha256": sha256_file(C.ROOT / "src" / "schema.py")},
        "runtime": env, "generation_config_requested": C.GENERATION_CONFIG,
        "generation_config_effective": gen_cfg.to_dict(),
        "parser_and_scoring": "schema.parse_model_output (lenient: first JSON object); schema.validate_record; "
                              "schema.exact_match; evaluate.field_correct (item/color case-insensitive, unit/intent "
                              "case-sensitive, quantity numeric, bool rejected); infer_utils.is_strict_format (diagnostic)",
        "metrics": metrics, "family_breakdown": E.family_breakdown(entries, recs),
        "records_attempted": len(recs),
        "records_completed_without_inference_error": len(recs) - metrics["inference_error_count"],
        "wall_clock_seconds": round(time.time() - t0, 1), "single_session": True,
    }
    (OUT / "baseline_predictions.json").write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "baseline_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    E.write_csv(entries, OUT / "baseline_results.csv")
    (REP / "baseline_error_analysis.md").write_text(
        E.error_analysis_draft(entries, recs, "Baseline error analysis (base Qwen2.5-1.5B-Instruct)"), encoding="utf-8")
    w = metrics["wilson_95_exact_match"]
    (REP / "baseline_run.md").write_text("\n".join([
        "# Baseline run record", "", f"- Run (UTC): {ts}", f"- Test sha256: {summary['test_file']['sha256']}",
        f"- Train sha256: {summary['train_file']['sha256']}", f"- Schema sha256: {summary['schema_file']['sha256']}",
        f"- Prompt sha256: {prompt_hash}",
        f"- Model: {C.MODEL_ID} @ {C.MODEL_REVISION} (loaded commit {loaded}; fp16, {dtypes})",
        f"- GPU: {env.get('gpu_name')} ({env.get('gpu_memory_gb')} GB) | torch {env['torch']} | CUDA {env['torch_cuda_version']}",
        f"- Packages: {json.dumps(env['packages'])} | Python {env['python']}",
        f"- Effective generation config: {json.dumps(gen_cfg.to_dict())}",
        "- Scoring: schema.parse_model_output / validate_record / exact_match (unmodified)",
        f"- Records attempted/completed: {len(recs)}/{summary['records_completed_without_inference_error']}",
        f"- Inference errors: {metrics['inference_error_count']}", "- Completed in a single session: yes",
        f"- EM: {metrics['exact_match_count']}/20 = {metrics['exact_match_pct']}%  (Wilson 95%: {w['lower']:.3f}-{w['upper']:.3f})",
        "- No fine-tuning, no adapter, no test-set prompt tuning occurred in this run.", ""]), encoding="utf-8")

    print(f"\nEXACT MATCH {metrics['exact_match_count']}/20 = {metrics['exact_match_pct']}%  "
          f"Wilson95 [{w['lower']:.3f}, {w['upper']:.3f}]")
    print("field accuracy (denominator 20):", metrics["field_accuracy_pct_denominator_n"])
    print(f"parseable {metrics['json_parseable_count']}/20 | schema-valid {metrics['schema_valid_count']}/20 | "
          f"strict {metrics['strict_format_count']}/20")


if __name__ == "__main__":
    main()
