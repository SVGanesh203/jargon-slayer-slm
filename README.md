# Jargon Slayer SLM: Hinglish WhatsApp textile messages to structured JSON

**Question.** Can a small model turn a noisy Hinglish WhatsApp message from a textile customer into a reliable JSON record
(`item`, `quantity`, `unit`, `color`, `intent`), and how much does LoRA fine-tuning help on message patterns it has not seen?

**Answer, on this test set.** On 20 held-out messages from 8 template families that never appear in training, LoRA fine-tuning of
`Qwen/Qwen2.5-1.5B-Instruct` raised exact match from **7/20 (35%)** to **16/20 (80%)** with **9 records fixed and 0 broken**.
It did not fix quantities written as Hinglish number words (0/3 before and after). n = 20, one run, one seed: this is a pilot, not proof of general performance.

| Metric (same 20 test records) | Base | LoRA-adapted |
|---|---|---|
| Exact match | 7/20 (35.0%) | **16/20 (80.0%)** |
| Exact-match Wilson 95% interval | 18.1% to 56.7% | 58.4% to 91.9% |
| Item / Quantity / Unit / Colour / Intent accuracy | 17 / 17 / 10 / 15 / 17 of 20 | 20 / 17 / 19 / 20 / 19 of 20 |
| JSON parseable / schema-valid / strict single-object | 20 / 9 / 20 of 20 | 20 / 20 / 20 of 20 |

Full table, per-family results and every changed record: [`reports/comparison.md`](reports/comparison.md).
Two-page report: [`reports/evaluation_report.pdf`](reports/evaluation_report.pdf). Demo video: **[OWNER TO COMPLETE: Loom link]**

---

## Repository layout

```
data/        train.json (180)  test.json (20)  labelled_dataset.json  raw_messages.json  label_audit_sample.csv
prompts/     extraction_prompt.txt            (frozen; system + user template)
src/         schema.py  config.py  infer_utils.py  evaluate.py        (shared by every run)
             build_dataset.py                                         (Phase 1)
             verify_model.py  stage_c_smoke.py  run_baseline.py       (base model)
             lora_data.py  lora_check.py  train_lora.py  cv_select.py (LoRA training + CV)
             adapter_smoke.py  run_adapted.py  compare.py             (adapter check + formal evaluation)
             inference.py                                             (reusable app: extract_order)
models/jargon_slayer_lora/   adapter_model.safetensors (73.9 MB) + adapter_config.json + training_metadata.json
outputs/     baseline_*.json|csv   adapted_*.json|csv   evaluation_results.csv   smoke_test.json   cv/   training/
reports/     evaluation_report.pdf  comparison.md  baseline_error_analysis.md  adapted_error_analysis.md
             model_card_verification.md  stage_c_environment.md  baseline_run.md  phase3_experiment_log.md
```

## Setup and commands

Environment: Google Colab, Tesla T4. Nothing was installed: Colab's preinstalled stack was used (versions in the log below and in [`requirements.txt`](requirements.txt)).

```bash
git clone https://github.com/SVGanesh203/jargon-slayer-slm.git && cd jargon-slayer-slm
# Data is committed and hash-checked; do not regenerate it (src/build_dataset.py is kept for transparency).
python src/verify_model.py            # live Hub check of the pinned base revision -> reports/model_card_verification.md
python src/stage_c_smoke.py           # FP16 load + one non-dataset message
python src/run_baseline.py            # base model on the 20 test records (writes outputs/baseline_*; refuses to overwrite)
python src/lora_data.py               # tokenizer-only check of chat format and loss mask
python src/lora_check.py              # LoRA target modules, dtypes, memory per micro-batch
python src/train_lora.py cv --name r8_lr1e-4  --r 8  --alpha 16 --lr 1e-4    # 3 grouped folds on train.json only
python src/train_lora.py cv --name r8_lr2e-4  --r 8  --alpha 16 --lr 2e-4
python src/train_lora.py cv --name r16_lr2e-4 --r 16 --alpha 32 --lr 2e-4
python src/cv_select.py               # applies the pre-registered selection rule
python src/train_lora.py final --name r16_lr2e-4 --r 16 --alpha 32 --lr 2e-4  # all 180 records -> models/jargon_slayer_lora
python src/adapter_smoke.py           # reload adapter on the pinned base, 3 new messages, adapter on/off
python src/run_adapted.py             # formal test evaluation, run once (refuses to overwrite)
python src/compare.py                 # outputs/evaluation_results.csv + reports/comparison.md
```

To re-run the two formal evaluations, move the existing `outputs/baseline_*` / `outputs/adapted_*` files aside first; the scripts have no override flag on purpose.

### Use the adapter on a new message

```python
import sys; sys.path.insert(0, "src")
from inference import extract_order, extract_with_diagnostics
print(extract_order("Bhai 500m blue cotton chahiye"))        # validated 5-key dict, or None if the output is not schema-valid
```
```bash
python src/inference.py "Bhai 300 mtr poly cotton laal chahiye, rate batao" --compare    # base vs adapted, same input
```
The adapter loads onto the **pinned** base `Qwen/Qwen2.5-1.5B-Instruct @ 989aa7980e4cf806f80c7fef2b1adb7bc71aa306` in FP16 (it will not work on a different base revision without re-checking).

---

# Research & Experimentation Log

## 0. Timeline and integrity

| Tag | Commit | Meaning |
|---|---|---|
| `baseline-v1` | `314d58b` | code + frozen data and prompt, before any baseline run |
| `baseline-results-v1` | `21e151e` | formal baseline result and pre-registration of the Phase 3 plan |
| `adapter-v1` | `4244e39` | final adapter, CV results and training scripts |
| `results-v1` | `3f3cc7b` | formal adapted evaluation outputs: predictions, summary, CSVs, comparison table |
| `final-v1` | the commit this tag points to on GitHub | adds the evaluation scripts (`run_adapted.py`, `compare.py`), `src/inference.py`, the adapted error analysis, this README and the report |

Frozen hashes (SHA-256 prefix): `data/train.json` `553391d45f741d2f` | `data/test.json` `b27e9d6f78cd3510` | `src/schema.py` `9fe47ec840ea122d` |
prompt `6e0196780a7c7b4f` | adapter `0c557074bc8dd38c` | `outputs/baseline_predictions.json` `5178804437a2d34d` | `outputs/adapted_predictions.json` `8ac8347efd72e831`.
Every formal script re-checks these before running.

Pre-registration: the training plan, hypotheses and model-selection rule were committed in [`reports/phase3_experiment_log.md`](reports/phase3_experiment_log.md)
(commit `d66493c`, 2026-12-08 00:01 -0800 = 08:01 UTC); the first CV run's log lines are timestamped 08:12 UTC. The adapter file hash was recorded in
`outputs/training/adapter_smoke.json` before the test evaluation and re-verified by the `run_adapted.py` preflight. The test set was evaluated once per model.

## 1. GPU and stack

All numbers below are read from the runs ([`outputs/baseline_summary.json`](outputs/baseline_summary.json), [`reports/stage_c_environment.md`](reports/stage_c_environment.md)).

- GPU: **Tesla T4**, 14.56 GB usable (15360 MiB), driver 580.82.07, Google Colab free tier. BF16 reported as supported but never used; the model runs in **FP16**.
- Python 3.13.16, PyTorch 2.14.1+cu130 (CUDA 13.0), transformers 5.24.1, peft 0.22.0, accelerate 1.16.0, huggingface_hub 1.33.0, safetensors 0.8.0, tokenizers 0.23.3, datasets 5.0.1 (TRL not installed; a plain training loop is used).
- I planned a pinned older install (transformers 4.57.6 / hub 0.36.2), but Colab already ships a mutually consistent transformers 5.x stack, so nothing was installed or upgraded.

## 2. Dataset

- **200 messages**: 50 hand-labelled (20 test + 30 train) and 150 synthetic (train). Train 180 / test 20.
- **Schema** (`src/schema.py`): five keys always present; missing = JSON `null`; `intent` never null (`unclear` fallback); `unit` is one of `meters, yards, kg, pieces, rolls, thaan` and is null when `quantity` is null; no unit conversion; one item per message; intent priority `complaint_return > delivery_status > price_check > sample_request > availability_check > order > unclear`.
- **Synthetic generation** (`src/build_dataset.py`, seed 42): slot-filling from 12 families of 3 to 6 surface templates, 18 fabric names (with typo and Hindi variants), 16 colours (English and Hindi names), 6 units with abbreviations, plus noise (prefixes, suffixes, emoji, casing, 25% item typos). **No LLM generated the synthetic messages**, so labels are correct by construction from the slots.
- **Label checks**: schema validation of every record; quantity digits must appear in the message; unit surface form must appear; no duplicate messages; 30 random synthetic rows exported for human audit ([`data/label_audit_sample.csv`](data/label_audit_sample.csv)). **[OWNER TO COMPLETE: audit result, e.g. "30/30 correct" or the errors found]**
- **Hand labels**: the 50 manual messages and labels were **drafted by the AI assistant** from the schema rules. **[OWNER TO COMPLETE: state exactly what you reviewed, and which labels you changed, if any]**
- **Leakage prevention**: 18 training families (M1-M6, S01-S12) vs 8 test-only families (T1-T8); the validator fails the build if a family appears on both sides; highest test-to-train character-trigram similarity is 0.35; 0 identical messages across splits. Training has 0 messages with spelled-out quantities and 3 with Devanagari; the test set has 3 and 2.
- **Known overlap**: items, colours and intent labels recur across splits by design. The frozen prompt contains a few generic mappings that also occur in test messages (`safed`, `gaj`, `swatch`, `damage`). The test messages were written before any model run.
- **Tuning without the test set**: 3-fold CV grouped by template family inside `train.json` (folds 60/58/62). Caveat found before training: some intents occur in only one or two families, so for fold 2 the training folds contain no `delivery_status` or `unclear` example. CV intent accuracy therefore partly measures unseen intents, and intent was excluded from the selection rule.

## 3. Model choice

- **Base**: `Qwen/Qwen2.5-1.5B-Instruct`, **Apache-2.0** (live Hub check 2026-12-08T02:58:59Z, [`reports/model_card_verification.md`](reports/model_card_verification.md)), revision pinned to `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, 1,543,714,304 parameters stored as BF16 and loaded as FP16. The Hub tags list only English (`en`) and the card's language list does not name Hindi, so Hindi/Hinglish ability was an open question.
- **Method**: LoRA (not QLoRA, not full tuning): the model trains in FP16 on a T4 with a peak of about 7 GB, and the small dataset (180 examples) argues for a small number of trainable parameters.
- **Which weights change**: only LoRA A/B matrices on `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` in all 28 layers (196 wrapped linears); base weights frozen. r=16, alpha=32, dropout 0.05. Trainable parameters: **18,464,768 (derived as exactly 2x the 9,232,384 measured at r=8; exact value in [`outputs/training/final_r16_lr2e-4/metrics.json`](outputs/training/final_r16_lr2e-4/metrics.json))**, about 1.2% of the model.
- **Training format**: system = frozen prompt, user = frozen template `Message: {message}`, assistant = the gold label as JSON; loss only on the assistant JSON and `<|im_end|>` (about 95% of tokens are masked prompt; sequences are 717 to 750 tokens, longest example 750, nothing truncated).
- **Optimisation**: AdamW, lr 2e-4, weight decay 0, 10% warmup then linear decay, gradient clipping 1.0, fp16 autocast with GradScaler (adapter weights in FP32), 3 epochs, micro-batch 1 x accumulation 8 (effective batch 8), seed 42, 69 optimizer steps, 254.8 s, peak 7.03 GB.
- **Selection by CV** (3 configs x 3 folds, validation inside the training data only; rule fixed in advance: lowest mean final-epoch validation loss, tie-break within 0.01 by mean item/quantity/unit/colour accuracy):

| Config | Fold val loss (0 / 1 / 2) | Mean val loss | Mean 4-field acc |
|---|---|---|---|
| **r16, lr 2e-4** (selected) | 0.0085 / 0.0439 / 0.0854 | **0.0459** | **95.27** |
| r8, lr 2e-4 | 0.0139 / 0.0532 / 0.0890 | 0.0520 | 93.05 |
| r8, lr 1e-4 | 0.0318 / 0.0543 / 0.1048 | 0.0636 | 90.98 |

  All validation curves were still falling at epoch 3, so "better" mostly means "learns faster in a fixed 3-epoch budget". Epochs were fixed in advance and not searched. Raw folds: [`outputs/cv/`](outputs/cv/), selection: [`outputs/training/selected_config.json`](outputs/training/selected_config.json).
- **Adapted weights**: [`models/jargon_slayer_lora/`](models/jargon_slayer_lora/) (73,911,112 bytes). Reload check: [`outputs/training/adapter_smoke.json`](outputs/training/adapter_smoke.json); with the adapter disabled the base reproduced its earlier output exactly.

## 4. Failed runs and problems

| What happened | Evidence | Change and why |
|---|---|---|
| **Micro-batch 4 ran out of memory** in the LoRA pre-flight on the T4 (micro-batch 2 peaked at 11.15 GB) | CUDA allocator message `memory allocation failed with OOM ... (free: 27066368, total: 15637086208)`; [`outputs/training/lora_env_check.json`](outputs/training/lora_env_check.json) | Training uses micro-batch 1 with gradient accumulation 8 (same effective batch of 8); peak fell to about 6.9 to 7.0 GB |
| Allocator warning during CV fold 0 (`failed to allocate 455081984 bytes, free 161284096`) | console log | Non-fatal: PyTorch freed cached blocks and continued; peak allocated stayed 6.87 GB. No settings changed mid-experiment |
| Base model's smoke-test output used `"unit": "meter"` (not in the allowed set), so it failed schema validation | [`outputs/smoke_test.json`](outputs/smoke_test.json) | Recorded as a finding; the frozen prompt was **not** edited (it would have changed the baseline) |
| Process errors: first Colab commands typed in a local PowerShell; repo files were flat; `.gitignore` blocked the adapter; `baseline-v1` and an early `results-v1` tag pointed at earlier commits; the README and report were first uploaded through the GitHub web page (a duplicate `README (1).md` and a root-level PDF) and the evaluation scripts were missing from the first results commit | git history | Folder layout fixed, ignore rule negated for the adapter, `baseline-results-v1` added, the early `results-v1` tag deleted and re-created on the results commit, and the duplicates moved or removed and the scripts added in the `final-v1` commit |

## 5. Evaluation

- Same 20 test records, frozen prompt, chat template, parser, scorer and greedy decoding for both models. `run_adapted.py` refuses to run unless the effective generation config equals the baseline's.
- Raw outputs: [`outputs/baseline_predictions.json`](outputs/baseline_predictions.json), [`outputs/adapted_predictions.json`](outputs/adapted_predictions.json); summaries [`outputs/baseline_summary.json`](outputs/baseline_summary.json), [`outputs/adapted_summary.json`](outputs/adapted_summary.json); tables [`outputs/evaluation_results.csv`](outputs/evaluation_results.csv).
- Baseline errors ([`reports/baseline_error_analysis.md`](reports/baseline_error_analysis.md)): all 20 outputs were valid, strict JSON, but 11 failed the schema, every one through the `unit` field (7 surface forms such as `mtr`, `m`, `gaj`; 4 invented units with no quantity). Colour was left in Hindi or invented (`saffron`), typos were not corrected, and all 3 intent errors predicted `order`.
- Remaining errors after adaptation ([`reports/adapted_error_analysis.md`](reports/adapted_error_analysis.md)): the 3 number-word records (`dedh sau` -> 1, `paanch sau` -> 5, `do thaan` -> null; identical to the base model's values) and one vague-message intent (`bhai kuch naya aaya hai kya?` -> `unclear`, gold `availability_check`).
- Expectations written before training: supported were higher exact match, gains driven by unit and schema conventions, and number words staying hard; **not supported** was "Devanagari improves at most partially" (it went from 0/2 to 2/2, with n = 2); no regressions occurred.

## 6. Decisions I made, and AI assistance

**AI tool: Claude (Anthropic), used through claude.ai chat.** It drafted: all code in `src/` (dataset builder, schema, evaluation, baseline, training, CV selection, inference), the extraction prompt, the 50 manual message and label drafts, the error-analysis text, and the drafts of this README and the report. I ran the code on Colab, checked hashes and outputs, and own the conclusions. The AI's scripts were exercised with stub tests before Colab; the real runs are the evidence.

**One decision I made, with the evidence I checked.** I froze the extraction prompt **without** the example `dedh sau -> 150`, after it was flagged that this phrase appears verbatim in the held-out test message `m_test_15` (`grep` count: 1 in `test.json`, 0 in `train.json`), and replaced it with `teen sau -> 300`, which occurs in neither split. Putting a test phrase in the prompt would have leaked part of the answer to both models and weakened the "unseen pattern" claim for number words. Other owner decisions recorded before the baseline: lenient JSON parser for scoring plus a separate strict-format diagnostic; per-field accuracy always over 20 records; unit/intent compared case-sensitively and item/colour case-insensitively; `repetition_penalty` explicitly 1.0 (Qwen's checkpoint default of 1.1 would otherwise have applied); no override flag on the formal evaluations; the Phase 3 plan and selection rule fixed before any CV run. **[OWNER TO COMPLETE: add or edit decisions you personally made]**

## 7. Limitations

- n = 20 over 8 test-only families, one run and one seed; the intervals above are descriptive, not a significance test.
- The same person defines training and test conventions (with AI drafting), so results on real customer messages are untested.
- Training loss reached about 0.001: the adapter fits the training templates closely.
- Number-word quantities (`dedh sau`, `paanch sau`, `do thaan`) are a measured failure: 0/3 before and after.
- CV intent scores are not interpretable as generalisation (some intents have one or two training families).
- Gold conventions (canonical unit names, `gaj` = yards, `sky blue` as one value, vague messages) are project decisions.
- One item per message; no deadline or price extraction.

## 8. Colab Deploy

-  for Link access jargon_slayer_slm(https://colab.research.google.com/drive/1QQC8i5B_0F7FQZm8bDAn6blpc4U8AK-q?usp=sharing)
- for download jargon_slayer_slm.ipyub
