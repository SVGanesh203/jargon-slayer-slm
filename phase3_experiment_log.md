# Phase 3 experiment log (pre-registration: written BEFORE any LoRA training run)

_Status when written: baseline frozen (7/20 exact match; commit tag `baseline-v1` once pushed). No adapter exists yet.
The git commit time of this file is the evidence that it predates training._

## 1. Frozen inputs
- Base model `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` (Apache-2.0), FP16 on T4.
- `data/train.json` sha256 `553391d45f741d2f…`, 180 records. `data/test.json` is NOT used in Phase 3.
- Prompt sha256 `6e0196780a7c7b4f…`; schema sha256 `9fe47ec840ea122d…`.
- Training/validation input is built with the SAME `config.build_messages()` used at baseline and in Phase 4
  (system = frozen prompt; user = frozen template `Message: {message}`), so train and inference formats match.

## 2. Hypotheses (from `reports/baseline_error_analysis.md`; directional, not claims)
- **H1 (primary):** the adapted model gets more of the 20 held-out records exactly right than the baseline's 7/20.
  With n = 20 one record = 5 points; no significance will be claimed.
- **H2:** most of the gain comes from schema conventions: unit accuracy (baseline 10/20) and schema-valid outputs
  (baseline 9/20) rise, because all 180 training labels follow the canonical-unit and unit-null-without-quantity rules.
- **H3:** number-word quantities (0/3 at baseline) improve little or not at all: 0 of 180 training messages contain number words.
- **H4:** Devanagari (0/2 at baseline) improves at most partially: only 3 of 180 training messages are Devanagari.
- **H5:** the adapter may regress some records the baseline got right; Phase 4 reports regressions and gains.
- No training data is added/edited in response to baseline errors. Any change to this plan is logged below as a new decision.

## 3. Audit of the frozen training data (sandbox copy; hashes match the Colab run)
- 180 train / 20 test; all train labels pass `validate_record`; every record has the 5 keys; ids unique; 0 identical messages across splits.
- 18 training families, each in exactly ONE `cv_fold`; 0 train/test family overlap (test has 8 test-only families).
- Fold sizes 60 / 58 / 62.
- **Caveat found:** grouped folds make some intents scarce outside their own fold, because some intents come from only 1-2 families:

| Fold | n | price | order | avail | complaint | delivery | sample | unclear | Devanagari |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 60 | 14 | 22 | 12 | 12 | 0 | 0 | 0 | 0 |
| 1 | 58 | 14 | 26 | 6 | 0 | 0 | 12 | 0 | 3 |
| 2 | 62 | 6 | 22 | 13 | 2 | 14 | 1 | 4 | 0 |

  Validating on fold 2 trains on folds 0+1 with **no delivery_status and no unclear examples**; validating on fold 0 trains with only 2 complaint examples; fold 1 with 1 sample example.
  Consequence: CV intent accuracy partly measures "intent never seen in training", not hyperparameter quality. Re-grouping cannot fix this
  (delivery_status exists in essentially one family), so the existing folds are kept unchanged and the caveat is reported.

## 4. Proposed model-selection rule (PENDING owner approval; fixed before any run)
- Primary criterion: mean validation assistant-token loss over the 3 folds.
- Tie-break / sanity: mean accuracy over item, quantity, unit, color (intent excluded because of the caveat above).
- Exact match and intent accuracy are reported per fold as diagnostics only.
- Small grid only (see approved plan); no search beyond it; the 20 test records are never touched.

## 5. Pre-flight measurements (Colab T4, real run of `src/lora_check.py`)
- LoRA on q,k,v,o,gate,up,down in all 28 layers = 196 wrapped linears; 9,232,384 trainable / 1,552,946,688 total (0.595%) at r=8.
- Adapter params are fp32 (PEFT default), base frozen fp16; gradients finite.
- Peak memory: micro-batch 2 = 11.15 GB (loss 0.3612 on 2 train examples before any training); micro-batch 4 = CUDA OOM.
  -> training uses micro-batch 1 with gradient accumulation 8 (effective batch 8), leaving headroom.

## 6. Training plan (fixed before any run)
- Fixed: AdamW, weight decay 0.0, warmup 10% then linear decay, grad-clip 1.0, fp16 autocast + GradScaler, dropout 0.05,
  3 epochs, seed 42, max length 768 (longest example 750 tokens, nothing truncated), loss on assistant JSON + `<|im_end|>` only.
- CV grid (3 configs, 3 grouped folds each; validation = held-out train fold only): `r8_lr1e-4` (r=8, alpha=16, lr=1e-4),
  `r8_lr2e-4` (r=8, alpha=16, lr=2e-4), `r16_lr2e-4` (r=16, alpha=32, lr=2e-4).
- Epoch count is not searched: validation loss is logged each epoch to detect overfitting, and 3 epochs is the fixed setting.
- Selection: rule in section 4 via `src/cv_select.py`. The final adapter is trained once on all 180 records with the selected config.

## 7. Decisions and changes log
- (none yet)
