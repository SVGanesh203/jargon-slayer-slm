# Adapted-model error analysis (LoRA r=16, alpha=32; n = 20 held-out records)

_Sections 1-3 are generated mechanically from the saved predictions. Section 4 (interpretation) is written after reading them. n = 20: descriptive only._

## 1. Failure-category counts (records can fall in several)

| Category | Records |
|---|---|
| wrong_intent | 1 |
| wrong_quantity | 3 |
| wrong_unit | 1 |

## 2. Per-test-family exact match

| Family | EM | n |
|---|---|---|
| T1_rate_first_qty_last | 2 | 2 |
| T2_devanagari_b | 2 | 2 |
| T3_formal_english | 3 | 3 |
| T4_delivery_followup | 2 | 2 |
| T5_complaint_story | 2 | 2 |
| T6_typo_sample | 3 | 3 |
| T7_number_words | 0 | 3 |
| T8_vague_missing | 2 | 3 |

## 3. Every record that is not an exact match

### m_test_15  (T7_number_words)
- Message: `dedh sau meter crepe chahiye, black`
- Gold: `{"item": "crepe", "quantity": 150, "unit": "meters", "color": "black", "intent": "order"}`
- Parsed: `{"item": "crepe", "quantity": 1, "unit": "meters", "color": "black", "intent": "order"}`  | parse: ok | schema errors: [] | strict_format: True
- Wrong fields: ['quantity']
- Raw output:
```
{"item": "crepe", "quantity": 1, "unit": "meters", "color": "black", "intent": "order"}
```

### m_test_16  (T7_number_words)
- Message: `paanch sau gaj mulmul safed mil jayega?`
- Gold: `{"item": "mulmul", "quantity": 500, "unit": "yards", "color": "white", "intent": "availability_check"}`
- Parsed: `{"item": "mulmul", "quantity": 5, "unit": "yards", "color": "white", "intent": "availability_check"}`  | parse: ok | schema errors: [] | strict_format: True
- Wrong fields: ['quantity']
- Raw output:
```
{"item": "mulmul", "quantity": 5, "unit": "yards", "color": "white", "intent": "availability_check"}
```

### m_test_17  (T7_number_words)
- Message: `do thaan corduroy bhej dena, bottle green`
- Gold: `{"item": "corduroy", "quantity": 2, "unit": "thaan", "color": "bottle green", "intent": "order"}`
- Parsed: `{"item": "corduroy", "quantity": null, "unit": null, "color": "bottle green", "intent": "order"}`  | parse: ok | schema errors: [] | strict_format: True
- Wrong fields: ['quantity', 'unit']
- Raw output:
```
{"item": "corduroy", "quantity": null, "unit": null, "color": "bottle green", "intent": "order"}
```

### m_test_18  (T8_vague_missing)
- Message: `bhai kuch naya aaya hai kya?`
- Gold: `{"item": null, "quantity": null, "unit": null, "color": null, "intent": "availability_check"}`
- Parsed: `{"item": null, "quantity": null, "unit": null, "color": null, "intent": "unclear"}`  | parse: ok | schema errors: [] | strict_format: True
- Wrong fields: ['intent']
- Raw output:
```
{"item": null, "quantity": null, "unit": null, "color": null, "intent": "unclear"}
```

## 4. Interpretation (descriptive; n = 20, one formal run)

Written after reading `outputs/adapted_predictions.json`. Every count can be checked there and in `reports/comparison.md`.

**Headline.** The adapted model gets 16/20 records exactly right (base: 7/20). All 20 outputs parse, are strict single-JSON objects and pass schema validation (base: 9/20 schema-valid). No record that the base model got right was broken (0 regressions); 9 records were fixed.

**What the 4 remaining errors are**
- Three are the number-word records (T7, 0/3 for both models). Predicted quantities are `1` for `dedh sau` (m_test_15, gold 150), `5` for `paanch sau` (m_test_16, gold 500) and `null` for `do thaan` (m_test_17, gold 2). These are exactly the values the base model produced, so adaptation changed nothing here. The training set has 0 messages with spelled-out quantities.
- m_test_17 has a second wrong field: the adapter set `unit` to null along with `quantity` (it follows the null-unit-without-quantity rule but drops `thaan`; gold has `thaan`).
- One is an intent miss: m_test_18 (`bhai kuch naya aaya hai kya?`) is labelled `unclear` instead of gold `availability_check`. The base model said `order`. The message names no product, so this label is a defensible judgement call under our own conventions.

**What changed relative to the baseline (the 9 fixed records: m_test_01, 02, 03, 04, 06, 08, 12, 13, 14)**
- Units: surface forms (`mtr`, `m`, `gaj`, `meter`) became the canonical `meters`/`yards`, and units are no longer invented when no quantity is present (base had put `kg`, `pieces`, `pieces`). Unit accuracy 10/20 -> 19/20.
- Colour: transliterated or untranslated values (`neela`, `kale`, `safed`), a dropped modifier (`sky blue` -> `blue`) and an invented colour (`saffron`) are gone. Colour 15/20 -> 20/20.
- Item: typo and compound-name errors fixed (`chifon` -> `chiffon`, `polycotton` -> `poly cotton`, `thaan corduroy` -> `corduroy`). Item 17/20 -> 20/20.
- Intent: 17/20 -> 19/20.
- Quantity unchanged at 17/20.

**Per-family exact match (2-3 records per family, descriptive only), base -> adapted:** T1 rate-first 0->2/2, T2 Devanagari 0->2/2, T3 formal English 2->3/3, T4 delivery 1->2/2, T5 complaint 2->2/2, T6 typos 0->3/3, T7 number words 0->0/3, T8 vague 2->2/3.

## 5. Check against the expectations recorded before training (`reports/phase3_experiment_log.md`)
- H1 (adapted exact match above the baseline's 7/20): supported on this test set (16/20).
- H2 (gain mostly from schema conventions; unit accuracy and schema validity rise): supported (unit 10 -> 19, schema-valid 9 -> 20). The gains also extended to item and colour, which the expectation did not single out.
- H3 (number-word quantities stay hard): consistent with the result (0/3 -> 0/3, identical wrong values).
- H4 (Devanagari improves at most partially): **not supported as stated.** Both Devanagari test records became exact matches (0/2 -> 2/2). With n = 2, simple items and colours, and 3 Devanagari messages in training, this shows the pattern is not alien to the adapter; it says nothing about harder Devanagari text.
- H5 (possible regressions): none observed (0 of the 7 baseline-correct records changed).

## 6. Limits
n = 20 from 8 test-only template families, one training run and one seed; the Wilson 95% interval for 16/20 is 58.4%-91.9% (base: 18.1%-56.7%). The intervals do not overlap here, but that is not a significance test and the sample is small. Test and training data were written by the same project owner under the same conventions, with an AI assistant drafting the messages, so performance on real customer messages is untested. Training loss reached about 0.001, so the adapter fits the training templates very closely. No claim is made beyond this test set.
