# Base vs adapted: same 20 held-out test records

Same frozen prompt, chat template, parser, scorer and greedy decoding. n = 20: one record = 5 percentage points.

| Metric | Base model | Adapted model (LoRA) | Change (records) |
|---|---|---|---|
| Exact match | 7/20 (35.0%) | 16/20 (80.0%) | +9 |
| item accuracy | 17/20 (85.0%) | 20/20 (100.0%) | +3 |
| quantity accuracy | 17/20 (85.0%) | 17/20 (85.0%) | +0 |
| unit accuracy | 10/20 (50.0%) | 19/20 (95.0%) | +9 |
| color accuracy | 15/20 (75.0%) | 20/20 (100.0%) | +5 |
| intent accuracy | 17/20 (85.0%) | 19/20 (95.0%) | +2 |
| JSON validity (parseable) | 20/20 (100.0%) | 20/20 (100.0%) | +0 |
| Schema-valid | 9/20 (45.0%) | 20/20 (100.0%) | +11 |
| Strict format | 20/20 (100.0%) | 20/20 (100.0%) | +0 |

Exact-match Wilson 95% intervals: base 0.181-0.567; adapted 0.584-0.919. Intervals this wide overlap heavily unless the gap is large; no significance is claimed.

## Paired record outcomes (exact match)

- Both correct: 7 | fixed by the adapter: 9 | broken by the adapter (regressions): 0 | both wrong: 4

## Per-family exact match (2-3 records each; descriptive only)

| Family | Base | Adapted |
|---|---|---|
| T1_rate_first_qty_last | 0/2 | 2/2 |
| T2_devanagari_b | 0/2 | 2/2 |
| T3_formal_english | 2/3 | 3/3 |
| T4_delivery_followup | 1/2 | 2/2 |
| T5_complaint_story | 2/2 | 2/2 |
| T6_typo_sample | 0/3 | 3/3 |
| T7_number_words | 0/3 | 0/3 |
| T8_vague_missing | 2/3 | 2/3 |

## Every record whose exact-match outcome differs between models

### Fixed by the adapter: 9
- m_test_01 (T1_rate_first_qty_last): `rate batao georgette ka, maroon colour, 300 mtr`
  - gold: `{"item": "georgette", "quantity": 300, "unit": "meters", "color": "maroon", "intent": "price_check"}`
  - base: `{"item": "georgette", "quantity": 300.0, "unit": "mtr", "color": "maroon", "intent": "price_check"}`
  - adapted: `{"item": "georgette", "quantity": 300, "unit": "meters", "color": "maroon", "intent": "price_check"}`
- m_test_02 (T1_rate_first_qty_last): `price kya chalega viscose ka sky blue, 250 yds`
  - gold: `{"item": "viscose", "quantity": 250, "unit": "yards", "color": "sky blue", "intent": "price_check"}`
  - base: `{"item": "viscose", "quantity": 250, "unit": "yards", "color": "blue", "intent": "price_check"}`
  - adapted: `{"item": "viscose", "quantity": 250, "unit": "yards", "color": "sky blue", "intent": "price_check"}`
- m_test_03 (T2_devanagari_b): `मुझे 200 मीटर रेयॉन चाहिए, नीले रंग में`
  - gold: `{"item": "rayon", "quantity": 200, "unit": "meters", "color": "blue", "intent": "order"}`
  - base: `{"item": "rayon", "quantity": 200, "unit": "m", "color": "neela", "intent": "order"}`
  - adapted: `{"item": "rayon", "quantity": 200, "unit": "meters", "color": "blue", "intent": "order"}`
- m_test_04 (T2_devanagari_b): `डेनिम का रेट क्या है, काला?`
  - gold: `{"item": "denim", "quantity": null, "unit": null, "color": "black", "intent": "price_check"}`
  - base: `{"item": "denim", "quantity": null, "unit": "kg", "color": "kale", "intent": "price_check"}`
  - adapted: `{"item": "denim", "quantity": null, "unit": null, "color": "black", "intent": "price_check"}`
- m_test_06 (T3_formal_english): `Kindly share your best price for 1200 meters polyester, white.`
  - gold: `{"item": "polyester", "quantity": 1200, "unit": "meters", "color": "white", "intent": "price_check"}`
  - base: `{"item": "polyester", "quantity": 1200, "unit": "m", "color": "white", "intent": "price_check"}`
  - adapted: `{"item": "polyester", "quantity": 1200, "unit": "meters", "color": "white", "intent": "price_check"}`
- m_test_08 (T4_delivery_followup): `kal wala 100m satin ka maal kab tak pahuchega?`
  - gold: `{"item": "satin", "quantity": 100, "unit": "meters", "color": null, "intent": "delivery_status"}`
  - base: `{"item": "satin", "quantity": 100, "unit": "m", "color": null, "intent": "order"}`
  - adapted: `{"item": "satin", "quantity": 100, "unit": "meters", "color": null, "intent": "delivery_status"}`
- m_test_12 (T6_typo_sample): `sampl bhejo chifon pink ka, 2 mtr`
  - gold: `{"item": "chiffon", "quantity": 2, "unit": "meters", "color": "pink", "intent": "sample_request"}`
  - base: `{"item": "chifon", "quantity": 2.0, "unit": "mtr", "color": "pink", "intent": "sample_request"}`
  - adapted: `{"item": "chiffon", "quantity": 2, "unit": "meters", "color": "pink", "intent": "sample_request"}`
- m_test_13 (T6_typo_sample): `bhai velvt ka sampel mil jayega kya? maroon`
  - gold: `{"item": "velvet", "quantity": null, "unit": null, "color": "maroon", "intent": "sample_request"}`
  - base: `{"item": "velvet", "quantity": null, "unit": "pieces", "color": "maroon", "intent": "sample_request"}`
  - adapted: `{"item": "velvet", "quantity": null, "unit": null, "color": "maroon", "intent": "sample_request"}`
- m_test_14 (T6_typo_sample): `ek swatch card bhej do polycotton ka`
  - gold: `{"item": "poly cotton", "quantity": null, "unit": null, "color": null, "intent": "sample_request"}`
  - base: `{"item": "poly", "quantity": null, "unit": "pieces", "color": "saffron", "intent": "sample_request"}`
  - adapted: `{"item": "poly cotton", "quantity": null, "unit": null, "color": null, "intent": "sample_request"}`

### Regressions: 0

## Records still wrong after adaptation

- m_test_15 (T7_number_words): `dedh sau meter crepe chahiye, black` | wrong fields: ['quantity'] | schema errors: []
  - gold: `{"item": "crepe", "quantity": 150, "unit": "meters", "color": "black", "intent": "order"}`
  - adapted raw: `{"item": "crepe", "quantity": 1, "unit": "meters", "color": "black", "intent": "order"}`
- m_test_16 (T7_number_words): `paanch sau gaj mulmul safed mil jayega?` | wrong fields: ['quantity'] | schema errors: []
  - gold: `{"item": "mulmul", "quantity": 500, "unit": "yards", "color": "white", "intent": "availability_check"}`
  - adapted raw: `{"item": "mulmul", "quantity": 5, "unit": "yards", "color": "white", "intent": "availability_check"}`
- m_test_17 (T7_number_words): `do thaan corduroy bhej dena, bottle green` | wrong fields: ['quantity', 'unit'] | schema errors: []
  - gold: `{"item": "corduroy", "quantity": 2, "unit": "thaan", "color": "bottle green", "intent": "order"}`
  - adapted raw: `{"item": "corduroy", "quantity": null, "unit": null, "color": "bottle green", "intent": "order"}`
- m_test_18 (T8_vague_missing): `bhai kuch naya aaya hai kya?` | wrong fields: ['intent'] | schema errors: []
  - gold: `{"item": null, "quantity": null, "unit": null, "color": null, "intent": "availability_check"}`
  - adapted raw: `{"item": null, "quantity": null, "unit": null, "color": null, "intent": "unclear"}`
