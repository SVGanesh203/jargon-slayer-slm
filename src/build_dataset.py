"""Phase 1: build, split and validate the 200-message dataset.

    python src/build_dataset.py

Composition (assignment-mandated):
  50 hand-labelled  -> 20 TEST (families T*, never used in training/tuning) + 30 TRAIN (families M*)
  150 synthetic     -> TRAIN (families S*), labels derived from generator slots, then machine-checked
                       and human-audited on a random sample (data/label_audit_sample.csv)
  => 180 train / 20 test.  Template families never cross the train/test boundary.

NOTE: the 50 manual rows below are DRAFTS. You must read every one, fix anything you disagree
with, and record that you did so in the README log (the brief says you own the labels).
"""
import csv
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from schema import KEYS, INTENTS, UNITS, validate_record  # noqa: E402

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def L(item=None, quantity=None, unit=None, color=None, intent="unclear"):
    return {"item": item, "quantity": quantity, "unit": unit, "color": color, "intent": intent}


def M(fam, msg, label, words=False):
    return {"family": fam, "message": msg, "label": label, "qty_in_words": words}


# --------------------------------------------------------------------------- #
# 20 MANUAL TEST MESSAGES  (8 families, none shared with any training family)
# --------------------------------------------------------------------------- #
TEST = [
    M("T1_rate_first_qty_last", "rate batao georgette ka, maroon colour, 300 mtr", L("georgette", 300, "meters", "maroon", "price_check")),
    M("T1_rate_first_qty_last", "price kya chalega viscose ka sky blue, 250 yds", L("viscose", 250, "yards", "sky blue", "price_check")),
    M("T2_devanagari_b", "मुझे 200 मीटर रेयॉन चाहिए, नीले रंग में", L("rayon", 200, "meters", "blue", "order")),
    M("T2_devanagari_b", "डेनिम का रेट क्या है, काला?", L("denim", None, None, "black", "price_check")),
    M("T3_formal_english", "Please confirm availability of 40 rolls black denim.", L("denim", 40, "rolls", "black", "availability_check")),
    M("T3_formal_english", "Kindly share your best price for 1200 meters polyester, white.", L("polyester", 1200, "meters", "white", "price_check")),
    M("T3_formal_english", "We would like to place an order for 75 kg lycra in navy blue.", L("lycra", 75, "kg", "navy blue", "order")),
    M("T4_delivery_followup", "kal wala 100m satin ka maal kab tak pahuchega?", L("satin", 100, "meters", None, "delivery_status")),
    M("T4_delivery_followup", "bhai mera linen ka parcel abhi tak nahi aaya, 30 thaan tha", L("linen", 30, "thaan", None, "delivery_status")),
    M("T5_complaint_story", "pichle hafte jo 50 kg cotton bheja tha usme rang kaccha nikla, wapas lo", L("cotton", 50, "kg", None, "complaint_return")),
    M("T5_complaint_story", "ye khadi ka 20 pieces damage aaya hai, return karna hai", L("khadi", 20, "pieces", None, "complaint_return")),
    M("T6_typo_sample", "sampl bhejo chifon pink ka, 2 mtr", L("chiffon", 2, "meters", "pink", "sample_request")),
    M("T6_typo_sample", "bhai velvt ka sampel mil jayega kya? maroon", L("velvet", None, None, "maroon", "sample_request")),
    M("T6_typo_sample", "ek swatch card bhej do polycotton ka", L("poly cotton", None, None, None, "sample_request")),
    M("T7_number_words", "dedh sau meter crepe chahiye, black", L("crepe", 150, "meters", "black", "order"), True),
    M("T7_number_words", "paanch sau gaj mulmul safed mil jayega?", L("mulmul", 500, "yards", "white", "availability_check"), True),
    M("T7_number_words", "do thaan corduroy bhej dena, bottle green", L("corduroy", 2, "thaan", "bottle green", "order"), True),
    M("T8_vague_missing", "bhai kuch naya aaya hai kya?", L(None, None, None, None, "availability_check")),
    M("T8_vague_missing", "kya rate chal raha hai aaj?", L(None, None, None, None, "price_check")),
    M("T8_vague_missing", "acha dekhta hu, thanks", L(None, None, None, None, "unclear")),
]

# --------------------------------------------------------------------------- #
# 30 MANUAL TRAIN MESSAGES  (families M1..M6, train-only)
# --------------------------------------------------------------------------- #
MANUAL_TRAIN = [
    M("M1_qty_first_chahiye", "bhai 500m poly coton blue chahiye kal tak, rate kya hai?", L("poly cotton", 500, "meters", "blue", "price_check")),
    M("M1_qty_first_chahiye", "200 mtr cotton red chahiye", L("cotton", 200, "meters", "red", "order")),
    M("M1_qty_first_chahiye", "300m rayon green chahiye bhai urgent", L("rayon", 300, "meters", "green", "order")),
    M("M1_qty_first_chahiye", "50 kg lycra black chahiye", L("lycra", 50, "kg", "black", "order")),
    M("M1_qty_first_chahiye", "1000 yds polyester white chahiye, kal tak", L("polyester", 1000, "yards", "white", "order")),
    M("M2_kya_hai_stock", "bhai satin yellow available hai kya? 100 mtr", L("satin", 100, "meters", "yellow", "availability_check")),
    M("M2_kya_hai_stock", "georgette pink stock me hai?", L("georgette", None, None, "pink", "availability_check")),
    M("M2_kya_hai_stock", "denim navy blue 60 rolls hai kya aapke paas", L("denim", 60, "rolls", "navy blue", "availability_check")),
    M("M2_kya_hai_stock", "chiffon ka stock hai kya", L("chiffon", None, None, None, "availability_check")),
    M("M2_kya_hai_stock", "do you have 25 kg fleece in grey?", L("fleece", 25, "kg", "grey", "availability_check")),
    M("M3_rate_kya_hai", "cotton ka rate kya hai bhai", L("cotton", None, None, None, "price_check")),
    M("M3_rate_kya_hai", "viscose black 400m ka rate batao", L("viscose", 400, "meters", "black", "price_check")),
    M("M3_rate_kya_hai", "poly cotton ka kya bhaav chal raha hai, white", L("poly cotton", None, None, "white", "price_check")),
    M("M3_rate_kya_hai", "linen 150 mtr ka price?", L("linen", 150, "meters", None, "price_check")),
    M("M3_rate_kya_hai", "velvet maroon rate per meter?", L("velvet", None, None, "maroon", "price_check")),
    M("M4_bhej_do", "20 thaan khadi bhej do cream colour", L("khadi", 20, "thaan", "cream", "order")),
    M("M4_bhej_do", "bhai 5 roll canvas olive green bhej dena", L("canvas", 5, "rolls", "olive green", "order")),
    M("M4_bhej_do", "10 thaan mulmul safed bhej do", L("mulmul", 10, "thaan", "white", "order")),
    M("M4_bhej_do", "order karna hai 75m denim blue", L("denim", 75, "meters", "blue", "order")),
    M("M4_bhej_do", "confirm kar do 90 kg polyester black ka order", L("polyester", 90, "kg", "black", "order")),
    M("M5_devanagari_a", "500 मीटर कॉटन चाहिए सफेद", L("cotton", 500, "meters", "white", "order")),
    M("M5_devanagari_a", "सैटिन का रेट बताओ, गुलाबी", L("satin", None, None, "pink", "price_check")),
    M("M5_devanagari_a", "जॉर्जेट मिलेगा क्या 100 मीटर?", L("georgette", 100, "meters", None, "availability_check")),
    M("M6_ops_mixed", "mera order kab aayega? 200m rayon tha", L("rayon", 200, "meters", None, "delivery_status")),
    M("M6_ops_mixed", "tracking batao, cotton 40 thaan ka parcel", L("cotton", 40, "thaan", None, "delivery_status")),
    M("M6_ops_mixed", "30 kg viscose me defect hai, claim karna hai", L("viscose", 30, "kg", None, "complaint_return")),
    M("M6_ops_mixed", "colour match nahi hua, red satin wapas bhej raha hu", L("satin", None, None, "red", "complaint_return")),
    M("M6_ops_mixed", "sample chahiye georgette ka blue", L("georgette", None, None, "blue", "sample_request")),
    M("M6_ops_mixed", "satin ka 80m ka kitna lagega?", L("satin", 80, "meters", None, "price_check")),
    M("M6_ops_mixed", "hello bhai", L(None, None, None, None, "unclear")),
]

# --------------------------------------------------------------------------- #
# SYNTHETIC GENERATOR (12 families x 3-5 surface templates, slot filling + noise)
# --------------------------------------------------------------------------- #
ITEM_SURF = {
    "cotton": ["cotton", "kotton"], "poly cotton": ["poly cotton", "poly coton", "p.cotton"],
    "polyester": ["polyester", "polyestar", "poly"], "rayon": ["rayon", "rayan"],
    "viscose": ["viscose", "viscos"], "georgette": ["georgette", "jorjet"],
    "chiffon": ["chiffon", "shifon"], "satin": ["satin", "saten"], "denim": ["denim", "denem"],
    "linen": ["linen", "linan"], "crepe": ["crepe", "crep"], "velvet": ["velvet", "makhmal"],
    "corduroy": ["corduroy", "cordroy"], "lycra": ["lycra", "likra"], "fleece": ["fleece"],
    "khadi": ["khadi"], "mulmul": ["mulmul", "malmal"], "canvas": ["canvas"],
}
COLOR_SURF = {
    "blue": ["blue", "neela", "nila"], "red": ["red", "laal", "lal"], "black": ["black", "kaala", "kala"],
    "white": ["white", "safed", "safaid"], "green": ["green", "hara"], "yellow": ["yellow", "peela"],
    "pink": ["pink", "gulabi"], "maroon": ["maroon"], "navy blue": ["navy blue", "navy"],
    "grey": ["grey", "gray"], "cream": ["cream"], "orange": ["orange", "kesariya"],
    "purple": ["purple", "jamuni"], "brown": ["brown"], "sky blue": ["sky blue", "aasmani"],
    "bottle green": ["bottle green"],
}
UNIT_SURF = {
    "meters": ["m", "mtr", "mtrs", "meter", "meters", "metre"], "yards": ["yd", "yds", "yards", "gaj"],
    "kg": ["kg", "kgs", "kilo"], "pieces": ["pcs", "pc", "pieces"], "rolls": ["roll", "rolls"],
    "thaan": ["thaan", "than", "thaans"],
}
GLUE_OK = {"m", "mtr", "kg", "kgs", "yd", "yds", "pcs"}
UNIT_WEIGHTS = [("meters", 50), ("yards", 10), ("kg", 20), ("pieces", 5), ("rolls", 7), ("thaan", 8)]
QTY_POOL = {
    "meters": [10, 20, 25, 30, 40, 50, 60, 75, 80, 100, 120, 150, 200, 250, 300, 400, 500, 600, 800, 1000],
    "yards": [20, 50, 60, 100, 120, 150, 200, 250, 300, 500],
    "kg": [10, 20, 25, 30, 40, 50, 60, 75, 80, 100, 120, 150, 200],
    "pieces": [10, 12, 24, 25, 50, 100],
    "rolls": [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20],
    "thaan": [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30],
}

# family -> list of (intent, template).  {i}=item {c}=colour {qu}=quantity+unit
FAMILIES = {
    "S01_order_qty_first": [("order", "{qu} {i} {c} chahiye"), ("order", "{qu} {c} {i} lena hai"), ("order", "{c} {i} {qu} chahiye")],
    "S02_order_send": [("order", "{i} {c} {qu} bhej do"), ("order", "{qu} {i} {c} bhej dena"), ("order", "pls send {qu} {i} {c}")],
    "S03_order_confirm": [("order", "{qu} {i} ({c}) ka order confirm karo"), ("order", "order lock karo {qu} {i} {c}"), ("order", "{i} {c} ka order dena hai, {qu}")],
    "S04_price_with_qty": [("price_check", "{qu} {i} {c} ka rate kya hai"), ("price_check", "rate? {qu} {i} {c}"), ("price_check", "{i} ka {c} {qu} ka kya bhaav")],
    "S05_price_no_qty": [("price_check", "{i} ka rate bhejo"), ("price_check", "{i} {c} price kya chal raha"), ("price_check", "{i} per meter kitna padega"), ("price_check", "{c} {i} ka bhav?")],
    "S06_avail_have": [("availability_check", "{i} {c} hai kya?"), ("availability_check", "{i} {c} stock me hai? {qu} chahiye"), ("availability_check", "do you have {i} in {c}"), ("availability_check", "{i} {c} milega?")],
    "S07_avail_ready": [("availability_check", "{qu} {i} {c} ready hai kya"), ("availability_check", "kitna stock hai {i} {c} ka"), ("availability_check", "{i} {qu} available hai?")],
    "S08_sample": [("sample_request", "{i} {c} ka sample bhejo"), ("sample_request", "sample mil sakta hai {i} ka?"), ("sample_request", "swatch bhej do {i} {c}"), ("sample_request", "{i} ka shade card chahiye")],
    "S09_delivery": [("delivery_status", "{qu} {i} ka order kab tak aayega"), ("delivery_status", "dispatch hua kya {i} {c}?"), ("delivery_status", "{i} ka maal abhi tak nahi pahuncha"), ("delivery_status", "{i} {c} {qu} ka parcel kahan hai")],
    "S10_complaint": [("complaint_return", "{i} ka {qu} maal kharab hai, replace karo"), ("complaint_return", "{c} {i} me shade difference hai, complain karni hai"), ("complaint_return", "{i} ki quality theek nahi, credit note do"), ("complaint_return", "{qu} {i} {c} return karna hai")],
    "S11_english_order": [("order", "I need {qu} of {c} {i}"), ("order", "Want to buy {qu} {i} {c}"), ("order", "Please send {qu} {c} {i} today")],
    "S12_short_missing": [("order", "{i} chahiye"), ("order", "{c} {i} chahiye"), ("order", "{i} {c} lena hai"), ("order", "{qu} chahiye {i}"), ("unclear", "kal baat karte hai"), ("unclear", "ok done bhai")],
}
PREFIX = ["bhai ", "bhaiya ", "sir ", "yaar ", "", "", "", ""]
SUFFIX = ["", "", "", " urgent", " kal tak", " jaldi", " 🙏", " pls", " asap"]


def typo(surface, rng):
    toks = surface.split(" ")
    j = max(range(len(toks)), key=lambda k: len(toks[k]))
    w = toks[j]
    if len(w) < 4 or not w.isascii():
        return surface
    i = rng.randrange(1, len(w) - 1)
    op = rng.choice(["drop", "swap", "dup"])
    w = {"drop": w[:i] + w[i + 1:], "swap": w[:i] + w[i + 1] + w[i] + w[i + 2:], "dup": w[:i] + w[i] + w[i:]}[op]
    toks[j] = w
    return " ".join(toks)


def norm_msg(s):
    return re.sub(r"\s+", " ", s.lower().strip())


def make_synthetic(rng):
    out, seen = [], set()
    fams = sorted(FAMILIES)
    quotas = {f: (13 if k < 6 else 12) for k, f in enumerate(fams)}  # 6*13 + 6*12 = 150
    for fam in fams:
        n, attempts = 0, 0
        while n < quotas[fam]:
            attempts += 1
            assert attempts < 5000, f"cannot fill {fam}"
            intent, tpl = rng.choice(FAMILIES[fam])
            item = rng.choice(list(ITEM_SURF)); color = rng.choice(list(COLOR_SURF))
            unit = rng.choices([u for u, _ in UNIT_WEIGHTS], [w for _, w in UNIT_WEIGHTS])[0]
            qty = rng.choice(QTY_POOL[unit])
            i_s, c_s, u_s = rng.choice(ITEM_SURF[item]), rng.choice(COLOR_SURF[color]), rng.choice(UNIT_SURF[unit])
            if rng.random() < 0.25:
                i_s = typo(i_s, rng)
            qu = f"{qty}{u_s}" if (u_s in GLUE_OK and rng.random() < 0.5) else f"{qty} {u_s}"
            msg = tpl.format(i=i_s, c=c_s, qu=qu)
            msg = rng.choice(PREFIX) + msg + rng.choice(SUFFIX)
            r = rng.random()
            msg = msg.capitalize() if r < 0.15 else (msg.upper() if r > 0.97 else msg)
            if norm_msg(msg) in seen:
                continue
            seen.add(norm_msg(msg))
            has_q = "{qu}" in tpl
            label = L(item if "{i}" in tpl else None, qty if has_q else None, unit if has_q else None,
                      color if "{c}" in tpl else None, intent)
            out.append({"family": fam, "message": msg, "label": label, "qty_in_words": False,
                        "meta": {"template": tpl, "item_surface": i_s, "color_surface": c_s, "unit_surface": u_s}})
            n += 1
    return out


# --------------------------------------------------------------------------- #
# ASSEMBLY, SPLIT, VALIDATION
# --------------------------------------------------------------------------- #
def trigrams(s):
    s = norm_msg(s)
    return {s[i:i + 3] for i in range(max(1, len(s) - 2))}


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def build():
    rng = random.Random(SEED)
    recs = []
    for k, r in enumerate(TEST, 1):
        recs.append({"id": f"m_test_{k:02d}", "source": "manual", "split": "test", **r})
    for k, r in enumerate(MANUAL_TRAIN, 1):
        recs.append({"id": f"m_train_{k:02d}", "source": "manual", "split": "train", **r})
    for k, r in enumerate(make_synthetic(rng), 1):
        recs.append({"id": f"s_{k:03d}", "source": "synthetic", "split": "train", **r})

    train_fams = sorted({r["family"] for r in recs if r["split"] == "train"})
    fold = {f: k % 3 for k, f in enumerate(train_fams)}   # family-grouped 3-fold CV for tuning
    for r in recs:
        r["cv_fold"] = fold.get(r["family"]) if r["split"] == "train" else None
    return recs


def validate(recs):
    problems = []
    c = Counter((r["source"], r["split"]) for r in recs)
    expect = {("manual", "test"): 20, ("manual", "train"): 30, ("synthetic", "train"): 150}
    for k, v in expect.items():
        if c[k] != v:
            problems.append(f"count {k}: {c[k]} != {v}")
    if len(recs) != 200:
        problems.append(f"total {len(recs)} != 200")
    if len({r["id"] for r in recs}) != len(recs):
        problems.append("duplicate ids")
    if len({norm_msg(r["message"]) for r in recs}) != len(recs):
        problems.append("duplicate messages")
    tr_f = {r["family"] for r in recs if r["split"] == "train"}
    te_f = {r["family"] for r in recs if r["split"] == "test"}
    if tr_f & te_f:
        problems.append(f"FAMILY LEAKAGE: {tr_f & te_f}")
    for r in recs:
        e = validate_record(r["label"])
        if e:
            problems.append(f"{r['id']} schema: {e}")
        lab = r["label"]
        if lab["quantity"] is not None and not r["qty_in_words"]:
            q = str(int(lab["quantity"]))
            if not re.search(rf"(?<!\d){q}(?!\d)", r["message"]):
                problems.append(f"{r['id']} quantity {q} not found in message")
        if r["source"] == "synthetic" and lab["unit"]:
            if r["meta"]["unit_surface"].lower() not in r["message"].lower():
                problems.append(f"{r['id']} unit surface missing")
    # near-duplicate check, test vs train (char-trigram Jaccard)
    tr = [(r["id"], trigrams(r["message"])) for r in recs if r["split"] == "train"]
    sims = []
    for r in recs:
        if r["split"] == "test":
            g = trigrams(r["message"])
            best = max(tr, key=lambda t: jaccard(g, t[1]))
            sims.append((jaccard(g, best[1]), r["id"], best[0]))
    sims.sort(reverse=True)
    return problems, sims


def write(recs):
    DATA.mkdir(exist_ok=True)
    dump = lambda p, o: (DATA / p).write_text(json.dumps(o, ensure_ascii=False, indent=2), encoding="utf-8")
    dump("raw_messages.json", [{"id": r["id"], "message": r["message"]} for r in recs])
    dump("labelled_dataset.json", recs)
    dump("train.json", [r for r in recs if r["split"] == "train"])
    dump("test.json", [r for r in recs if r["split"] == "test"])
    rng = random.Random(SEED + 1)
    audit = rng.sample([r for r in recs if r["source"] == "synthetic"], 30)
    with open(DATA / "label_audit_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "message", "label_json", "human_correct(Y/N)", "notes"])
        for r in audit:
            w.writerow([r["id"], r["message"], json.dumps(r["label"], ensure_ascii=False), "", ""])


if __name__ == "__main__":
    recs = build()
    problems, sims = validate(recs)
    write(recs)
    print(f"records={len(recs)}  train={sum(r['split']=='train' for r in recs)}  test={sum(r['split']=='test' for r in recs)}")
    print("families: train", len({r['family'] for r in recs if r['split']=='train'}),
          "| test", len({r['family'] for r in recs if r['split']=='test'}))
    for name in ("train", "test"):
        sub = [r for r in recs if r["split"] == name]
        print(f"\n[{name}] intent:", dict(Counter(r["label"]["intent"] for r in sub)))
        print(f"[{name}] unit:  ", dict(Counter(r["label"]["unit"] for r in sub)))
        print(f"[{name}] null rate per field:",
              {k: round(sum(r["label"][k] is None for r in sub) / len(sub), 2) for k in KEYS})
    print("\nhighest test->train similarity (char-3gram Jaccard):")
    for s, t, n in sims[:5]:
        print(f"  {s:.2f}  {t}  ~  {n}")
    print("\nVALIDATION:", "PASS" if not problems else "FAIL")
    for p in problems:
        print("  -", p)
    sys.exit(1 if problems else 0)
