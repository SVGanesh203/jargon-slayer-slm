"""Apply the PRE-REGISTERED selection rule to the CV results (reads outputs/cv only; never test data).
Primary: lowest mean final-epoch validation loss over 3 folds. If two configs are within 0.01, prefer higher mean four-field
(item, quantity, unit, color) accuracy. EM and intent accuracy are diagnostics only (fold intent coverage caveat)."""
import json, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
rows = []
for d in sorted((ROOT / "outputs" / "cv").glob("*")):
    ms = [json.loads((d / f"fold_{k}" / "metrics.json").read_text()) for k in (0, 1, 2) if (d / f"fold_{k}" / "metrics.json").exists()]
    if len(ms) != 3:
        print(f"skip {d.name}: {len(ms)}/3 folds"); continue
    rows.append({"config": d.name, "val_loss": [m["epoch_val_loss"][-1] for m in ms],
                 "mean_val_loss": round(statistics.mean(m["epoch_val_loss"][-1] for m in ms), 4),
                 "mean_4field_acc": round(statistics.mean(m["four_field_acc"] for m in ms), 2),
                 "EM_per_fold": [m["gen_metrics"]["exact_match_count"] for m in ms],
                 "intent_acc_per_fold": [m["gen_metrics"]["field_accuracy_pct_denominator_n"]["intent"] for m in ms],
                 "epoch_curves": [m["epoch_val_loss"] for m in ms]})
rows.sort(key=lambda r: r["mean_val_loss"])
for r in rows:
    print(json.dumps(r))
if rows:
    best = rows[0]
    near = [r for r in rows if r["mean_val_loss"] - best["mean_val_loss"] < 0.01]
    best = max(near, key=lambda r: r["mean_4field_acc"])
    print("\nSELECTED:", best["config"], "(candidates within 0.01 of the lowest loss:", [r["config"] for r in near], ")")
    out = ROOT / "outputs" / "training"; out.mkdir(parents=True, exist_ok=True)
    (out / "selected_config.json").write_text(json.dumps({"selected": best["config"], "table": rows}, indent=2))
