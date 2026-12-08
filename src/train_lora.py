"""Phase 3 LoRA training: custom loop, fp16 AMP, assistant-only loss. NEVER reads data/test.json.

3-fold grouped CV on train.json (one config):
    python src/train_lora.py cv    --name r8_lr1e-4 --r 8  --alpha 16 --lr 1e-4
Final adapter on all 180 train records:
    python src/train_lora.py final --name r8_lr1e-4 --r 8  --alpha 16 --lr 1e-4
Quick plumbing check (fold 0 only, 4 optimizer steps, 4 validation generations, nothing saved as a result):
    python src/train_lora.py cv --name smoke --r 8 --alpha 16 --lr 1e-4 --max_steps 4 --max_val_gen 4
"""
import argparse, csv, gc, json, math, random, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch.optim.lr_scheduler import LambdaLR
import config as C, infer_utils as U, lora_data as L, evaluate as E
from lora_check import collate, TARGETS

AMP = torch.cuda.is_available()


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def val_loss(pm, exs, pad_id):
    """Token-weighted mean assistant-token loss."""
    pm.eval(); tot = n = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
        for e in exs:
            b = {k: v.to(pm.device) for k, v in collate([e], pad_id).items()}
            nt = int((b["labels"][:, 1:] != -100).sum())
            tot += float(pm(**b).loss) * nt; n += nt
    return tot / n


def train_one(args, train_ex, val_ex, val_recs, out_dir, save_to=None):
    set_seed(args.seed)
    t0 = time.time()
    tok, model, dtypes = U.load_model_and_tokenizer(C.MODEL_ID, C.MODEL_REVISION)
    assert set(dtypes) == {"torch.float16"}, dtypes
    model.config.use_cache = False
    cfg = LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
                     target_modules=TARGETS, revision=C.MODEL_REVISION)
    pm = get_peft_model(model, cfg)
    params = [p for p in pm.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in params), "adapter params must be fp32 for fp16 AMP"
    n_train, n_total = sum(p.numel() for p in params), sum(p.numel() for p in pm.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    spe = math.ceil(len(train_ex) / args.accum)
    total = spe * args.epochs if not args.max_steps else min(spe * args.epochs, args.max_steps)
    warm = max(1, int(args.warmup * total))
    sched = LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    scaler = torch.amp.GradScaler("cuda", enabled=AMP)
    pad = tok.pad_token_id
    log, epoch_val, step = [], [], 0
    torch.cuda.reset_peak_memory_stats()
    for ep in range(1, args.epochs + 1):
        pm.train()
        order = list(range(len(train_ex))); random.Random(args.seed + ep).shuffle(order)
        for g in range(0, len(order), args.accum):
            group = order[g:g + args.accum]; lsum = 0.0
            for i in group:                                   # micro-batch size 1 (measured: bs 2 = 11.2 GB, bs 4 OOM)
                b = {k: v.to(pm.device) for k, v in collate([train_ex[i]], pad).items()}
                with torch.autocast("cuda", dtype=torch.float16, enabled=AMP):
                    loss = pm(**b).loss
                lsum += float(loss.detach())
                scaler.scale(loss / len(group)).backward()
            scaler.unscale_(opt)
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            log.append({"step": step, "epoch": ep, "train_loss": round(lsum / len(group), 4), "lr": sched.get_last_lr()[0], "grad_norm": round(gn, 4)})
            if step % 5 == 0 or step == total:
                print(f"  ep{ep} step {step}/{total} train_loss={log[-1]['train_loss']} gn={gn:.2f}", flush=True)
            if step >= total:
                break
        if val_ex:
            epoch_val.append(round(val_loss(pm, val_ex, pad), 4)); print(f"  epoch {ep} val_loss={epoch_val[-1]}", flush=True)
        if step >= total:
            break
    train_sec = time.time() - t0
    peak = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2) if AMP else None

    metrics = {"epoch_val_loss": epoch_val, "train_seconds": round(train_sec, 1), "peak_mem_gb": peak,
               "trainable_params": n_train, "total_params": n_total, "steps": step, "args": vars(args)}
    if val_recs:
        pm.eval(); model.config.use_cache = True              # KV cache for fast generation
        gen_cfg = C.make_generation_config(model)
        system, tpl, _ = C.load_prompt()
        ents = []
        for r in (val_recs[:args.max_val_gen] if args.max_val_gen else val_recs):
            raw, n, hit = U.generate_raw(pm, tok, C.build_messages(r["message"], system, tpl), gen_cfg)
            ents.append(E.score_record(r, raw, n, hit))
        m = E.summarise(ents); fa = m["field_accuracy_pct_denominator_n"]
        metrics.update(gen_metrics=m, four_field_acc=round(sum(fa[k] for k in ("item", "quantity", "unit", "color")) / 4, 2))
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "predictions.json").write_text(json.dumps(ents, ensure_ascii=False, indent=2), encoding="utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "train_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    if save_to:
        save_to.mkdir(parents=True, exist_ok=True)
        pm.save_pretrained(str(save_to))
        (save_to / "training_metadata.json").write_text(json.dumps({
            "base_model": C.MODEL_ID, "base_revision": C.MODEL_REVISION, "licence_of_base": "apache-2.0",
            "train_sha256": C.TRAIN_SHA256, "prompt_sha256": C.PROMPT_SHA256, "schema_sha256": C.SCHEMA_SHA256,
            "n_train_records": len(train_ex), "env": U.environment_info(), **metrics}, indent=2, default=str), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    del pm, model, opt; gc.collect(); torch.cuda.empty_cache()
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cv", "final"]); ap.add_argument("--name", required=True)
    ap.add_argument("--r", type=int, default=8); ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--accum", type=int, default=8); ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--warmup", type=float, default=0.1); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_steps", type=int, default=0); ap.add_argument("--max_val_gen", type=int, default=0)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "no CUDA"

    from transformers import AutoTokenizer
    tok0 = AutoTokenizer.from_pretrained(C.MODEL_ID, revision=C.MODEL_REVISION, trust_remote_code=False)
    recs = L.load_train()                                       # train.json only (hash-checked)
    ex = {e["id"]: e for e in L.build_all(tok0, recs)}
    base = C.ROOT / "outputs" / ("cv_smoke" if args.max_steps else "cv") / args.name
    if args.mode == "cv":
        for fold in ([0] if args.max_steps else [0, 1, 2]):
            tr = [r for r in recs if r["cv_fold"] != fold]; va = [r for r in recs if r["cv_fold"] == fold]
            print(f"== {args.name} fold {fold}: train {len(tr)} / val {len(va)}", flush=True)
            m = train_one(args, [ex[r["id"]] for r in tr], [ex[r["id"]] for r in va], va, base / f"fold_{fold}")
            (base / f"fold_{fold}" / "families.json").write_text(json.dumps({
                "train_families": sorted({r["family"] for r in tr}), "val_families": sorted({r["family"] for r in va})}, indent=2))
            print(f"   -> epoch val losses {m['epoch_val_loss']} | EM {m['gen_metrics']['exact_match_count']}/{len(va) if not args.max_val_gen else args.max_val_gen} | 4-field acc {m['four_field_acc']} | peak {m['peak_mem_gb']} GB | {m['train_seconds']}s", flush=True)
    else:
        m = train_one(args, [ex[r["id"]] for r in recs], None, None, C.ROOT / "outputs" / "training" / f"final_{args.name}",
                      save_to=C.ROOT / "models" / "jargon_slayer_lora")
        print("FINAL TRAINING DONE; adapter in models/jargon_slayer_lora |", {k: m[k] for k in ("train_seconds", "peak_mem_gb", "steps")})
