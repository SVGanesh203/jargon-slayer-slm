"""Phase 3 GPU pre-flight. NO optimizer step, NO training, NEVER reads data/test.json.
Checks: LoRA target modules exist, adapter dtypes, base frozen, one forward+backward per micro-batch size (memory/NaN).
    python src/lora_check.py
"""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import torch
from peft import LoraConfig, get_peft_model
import config as C, infer_utils as U, lora_data as L

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LORA = dict(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=TARGETS)


def collate(exs, pad_id):
    n = max(len(e["input_ids"]) for e in exs)
    ids = torch.full((len(exs), n), pad_id, dtype=torch.long)
    lab = torch.full((len(exs), n), -100, dtype=torch.long)
    att = torch.zeros((len(exs), n), dtype=torch.long)
    for i, e in enumerate(exs):
        k = len(e["input_ids"])
        ids[i, :k] = torch.tensor(e["input_ids"]); lab[i, :k] = torch.tensor(e["labels"]); att[i, :k] = 1
    return {"input_ids": ids, "attention_mask": att, "labels": lab}


if __name__ == "__main__":
    torch.manual_seed(42)
    assert torch.cuda.is_available(), "no CUDA"
    tok, model, dtypes = U.load_model_and_tokenizer(C.MODEL_ID, C.MODEL_REVISION)
    assert set(dtypes) == {"torch.float16"}, dtypes
    assert tok.pad_token_id is not None, "tokenizer has no pad token"
    linear = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    print("Linear module names in the model:", sorted(linear))
    missing = [t for t in TARGETS if t not in linear]
    assert not missing, f"target modules missing: {missing}"
    n_layers = sum(1 for n, _ in model.named_modules() if n.endswith(".self_attn.q_proj"))

    recs = L.load_train()                      # train.json only
    ex = L.build_all(tok, recs)
    model.config.use_cache = False
    pm = get_peft_model(model, LoraConfig(**LORA))
    tr = [p for p in pm.parameters() if p.requires_grad]
    trainable, total = sum(p.numel() for p in tr), sum(p.numel() for p in pm.parameters())
    adapter_dtypes = Counter(str(p.dtype) for p in tr)
    recast = False
    if set(adapter_dtypes) != {"torch.float32"}:           # fp16 AMP needs fp32 trainable params
        for p in tr:
            p.data = p.data.float()
        recast = True
    base_frozen = all(not p.requires_grad for n, p in pm.named_parameters() if "lora_" not in n)
    n_lora = sum(1 for n, _ in pm.named_modules() if n.endswith(".lora_A"))
    print(f"decoder layers={n_layers} | LoRA-wrapped linears={n_lora} (expected {n_layers * len(TARGETS)})")
    print(f"trainable={trainable:,} total={total:,} ({100 * trainable / total:.3f}%) | adapter dtypes before cast={dict(adapter_dtypes)} recast_to_fp32={recast} | base frozen={base_frozen}")
    assert base_frozen and n_lora == n_layers * len(TARGETS)

    pm.train()
    results = []
    for bs in (2, 4, 8):
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); pm.zero_grad(set_to_none=True)
            batch = {k: v.to("cuda") for k, v in collate(ex[:bs], tok.pad_token_id).items()}
            with torch.autocast("cuda", dtype=torch.float16):
                out = pm(**batch)
            out.loss.backward()
            fin = all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in tr)
            results.append({"micro_batch": bs, "loss": round(float(out.loss), 4), "loss_finite": bool(torch.isfinite(out.loss)),
                            "grads_finite": fin, "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2)})
        except torch.cuda.OutOfMemoryError:
            results.append({"micro_batch": bs, "error": "CUDA OOM"}); break
        finally:
            pm.zero_grad(set_to_none=True)
    for r in results:
        print(r)
    rep = {"lora_config": LORA, "trainable_params": trainable, "total_params": total, "n_layers": n_layers,
           "adapter_dtypes_before_cast": dict(adapter_dtypes), "recast_to_fp32": recast, "base_frozen": base_frozen,
           "micro_batch_results": results, "gpu": torch.cuda.get_device_name(0), "env": U.environment_info()}
    out = C.ROOT / "outputs" / "training"; out.mkdir(parents=True, exist_ok=True)
    (out / "lora_env_check.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("LORA PRE-FLIGHT DONE")
