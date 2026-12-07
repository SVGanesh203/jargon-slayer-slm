"""Shared inference helpers. Used IDENTICALLY by the base-model baseline (Stage D) and, in
Phase 4, the LoRA-adapted model, so the two runs differ only in the weights."""
import json
import platform
import sys
from collections import Counter
from importlib import metadata


def package_versions(names=("transformers", "accelerate", "huggingface_hub", "safetensors",
                            "tokenizers", "peft", "trl", "datasets")):
    out = {}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def environment_info():
    import torch
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "torch_cuda_version": torch.version.cuda, "packages": package_versions()}
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(gpu_name=torch.cuda.get_device_name(0),
                    gpu_memory_gb=round(props.total_memory / 1024 ** 3, 2),
                    bf16_supported_diagnostic_only=torch.cuda.is_bf16_supported())
    return info


def load_model_and_tokenizer(model_id, revision):
    """Pinned revision, explicit FP16, eval mode. Never bf16 / 'auto' / quantised."""
    import torch
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype_kw = "dtype" if Version(transformers.__version__) >= Version("4.56.0") else "torch_dtype"
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, device_map="auto", low_cpu_mem_usage=True,
        trust_remote_code=False, **{dtype_kw: torch.float16})
    model.eval()
    return tok, model, dict(Counter(str(p.dtype) for p in model.parameters()))


def loaded_commit_hash(model):
    """Commit hash HF actually resolved when loading (evidence that the pinned revision was used)."""
    return getattr(model.config, "_commit_hash", None)


def generate_raw(model, tokenizer, messages, gen_cfg):
    """Official chat template, greedy decode, returns (raw_text_of_NEW_tokens_only, n_new_tokens, hit_limit)."""
    import torch
    enc = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                        return_tensors="pt", return_dict=True).to(model.device)
    with torch.inference_mode():
        out = model.generate(**enc, generation_config=gen_cfg)
    new = out[0, enc["input_ids"].shape[-1]:]
    eos = gen_cfg.eos_token_id if isinstance(gen_cfg.eos_token_id, (list, tuple)) else [gen_cfg.eos_token_id]
    hit_limit = len(new) >= gen_cfg.max_new_tokens and int(new[-1]) not in eos
    return tokenizer.decode(new, skip_special_tokens=True), int(len(new)), bool(hit_limit)


def is_strict_format(raw):
    """True only if the raw output is exactly ONE JSON object: no prose, no fences, no extra text.
    Leading/trailing whitespace is tolerated. Diagnostic only; never used for primary scoring."""
    if not isinstance(raw, str):
        return False
    try:
        return isinstance(json.loads(raw.strip()), dict)
    except json.JSONDecodeError:
        return False


def wilson_interval(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return {"n": n, "k": k, "p": p, "lower": max(0.0, centre - half), "upper": min(1.0, centre + half)}
