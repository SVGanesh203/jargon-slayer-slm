"""Central FROZEN configuration. Imported by baseline, evaluation and LoRA inference so that
base and adapted models share the identical prompt, revision and decoding settings."""
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
# Full commit SHA approved in Stage B (read from the repo's file-tree/LICENSE/config links).
# Stage C re-resolves it live via HfApi; never replace this with "main".
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

# Frozen integrity hashes (Phase 1 / Stage B). A mismatch aborts any formal run.
TEST_SHA256 = "b27e9d6f78cd3510fb34ca8bf5aa8743091f1bbfc9fd3f14e79096192fb44199"
TRAIN_SHA256 = "553391d45f741d2f8931620c69def1a21a2a271811e99156d6565370143f0840"
SCHEMA_SHA256 = "9fe47ec840ea122d365996be17bb233dff02a10a52262b5591ef3c1a7cf718e6"
PROMPT_SHA256 = "6e0196780a7c7b4fbcb80f20a3e09ad135d8a1c31bda2d130f4b4f095deeb68c"

PROMPT_PATH = ROOT / "prompts" / "extraction_prompt.txt"
SYSTEM_MARK, USER_MARK = "=====SYSTEM=====", "=====USER====="

# Greedy decoding. repetition_penalty is set EXPLICITLY to 1.0 because Qwen's own
# generation_config.json defaults to 1.1 (+ sampling params) and HF would merge those in.
GENERATION_CONFIG = dict(do_sample=False, num_beams=1, max_new_tokens=128, repetition_penalty=1.0)


def load_prompt(path=PROMPT_PATH):
    """Return (system_prompt, user_template, sha256_of_file). Single source for ALL inference paths."""
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8")
    assert text.startswith(SYSTEM_MARK) and USER_MARK in text, "prompt file missing section markers"
    system, user = text[len(SYSTEM_MARK):].split(USER_MARK, 1)
    system, user = system.strip(), user.strip()
    assert "{message}" in user, "user template needs a {message} placeholder"
    return system, user, hashlib.sha256(raw).hexdigest()


def build_messages(message, system, user_template):
    # str.replace, NOT str.format: the system text contains literal braces.
    return [{"role": "system", "content": system},
            {"role": "user", "content": user_template.replace("{message}", message)}]


def make_generation_config(model):
    """Fresh GenerationConfig: our decoding settings + eos/pad ids taken from the model's own config."""
    from transformers import GenerationConfig
    g = model.generation_config
    return GenerationConfig(**GENERATION_CONFIG, eos_token_id=g.eos_token_id, pad_token_id=g.pad_token_id)
