"""Run in Colab (needs huggingface.co access):  python src/verify_model.py
Resolves the pinned revision live via HfApi and writes reports/model_card_verification.md."""
import datetime, sys
from pathlib import Path
from huggingface_hub import HfApi
sys.path.insert(0, str(Path(__file__).parent))
from config import MODEL_ID, MODEL_REVISION, ROOT

api = HfApi()
pinned = api.model_info(MODEL_ID, revision=MODEL_REVISION)
main = api.model_info(MODEL_ID)
cd = pinned.card_data.to_dict() if pinned.card_data else {}
ok = pinned.sha == MODEL_REVISION
ts = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
st = pinned.safetensors
lines = [
    "# Model verification (live HfApi call)", "",
    f"- Verified (UTC): {ts}",
    f"- Repository: {pinned.id}  | author/org: {pinned.author or pinned.id.split('/')[0]}",
    f"- Model card: https://huggingface.co/{MODEL_ID}",
    f"- Pinned revision (config.py): {MODEL_REVISION}",
    f"- Resolved SHA for pinned revision: {pinned.sha}  -> match: {ok}",
    f"- Current `main` SHA: {main.sha}  -> same as pinned: {main.sha == MODEL_REVISION}",
    f"- Licence (card metadata): {cd.get('license')}",
    f"- Tags: {', '.join(pinned.tags or [])}",
    f"- Safetensors info: {getattr(st, 'parameters', None)} (total={getattr(st, 'total', None)})",
    "",
    "Licence permits use, modification and redistribution of the model and derivatives (Apache-2.0 text, "
    "LICENSE file in the repo); redistribution requires the licence copy and change notices.",
    "Dataset rights and dependency licences (Transformers, PEFT, TRL, ...) are separate from the model licence.",
]
out = ROOT / "reports" / "model_card_verification.md"
out.parent.mkdir(exist_ok=True)
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
sys.exit(0 if ok else 1)
