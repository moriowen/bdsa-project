"""Download configuration/tokenizer only; never load weights or run inference."""
import json
import hashlib
import os
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "model_metadata"
OUT.mkdir(parents=True, exist_ok=True)
MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
REVISION = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
data = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}", timeout=30))
if data.get("sha") != REVISION:
    raise RuntimeError("Official model revision does not match the pinned revision")
(OUT / "model_info.json").write_text(json.dumps(data, indent=2))
print({k: data.get(k) for k in ["id", "sha", "gated", "private"]})
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if not token:
    token_path = Path(os.environ.get("HF_TOKEN_PATH", str(Path(os.environ.get("HF_HOME", str(Path.home() / ".cache/huggingface"))) / "token")))
    if token_path.is_file():
        token = token_path.read_text().strip()
print("huggingface_credential_present:", bool(token))
status = {"model": MODEL, "revision": data["sha"], "files": {}}
for name in ["config.json", "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "generation_config.json"]:
    url = f"https://huggingface.co/{MODEL}/resolve/{data['sha']}/{name}"
    req = urllib.request.Request(url, headers={"Authorization": "Bearer " + token} if token else {})
    try:
        blob = urllib.request.urlopen(req, timeout=45).read()
        (OUT / name).write_bytes(blob)
        status["files"][name] = {"status": "downloaded", "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
    except urllib.error.HTTPError as error:
        status["files"][name] = {"status": "unavailable", "http_status": error.code}
    print(name, status["files"][name])
(OUT / "access_status.json").write_text(json.dumps(status, indent=2))
