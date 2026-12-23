"""Public starter models. Only setup or an explicit yes may initiate a download."""

import hashlib
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"


@dataclass(frozen=True)
class Model:
    repo: str
    filename: str
    size: str
    sha256: str

    @property
    def url(self):
        return f"https://huggingface.co/{self.repo}/resolve/main/{self.filename}"


CHAT = Model(
    "LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-Q4_K_M.gguf", "1.1 GB",
    "3793e1e6e2266919d6e015287221b41100175a98eddaba92e111aed3b05c93c4",
)
EMBED = Model(
    "ggml-org/bge-small-en-v1.5-Q8_0-GGUF", "bge-small-en-v1.5-q8_0.gguf", "37 MB",
    "f046db1dc724cf4f6f0a0c5917e922823b73eb1d27b8f9a9c2797f7866974804",
)


def download(model, dest):
    """Stream to a private file and publish only after checksum verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    temp = None
    print(f"Downloading {model.filename} ({model.size})…", flush=True)
    try:
        with urllib.request.urlopen(model.url, timeout=60) as response:
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part") as f:
                temp = Path(f.name)
                while block := response.read(1024 * 1024):
                    f.write(block)
                    digest.update(block)
                    print(f"\r{f.tell() / 1e6:.0f} MB received", end="", flush=True)
        print()
        if digest.hexdigest() != model.sha256:
            raise ValueError(f"Checksum mismatch for {model.filename}. Download discarded. "
                             "Retry or check the model page for changes.")
        os.replace(temp, dest)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def prepare(requests, *, setup=False, offline=False):
    """Resolve (model, optional explicit path) pairs. Never replace user models."""
    paths, missing = [], []
    for model, explicit in requests:
        path = explicit.expanduser() if explicit else MODELS / model.filename
        if not path.is_file():
            if explicit:
                raise ValueError(f"Model file not found: {path}")
            missing.append((model, path))
        else:
            with path.open("rb") as f:
                if f.read(4) != b"GGUF":
                    raise ValueError(f"{path} is not a GGUF file. Check your download.")
        paths.append(path.absolute())
    if missing:
        if offline:
            raise ValueError("Missing offline model(s): " + ", ".join(str(p) for _, p in missing)
                             + ". Run python3 rag.py --setup while online or supply local paths.")
        print("These files will come from Hugging Face. Model terms apply.")
        for model, path in missing:
            print(f"  {model.filename} ({model.size}) from https://huggingface.co/{model.repo}")
        print(f"Destination: {MODELS}")
        if not setup:
            try:
                setup = input("Download now? [y/N] ").strip().lower() in ("y", "yes")
            except EOFError:
                raise ValueError("No download started. Run python3 rag.py --setup first.") from None
        if not setup:
            raise ValueError("No download started. Try --search or use your own --model with --keyword.")
        for model, path in missing:
            download(model, path)
    return paths
