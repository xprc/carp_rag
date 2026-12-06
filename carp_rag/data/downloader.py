"""Dataset downloader with HuggingFace endpoint fallback to hf-mirror."""

import os
import urllib.request

from carp_rag.config import DATASET_REPO, DOMAINS


def ensure_data_downloaded(data_dir: str) -> None:
    """Download RAGRouter-Bench corpus and query files if missing locally."""
    primary = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    endpoints = [primary]
    if "hf-mirror.com" not in primary:
        endpoints.append("https://hf-mirror.com")

    for domain in DOMAINS:
        for fname in ("Corpus.json", "Question.json"):
            dest = os.path.join(data_dir, domain, fname)
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            last_err = None
            for ep in endpoints:
                url = f"{ep}/datasets/{DATASET_REPO}/resolve/main/data/{domain}/{fname}"
                try:
                    print(f"Downloading {url} -> {dest}")
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as f:
                        while True:
                            chunk = resp.read(1024 * 256)
                            if not chunk:
                                break
                            f.write(chunk)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    print(f"Download failed from {ep}: {exc}")
            if last_err is not None:
                raise RuntimeError(
                    f"Failed to download {domain}/{fname} from all endpoints: {last_err}"
                )
