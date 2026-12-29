"""Dataset downloader with HuggingFace auth header support, atomic writes, and mirror fallback."""

import os
import urllib.request

from carp_rag.config import DATASET_REPO, DOMAINS


def ensure_data_downloaded(data_dir: str) -> None:
    """Download RAGRouter-Bench corpus and query files if missing locally."""
    repo_id = os.environ.get("CARP_DATASET_REPO", DATASET_REPO).strip() or DATASET_REPO
    primary = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    endpoints = [primary]
    if "hf-mirror.com" not in primary:
        endpoints.append("https://hf-mirror.com")

    hf_token = (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    ).strip()

    for domain in DOMAINS:
        for fname in ("Corpus.json", "Question.json"):
            dest = os.path.join(data_dir, domain, fname)
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            tmp_dest = dest + ".tmp"
            last_err = None
            for ep in endpoints:
                url = f"{ep}/datasets/{repo_id}/resolve/main/data/{domain}/{fname}"
                headers = {"User-Agent": "Mozilla/5.0"}
                if hf_token:
                    headers["Authorization"] = f"Bearer {hf_token}"
                try:
                    print(f"Downloading {url} -> {dest}", flush=True)
                    req = urllib.request.Request(url, headers=headers)
                    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_dest, "wb") as f:
                        while True:
                            chunk = resp.read(1024 * 256)
                            if not chunk:
                                break
                            f.write(chunk)
                    os.replace(tmp_dest, dest)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    if os.path.exists(tmp_dest):
                        try:
                            os.remove(tmp_dest)
                        except OSError:
                            pass
                    print(f"Download failed from {ep}: {exc}", flush=True)
            if last_err is not None:
                raise RuntimeError(
                    f"Failed to download {domain}/{fname} from {repo_id}: {last_err}"
                )
