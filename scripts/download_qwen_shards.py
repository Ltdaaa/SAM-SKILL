from __future__ import annotations

import time
from pathlib import Path

import requests

ROOT = Path(r"C:\Users\10084\Desktop\skill-guard_xin\instruction_focus_sam\models\qwen\Qwen2.5-3B-Instruct")
FILES = [
    (
        "model-00001-of-00002.safetensors",
        "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/main/model-00001-of-00002.safetensors?download=true",
    ),
    (
        "model-00002-of-00002.safetensors",
        "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/resolve/main/model-00002-of-00002.safetensors?download=true",
    ),
]
CHUNK = 1024 * 1024 * 8
MAX_RETRIES = 100


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "instruction-focus-sam-downloader/1.0"})
    for name, url in FILES:
        _download_file(session, name=name, url=url)
    print("ALL_DONE", flush=True)


def _download_file(session: requests.Session, *, name: str, url: str) -> None:
    path = ROOT / name
    head = session.head(url, allow_redirects=True, timeout=120)
    head.raise_for_status()
    total = int(head.headers.get("content-length", "0"))
    attempts = 0
    while True:
        existing = path.stat().st_size if path.exists() else 0
        if existing >= total > 0:
            print(f"DOWNLOAD_DONE {name} {existing}/{total}", flush=True)
            return
        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        mode = "ab" if existing > 0 else "wb"
        try:
            print(f"DOWNLOAD_START {name} existing={existing} total={total} attempt={attempts}", flush=True)
            with session.get(url, headers=headers, stream=True, timeout=120) as response:
                response.raise_for_status()
                with open(path, mode) as handle:
                    downloaded = existing
                    for chunk in response.iter_content(chunk_size=CHUNK):
                        if not chunk:
                            continue
                        handle.write(chunk)
                        downloaded += len(chunk)
                        print(f"PROGRESS {name} {downloaded}/{total}", flush=True)
            attempts = 0
        except requests.RequestException as exc:
            attempts += 1
            if attempts > MAX_RETRIES:
                raise RuntimeError(f"download failed for {name} after {MAX_RETRIES} retries") from exc
            print(f"RETRY {name} attempt={attempts} error={exc}", flush=True)
            time.sleep(min(30, attempts * 2))


if __name__ == "__main__":
    main()
