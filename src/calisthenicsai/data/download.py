"""Download the keypoints dataset and check it is the file we expect.

Run with: python -m calisthenicsai.data.download
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

from calisthenicsai.config import load_config


def sha256_of(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download(force: bool = False) -> Path:
    """Fetch the dataset CSV unless a verified copy is already on disk."""
    cfg = load_config()
    dest = cfg.raw_csv
    if dest.exists() and not force and sha256_of(dest) == cfg.dataset_sha256:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(".part")
    with urllib.request.urlopen(cfg.dataset_url) as response, open(partial, "wb") as f:
        shutil.copyfileobj(response, f)

    actual = sha256_of(partial)
    if actual != cfg.dataset_sha256:
        partial.unlink()
        raise RuntimeError(
            f"Checksum mismatch: expected {cfg.dataset_sha256}, got {actual}. "
            "The upstream file has changed or the download was cut short."
        )
    partial.replace(dest)
    return dest


if __name__ == "__main__":
    path = download(force="--force" in sys.argv)
    print(f"Dataset ready at {path}")
