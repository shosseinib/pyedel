"""Preparation provenance and hashing helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping


__all__ = [
    "canonical_digest",
    "file_sha256",
    "write_manifest",
]


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 of a file without loading it fully."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_digest(payload: Mapping[str, object]) -> str:
    """Return the SHA-256 of the canonical JSON form of a manifest payload."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def write_manifest(path: str | Path, payload: Mapping[str, object]) -> str:
    """Write a deterministic JSON manifest and return its file hash."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=1, sort_keys=True) + "\n"
    target.write_text(text)
    return file_sha256(target)
