"""Filesystem persistence shell for versioned run manifests."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from pyedel._validation import is_of_type
from pyedel.run_manifest_codec import (
    RunManifestFormatError,
    parse_run_manifest,
    render_run_manifest,
)
from pyedel.runs import RunManifest


__all__ = [
    "RunManifestFormatError",
    "load_run_manifest",
    "parse_run_manifest",
    "render_run_manifest",
    "write_run_manifest",
]


def _validate_manifest_path(path: Path) -> None:
    """Validate the filesystem path contract without provisioning storage."""
    if not is_of_type(path, Path):
        raise ValueError("path must be a pathlib.Path.")


def write_run_manifest(path: Path, manifest: RunManifest) -> None:
    """Durably replace one manifest file without truncating prior state."""
    _validate_manifest_path(path)
    text = render_run_manifest(manifest)

    if not path.parent.is_dir():
        raise FileNotFoundError(
            f"Run-manifest parent directory does not exist: {path.parent}"
        )

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(
            descriptor,
            "w",
            encoding="utf-8",
            newline="\n",
        ) as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        try:
            temporary_path.unlink(missing_ok=True)
        finally:
            raise


def load_run_manifest(path: Path) -> RunManifest:
    """Load one persisted run manifest without masking filesystem failures."""
    _validate_manifest_path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise RunManifestFormatError(
            "Run-manifest file must contain valid UTF-8 text."
        ) from exc
    return parse_run_manifest(text)
