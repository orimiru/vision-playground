"""Content-addressed cache keys: rerun only when model, input, config or code changed."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from pathlib import Path

KEY_FILE = ".cache-key"


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_digest(pipeline_dir: Path) -> str:
    """Hash of the pipeline's own source and config, so editing it invalidates its outputs.

    Covers *.py, *.json, *.toml and uv.lock in the pipeline folder; virtualenvs, caches and
    hidden folders are skipped.
    """
    h = hashlib.sha256()
    files = [
        p
        for p in pipeline_dir.rglob("*")
        if p.is_file()
        and (p.suffix in {".py", ".json", ".toml"} or p.name == "uv.lock")
        and not any(part.startswith(".") or part in {"__pycache__", "node_modules"} for part in p.relative_to(pipeline_dir).parts)
    ]
    for p in sorted(files):
        h.update(p.relative_to(pipeline_dir).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def compute_key(
    *, pipeline: str, version: str, code: str, inputs: Iterable[Path], config: dict, models: list[dict]
) -> str:
    payload = {
        "pipeline": pipeline,
        "version": version,
        "code": code,
        "inputs": [[p.name, file_digest(p)] for p in inputs],
        "config": config,
        "models": [[m["name"], m["revision"]] for m in models],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def is_fresh(out_dir: Path, key: str) -> bool:
    kf = out_dir / KEY_FILE
    return (out_dir / "manifest.json").exists() and kf.exists() and kf.read_text().strip() == key


def mark(out_dir: Path, key: str) -> None:
    (out_dir / KEY_FILE).write_text(key + "\n")
