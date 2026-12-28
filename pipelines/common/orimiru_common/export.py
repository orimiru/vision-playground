"""Writing web assets and the versioned manifest (schemas/manifest.schema.json)."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import jsonschema
import numpy as np

from .paths import PUBLIC_DEMOS_DIR, SCHEMAS_DIR

SCHEMA_VERSION = 1
_KINDS = {
    ".webp": "image",
    ".png": "image",
    ".avif": "image",
    ".jpg": "image",
    ".mp4": "video",
    ".json": "json",
    ".glb": "model3d",
}


@cache
def manifest_schema() -> dict:
    return json.loads((SCHEMAS_DIR / "manifest.schema.json").read_text())


def validate_manifest(manifest: dict) -> None:
    jsonschema.validate(manifest, manifest_schema(), format_checker=jsonschema.FormatChecker())


class AssetWriter:
    """Collects files written for one sample and describes them for the manifest."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.assets: dict[str, dict] = {}
        out_dir.mkdir(parents=True, exist_ok=True)

    def _add(self, key: str, name: str, **extra) -> Path:
        path = self.out_dir / name
        self.assets[key] = {"path": name, "kind": extra.pop("kind", _KINDS.get(path.suffix, "binary")), **extra}
        return path

    def finalize(self) -> dict[str, dict]:
        for a in self.assets.values():
            a["bytes"] = (self.out_dir / a["path"]).stat().st_size
        return self.assets

    def image(self, key: str, name: str, img, *, quality: int = 82, description: str | None = None, **save_kw) -> Path:
        """Save a PIL image. WebP by default; pass lossless=True for masks/label maps."""
        path = self._add(key, name, **({"description": description} if description else {}))
        if path.suffix == ".webp":
            img.save(path, "WEBP", quality=quality, method=6, **save_kw)
        else:
            img.save(path, **save_kw)
        return path

    def array(self, key: str, name: str, arr: np.ndarray, *, description: str | None = None) -> Path:
        """Raw little-endian, C-order (row-major) typed array; dtype/shape go in the manifest."""
        arr = np.ascontiguousarray(arr)
        if arr.dtype.byteorder == ">":
            arr = arr.byteswap().view(arr.dtype.newbyteorder("<"))
        path = self._add(
            key,
            name,
            kind="binary",
            dtype=arr.dtype.name,
            shape=list(arr.shape),
            **({"description": description} if description else {}),
        )
        arr.tofile(path)
        return path

    def json(self, key: str, name: str, obj, *, description: str | None = None) -> Path:
        path = self._add(key, name, **({"description": description} if description else {}))
        path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
        return path

    def file(self, key: str, name: str, *, description: str | None = None, kind: str | None = None) -> Path:
        """Register a file the caller writes itself (video, GLB, ...). Returns the path to write."""
        extra = {"description": description} if description else {}
        if kind:
            extra["kind"] = kind
        return self._add(key, name, **extra)


def write_manifest(out_dir: Path, manifest: dict) -> None:
    validate_manifest(manifest)
    for key, a in manifest["assets"].items():
        if not (out_dir / a["path"]).is_file():
            raise FileNotFoundError(f"manifest asset '{key}' missing on disk: {a['path']}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")


def update_samples_index(demo_id: str, order: list[str] | None = None) -> dict:
    """Rebuild public/demos/<id>/samples.json from the manifests present on disk."""
    demo_dir = PUBLIC_DEMOS_DIR / demo_id
    entries = {}
    for mf in sorted(demo_dir.glob("*/manifest.json")):
        m = json.loads(mf.read_text())
        e = {"id": m["sampleId"], "title": m["title"]}
        if "thumbnail" in m["assets"]:
            e["thumbnail"] = m["assets"]["thumbnail"]["path"]
        entries[m["sampleId"]] = e
    ids = [i for i in (order or []) if i in entries] + sorted(i for i in entries if i not in (order or []))
    index = {"schemaVersion": SCHEMA_VERSION, "demoId": demo_id, "samples": [entries[i] for i in ids]}
    (demo_dir / "samples.json").write_text(json.dumps(index, ensure_ascii=False, indent=1) + "\n")
    return index
