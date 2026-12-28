"""Task runner behind the Makefile: python -m orimiru_common.cli <command>."""

from __future__ import annotations

import argparse
import json
import sys

from . import gpu
from .export import validate_manifest
from .paths import PIPELINES_DIR, PUBLIC_DEMOS_DIR, REPO_ROOT
from .pipeline import available_demos, run_demo

# GitHub Pages: published site soft limit 1 GB; repo recommended < 1 GB; files > 100 MB rejected.
PAGES_SITE_LIMIT_MB = 1000
DEMO_BUDGET_MB = 40
FILE_WARN_MB = 10


def cmd_infer(a) -> int:
    demos = [a.demo] if a.demo else available_demos()
    bad = 0
    for d in demos:
        try:
            recs = run_demo(d, sample_id=a.sample, force=a.force)
        except gpu.GpuUnavailable as e:
            print(f"[{d}] BLOCKED — GPU unavailable: {e}", file=sys.stderr)
            bad += 1
            continue
        bad += sum(r["status"] in ("failed", "blocked") for r in recs)
    return 1 if bad else 0


def cmd_gpu_status(_a) -> int:
    print(json.dumps(gpu.status(), indent=2))
    return 0


def _demo_sizes() -> dict[str, int]:
    return {
        d.name: sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        for d in sorted(PUBLIC_DEMOS_DIR.iterdir())
        if d.is_dir()
    }


def cmd_assets_check(_a) -> int:
    """Validate every published manifest, its files, and the size budgets."""
    errors, warnings = [], []
    for mf in sorted(PUBLIC_DEMOS_DIR.glob("*/*/manifest.json")):
        rel = mf.relative_to(PUBLIC_DEMOS_DIR)
        try:
            m = json.loads(mf.read_text())
            validate_manifest(m)
        except Exception as e:
            errors.append(f"{rel}: {str(e).splitlines()[0]}")
            continue
        if [m["demoId"], m["sampleId"]] != list(rel.parts[:2]):
            errors.append(f"{rel}: demoId/sampleId do not match the folder")
        for key, asset in m["assets"].items():
            f = mf.parent / asset["path"]
            if not f.is_file():
                errors.append(f"{rel}: asset '{key}' missing ({asset['path']})")
            elif f.stat().st_size > FILE_WARN_MB * 2**20:
                warnings.append(f"{rel}: '{key}' is {f.stat().st_size / 2**20:.1f} MB")
        if m["generation"]["dataKind"] == "placeholder":
            warnings.append(f"{rel}: placeholder data — not publishable as a finished demo")
    for d in sorted(p for p in PUBLIC_DEMOS_DIR.iterdir() if p.is_dir()):
        listed = (
            {s["id"] for s in json.loads((d / "samples.json").read_text())["samples"]}
            if (d / "samples.json").exists()
            else set()
        )
        on_disk = {p.parent.name for p in d.glob("*/manifest.json")}
        if listed != on_disk:
            errors.append(f"{d.name}/samples.json out of sync: listed={sorted(listed)} disk={sorted(on_disk)}")
    sizes = _demo_sizes()
    total = sum(sizes.values()) / 2**20
    for name, b in sizes.items():
        flag = "  <-- over budget" if b / 2**20 > DEMO_BUDGET_MB else ""
        print(f"  {name:<20} {b / 2**20:8.2f} MB{flag}")
        if flag:
            warnings.append(f"{name}: {b / 2**20:.1f} MB exceeds the {DEMO_BUDGET_MB} MB per-demo budget")
    print(f"  {'TOTAL':<20} {total:8.2f} MB (GitHub Pages site limit ≈ {PAGES_SITE_LIMIT_MB} MB)")
    for w in warnings:
        print(f"WARN  {w}")
    for e in errors:
        print(f"ERROR {e}")
    return 1 if errors else 0


def cmd_status(_a) -> int:
    """What exists on disk per demo (docs/STATUS.md stays the human-judged record)."""
    fe = REPO_ROOT / "frontend" / "src" / "demos"
    ids = (
        sorted({p.name for p in fe.iterdir() if p.is_dir()} | set(available_demos()))
        if fe.is_dir()
        else available_demos()
    )
    print(f"{'demo':<20} {'ui':<4} {'pipeline':<9} {'samples':<8} kinds")
    for d in ids:
        manifests = [json.loads(p.read_text()) for p in (PUBLIC_DEMOS_DIR / d).glob("*/manifest.json")]
        kinds = sorted({m["generation"]["dataKind"] for m in manifests})
        print(
            f"{d:<20} {'yes' if (fe / d / 'Demo.tsx').exists() else '-':<4} "
            f"{'yes' if (PIPELINES_DIR / d / 'pipeline.py').exists() else '-':<9} {len(manifests):<8} {','.join(kinds) or '-'}"
        )
    return 0


def cmd_report(_a) -> int:
    """Summarize the inference job log: time and peak VRAM per demo/sample."""
    logs = sorted((REPO_ROOT / "logs").glob("inference-*.jsonl"))
    if not logs:
        print("no inference logs yet")
        return 0
    print(f"{'demo/sample':<40} {'ok':<5} {'sec':>8} {'peakVRAM MiB':>13}  started")
    for lf in logs:
        latest: dict[str, dict] = {}
        for line in lf.read_text().splitlines():
            r = json.loads(line)
            latest[f"{r['demo']}/{r['sample']}"] = r
        for k, r in latest.items():
            print(
                f"{k:<40} {str(r['ok']):<5} {r.get('durationSec', '-')!s:>8} {r.get('peakVramMb') or '-'!s:>13}  {r['startedAt']}"
            )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="orimiru")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer", help="run pipelines (cached unless --force)")
    i.add_argument("--demo")
    i.add_argument("--sample")
    i.add_argument("--force", action="store_true")
    i.set_defaults(fn=cmd_infer)
    for name, fn in [
        ("gpu-status", cmd_gpu_status),
        ("assets-check", cmd_assets_check),
        ("status", cmd_status),
        ("report", cmd_report),
    ]:
        sub.add_parser(name).set_defaults(fn=fn)
    a = p.parse_args(argv)
    if a.cmd in ("infer", "gpu-status"):
        gpu.ensure_userspace(["-m", "orimiru_common.cli", *(sys.argv[1:] if argv is None else argv)])
    if a.cmd == "infer" and a.sample and not a.demo:
        p.error("--sample requires --demo")
    PUBLIC_DEMOS_DIR.mkdir(parents=True, exist_ok=True)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
