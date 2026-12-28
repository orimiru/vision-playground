"""Scaffold a demo: python scripts/new_demo.py <demo-id>. See docs/ADDING_A_DEMO.md."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

METADATA = """import type {{ DemoMetadata }} from '@/types/demo'

const metadata: DemoMetadata = {{
  id: '{id}',
  order: 99,
  category: 'detection',
  tags: [],
  technologies: [],
  inferenceModes: ['precomputed', 'interactive'],
  hasSamples: true,
  status: 'planned', // switch to 'ready' only when real results are published
  supportedDevices: ['mobile', 'desktop'],
  version: '0.1.0',
}}

export default metadata
"""

DEMO = """import {{ useTranslation }} from 'react-i18next'
import type {{ DemoProps }} from '@/types/demo'

export default function Demo({{ manifest, assetBase }}: DemoProps) {{
  const {{ t }} = useTranslation()
  if (!manifest) return null
  return (
    <div className="stage p-6 text-sm text-muted">
      {{t('demos.{id}.ui.todo')}} — {{assetBase}}
    </div>
  )
}}
"""

PIPELINE = '''"""{id} — offline pipeline. Contract: orimiru_common/pipeline.py, docs/ADDING_A_DEMO.md."""

from __future__ import annotations

from orimiru_common.export import AssetWriter
from orimiru_common.pipeline import Result, RunContext, Sample

VERSION = "1"
NEEDS_GPU = False
MODELS: list[dict] = []


def list_samples() -> list[Sample]:
    return []


def run(sample: Sample, out: AssetWriter, ctx: RunContext) -> Result:
    raise NotImplementedError
'''


def locale(lang: str, demo_id: str) -> dict:
    todo = "未実装" if lang == "ja" else "Not implemented yet"
    return {
        "title": demo_id,
        "tagline": todo,
        "howToUse": [],
        "howItWorks": [],
        "useCases": [],
        "tech": [],
        "limits": [],
        "ui": {"todo": todo},
    }


def main() -> int:
    if len(sys.argv) != 2 or not re.fullmatch(r"[a-z][a-z0-9-]*", sys.argv[1]):
        print("usage: new_demo.py <demo-id>  (lowercase letters, digits, hyphens)")
        return 2
    demo_id = sys.argv[1]
    fe = ROOT / "frontend" / "src" / "demos" / demo_id
    pl = ROOT / "pipelines" / demo_id
    if fe.exists() or pl.exists():
        print(f"{demo_id} already exists")
        return 1
    (fe / "locales").mkdir(parents=True)
    pl.mkdir(parents=True)
    (fe / "metadata.ts").write_text(METADATA.format(id=demo_id))
    (fe / "Demo.tsx").write_text(DEMO.format(id=demo_id))
    for lang in ("ja", "en"):
        (fe / "locales" / f"{lang}.json").write_text(
            json.dumps(locale(lang, demo_id), ensure_ascii=False, indent=2) + "\n"
        )
    (pl / "pipeline.py").write_text(PIPELINE.format(id=demo_id))
    print(f"created {fe.relative_to(ROOT)} and {pl.relative_to(ROOT)} — next: docs/ADDING_A_DEMO.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
