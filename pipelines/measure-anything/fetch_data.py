"""Fetch the Mode B inputs (TUM RGB-D frames) into data/raw/measure-anything/tum/.

    uv run --no-sync python pipelines/measure-anything/fetch_data.py [--keep-archives]

Details, dataset licence and the exact frames: ma_tum.py.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import ma_tum  # noqa: E402

if __name__ == "__main__":
    ma_tum.fetch(keep_archives="--keep-archives" in sys.argv)
