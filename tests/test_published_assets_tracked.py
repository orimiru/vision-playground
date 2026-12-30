"""Everything under frontend/public must be tracked: an ignored file works here and 404s on the live site."""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]


def test_no_published_file_is_git_ignored():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(
        ["git", "ls-files", "--others", "--ignored", "--exclude-standard", "frontend/public"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.split()
    assert out == [], f"ignored by .gitignore but needed by the site: {out[:5]}"
