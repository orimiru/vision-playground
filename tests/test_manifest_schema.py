import json

import jsonschema
import pytest
from orimiru_common.export import validate_manifest
from orimiru_common.paths import SCHEMAS_DIR

FIXTURES = sorted((SCHEMAS_DIR / "fixtures").glob("*.json"))


def test_fixture_sets_exist():
    names = [f.name for f in FIXTURES]
    assert any(n.startswith("valid-") for n in names) and any(n.startswith("invalid-") for n in names)


@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_fixture(path):
    """The same fixtures are checked by the frontend's Zod schema (manifest.test.ts)."""
    manifest = json.loads(path.read_text())
    if path.name.startswith("valid-"):
        validate_manifest(manifest)
    else:
        with pytest.raises(jsonschema.ValidationError):
            validate_manifest(manifest)
