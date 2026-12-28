import pytest


@pytest.fixture(autouse=True)
def isolated_state(tmp_path, monkeypatch):
    """Never touch the real machine-wide GPU lock from tests."""
    monkeypatch.setenv("ORIMIRU_STATE_DIR", str(tmp_path / "state"))
