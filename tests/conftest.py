"""Settings for every test."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _no_real_codex(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A test must never start a real Codex run, which uses the player's ChatGPT plan."""
    monkeypatch.setenv("BASS_REVIEW_CODEX", str(tmp_path / "no codex here"))
