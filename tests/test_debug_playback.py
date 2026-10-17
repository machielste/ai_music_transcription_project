"""Exercise the real browser playback class with deterministic media clocks."""

import shutil
import subprocess
from pathlib import Path

import pytest


def test_javascript_playback_regressions() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed for the browser playback regression tests")
    test = Path(__file__).parent / "js" / "fingering_playback.test.cjs"
    result = subprocess.run([node, "--test", str(test)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
