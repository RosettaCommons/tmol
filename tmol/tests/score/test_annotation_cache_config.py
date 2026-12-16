"""A malformed performance hint must not prevent importing or using TMol."""

import os
import subprocess
import sys


def test_invalid_cache_size_does_not_break_import():
    env = {**os.environ, "TMOL_ANNOTATION_CACHE_SIZE": "invalid"}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from tmol.score._annotation_cache import _ANNOTATION_CACHE_SIZE; "
            "assert _ANNOTATION_CACHE_SIZE == 2",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "expected a positive integer; using 2" in result.stderr
