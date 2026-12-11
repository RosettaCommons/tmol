"""A malformed performance hint must not prevent importing or using TMol."""

import os
import subprocess
import sys

import pytest

from tmol.score._annotation_cache import _annotation_cache_size


@pytest.mark.parametrize("value", ["", "bad", "1.5", "0", "-3"])
def test_invalid_cache_size_uses_reported_preset(value, monkeypatch, caplog):
    monkeypatch.setenv("TMOL_ANNOTATION_CACHE_SIZE", value)
    assert _annotation_cache_size() == 2
    assert "expected a positive integer; using 2" in caplog.text
    assert repr(value) in caplog.text


@pytest.mark.parametrize("value,expected", [(None, 2), ("1", 1), ("32", 32)])
def test_valid_cache_size(value, expected, monkeypatch, caplog):
    if value is None:
        monkeypatch.delenv("TMOL_ANNOTATION_CACHE_SIZE", raising=False)
    else:
        monkeypatch.setenv("TMOL_ANNOTATION_CACHE_SIZE", value)
    assert _annotation_cache_size() == expected
    assert not caplog.records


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
