"""Parsing the annotation cache limit is shared by all frontends."""

import pytest

from tmol_core.cache import _annotation_cache_size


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
