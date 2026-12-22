"""Network errors should reach the caller before structure parsing."""

from unittest.mock import patch

import pytest
import requests

from tmol.io import fetch_cif


def test_fetch_cif():
    with patch("tmol.io._extern.requests.get") as get:
        response = get.return_value
        response.text = "data_1UBQ"
        assert fetch_cif("1ubq") == response.text
        get.assert_called_once_with(
            "https://files.rcsb.org/download/1UBQ.cif", timeout=30
        )

        response.raise_for_status.side_effect = requests.HTTPError("not found")
        with pytest.raises(requests.HTTPError):
            fetch_cif("missing")
