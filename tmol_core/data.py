"""Canonical data locations for installed packages and source checkouts."""

from pathlib import Path


def default_directory() -> Path:
    """Return the versioned chemistry, scoring tables and weight sets."""
    return Path(__file__).parent / "default"


def chemical_directory() -> Path:
    return default_directory() / "chemical"


def scoring_directory() -> Path:
    return default_directory() / "scoring"
