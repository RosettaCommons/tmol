#!/usr/bin/env python3
"""Validate that a tmol release contains the intended wheel matrix."""

from __future__ import annotations

import argparse
from pathlib import Path

from packaging.utils import parse_wheel_filename

from release_matrix import expected_wheel_keys


def validate_manifest(paths):
    found, versions = set(), set()
    for path in paths:
        name, version, build, tags = parse_wheel_filename(path.name)
        if build or version.local or len(tags) != 1:
            raise ValueError(f"unexpected release wheel: {path.name}")
        versions.add(version)
        key = (name, str(next(iter(tags))))
        if key in found:
            raise ValueError(f"duplicate release wheel: {key}")
        found.add(key)
    if len(versions) != 1:
        raise ValueError(f"expected one release version, found {sorted(versions)}")
    expected = expected_wheel_keys()
    if found != expected:
        raise ValueError(
            f"release manifest mismatch; missing={sorted(expected - found)}, "
            f"extra={sorted(found - expected)}"
        )
    return versions.pop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel_dir", type=Path)
    args = parser.parse_args()
    paths = sorted(args.wheel_dir.glob("*.whl"))
    try:
        version = validate_manifest(paths)
    except ValueError as error:
        parser.error(str(error))
    print(f"Validated {len(paths)} wheels for tmol {version}")
