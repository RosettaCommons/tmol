#!/usr/bin/env python3
"""Name each ``+`` release note fragment after the pull request that added it.

A fragment written before its pull request had a number is named
``+<name>.<type>.md``, and towncrier gives it no pull request link. Run this
before ``towncrier build`` at release: for each such fragment, it finds the
commit on the current branch that added the file, reads the pull request number
from that commit's subject, and renames the fragment ``<number>.<type>.md``
with ``git mv``, so the release notes link the pull request.

TMol squash-merges pull requests, so the commit's subject ends with ``(#N)``.
Renames are followed, so a fragment renamed by a later pull request keeps the
one that wrote it. A fragment whose commit names no pull request, such as one
from a rebase merge or committed directly to the branch, keeps its name and is
listed. A fragment that reached the branch inside another pull request, as in a
stack merged into its base branch, is named after that pull request. When the
pull request already has a fragment of the same type, the new name gets a
counter, ``<number>.<type>.<k>.md``, as towncrier allows.

Usage:
  python scripts/name_release_fragments.py            # rename
  python scripts/name_release_fragments.py --dry-run  # only show the renames
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from check_release_fragments import FRAGMENT, REPO_ROOT, _config

PULL_REQUEST = re.compile(r"\(#(\d+)\)\s*$")


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout


def pull_request_of(root: Path, path: Path) -> int | None:
    """The pull request whose commit first added ``path``, from its subject."""
    subjects = _git(
        root,
        "log",
        "--follow",
        "--diff-filter=A",
        "--format=%s",
        "--",
        str(path.relative_to(root)),
    ).splitlines()
    match = PULL_REQUEST.search(subjects[-1]) if subjects else None
    return int(match.group(1)) if match else None


def _free_name(taken: set[str], number: int, fragment_type: str) -> str:
    name = f"{number}.{fragment_type}.md"
    counter = 0
    while name in taken:
        counter += 1
        name = f"{number}.{fragment_type}.{counter}.md"
    return name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()

    config = _config(root)
    directory = root / config["directory"]
    types = {entry["directory"] for entry in config["type"]}
    taken = {path.name for path in directory.iterdir()}
    unnamed = []
    for path in sorted(directory.glob("+*.md")):
        match = FRAGMENT.fullmatch(path.name)
        number = pull_request_of(root, path)
        if not match or match[1] not in types or number is None:
            unnamed.append(path)
            continue
        new = directory / _free_name(taken, number, match[1])
        taken.add(new.name)
        print(f"{path.relative_to(root)} -> {new.relative_to(root)}")
        if not args.dry_run:
            _git(root, "mv", str(path.relative_to(root)), str(new.relative_to(root)))
    for path in unnamed:
        print(f"{path.relative_to(root)}: no pull request found; it keeps no link")
    return 0


if __name__ == "__main__":
    sys.exit(main())
