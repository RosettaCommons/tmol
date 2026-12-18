#!/usr/bin/env python3
"""Check the release note fragments in changes/ before towncrier renders them.

towncrier accepts an empty fragment (it renders as a bare pull request link)
and any text in a ``breaking`` fragment, which the release notes template
places in the migration table. This script rejects, for each fragment:

- a name that isn't ``<pull request>.<type>.md`` or ``+<name>.<type>.md`` with
  a type from ``[tool.towncrier]`` in pyproject.toml (towncrier would link any
  other first part as a pull request number);
- no text, once HTML comments are removed;
- a Markdown heading, which would break the structure of the notes;
- a fenced code block, which the pull request link after it would leave
  unclosed;
- for ``breaking``: anything but one table row,
  ``| existing call | updated call | change |``, with every cell filled in and
  no ``TODO`` left, after an optional ``<!-- ... -->`` comment.

With ``--pull-request N --compare-with REF``, as CI runs it, it also rejects a
fragment the pull request adds whose name starts with another pull request's
number, such as one copied from another pull request.

Usage:
  python scripts/check_release_fragments.py
  python scripts/check_release_fragments.py --pull-request 725 --compare-with origin/master
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
CELL_SEPARATOR = re.compile(r"(?<!\\)\|")


def _config(root: Path) -> dict:
    return tomllib.loads((root / "pyproject.toml").read_text())["tool"]["towncrier"]


def _table_cells(row: str) -> list[str] | None:
    row = row.strip()
    if not (row.startswith("|") and row.endswith("|")):
        return None
    return [cell.strip() for cell in CELL_SEPARATOR.split(row[1:-1])]


def fragment_problems(path: Path, types: set[str]) -> list[str]:
    """What is wrong with one fragment; empty if it is valid."""
    parts = path.name.split(".")
    if len(parts) < 3 or parts[-1] != "md":
        return ["name must be <pull request>.<type>.md or +<name>.<type>.md"]
    fragment_type = parts[-2] if parts[-2] in types else parts[-3]
    if fragment_type not in types or not parts[0]:
        return [f"type must be one of {', '.join(sorted(types))}"]
    # towncrier links anything else as a pull request number.
    if not (parts[0].isdigit() or parts[0].startswith("+")):
        return [
            "name must start with the pull request number, e.g. "
            f"712.{fragment_type}.md, or with + if it has none yet, e.g. "
            f"+{parts[0]}.{fragment_type}.md"
        ]

    text = COMMENT.sub("", path.read_text())
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return ["is empty; write one or two sentences for users"]
    problems = []
    if any(line.lstrip().startswith("#") for line in lines):
        problems.append("contains a heading; the notes add their own")
    # The pull request link would follow the closing fence, which then no
    # longer closes the block, and the rest of the notes would be code.
    if any(line.lstrip().startswith(("```", "~~~")) for line in lines):
        problems.append("contains a code block; use inline code in backticks")
    if fragment_type == "breaking":
        cells = _table_cells(lines[0]) if len(lines) == 1 else None
        if cells is None or len(cells) != 3:
            problems.append(
                "must be one table row: | existing call | updated call | change |"
            )
        elif any(not cell or cell.startswith("TODO") for cell in cells):
            problems.append("has an empty or TODO cell in its table row")
    return problems


def misnumbered(root: Path, directory: str, base: str, number: int) -> list[str]:
    """Problems with fragments added since ``base`` named for another number."""
    added = subprocess.run(
        # Three dots: what the pull request adds since it left ``base``.
        ["git", "diff", "--name-only", "--no-renames", "--diff-filter=A"]
        + [f"{base}...HEAD", "--", directory],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    problems = []
    for name in added:
        fragment = Path(name).name
        first, _, rest = fragment.partition(".")
        if first.isdigit() and int(first) != number:
            problems.append(
                f"{name}: this is pull request #{number}; name it "
                f"{number}.{rest}, or +<name>.{rest} to have it named at release"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("filenames", nargs="*", help=argparse.SUPPRESS)
    parser.add_argument("--pull-request", type=int, metavar="N")
    parser.add_argument("--compare-with", metavar="REF")
    args = parser.parse_args(argv)
    if (args.pull_request is None) != (args.compare_with is None):
        parser.error("--pull-request and --compare-with go together")
    root = args.root.resolve()

    config = _config(root)
    directory = root / config["directory"]
    types = {entry["directory"] for entry in config["type"]}
    ignored = set(config.get("ignore", []))
    failed = False
    for path in sorted(directory.iterdir()) if directory.is_dir() else []:
        if path.name in ignored or not path.is_file():
            continue
        for problem in fragment_problems(path, types):
            print(f"{path.relative_to(root)}: {problem}")
            failed = True
    if args.pull_request is not None:
        for problem in misnumbered(
            root, config["directory"], args.compare_with, args.pull_request
        ):
            print(problem)
            failed = True
    if failed:
        print('\nSee "Release notes" in docs/contributor_guide.md.')
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
