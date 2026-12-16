"""Release notes build from changes/ fragments with the repository's towncrier
configuration and template."""

import shutil
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def project(tmp_path):
    shutil.copy(REPO / "pyproject.toml", tmp_path / "pyproject.toml")
    shutil.copytree(REPO / "changes", tmp_path / "changes")
    for path in (tmp_path / "changes").iterdir():
        if path.name not in {"README.md", "template.md.jinja"}:
            path.unlink()  # start from no pending fragments
    (tmp_path / "docs/release_notes").mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    return tmp_path


def _fragment(project, name, text):
    (project / "changes" / name).write_text(textwrap.dedent(text).lstrip())


def _towncrier(project, *args):
    return subprocess.run(
        [sys.executable, "-m", "towncrier", "build", "--version", "9.9.0", *args],
        cwd=project,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def test_fragment_types_are_documented():
    config = tomllib.loads((REPO / "pyproject.toml").read_text())["tool"]["towncrier"]
    readme = (REPO / "changes/README.md").read_text()
    types = [entry["directory"] for entry in config["type"]]
    assert types[0] == "breaking"  # migration table first
    for name in types:
        assert f"| `{name}` |" in readme


def test_notes_render_breaking_changes_as_a_migration_table(project):
    _fragment(
        project,
        "+tmol.score.breaking.md",
        """
        <!-- data for a script, not shown -->
        | `score(p)` | `score(p, cutoff=6.0)` | default of `cutoff` changed (COMPAT006) |
        """,
    )
    _fragment(
        project, "700.breaking.md", "| `f(x, y)` | `f(x, z=y)` | `y` renamed to `z` |\n"
    )
    _fragment(project, "699.feature.md", "Added a failure logger.\n")
    _fragment(project, "+fix.bugfix.md", "Fixed a crash.\n")

    notes = _towncrier(project, "--draft")
    notes = notes[notes.index("# TMol 9.9.0") :]
    assert notes.startswith(
        "# TMol 9.9.0\n\n"
        "## Breaking changes\n\n"
        "| Existing call | Updated call | Change |\n"
        "|---|---|---|\n"
        "| `f(x, y)` | `f(x, z=y)` | `y` renamed to `z` "
        "([#700](https://github.com/RosettaCommons/tmol/pull/700)) |\n"
        "| `score(p)` | `score(p, cutoff=6.0)` | default of `cutoff` changed (COMPAT006) |\n"
        "\n## Features\n\n"
        "- Added a failure logger. "
        "([#699](https://github.com/RosettaCommons/tmol/pull/699))\n"
        "\n## Bug fixes\n\n"
        "- Fixed a crash.\n"
    )
    assert "data for a script" not in notes


def test_build_writes_the_release_file_and_removes_fragments(project):
    _fragment(project, "699.feature.md", "Added a failure logger.\n")
    subprocess.run(["git", "add", "-A"], cwd=project, check=True)
    _towncrier(project, "--yes")
    notes = (project / "docs/release_notes/9.9.0.md").read_text()
    assert notes.startswith("# TMol 9.9.0\n\n## Features\n")
    assert sorted(p.name for p in (project / "changes").iterdir()) == [
        "README.md",
        "template.md.jinja",
    ]
