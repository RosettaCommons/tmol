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


sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_release_fragments  # noqa: E402


def _check(project, capsys):
    code = check_release_fragments.main(["--root", str(project)])
    return code, capsys.readouterr().out


@pytest.mark.parametrize(
    "name, text",
    [
        ("699.feature.md", "Added a failure logger.\n"),
        ("+fix.bugfix.md", "Fixed a crash.\n"),
        ("700.breaking.1.md", "| `f(x)` | `g(x)` | renamed |\n"),
        ("700.breaking.md", "| `f(x, y)` | `f(x, z=y)` | `y` renamed to `z` |\n"),
        (
            "+tmol.score.breaking.md",
            '<!-- tmol-api {"signature": "tmol.score"} -->\n'
            "| `score(p)` | `score(p, cutoff=6.0)` | `x: int \\| None` |\n",
        ),
    ],
)
def test_valid_fragments_pass(project, capsys, name, text):
    _fragment(project, name, text)
    assert _check(project, capsys) == (0, "")


@pytest.mark.parametrize(
    "name, text, problem",
    [
        ("800.feature.md", "", "is empty"),
        ("800.feature.md", "  \n\n", "is empty"),
        ("800.feature.md", "<!-- only a comment -->\n", "is empty"),
        ("800.feature.md", "## Big news\nAdded it.\n", "contains a heading"),
        (
            "800.docs.md",
            "Documented it:\n\n```python\nx = f()\n```\n",
            "contains a code block; use inline code in backticks",
        ),
        (
            "800.docs.md",
            "Documented it:\n\n~~~\nx = f()\n~~~\n",
            "contains a code block",
        ),
        ("800.feature.txt", "Added it.\n", "name must be"),
        ("800.feature.typo.md", "Added it.\n", "name must be"),
        ("800.typo.feature.md", "Added it.\n", "name must be"),
        ("800.feat.md", "Added it.\n", "type must be one of"),
        ("fixtypo.feature.md", "Added it.\n", "name must be"),
        ("800.breaking.md", "Renamed y to z.\n", "must be one table row"),
        ("800.breaking.md", "| `f(x)` | `g(x)` |\n", "must be one table row"),
        (
            "800.breaking.md",
            "| `f(x)` | `g(x)` | renamed |\n| `h()` | `i()` | renamed |\n",
            "must be one table row",
        ),
        ("800.breaking.md", "| `f(x)` |  | renamed |\n", "has an empty or TODO cell"),
        (
            "+tmol.f.breaking.md",
            "<!-- tmol-api {} -->\n| TODO: an existing call | `g(x)` | renamed |\n",
            "has an empty or TODO cell",
        ),
    ],
)
def test_invalid_fragments_are_reported(project, capsys, name, text, problem):
    (project / "changes" / name).write_text(text)
    code, out = _check(project, capsys)
    assert code == 1
    assert f"changes/{name}: {problem}" in out


def test_readme_and_template_are_not_fragments(project, capsys):
    assert _check(project, capsys) == (0, "")


def test_repository_fragments_are_valid(capsys):
    assert _check(REPO, capsys)[0] == 0


def _commit(project, subject):
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "add", "-A"], cwd=project, check=True)
    subprocess.run([*git, "commit", "-qm", subject], cwd=project, check=True)


def _name_fragments(project, capsys, *args):
    sys.path.insert(0, str(REPO / "scripts"))
    import name_release_fragments

    capsys.readouterr()
    assert name_release_fragments.main(["--root", str(project), *args]) == 0
    return capsys.readouterr().out


def _names(project):
    return sorted(
        p.name for p in (project / "changes").iterdir() if p.name.endswith(".md")
    )


def test_fragments_are_named_after_the_pull_request_that_added_them(project, capsys):
    _commit(project, "Set up the project")
    _fragment(project, "+tmol.score.breaking.md", "| `a` | `b` | c |\n")
    _fragment(project, "+tmol.sub.score.breaking.md", "| `d` | `e` | f |\n")
    _fragment(project, "+logger.feature.md", "Added a logger.\n")
    _commit(project, "Record ligand failures (#699)")
    _fragment(project, "+rebased.bugfix.md", "Fixed it.\n")
    _commit(project, "Fix it, rebase-merged without a number")
    _fragment(project, "+typo.bugfix.md", "Fixed a crash.\n")
    _commit(project, "Fix a crash (#700)")
    (project / "changes/+typo.bugfix.md").rename(project / "changes/+crash.bugfix.md")
    _commit(project, "Rename a fragment (#702)")
    _fragment(project, "+direct.docs.md", "Documented it.\n")
    _fragment(project, "701.feature.md", "Already numbered.\n")
    _commit(project, "Edit the docs on master")

    preview = _name_fragments(project, capsys, "--dry-run")
    assert "changes/+logger.feature.md -> changes/699.feature.md" in preview
    assert "+tmol.score.breaking.md" in _names(project)  # nothing moved yet

    out = _name_fragments(project, capsys)
    assert out == preview
    # Two entries of one type from one pull request get a counter.
    assert _names(project) == [
        "+direct.docs.md",
        "+rebased.bugfix.md",
        "699.breaking.1.md",
        "699.breaking.md",
        "699.feature.md",
        "700.bugfix.md",
        "701.feature.md",
        "README.md",
    ]
    assert "changes/+direct.docs.md: no pull request found; it keeps no link" in out
    # A renamed fragment keeps the pull request that wrote it.
    assert "changes/+crash.bugfix.md -> changes/700.bugfix.md" in out
    assert (
        "699.breaking.md"
        in subprocess.run(
            ["git", "diff", "--cached", "--name-status"],
            cwd=project,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )  # staged with git mv, ready for towncrier build

    notes = _towncrier(project, "--draft")
    assert "| `a` | `b` | c ([#699](" in notes
    assert "- Fixed a crash. ([#700](" in notes
    assert "- Fixed it.\n" in notes
    assert "- Documented it.\n" in notes


def test_build_refuses_a_name_it_would_link_wrongly(project):
    _fragment(project, "fixtypo.feature.md", "Added it.\n")
    with pytest.raises(subprocess.CalledProcessError) as raised:
        _towncrier(project, "--draft")
    assert "does not match the configured pattern" in raised.value.stderr


def test_numbered_fragments_must_name_their_pull_request(project, capsys):
    _commit(project, "Set up the project")
    subprocess.run(["git", "branch", "-q", "base"], cwd=project, check=True)
    _fragment(project, "+own.feature.md", "Added one.\n")
    _fragment(project, "725.bugfix.md", "Fixed one.\n")
    _fragment(project, "720.feature.1.md", "Copied from #720.\n")
    _commit(project, "Work on the pull request")

    sys.path.insert(0, str(REPO / "scripts"))
    import check_release_fragments

    capsys.readouterr()
    args = ["--root", str(project), "--compare-with", "base", "--pull-request"]
    assert check_release_fragments.main([*args, "725"]) == 1
    out = capsys.readouterr().out
    assert (
        "changes/720.feature.1.md: this is pull request #725; name it "
        "725.feature.1.md, or +<name>.feature.1.md to have it named at release"
    ) in out
    assert "725.bugfix.md" not in out and "+own" not in out

    # Fragments already on the base branch are not this pull request's.
    subprocess.run(["git", "branch", "-qf", "base"], cwd=project, check=True)
    assert check_release_fragments.main([*args, "725"]) == 0
