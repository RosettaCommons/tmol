"""Tests for scripts/check_api_signatures.py, run against a synthetic package."""

import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_api_signatures  # noqa: E402
from check_api_signatures import SNAPSHOT, main  # noqa: E402


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))


IMPL = """
    import attr
    from typing import overload

    def score(pose_stack: "PoseStack", *, device=None) -> float:
        pass

    def _private(x):
        pass

    class Base:
        def inherited(self, n: int) -> int:
            pass

    class Thing(Base):
        def __init__(self, param_db, *, device=None):
            pass
        def __call__(self, coords):
            pass
        @classmethod
        def from_db(cls, param_db):
            pass
        @property
        def size(self) -> int:
            pass
        def _hidden(self):
            pass

    @attr.s(auto_attribs=True, frozen=True)
    class Record:
        n: int
        flag: bool = attr.ib(default=False, kw_only=True)

    @overload
    def pick(x: int) -> int: ...
    @overload
    def pick(x: str) -> str: ...
    def pick(x):
        pass
"""


@pytest.fixture
def repo(tmp_path):
    _write(
        tmp_path,
        "tmol/__init__.py",
        """
        __all__ = ["score", "Thing", "Record", "pick"]
        from tmol._impl import score, Thing, Record, pick
        """,
    )
    _write(tmp_path, "tmol/_impl.py", IMPL)
    _write(
        tmp_path,
        "tmol/sub/__init__.py",
        '__all__ = ["score"]\nfrom tmol._impl import score\n',
    )
    _write(
        tmp_path,
        "tmol/dock/__init__.py",
        '__all__ = ["Schedule"]\nfrom tmol.dock.ga import Schedule\n',
    )
    _write(
        tmp_path,
        "tmol/dock/ga.py",
        "class Schedule:\n    def run(self, n: int) -> None:\n        pass\n",
    )
    _write(tmp_path, "tmol/tests/__init__.py", '__all__ = ["bad"]\ndef bad(x): pass\n')
    (tmp_path / "scripts").mkdir()
    assert main(["--root", str(tmp_path), "--update"]) == 0
    return tmp_path


def _edit(repo: Path, old: str, new: str) -> None:
    path = repo / "tmol/_impl.py"
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new))


def _snapshot(repo: Path) -> list[str]:
    return check_api_signatures.read_snapshot(repo)


def test_snapshot_records_public_signatures(repo):
    lines = _snapshot(repo)
    assert lines == check_api_signatures.collect_signatures(repo)
    assert "tmol.score(pose_stack: 'PoseStack', *, device=None) -> float" in lines
    assert "tmol.sub.score(pose_stack: 'PoseStack', *, device=None) -> float" in lines
    assert "tmol.Thing.__init__(self, param_db, *, device=None)" in lines
    assert "tmol.Thing.__call__(self, coords)" in lines
    assert "[classmethod] tmol.Thing.from_db(cls, param_db)" in lines
    assert "[property] tmol.Thing.size(self) -> int" in lines
    assert "tmol.Thing.inherited(self, n: int) -> int" in lines
    assert "tmol.Record.__init__(n: int, *, flag: bool=False)" in lines
    assert "[overload] tmol.pick(x: int) -> int" in lines
    assert "tmol.pick(x)" in lines
    joined = "\n".join(lines)
    assert "_private" not in joined
    assert "_hidden" not in joined
    assert "bad" not in joined


def test_unchanged_source_passes(repo):
    assert main(["--root", str(repo)]) == 0


def test_formatting_only_changes_pass(repo):
    _edit(
        repo,
        'def score(pose_stack: "PoseStack", *, device=None) -> float:',
        'def score(\n    pose_stack:  "PoseStack",\n    *,\n    device = None,\n) -> float:',
    )
    assert main(["--root", str(repo)]) == 0


@pytest.mark.parametrize(
    "old, new",
    [
        # new required positional argument
        ("def __call__(self, coords):", "def __call__(self, coords, scale):"),
        ("def __init__(self, param_db,", "def __init__(self, scale, param_db,"),
        # new optional positional argument before an existing one
        ("def from_db(cls, param_db):", "def from_db(cls, scale=1, param_db=None):"),
        # reordered positional arguments
        ("def from_db(cls, param_db):", "def from_db(param_db, cls):"),
        # new required keyword-only argument
        ("*, device=None) -> float:", "*, device=None, mode) -> float:"),
        # positional argument made keyword-only
        ("def __init__(self, param_db, *,", "def __init__(self, *, param_db,"),
        # renamed argument
        ("def inherited(self, n: int)", "def inherited(self, count: int)"),
        # default
        ("flag: bool = attr.ib(default=False", "flag: bool = attr.ib(default=True"),
        # annotation
        ("def inherited(self, n: int)", "def inherited(self, n: float)"),
        # method kind
        ("@classmethod\n    def from_db", "@staticmethod\n    def from_db"),
        # an overload
        ("def pick(x: str) -> str", "def pick(x: bytes) -> bytes"),
        # return annotation
        ("def size(self) -> int", "def size(self) -> float"),
    ],
)
def test_breaking_change_fails_and_keeps_snapshot(repo, old, new, capsys):
    before = (repo / SNAPSHOT).read_text()
    _edit(repo, old, new)
    assert main(["--root", str(repo)]) == 1
    captured = capsys.readouterr()
    assert "changed:" in captured.out
    assert "  breaks: " in captured.out
    assert "--update" in captured.out and "git add" in captured.out
    assert (repo / SNAPSHOT).read_text() == before


@pytest.mark.parametrize(
    "old, new",
    [
        # new optional keyword-only argument
        ("*, device=None) -> float:", "*, device=None, verbose=False) -> float:"),
        # new optional positional argument after the existing ones
        ("def __call__(self, coords):", "def __call__(self, coords, scale=1.0):"),
        # new optional keyword-only field in a generated constructor
        (
            "    flag: bool",
            "    extra: int = attr.ib(default=0, kw_only=True)\n    flag: bool",
        ),
        # keyword-only argument made positional after the existing ones
        ('def score(pose_stack: "PoseStack", *,', 'def score(pose_stack: "PoseStack",'),
        # required argument given a default
        ("def inherited(self, n: int)", "def inherited(self, n: int = 1)"),
        # new *args and **kwargs
        ("def __call__(self, coords):", "def __call__(self, coords, *args, **kwargs):"),
        # new overload
        (
            "@overload\ndef pick(x: int)",
            "@overload\ndef pick(x: bytes) -> bytes: ...\n@overload\ndef pick(x: int)",
        ),
    ],
)
def test_compatible_change_is_recorded_then_passes(repo, old, new, capsys):
    _edit(repo, old, new)
    assert main(["--root", str(repo)]) == 1
    assert "extended:" in capsys.readouterr().out
    assert _snapshot(repo) == check_api_signatures.collect_signatures(repo)
    assert main(["--root", str(repo)]) == 0


def test_removing_variadic_arguments_breaks(repo):
    _edit(
        repo,
        "def __call__(self, coords):",
        "def __call__(self, coords, *args, **kwargs):",
    )
    assert main(["--root", str(repo), "--update"]) == 0
    for old, new in (("*args, **kwargs", "**kwargs"), ("*args, **kwargs", "*args")):
        _edit(repo, old, new)
        assert main(["--root", str(repo)]) == 1
        _edit(repo, new, old)
    # Extra positional arguments went to *args, so none may come before it.
    _edit(repo, "coords, *args", "coords, scale=1.0, *args")
    assert main(["--root", str(repo)]) == 1


@pytest.mark.parametrize(
    "new, compatible",
    [
        # x can now be passed by keyword, where it used to reach **kwargs
        ("coords, **kwargs", False),
        # a new keyword-only argument would capture a key **kwargs received
        ("coords, /, *, scale=1.0, **kwargs", False),
        # so would a new positional-or-keyword one
        ("coords, /, scale=1.0, **kwargs", False),
        # a new positional-only argument cannot be passed by keyword
        ("coords, scale=1.0, /, **kwargs", True),
        ("coords, /, *args, **kwargs", True),
    ],
)
def test_keyword_names_cannot_take_arguments_from_kwargs(repo, new, compatible):
    _edit(
        repo, "def __call__(self, coords):", "def __call__(self, coords, /, **kwargs):"
    )
    assert main(["--root", str(repo), "--update"]) == 0
    _edit(repo, "self, coords, /, **kwargs", f"self, {new}")
    assert main(["--root", str(repo)]) == 1
    recorded = (repo / SNAPSHOT).read_text()
    assert ("self, " + new in recorded) is compatible


@pytest.mark.parametrize(
    "decorator, expected",
    [
        ("attr.s(auto_attribs=True)", "(b: int, a: int=1)"),
        ("attrs.define", "(b: int, a: int=1)"),
        ("dataclasses.dataclass", "(a: int=1, b: int=2)"),
    ],
)
def test_redeclared_field_moves_only_in_attrs(repo, decorator, expected):
    # attrs moves a field a subclass redeclares to the subclass's place in the
    # constructor; a dataclass keeps it where the base declared it.
    default = " = 2" if decorator.startswith("dataclasses") else ""
    _write(
        repo,
        "tmol/rec/__init__.py",
        '__all__ = ["Sub"]\nfrom tmol.rec._impl import Sub\n',
    )
    _write(
        repo,
        "tmol/rec/_impl.py",
        f"""
        import attr
        import attrs
        import dataclasses

        @{decorator}
        class Base:
            a: int
            b: int{default}

        @{decorator}
        class Sub(Base):
            a: int = 1
        """,
    )
    assert (
        f"tmol.rec.Sub.__init__{expected}"
        in check_api_signatures.collect_signatures(repo)
    )


@pytest.mark.parametrize(
    "old, new, code",
    [
        ("[classmethod] m.f(cls)", "[staticmethod] m.f(cls)", "COMPAT008"),
        ("m.f(x) -> int", "m.f(x) -> float", "COMPAT007"),
        ("m.f(*args)", "m.f()", "COMPAT009"),
        ("m.f(**kw: int)", "m.f(**kw: str)", "COMPAT007"),
        ("m.f(x)", "m.f(y)", "COMPAT002"),
        ("m.f(x: int)", "m.f(x: str)", "COMPAT007"),
        ("m.f(x=1)", "m.f(x)", "COMPAT006"),
        ("m.f(x=1)", "m.f(x=2)", "COMPAT006"),
        ("m.f(x)", "m.f(*, x)", "COMPAT005"),
        ("m.f(x)", "m.f(x, /)", "COMPAT005"),
        ("m.f(a, b)", "m.f(b, a)", "COMPAT004"),
        ("m.f(a, *args)", "m.f(a, b=1, *args)", "COMPAT010"),
        ("m.f(x, /, **kw)", "m.f(x, **kw)", "COMPAT011"),
        ("m.f(**kw)", "m.f(*, a=1, b=2, **kw)", "COMPAT011"),
        ("m.f(x)", "m.f(x, *, y)", "COMPAT003"),
        ("m.f(x)", "m.f(x, y=1)", None),
    ],
)
def test_breaking_reason_names_the_case(old, new, code):
    found = check_api_signatures.breaking_reason(old, new)
    if code is None:
        assert found is None
    else:
        assert found.endswith(f"({code})")


@pytest.mark.parametrize(
    "old, new, reason",
    [
        (
            "m.f(x)",
            "m.f(*, x)",
            "x became keyword-only, so calls passing it by position",
        ),
        (
            "m.f(x)",
            "m.f(x, /)",
            "x became positional-only, so calls passing it by keyword",
        ),
        (
            "m.f(**kw)",
            "m.f(*, a=1, b=2, **kw)",
            "a, b can now be passed by keyword, so calls that sent them to **kw no longer do",
        ),
    ],
)
def test_breaking_reason_names_the_parameters(old, new, reason):
    assert reason in check_api_signatures.breaking_reason(old, new)


def test_every_case_is_explained_in_the_style_guide():
    import re

    script = Path(check_api_signatures.__file__).read_text()
    guide = (Path(__file__).resolve().parents[1] / "docs/style_guide.md").read_text()
    used = {code.strip("()") for code in re.findall(r"\(COMPAT\d{3}\)", script)}
    # A heading is the code alone, with the name below it, so rewording the
    # name can't change the anchor the checker's links are built from.
    cases = re.findall(r"^### (COMPAT\S*)(.*)\n\n\*\*(.+)\*\*$", guide, re.MULTILINE)
    assert all(rest == "" for _, rest, _ in cases)
    assert {code for code, _, _ in cases} == used
    assert len(re.findall(r"^### COMPAT", guide, re.MULTILINE)) == len(used)


@pytest.mark.parametrize(
    "heading, anchor",
    [
        ("COMPAT011", "compat011"),
        (
            "SIG011: new keyword name where there was `**kwargs`",
            "sig011-new-keyword-name-where-there-was-kwargs",
        ),
        ("What counts as public", "what-counts-as-public"),
    ],
)
def test_heading_anchor_matches_github_and_myst(heading, anchor):
    assert check_api_signatures.heading_anchor(heading) == anchor


def test_kwargs_break_is_explained(repo, capsys):
    _edit(
        repo, "def __call__(self, coords):", "def __call__(self, coords, /, **kwargs):"
    )
    assert main(["--root", str(repo), "--update"]) == 0
    _edit(repo, "self, coords, /, **kwargs", "self, coords, **kwargs")
    assert main(["--root", str(repo)]) == 1
    # The / also made self positional-only, so it is named too.
    out = capsys.readouterr().out
    assert (
        "  breaks: self, coords can now be passed by keyword, so calls that sent "
        "them to **kwargs no longer do (COMPAT011)"
    ) in out
    assert (
        "(COMPAT011)\n"
        "    More info: "
        "https://rosettacommons.github.io/tmol/latest/style_guide.html#compat011\n"
    ) in out


def test_unmatched_overload_is_named(repo, capsys):
    _edit(repo, "def pick(x: str) -> str", "def pick(x: bytes) -> bytes")
    _edit(repo, "def pick(x: int) -> int", "def pick(x: float) -> float")
    assert main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    for overload in ("tmol.pick(x: int) -> int", "tmol.pick(x: str) -> str"):
        assert (
            f"  breaks: no compatible replacement for [overload] {overload} (COMPAT012)"
        ) in out


def test_removed_signature_fails(repo, capsys):
    _edit(repo, "    def __call__(self, coords):\n        pass\n", "")
    assert main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "removed: tmol.Thing.__call__" in out
    assert "  breaks: the public path no longer exists (COMPAT001)" in out


def test_unexported_function_counts_as_removed(repo, capsys):
    init = repo / "tmol/sub/__init__.py"
    init.write_text("from tmol._impl import score\n")
    assert main(["--root", str(repo)]) == 1
    assert "removed: tmol.sub.score" in capsys.readouterr().out


def test_new_signature_is_recorded_then_passes(repo, capsys):
    _edit(repo, "    def _hidden(self):", "    def extra(self) -> None:")
    assert main(["--root", str(repo)]) == 1
    assert "added: tmol.Thing.extra" in capsys.readouterr().out
    assert "tmol.Thing.extra(self) -> None" in _snapshot(repo)
    assert main(["--root", str(repo)]) == 0


def test_update_accepts_a_change(repo):
    _edit(repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    assert main(["--root", str(repo)]) == 1
    assert main(["--root", str(repo), "--update"]) == 0
    assert main(["--root", str(repo)]) == 0


def test_definition_in_a_public_module_is_also_recorded_there(repo):
    lines = _snapshot(repo)
    assert "tmol.dock.Schedule.run(self, n: int) -> None" in lines
    assert "tmol.dock.ga.Schedule.run(self, n: int) -> None" in lines
    # Definitions in private modules are recorded only where they are exported.
    assert not any(line.startswith("tmol._impl.") for line in lines)


def test_moving_a_public_module_definition_breaks(repo, capsys):
    (repo / "tmol/dock/ga.py").rename(repo / "tmol/dock/_ga.py")
    init = repo / "tmol/dock/__init__.py"
    init.write_text(init.read_text().replace("tmol.dock.ga", "tmol.dock._ga"))
    assert main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "removed: tmol.dock.ga.Schedule.run" in out
    assert "removed: tmol.dock.Schedule.run" not in out


def test_moving_a_private_module_definition_passes(repo):
    (repo / "tmol/_impl.py").rename(repo / "tmol/_other.py")
    for init in ("tmol/__init__.py", "tmol/sub/__init__.py"):
        path = repo / init
        path.write_text(path.read_text().replace("tmol._impl", "tmol._other"))
    assert main(["--root", str(repo)]) == 0


def test_repository_snapshot_is_current():
    root = check_api_signatures.REPO_ROOT
    assert check_api_signatures.read_snapshot(root) == (
        check_api_signatures.collect_signatures(root)
    )
