"""Tests for scripts/check_api_signatures.py, run against a synthetic package."""

import subprocess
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


def _entries(repo: Path) -> dict[str, dict]:
    return {
        key: entry for key, (_, entry) in check_api_signatures._entries(repo).items()
    }


def _fill_entries(repo: Path) -> None:
    for path in (repo / "changes").glob("+*.breaking.md"):
        text = path.read_text()
        text = text.replace(check_api_signatures.OLD_CALL, "`old(x)`")
        path.write_text(text.replace(check_api_signatures.NEW_CALL, "`new(x)`"))


def _accept_breaks(repo: Path) -> None:
    """Accept the current breaks the way a developer would: fill in the
    templates the check writes, then record the snapshot."""
    main(["--root", str(repo)])
    _fill_entries(repo)
    assert main(["--root", str(repo), "--update"]) == 0


def _release(repo: Path) -> None:
    """Publish the entries, as ``towncrier build`` does: they leave changes/."""
    for path in (repo / "changes").glob("+*.breaking.md"):
        path.unlink()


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
    assert "has no migration entry: changes/+" in captured.out
    assert (repo / SNAPSHOT).read_text() == before
    # One entry per broken public path; a name exported twice gets two.
    entries = _entries(repo).values()
    assert entries and all(e["old_call"].startswith("TODO") for e in entries)
    # --update doesn't bypass the entry.
    assert main(["--root", str(repo), "--update"]) == 1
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
    _accept_breaks(repo)
    _release(repo)  # otherwise undoing the / would revert the first break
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
    "old, new",
    [
        ("m.f(**kw)", "m.f(**kw: Any)"),
        ("m.f(*args: typing.Any)", "m.f(*args)"),
        ("m.f(x)", "m.f(x: Any)"),
        ("m.f(x: Any)", "m.f(x: typing.Any)"),
        ("m.f(x)", "m.f(x) -> Any"),
    ],
)
def test_missing_annotation_and_any_are_the_same(old, new):
    assert check_api_signatures.breaking_reason(old, new) is None
    assert check_api_signatures.breaking_reason(new, old) is None


@pytest.mark.parametrize(
    "old, new",
    [
        ("m.C.__init__(self, x: int)", "m.C.__init__(self, x: int) -> None"),
        ("m.C.__init__(self, x: int) -> None", "m.C.__init__(self, x: int)"),
    ],
)
def test_constructor_return_annotation_is_ignored(old, new):
    assert check_api_signatures.breaking_reason(old, new) is None


def test_constructor_return_annotation_is_still_recorded(repo):
    _edit(
        repo,
        "def __init__(self, param_db, *, device=None):",
        "def __init__(self, param_db, *, device=None) -> None:",
    )
    assert main(["--root", str(repo)]) == 1  # recorded, like a compatible change
    assert "tmol.Thing.__init__(self, param_db, *, device=None) -> None" in (
        _snapshot(repo)
    )
    assert _entries(repo) == {}
    assert main(["--root", str(repo)]) == 0


@pytest.mark.parametrize(
    "old, new, reason",
    [
        ("m.f(x)", "m.f(x: int)", "annotation of x changed from no annotation to int"),
        ("m.f(**kw: int)", "m.f(**kw)", "of **kw changed from int to no annotation"),
        ("m.f(x)", "m.f(x) -> int", "return annotation changed from no annotation"),
    ],
)
def test_other_annotations_still_break(old, new, reason):
    assert reason in check_api_signatures.breaking_reason(old, new)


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
    _accept_breaks(repo)
    _release(repo)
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


SETTABLE = (
    "    def size(self) -> int:\n        pass\n"
    "    @size.setter\n    def size(self, value: int) -> None:\n        pass\n"
    "    @size.deleter\n    def size(self) -> None:\n        pass\n"
)


@pytest.mark.parametrize(
    "removed, reason",
    [
        (
            "    @size.setter\n    def size(self, value: int) -> None:\n        pass\n",
            "size can no longer be set: its setter was removed (COMPAT008)",
        ),
        (
            "    @size.deleter\n    def size(self) -> None:\n        pass\n",
            "size can no longer be deleted: its deleter was removed (COMPAT008)",
        ),
    ],
)
def test_removed_property_accessor_is_explained(repo, capsys, removed, reason):
    _edit(repo, "    def size(self) -> int:\n        pass\n", SETTABLE)
    main(["--root", str(repo)])
    _edit(repo, removed, "")
    capsys.readouterr()
    assert main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert f"  breaks: {reason}\n" in out
    assert "COMPAT012" not in out


def test_property_accessors_are_compared_with_their_own_kind(repo, capsys):
    _edit(repo, "    def size(self) -> int:\n        pass\n", SETTABLE)
    main(["--root", str(repo)])
    # A changed getter is still explained while the setter changes compatibly.
    _edit(repo, "def size(self) -> int:", "def size(self) -> float:")
    _edit(repo, "value: int) -> None:", "value: int, *, check=True) -> None:")
    capsys.readouterr()
    assert main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert "breaks: return annotation changed from int to float (COMPAT007)" in out
    assert out.count("  breaks:") == 1


@pytest.mark.parametrize(
    "decorator, recorded",
    [
        ("torch.no_grad()", "no_grad"),
        ("torch.inference_mode()", "inference_mode"),
        ("contextlib.contextmanager", "contextmanager"),
        ("functools.lru_cache(maxsize=8)", "lru_cache"),
        ("abc.abstractmethod", "abstractmethod"),
    ],
)
def test_adding_a_recorded_decorator_breaks(repo, capsys, decorator, recorded):
    _edit(repo, "def score(", f"@{decorator}\ndef score(")
    assert main(["--root", str(repo)]) == 1
    assert f"decorators changed from none to [{recorded}] (COMPAT008)" in (
        capsys.readouterr().out
    )


def test_other_decorators_are_not_recorded(repo):
    _edit(repo, "def score(", "@_validate_args\n@functools.wraps(f)\ndef score(")
    assert main(["--root", str(repo)]) == 0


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


def test_break_is_accepted_once_its_entry_is_complete(repo, capsys):
    _edit(repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    before = _snapshot(repo)
    assert main(["--root", str(repo)]) == 1
    path = repo / "changes/+tmol.Thing.inherited.breaking.md"
    lines = path.read_text().splitlines()
    assert lines[0].startswith("<!-- tmol-api {") and lines[0].endswith("} -->")
    assert lines[1] == (
        "| TODO: an existing call | TODO: its replacement "
        "| `tmol.Thing.inherited`: annotation of n changed from int to float "
        "([COMPAT007](https://rosettacommons.github.io/tmol/latest/style_guide.html"
        "#compat007)) |"
    )
    entry = _entries(repo)["tmol.Thing.inherited"]
    assert entry["signature"] == "tmol.Thing.inherited"
    assert entry["cases"] == ["COMPAT007"]
    assert entry["before"] == ["tmol.Thing.inherited(self, n: int) -> int"]
    assert entry["after"] == ["tmol.Thing.inherited(self, n: float) -> int"]

    # Half-filled entries still block the break.
    path.write_text(
        path.read_text().replace(check_api_signatures.OLD_CALL, "`t.inherited(1)`")
    )
    capsys.readouterr()
    assert main(["--root", str(repo)]) == 1
    assert "needs the updated call" in capsys.readouterr().out
    assert _snapshot(repo) == before

    path.write_text(
        path.read_text().replace(check_api_signatures.NEW_CALL, "`t.inherited(1.0)`")
    )
    assert main(["--root", str(repo)]) == 1  # recorded once, like black
    assert "accepted breaking" in capsys.readouterr().out
    assert _snapshot(repo) == check_api_signatures.collect_signatures(repo)
    assert main(["--root", str(repo)]) == 0
    assert path.is_file()  # the entry stays until a release publishes it


def test_entry_for_a_signature_that_changes_again_needs_review(repo, capsys):
    _edit(repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    _accept_breaks(repo)
    _edit(repo, "def inherited(self, n: float)", "def inherited(self, n: str)")
    capsys.readouterr()
    assert main(["--root", str(repo)]) == 1
    assert "changed again since its migration entry" in capsys.readouterr().out
    entry = _entries(repo)["tmol.Thing.inherited"]
    # The first recorded signature and the calls are kept for review.
    assert entry["before"] == ["tmol.Thing.inherited(self, n: int) -> int"]
    assert entry["after"] == ["tmol.Thing.inherited(self, n: str) -> int"]
    assert entry["old_call"] == "`old(x)`"
    # The change is described from the first form, as the release notes need.
    assert "from int to str" in entry["change"]
    assert main(["--root", str(repo)]) == 1  # the refreshed entry is accepted
    assert main(["--root", str(repo)]) == 0


def test_compatible_edit_refreshes_the_entry(repo, capsys):
    _edit(repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    _accept_breaks(repo)
    _edit(
        repo,
        "def inherited(self, n: float)",
        "def inherited(self, n: float, *, debug=False)",
    )
    capsys.readouterr()
    assert main(["--root", str(repo)]) == 1  # the snapshot and entry to stage
    out = capsys.readouterr().out
    assert "refreshed the migration entry of tmol.Thing.inherited" in out
    assert "extended: tmol.Thing.inherited" in out
    entry = _entries(repo)["tmol.Thing.inherited"]
    assert entry["before"] == ["tmol.Thing.inherited(self, n: int) -> int"]
    assert entry["after"] == [
        "tmol.Thing.inherited(self, n: float, *, debug=False) -> int"
    ]
    assert (entry["old_call"], entry["new_call"]) == ("`old(x)`", "`new(x)`")
    assert "from int to float" in entry["change"]
    assert main(["--root", str(repo)]) == 0


@pytest.mark.parametrize(
    "restored",
    [
        "def inherited(self, n: int)",
        # compatible with what callers of the release use, so no break either
        "def inherited(self, n: int, *, debug=False)",
    ],
)
def test_restoring_a_signature_deletes_its_entry(repo, capsys, restored):
    _edit(repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    _accept_breaks(repo)
    _edit(repo, "def inherited(self, n: float)", restored)
    capsys.readouterr()
    assert main(["--root", str(repo)]) == 1  # the snapshot to stage
    out = capsys.readouterr().out
    assert "deleted the migration entry of restored tmol.Thing.inherited" in out
    assert "restored: tmol.Thing.inherited" in out
    assert _entries(repo) == {}
    assert _snapshot(repo) == check_api_signatures.collect_signatures(repo)
    assert main(["--root", str(repo)]) == 0


def test_restoring_a_removed_signature_deletes_its_entry(repo, capsys):
    method = "    def __call__(self, coords):\n        pass\n"
    source = (repo / "tmol/_impl.py").read_text()
    _edit(repo, method, "")
    _accept_breaks(repo)
    (repo / "tmol/_impl.py").write_text(source)
    assert main(["--root", str(repo)]) == 1
    assert _entries(repo) == {}
    assert main(["--root", str(repo)]) == 0


def test_readding_a_removed_signature_needs_review(repo, capsys):
    method = "    def __call__(self, coords):\n        pass\n"
    _edit(repo, method, "")
    _accept_breaks(repo)
    _edit(
        repo,
        "    @classmethod",
        "    def __call__(self, coords, extra):\n        pass\n    @classmethod",
    )
    capsys.readouterr()
    assert main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    # Shown as a break from the released signature, not as a new one.
    assert "added: tmol.Thing.__call__" not in out
    assert "changed: tmol.Thing.__call__\n" in out
    assert "  + tmol.Thing.__call__(self, coords, extra)" in out
    assert "breaks: new required parameter extra" in out
    assert "tmol.Thing.__call__ changed again since its migration entry" in out
    assert "refreshed" not in out
    assert "tmol.Thing.__call__(self, coords, extra)" not in _snapshot(repo)
    entry = _entries(repo)["tmol.Thing.__call__"]
    assert entry["before"] == ["tmol.Thing.__call__(self, coords)"]
    assert entry["after"] == ["tmol.Thing.__call__(self, coords, extra)"]
    assert entry["old_call"] == "`old(x)`"  # kept for review
    assert "new required parameter extra" in entry["change"]
    assert main(["--root", str(repo)]) == 1  # the reviewed entry is accepted
    assert "tmol.Thing.__call__(self, coords, extra)" in _snapshot(repo)
    assert main(["--root", str(repo)]) == 0


def test_entry_renamed_to_its_pull_request_is_still_found(repo, capsys):
    _edit(repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    _accept_breaks(repo)
    entry = repo / "changes/+tmol.Thing.inherited.breaking.md"
    renamed = repo / "changes/720.breaking.md"
    entry.rename(renamed)
    assert main(["--root", str(repo)]) == 0

    # The hook updates the renamed entry rather than writing a new one.
    _edit(
        repo,
        "def inherited(self, n: float)",
        "def inherited(self, n: float, *, debug=False)",
    )
    capsys.readouterr()
    assert main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert (
        "refreshed the migration entry of tmol.Thing.inherited: "
        "changes/720.breaking.md"
    ) in out
    assert sorted(p.name for p in (repo / "changes").iterdir()) == ["720.breaking.md"]
    assert "debug=False" in renamed.read_text()

    # Restoring the signature deletes it under its new name too.
    _edit(
        repo,
        "def inherited(self, n: float, *, debug=False)",
        "def inherited(self, n: int)",
    )
    main(["--root", str(repo)])
    assert not renamed.exists()


def test_hand_written_breaking_fragments_are_not_entries(repo):
    (repo / "changes").mkdir()
    (repo / "changes/721.breaking.md").write_text(
        "| `score(p)` | `score(p, strict=False)` | `score` raises on bad input |\n"
    )
    assert _entries(repo) == {}
    assert main(["--root", str(repo)]) == 0


def test_two_entries_for_one_signature_are_refused(repo, capsys):
    _edit(repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    main(["--root", str(repo)])
    entry = repo / "changes/+tmol.Thing.inherited.breaking.md"
    (repo / "changes/720.breaking.md").write_text(entry.read_text())
    capsys.readouterr()
    assert main(["--root", str(repo)]) == 1
    assert capsys.readouterr().out == (
        "changes/+tmol.Thing.inherited.breaking.md and changes/720.breaking.md "
        "are both migration entries for tmol.Thing.inherited; delete one\n"
    )


def test_pipes_in_a_change_are_escaped_for_the_table(repo):
    _edit(repo, "def inherited(self, n: int)", "def inherited(self, n: int | None)")
    assert main(["--root", str(repo)]) == 1
    entry = _entries(repo)["tmol.Thing.inherited"]
    assert "from int to int \\| None" in entry["change"]
    assert entry["old_call"] == check_api_signatures.OLD_CALL  # still one row


def test_unescaped_pipe_in_a_call_is_explained(repo, capsys):
    _edit(repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    main(["--root", str(repo)])
    path = repo / "changes/+tmol.Thing.inherited.breaking.md"
    text = path.read_text().replace(check_api_signatures.NEW_CALL, "`t.inherited(1.0)`")
    path.write_text(text.replace(check_api_signatures.OLD_CALL, "`t.inherited(a | b)`"))
    capsys.readouterr()
    assert main(["--root", str(repo)]) == 1
    out = capsys.readouterr().out
    assert (
        "tmol.Thing.inherited has 4 cells in its migration entry's row, not 3; "
        "write | inside a call as \\|"
    ) in out
    assert "`t.inherited(a | b)`" in path.read_text()  # left for the developer

    # Changing the signature again keeps the developer's row too.
    _edit(repo, "def inherited(self, n: float)", "def inherited(self, n: str)")
    main(["--root", str(repo)])
    assert "`t.inherited(a | b)`" in path.read_text()

    path.write_text(path.read_text().replace("a | b", "a \\| b"))
    _edit(repo, "def inherited(self, n: str)", "def inherited(self, n: float)")
    assert main(["--root", str(repo)]) == 1  # accepted and recorded
    assert main(["--root", str(repo)]) == 0


@pytest.mark.parametrize(
    "damage, problem",
    [
        (('"cases"', '"cases'), "is not valid JSON (line 1, column "),
        (("{", "[{", 1), None),
    ],
)
def test_damaged_entry_data_names_the_file(git_repo, capsys, damage, problem):
    base = _git(git_repo, "rev-parse", "HEAD")
    _edit(git_repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    main(["--root", str(git_repo)])
    path = git_repo / "changes/+tmol.Thing.inherited.breaking.md"
    text = path.read_text()
    path.write_text(text.replace(*damage))
    if problem is None:  # valid JSON, but not an object
        path.write_text(text.replace("{", "[{", 1).replace("} -->", "}] -->", 1))
        problem = "is not a JSON object"
    for args in ([], ["--base", base]):
        if args:  # as CI sees it: the snapshot and entry committed
            check_api_signatures.write_snapshot(
                git_repo, check_api_signatures.collect_signatures(git_repo)
            )
            _commit(git_repo, "a damaged entry")
        capsys.readouterr()
        assert main(["--root", str(git_repo), *args]) == 1
        out = capsys.readouterr().out
        assert out.startswith(
            f"changes/+tmol.Thing.inherited.breaking.md: its tmol-api comment {problem}"
        )
        assert "delete the file to have the hook write a new template" in out


def test_removed_signature_entry_has_no_after(repo):
    _edit(repo, "    def __call__(self, coords):\n        pass\n", "")
    assert main(["--root", str(repo)]) == 1
    entry = _entries(repo)["tmol.Thing.__call__"]
    assert entry["cases"] == ["COMPAT001"]
    assert entry["after"] == []


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture
def git_repo(repo):
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "base")
    return repo


def test_base_mode_requires_entries_for_committed_breaks(git_repo, capsys):
    base = _git(git_repo, "rev-parse", "HEAD")
    _edit(git_repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    # A snapshot regenerated by hand, bypassing the hook's entry check.
    check_api_signatures.write_snapshot(
        git_repo, check_api_signatures.collect_signatures(git_repo)
    )
    assert main(["--root", str(git_repo), "--base", base]) == 1
    out = capsys.readouterr().out
    assert "tmol.Thing.inherited has no migration entry" in out
    assert not (git_repo / "changes").exists()  # base mode writes nothing

    main(["--root", str(git_repo)])  # no break left in the working tree
    check_api_signatures._write_entry(
        git_repo / "changes/+tmol.Thing.inherited.breaking.md",
        "tmol.Thing.inherited",
        {
            "cases": ["COMPAT007"],
            "before": ["tmol.Thing.inherited(self, n: int) -> int"],
            "after": ["tmol.Thing.inherited(self, n: float) -> int"],
            "old_call": "`t.inherited(1)`",
            "new_call": "`t.inherited(1.0)`",
            "change": "`tmol.Thing.inherited`: `n` takes a float",
        },
    )
    assert main(["--root", str(git_repo), "--base", base]) == 0


def _commit(repo: Path, message: str) -> str:
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", message)
    return _git(repo, "rev-parse", "HEAD")


@pytest.mark.parametrize("on_base", [False, True])
def test_base_mode_accepts_an_entry_refreshed_by_a_compatible_edit(git_repo, on_base):
    base = _git(git_repo, "rev-parse", "HEAD")
    _edit(git_repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    _accept_breaks(git_repo)
    if on_base:
        base = _commit(git_repo, "break in an earlier pull request")
    _edit(
        git_repo,
        "def inherited(self, n: float)",
        "def inherited(self, n: float, *, debug=False)",
    )
    main(["--root", str(git_repo)])
    _commit(git_repo, "change twice")
    assert main(["--root", str(git_repo), "--base", base]) == 0


def test_base_mode_flags_entries_for_no_break(git_repo, capsys):
    base = _git(git_repo, "rev-parse", "HEAD")
    _edit(git_repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    _accept_breaks(git_repo)
    entry = (git_repo / "changes/+tmol.Thing.inherited.breaking.md").read_text()
    _edit(git_repo, "def inherited(self, n: float)", "def inherited(self, n: int)")
    main(["--root", str(git_repo)])
    # An entry restored by hand after the hook deleted it.
    (git_repo / "changes/+tmol.Thing.inherited.breaking.md").write_text(entry)
    _commit(git_repo, "revert, keeping the entry")
    capsys.readouterr()
    assert main(["--root", str(git_repo), "--base", base]) == 1
    out = capsys.readouterr().out
    assert "for no break since" in out
    assert "  tmol.Thing.inherited: changes/+tmol.Thing.inherited.breaking.md" in out

    # Entries already on base, and other fragments, are not this branch's.
    head = _git(git_repo, "rev-parse", "HEAD")
    (git_repo / "changes/+notes.feature.md").write_text("A feature.\n")
    _commit(git_repo, "a feature")
    assert main(["--root", str(git_repo), "--base", head]) == 0


def test_base_mode_flags_a_renamed_entry_for_no_break(git_repo, capsys):
    _edit(git_repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    _accept_breaks(git_repo)
    base = _commit(git_repo, "an earlier pull request's break")
    # Git would report this as a rename of the inherited entry.
    old = git_repo / "changes/+tmol.Thing.inherited.breaking.md"
    old.rename(git_repo / "changes/+tmol.Thing.size.breaking.md")
    _commit(git_repo, "an entry for no break")
    capsys.readouterr()
    assert main(["--root", str(git_repo), "--base", base]) == 1
    out = capsys.readouterr().out
    # An entry is named by its signature, whatever its file is called.
    assert "  tmol.Thing.inherited: changes/+tmol.Thing.size.breaking.md" in out


def test_base_mode_accepts_a_revert_of_a_break_on_base(git_repo):
    _edit(git_repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    _accept_breaks(git_repo)
    base = _commit(git_repo, "an earlier pull request's break")
    _edit(git_repo, "def inherited(self, n: float)", "def inherited(self, n: int)")
    main(["--root", str(git_repo)])
    assert not (git_repo / "changes/+tmol.Thing.inherited.breaking.md").exists()
    _commit(git_repo, "revert it")
    assert main(["--root", str(git_repo), "--base", base]) == 0


@pytest.mark.parametrize("suffix", ["", ".1"])
def test_base_mode_finds_renamed_entries(git_repo, capsys, suffix):
    base = _git(git_repo, "rev-parse", "HEAD")
    _edit(git_repo, "def inherited(self, n: int)", "def inherited(self, n: float)")
    _accept_breaks(git_repo)
    entry = git_repo / "changes/+tmol.Thing.inherited.breaking.md"
    named = f"changes/720.breaking{suffix}.md"
    entry.rename(git_repo / named)
    pull_request = _commit(git_repo, "a break, its entry named for the PR")
    assert main(["--root", str(git_repo), "--base", base]) == 0

    # A later pull request restores the signature and deletes the entry.
    _edit(git_repo, "def inherited(self, n: float)", "def inherited(self, n: int)")
    main(["--root", str(git_repo)])
    assert not (git_repo / named).exists()
    reverted = _commit(git_repo, "revert it")
    assert main(["--root", str(git_repo), "--base", pull_request]) == 0

    # An entry under any name is stale when its signature has no break.
    old_entry = _git(git_repo, "show", f"{pull_request}:{named}")
    stale = f"changes/722.breaking{suffix}.md"
    (git_repo / stale).write_text(old_entry + "\n")
    _commit(git_repo, "an entry for no break")
    capsys.readouterr()
    assert main(["--root", str(git_repo), "--base", reverted]) == 1
    assert f"  tmol.Thing.inherited: {stale}" in capsys.readouterr().out


def test_base_mode_without_a_snapshot_at_base_passes(git_repo):
    (git_repo / SNAPSHOT).unlink()
    _git(
        git_repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "drop"
    )
    base = _git(git_repo, "rev-parse", "HEAD")
    assert main(["--root", str(git_repo), "--update"]) == 0
    assert main(["--root", str(git_repo), "--base", base]) == 0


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
