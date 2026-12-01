"""Tests for scripts/check_api_style.py, run against a synthetic package."""

import ast
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_api_style  # noqa: E402


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text))


@pytest.fixture
def repo(tmp_path):
    """A fake tmol tree exporting one function, a lazily mapped class, and a private helper."""
    guide = check_api_style.REPO_ROOT / check_api_style.STYLE_GUIDE
    _write(tmp_path, check_api_style.STYLE_GUIDE.as_posix(), guide.read_text())
    _write(
        tmp_path,
        "tmol/__init__.py",
        """
        __all__ = ["good", "Thing"]
        from tmol._impl import good
        _LAZY = {"Thing": "tmol.sub._thing"}
        """,
    )
    _write(
        tmp_path,
        "tmol/_impl.py",
        """
        def good(pose_stack: "PoseStack", param_db: "ParameterDatabase", device):
            pass

        def _private(st, mc):  # private: never checked
            pass
        """,
    )
    _write(tmp_path, "tmol/sub/__init__.py", "")
    _write(
        tmp_path,
        "tmol/sub/_thing.py",
        """
        class Thing:
            ph: float
            def __init__(self, device, param_db):
                pass
            def set_move_mc_tor(self, rt, poses: "PoseStack | None"):
                pass
            def to(self, device):
                pass
        """,
    )
    _write(tmp_path, "tmol/tests/__init__.py", '__all__ = ["bad"]\ndef bad(x): pass\n')
    return tmp_path


def _rules(violations, include=()):
    """(rule, owner, detail) triples, leaving out API011 unless asked for.

    Most fixtures are unannotated on purpose, to keep them short.
    """
    return sorted(
        (v.rule, v.owner, v.detail)
        for v in violations
        if v.rule != "API011" or "API011" in include
    )


def test_reports_each_rule_on_public_names_only(repo):
    found = _rules(check_api_style.collect_violations(repo))
    assert found == [
        ("API001", "Thing.set_move_mc_tor", "parameter 'rt'"),
        ("API002", "Thing.set_move_mc_tor", "name 'set_move_mc_tor'"),
        ("API003", "Thing", "device before param_db"),
        ("API004", "Thing.set_move_mc_tor", "parameter 'poses' (PoseStack)"),
    ]


def test_allowed_short_names_and_suffixes(repo):
    _write(
        repo,
        "tmol/_impl.py",
        """
        def good(orig_pose_stack: "PoseStack", anneal_device: "torch.device", ph=7.4):
            pass
        """,
    )
    found = _rules(check_api_style.collect_violations(repo))
    assert not [f for f in found if f[1] == "good"]


def test_torch_device_reported_once_as_banned_name(repo):
    _write(
        repo,
        "tmol/_impl.py",
        "def good(param_db, torch_device: 'torch.device'):\n    pass\n",
    )
    found = [
        f for f in _rules(check_api_style.collect_violations(repo)) if f[1] == "good"
    ]
    assert found == [("API002", "good", "parameter 'torch_device'")]


def test_container_annotations_are_not_typed_names(repo):
    _write(repo, "tmol/_impl.py", "def good(poses: 'list[PoseStack]'):\n    pass\n")
    found = [
        f for f in _rules(check_api_style.collect_violations(repo)) if f[1] == "good"
    ]
    assert found == []


def test_baseline_suppresses_known_and_fails_on_new(repo, capsys):
    baseline = repo / "baseline.txt"
    args = ["--root", str(repo), "--baseline", str(baseline)]
    assert check_api_style.main(args) == 1
    assert check_api_style.main(args + ["--update-baseline"]) == 0
    assert check_api_style.main(args) == 0

    _write(repo, "tmol/_impl.py", "def good(fn):\n    pass\n")
    capsys.readouterr()
    assert check_api_style.main(args) == 1
    out = capsys.readouterr().out
    assert (
        "tmol/_impl.py:1: API001 good: parameter 'fn'; use 'constraint_function'" in out
    )


def test_fixed_baseline_entries_are_reported_but_pass(repo, capsys):
    baseline = repo / "baseline.txt"
    args = ["--root", str(repo), "--baseline", str(baseline)]
    check_api_style.main(args + ["--update-baseline"])
    _write(
        repo,
        "tmol/sub/_thing.py",
        "class Thing:\n    def __init__(self, param_db, device):\n        pass\n",
    )
    assert check_api_style.main(args) == 0
    assert "fixed; run with --update-baseline" in capsys.readouterr().err


def _edit_guide(repo, old, new):
    path = repo / check_api_style.STYLE_GUIDE
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def test_guide_version_bump_requires_checker_update(repo, capsys):
    _edit_guide(
        repo,
        f"Version: {check_api_style.STYLE_GUIDE_VERSION}",
        f"Version: {check_api_style.STYLE_GUIDE_VERSION + 1}",
    )
    assert check_api_style.main(["--root", str(repo)]) == 2
    err = capsys.readouterr().err
    assert "out of date with style guide" in err
    assert "Update scripts/check_api_style.py" in err


def test_rule_change_without_version_bump_is_an_error(repo, capsys):
    _edit_guide(repo, "| `bt` | `block_type` | whole name |\n", "")
    assert check_api_style.main(["--root", str(repo)]) == 2
    assert "Increase the version" in capsys.readouterr().err


def test_edits_outside_rule_sections_need_no_bump(repo):
    _edit_guide(repo, "## Open decisions\n", "## Open decisions\n\nA new note.\n")
    _write(
        repo,
        "tmol/_impl.py",
        "def good(param_db: 'ParameterDatabase', device: 'torch.device') -> None:\n"
        "    pass\n",
    )
    _write(repo, "tmol/sub/_thing.py", "class Thing:\n    pass\n")
    assert check_api_style.main(["--root", str(repo)]) == 0


def test_edits_inside_reasoning_blocks_need_no_bump(repo):
    _edit_guide(
        repo,
        "<summary>Reasoning</summary>\n\n",
        "<summary>Reasoning</summary>\n\nMore. ",
    )
    check_api_style.check_guide(repo)  # raises GuideMismatch on a mismatch


def test_missing_guide_is_an_error(repo, capsys):
    (repo / check_api_style.STYLE_GUIDE).unlink()
    assert check_api_style.main(["--root", str(repo)]) == 2
    assert "not found" in capsys.readouterr().err


def test_guide_fingerprint_matches_checker(capsys):
    assert check_api_style.main(["--guide-fingerprint"]) == 0
    out = capsys.readouterr().out
    assert f"STYLE_GUIDE_VERSION = {check_api_style.STYLE_GUIDE_VERSION}" in out
    assert check_api_style.STYLE_GUIDE_FINGERPRINT in out


FLAGS = """
class Task:
    def __init__(self, design=False):
        pass
    def or_bump_check(self, setting: bool = True):
        pass
    def build(self, pose_stack, verbose: bool = False, *, seed=None):
        pass
    def run(self, pose_stack, *, verbose: bool = False):
        pass
    def ramp(self, pose_stack, ramp: "Optional[bool]" = None, _debug=False):
        pass
"""


def _flag_repo(repo):
    _write(repo, "tmol/_impl.py", "def good(param_db, device):\n    pass\n")
    _write(repo, "tmol/sub/_thing.py", FLAGS.replace("class Task", "class Thing"))
    return repo


def test_provisional_rules_hidden_by_default(repo):
    found = check_api_style.collect_violations(_flag_repo(repo))
    assert not [v for v in found if v.rule in check_api_style.PROVISIONAL_RULES]


def test_extended_reports_keyword_only_flags(repo):
    found = check_api_style.collect_violations(_flag_repo(repo), extended=True)
    assert _rules(v for v in found if v.rule == "API005") == [
        ("API005", "Thing", "parameter 'design' is positional"),
        ("API005", "Thing.build", "parameter 'verbose' is positional"),
        ("API005", "Thing.ramp", "parameter 'ramp' is positional"),
    ]


def test_extended_never_fails_or_extends_baseline(repo, capsys):
    _flag_repo(repo)
    baseline = repo / "baseline.txt"
    args = ["--root", str(repo), "--baseline", str(baseline)]
    check_api_style.main(args + ["--update-baseline"])  # accept the API011 gaps
    capsys.readouterr()
    assert check_api_style.main(args + ["--extended"]) == 0
    assert "Provisional rules (3; informational" in capsys.readouterr().out
    check_api_style.main(args + ["--extended", "--update-baseline"])
    assert "API005" not in baseline.read_text()


NEGATIVE = """
class Thing:
    skip_protonation: bool
    non_ideal: bool
    no_count: int
    def build(self, pose_stack, *, no_optH: bool = False, optimize: bool = True):
        pass
    def load(self, disable_cache=False, non_polar=False, dont_check: "Optional[bool]" = None):
        pass
    def size(self, no_atoms: int = 0):
        pass
"""


def test_extended_reports_negative_flags(repo):
    _write(repo, "tmol/_impl.py", "def good(param_db, device):\n    pass\n")
    _write(repo, "tmol/sub/_thing.py", NEGATIVE)
    found = check_api_style.collect_violations(repo, extended=True)
    assert _rules(v for v in found if v.rule == "API006") == [
        ("API006", "Thing", "field 'skip_protonation'"),
        ("API006", "Thing.build", "parameter 'no_optH'"),
        ("API006", "Thing.load", "parameter 'disable_cache'"),
        ("API006", "Thing.load", "parameter 'dont_check'"),
    ]


def test_provisional_section_change_needs_version_bump(repo, capsys):
    _edit_guide(repo, "Not yet decided:", "Still not decided:")
    assert check_api_style.main(["--root", str(repo)]) == 2
    assert "Increase the version" in capsys.readouterr().err


def test_repository_has_no_new_violations():
    assert check_api_style.main([]) == 0


DEVICES = """
import attr

class Thing:
    device: "torch.device" = "cpu"
    torch_device: "torch.device" = attr.ib()
    other_device: "torch.device" = "cpu"
    def __init__(self, n, device=None):
        pass
    def build(self, pose_stack, param_db=None, *, device):
        pass
    def score(self, device, param_db=None, anneal_device=None):
        pass
    def load(self, torch_device: "torch.device" = None):
        pass
"""


def test_extended_reports_optional_or_late_device(repo):
    _write(repo, "tmol/_impl.py", "def good(param_db, device):\n    pass\n")
    _write(repo, "tmol/sub/_thing.py", DEVICES)
    found = check_api_style.collect_violations(repo, extended=True)
    assert _rules(v for v in found if v.rule == "API007") == [
        ("API007", "Thing", "field 'device' has a default"),
        ("API007", "Thing", "parameter 'device' has a default"),
        (
            "API007",
            "Thing.build",
            "parameter 'device' follows defaulted parameter 'param_db'",
        ),
        ("API007", "Thing.load", "parameter 'torch_device' has a default"),
    ]


def test_field_defaults_recognise_attrs_and_dataclass_forms():
    def has_default(src):
        return check_api_style._field_has_default(ast.parse(src).body[0].value)

    assert has_default("x: int = 3")
    assert has_default("x: int = attr.ib(default=3)")
    assert has_default("x: int = dataclasses.field(default_factory=list)")
    assert not has_default("x: int = attr.ib()")
    assert not has_default("x: int = attrs.field(converter=int)")
    assert not has_default("x: int")


ORDER = """
class Thing:
    def __init__(self, score_function, pose_stack, move_map=None, fold_forest=None):
        pass
    def create(self, device, n_poses):
        pass
    def inject(self, param_db, path, device):
        pass
    def build(self, pose_stack, param_db, device, *, seed=None):
        pass
    def load(self, atom_array, _filter=False, verbose=False):
        pass
    def late(self, path, param_db=None, *, device, pose_stack):
        pass
"""


def test_extended_reports_argument_order(repo):
    _write(repo, "tmol/_impl.py", "def good(param_db, device):\n    pass\n")
    _write(repo, "tmol/sub/_thing.py", ORDER)
    found = check_api_style.collect_violations(repo, extended=True)
    assert _rules(v for v in found if v.rule == "API010") == [
        ("API010", "Thing", "operator 'fold_forest' after 'move_map'"),
        ("API010", "Thing", "primary input 'pose_stack' after 'score_function'"),
        ("API010", "Thing.create", "required parameter 'n_poses' after 'device'"),
        ("API010", "Thing.late", "required parameter 'pose_stack' after 'param_db'"),
        ("API010", "Thing.load", "parameter 'verbose' after private '_filter'"),
    ]


ANNOTATIONS = """
class Thing:
    def __init__(self, n: int, *args, _debug=False, **kwargs):
        pass
    def build(self, pose_stack: "PoseStack") -> "PoseStack":
        pass
    def run(self, pose_stack) -> None:
        pass
    @classmethod
    def make(cls, n: int):
        pass
"""


def test_reports_missing_annotations(repo):
    _write(repo, "tmol/_impl.py", "def good(param_db, device):\n    pass\n")
    _write(repo, "tmol/sub/_thing.py", ANNOTATIONS)
    found = check_api_style.collect_violations(repo)
    assert _rules((v for v in found if v.rule == "API011"), include=("API011",)) == [
        ("API011", "Thing", "parameter '_debug' has no type annotation"),
        ("API011", "Thing", "parameter 'args' has no type annotation"),
        ("API011", "Thing.make", "no return annotation"),
        ("API011", "Thing.run", "parameter 'pose_stack' has no type annotation"),
        ("API011", "good", "no return annotation"),
        ("API011", "good", "parameter 'device' has no type annotation"),
        ("API011", "good", "parameter 'param_db' has no type annotation"),
    ]
