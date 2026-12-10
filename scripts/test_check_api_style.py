"""Tests for scripts/check_api_style.py, run against a synthetic package."""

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
        def good(pose_stack: "PoseStack", param_db: "ParameterDatabase", *, device=None):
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
            def __init__(self, param_db, *, device=None):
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
    """(rule, owner, detail) triples, leaving out API001 unless asked for.

    Most fixtures are unannotated on purpose, to keep them short.
    """
    return sorted(
        (v.rule, v.owner, v.detail)
        for v in violations
        if v.rule != "API001" or "API001" in include
    )


def test_reports_each_rule_on_public_names_only(repo):
    found = _rules(check_api_style.collect_violations(repo))
    assert found == [
        ("API005", "Thing.set_move_mc_tor", "parameter 'poses' (PoseStack)"),
        ("API008", "Thing.set_move_mc_tor", "parameter 'rt'"),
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
        "def good(param_db, *, torch_device: 'torch.device | None' = None):\n    pass\n",
    )
    found = [
        f for f in _rules(check_api_style.collect_violations(repo)) if f[1] == "good"
    ]
    assert found == [("API008", "good", "parameter 'torch_device'")]


def test_banned_names_are_banned_as_name_parts(repo):
    _write(
        repo,
        "tmol/_impl.py",
        """
        def good(rt_to_bt, default_torch_device, steps, mmff, bts, fns_by_rt):
            pass
        """,
    )
    violations = [
        v
        for v in check_api_style.collect_violations(repo)
        if v.owner == "good" and v.rule == "API008"
    ]
    assert [(v.detail, v.hint) for v in violations] == [
        ("parameter 'bts'", "use 'block_types'"),
        ("parameter 'default_torch_device'", "use 'default_device'"),
        ("parameter 'fns_by_rt'", "use 'constraint_functions_by_residue_type'"),
        ("parameter 'rt_to_bt'", "use 'residue_type_to_block_type'"),
    ]


def test_container_annotations_are_not_typed_names(repo):
    _write(repo, "tmol/_impl.py", "def good(poses: 'list[PoseStack]'):\n    pass\n")
    found = [
        f for f in _rules(check_api_style.collect_violations(repo)) if f[1] == "good"
    ]
    assert found == []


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
    _edit_guide(repo, "| `bt` | `block_type` |\n", "")
    assert check_api_style.main(["--root", str(repo)]) == 2
    assert "Increase the version" in capsys.readouterr().err


def test_edits_outside_rule_sections_need_no_bump(repo):
    _edit_guide(repo, "## Open decisions\n", "## Open decisions\n\nA new note.\n")
    _write(
        repo,
        "tmol/_impl.py",
        "def good(param_db: 'ParameterDatabase', *, device: 'torch.device | None' = None) -> None:\n"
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
    _write(repo, "tmol/_impl.py", "def good(param_db, *, device=None):\n    pass\n")
    _write(repo, "tmol/sub/_thing.py", FLAGS.replace("class Task", "class Thing"))
    return repo


def test_provisional_rules_hidden_by_default(repo):
    found = check_api_style.collect_violations(_flag_repo(repo))
    assert not [v for v in found if v.rule in check_api_style.PROVISIONAL_RULES]


def test_reports_keyword_only_flags(repo):
    found = check_api_style.collect_violations(_flag_repo(repo), extended=True)
    assert _rules(v for v in found if v.rule == "API002") == [
        ("API002", "Thing", "parameter 'design' is positional"),
        ("API002", "Thing.build", "parameter 'verbose' is positional"),
        ("API002", "Thing.ramp", "parameter 'ramp' is positional"),
    ]


def test_boolean_value_is_positional(repo):
    _write(
        repo,
        "tmol/_impl.py",
        "class MoveMap:\n"
        "    def set_move(self, pose_selection: int, block_selection: int | None = None,"
        " value: bool = True) -> None:\n"
        "        pass\n",
    )
    found = check_api_style.collect_violations(repo, extended=True)
    assert not [v for v in found if v.rule in ("API002", "API003")]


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


def test_reports_negative_flags(repo):
    _write(repo, "tmol/_impl.py", "def good(param_db, *, device=None):\n    pass\n")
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
    def env(self, device, param_db):
        pass
    def optional_db(self, device, param_db=None):
        pass
    def mutate(self, pose_stack, block, value, score_function=None, *, param_db=None, seed=None):
        pass
    def operator_late(self, pose_stack, block, param_db=None, sfxn=None):
        pass
    def energies(self, pose_stack, blocks, score_type, score_function):
        pass
    def late_type(self, pose_stack, sfxn, task, score_type):
        pass
    def tensor(self, pose_stack, *, device, dtype=None, _cache=None, requires_grad=False):
        pass
    def good_tensor(self, pose_stack, *, seed=None, dtype=None, device=None, requires_grad=False, _cache=None):
        pass
    def flags(self, pose_stack, *, verbose=False, seed=None, strict: bool = True):
        pass
    def good_order(self, pose_stack, sfxn, seed=None, *, param_db=None, verbose=False, device=None, _cache=None):
        pass
    def required_flag(self, pose_stack, value: bool, sfxn):
        pass
    def restart(self, pose_stack, task, *, score_function=None):
        pass
    def optional_address(self, pose_stack, sfxn, *, blocks=None):
        pass
    def crossing(self, pose_stack, move_map=None, *, sfxn=None):
        pass
    def required_kw(self, pose_stack, *, task=None, sfxn, verbose=False):
        pass
    def environment(self, pose_stack, context, chem_db, seed=None, param_db=None, *, canonical_ordering=None, verbose=False):
        pass
    def environment_order(self, pose_stack, *, chem_db=None, context=None, ph=None):
        pass
    def positional_flag(self, pose_stack, seed=None, verbose=False):
        pass
    def set_flag(self, setting=False):
        pass
"""


def test_reports_argument_order(repo):
    _write(repo, "tmol/_impl.py", "def good(param_db, *, device=None):\n    pass\n")
    _write(repo, "tmol/sub/_thing.py", ORDER)
    found = check_api_style.collect_violations(repo, extended=True)
    assert _rules(v for v in found if v.rule == "API003") == [
        ("API003", "Thing", "operator 'fold_forest' after 'move_map'"),
        ("API003", "Thing", "primary input 'pose_stack' after 'score_function'"),
        ("API003", "Thing.build", "parameter 'seed' after tensor option 'device'"),
        ("API003", "Thing.build", "tensor option 'device' before the '*'"),
        ("API003", "Thing.create", "parameter 'n_poses' after tensor option 'device'"),
        ("API003", "Thing.create", "tensor option 'device' before the '*'"),
        ("API003", "Thing.crossing", "operator 'sfxn' after 'move_map'"),
        ("API003", "Thing.energies", "operator 'score_function' after 'score_type'"),
        ("API003", "Thing.env", "parameter 'param_db' after tensor option 'device'"),
        ("API003", "Thing.env", "tensor option 'device' before the '*'"),
        ("API003", "Thing.environment_order", "environment 'context' after 'chem_db'"),
        ("API003", "Thing.environment_order", "parameter 'ph' after 'chem_db'"),
        ("API003", "Thing.flags", "parameter 'seed' after boolean option 'verbose'"),
        ("API003", "Thing.inject", "tensor option 'device' before the '*'"),
        ("API003", "Thing.late", "parameter 'pose_stack' after tensor option 'device'"),
        ("API003", "Thing.late", "required parameter 'pose_stack' after 'param_db'"),
        ("API003", "Thing.late", "required parameter 'pose_stack' is keyword-only"),
        ("API003", "Thing.late_type", "score type 'score_type' after 'task'"),
        ("API003", "Thing.load", "parameter 'verbose' after private '_filter'"),
        ("API003", "Thing.load", "private parameter '_filter' before the '*'"),
        ("API003", "Thing.mutate", "parameter 'seed' after 'param_db'"),
        ("API003", "Thing.operator_late", "operator 'sfxn' after 'param_db'"),
        (
            "API003",
            "Thing.optional_db",
            "parameter 'param_db' after tensor option 'device'",
        ),
        ("API003", "Thing.optional_db", "tensor option 'device' before the '*'"),
        ("API003", "Thing.positional_flag", "boolean option 'verbose' before the '*'"),
        ("API003", "Thing.required_kw", "required parameter 'sfxn' is keyword-only"),
        ("API003", "Thing.tensor", "parameter 'requires_grad' after private '_cache'"),
        ("API003", "Thing.tensor", "tensor option 'dtype' after 'device'"),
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
    _write(repo, "tmol/_impl.py", "def good(param_db, *, device=None):\n    pass\n")
    _write(repo, "tmol/sub/_thing.py", ANNOTATIONS)
    found = check_api_style.collect_violations(repo)
    assert _rules((v for v in found if v.rule == "API001"), include=("API001",)) == [
        ("API001", "Thing", "parameter '_debug' has no type annotation"),
        ("API001", "Thing.make", "no return annotation"),
        ("API001", "Thing.run", "parameter 'pose_stack' has no type annotation"),
        ("API001", "good", "no return annotation"),
        ("API001", "good", "parameter 'device' has no type annotation"),
        ("API001", "good", "parameter 'param_db' has no type annotation"),
    ]


BUILTINS_AND_RETURNS = """
from typing import overload

class Thing:
    type: str
    def load(self, path, format=None, *, filter: bool = False):
        pass
    def build(self, pose_stack, *, return_context: bool = False):
        pass
    def ranked(self, pose_stack, *, return_mode="tuple"):
        pass
    @overload
    def run(self, pose_stack, *, return_context=False): ...
    @overload
    def run(self, pose_stack, *, return_context=True): ...
    def run(self, pose_stack, *, return_context=False):
        pass
"""


def test_extended_reports_builtin_names_and_return_flags(repo):
    _write(repo, "tmol/_impl.py", "def good(param_db, *, device=None):\n    pass\n")
    _write(repo, "tmol/sub/_thing.py", BUILTINS_AND_RETURNS)
    found = check_api_style.collect_violations(repo, extended=True)
    assert _rules(v for v in found if v.rule in ("API007", "API011")) == [
        ("API007", "Thing.load", "parameter 'filter' hides a built-in"),
        ("API007", "Thing.load", "parameter 'format' hides a built-in"),
        ("API011", "Thing.build", "parameter 'return_context' changes the return type"),
    ]


def test_module_level_overloads_exempt_return_flags(repo):
    _write(
        repo,
        "tmol/_impl.py",
        "from typing import overload\n"
        "@overload\n"
        "def good(pose_stack, *, return_context=False): ...\n"
        "def good(pose_stack, *, return_context=False):\n"
        "    pass\n",
    )
    found = check_api_style.collect_violations(repo, extended=True)
    assert not [v for v in found if v.rule == "API011"]


TENSOR_OPTIONS = """
class Thing:
    def build(self, structure, device=None, *, param_db=None):
        pass
    def cast(self, coords, dtype=None, requires_grad=False):
        pass
    def load(self, path, param_db=None, *, dtype=None, device=None):
        pass
    def required(self, path, *, dtype=torch.float32, device, requires_grad=True):
        pass
    def to(self, device, dtype=None):
        pass
    def only(self, device):
        pass
"""


def test_extended_reports_positional_tensor_options(repo):
    _write(repo, "tmol/_impl.py", "def good(param_db, *, device=None):\n    pass\n")
    _write(repo, "tmol/sub/_thing.py", TENSOR_OPTIONS)
    found = check_api_style.collect_violations(repo, extended=True)
    assert _rules(v for v in found if v.rule == "API004") == [
        ("API004", "Thing.build", "parameter 'device' is positional"),
        ("API004", "Thing.cast", "parameter 'dtype' is positional"),
        ("API004", "Thing.cast", "parameter 'requires_grad' is positional"),
        ("API004", "Thing.required", "parameter 'device' doesn't default to None"),
        ("API004", "Thing.required", "parameter 'dtype' doesn't default to None"),
        (
            "API004",
            "Thing.required",
            "parameter 'requires_grad' doesn't default to False",
        ),
    ]
    # A keyword-only device may follow defaulted parameters.
    assert not [v for v in found if v.owner == "Thing.load" and v.rule != "API001"]


def _api017(repo, source):
    _write(repo, "tmol/sub/_thing.py", source)
    check_api_style._CLASS_INDEX.clear()
    found = check_api_style.collect_violations(repo, extended=True)
    return _rules(v for v in found if v.rule == "API013")


def test_extended_reports_tensor_classes_without_to(repo):
    nested = """
class Inner:
    table: Tensor[torch.float32]

class Thing:
    name: str
    inner: "Optional[Inner]"
"""
    assert _api017(repo, nested) == [
        ("API013", "Thing", "holds tensors (field 'inner') but has no to(device)")
    ]
    created = """
class Thing:
    def __init__(self, n):
        self.mask = torch.zeros(n, dtype=torch.bool)
"""
    assert _api017(repo, created) == [
        ("API013", "Thing", "holds tensors (field 'mask') but has no to(device)")
    ]


def test_inherited_to_satisfies_api017(repo):
    inherited = """
class Base:
    def to(self, device):
        return self

class Thing(Base):
    coords: torch.Tensor

class Other(TensorGroup):
    coords: torch.Tensor
"""
    assert _api017(repo, inherited) == []
    assert _api017(repo, "class Thing:\n    names: list[str]\n") == []


@pytest.mark.parametrize(
    "annotation",
    [
        "typing.Optional[bool]",
        "typing.Union[bool, None]",
        "Union[None, bool]",
        '"typing.Optional[bool]"',
    ],
)
def test_qualified_boolean_annotations_are_checked(repo, annotation):
    _write(
        repo,
        "tmol/_impl.py",
        f"def good(value: int, no_cache: {annotation} = None) -> None: pass",
    )
    found = check_api_style.collect_violations(repo)
    assert {v.rule for v in found if v.owner == "good"} >= {"API002", "API006"}


def test_aliased_exports_and_augmented_all_are_checked(repo):
    _write(
        repo,
        "tmol/__init__.py",
        "\n".join(
            [
                "from tmol._impl import _implementation as good",
                "from tmol._impl import other as ff",
                '__all__ = ["good"]',
                '__all__ += ["ff"]',
            ]
        ),
    )
    _write(
        repo,
        "tmol/_impl.py",
        "def _implementation(value, verbose=False): pass\ndef other(value: int) -> None: pass\n",
    )
    found = check_api_style.collect_violations(repo)
    assert any(v.rule == "API002" and "verbose" in v.detail for v in found)
    assert any(v.rule == "API008" and "ff" in v.detail for v in found)


def test_inherited_public_methods_are_checked(repo):
    _write(
        repo,
        "tmol/_base.py",
        "class Base:\n    def run(self, value, no_cache=False): pass\n",
    )
    _write(
        repo,
        "tmol/sub/_thing.py",
        "from tmol._base import Base as Parent\nclass Thing(Parent): pass\n",
    )
    found = check_api_style.collect_violations(repo)
    assert any(v.rule == "API002" and v.path == "tmol/_base.py" for v in found)
    assert any(v.rule == "API006" and v.path == "tmol/_base.py" for v in found)


def test_instance_fields_and_call_signatures_are_checked(repo):
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
class Thing:
    def __init__(self):
        self.ff = None
        self.skip_cache: bool = False
    def __call__(self, value: int, verbose: bool = False) -> None: pass
""",
    )
    found = check_api_style.collect_violations(repo)
    assert any(v.rule == "API008" and v.detail == "field 'ff'" for v in found)
    assert any(v.rule == "API006" and v.detail == "field 'skip_cache'" for v in found)
    assert any(v.rule == "API002" and v.owner == "Thing.__call__" for v in found)


def test_overload_implementation_is_checked(repo):
    _write(
        repo,
        "tmol/_impl.py",
        """
@overload
def good(value: int, *, verbose: bool = False) -> None: ...
def good(value, verbose=False): pass
""",
    )
    found = check_api_style.collect_violations(repo)
    assert any(v.rule == "API002" and v.owner == "good" for v in found)
    assert any(
        v.rule == "API001" and v.detail == "parameter 'value' has no type annotation"
        for v in found
    )


def test_keyword_only_boundary_does_not_restart_the_order(repo):
    _write(
        repo,
        "tmol/_impl.py",
        "def good(task: object, /, *, pose_stack: object) -> None: pass",
    )
    assert sorted(
        v.detail
        for v in check_api_style.collect_violations(repo)
        if v.owner == "good" and v.rule == "API003"
    ) == [
        "primary input 'pose_stack' after 'task'",
        "required parameter 'pose_stack' is keyword-only",
    ]


@pytest.mark.parametrize(
    "annotation", ["typing.Optional['bool']", "typing.Union['bool', None]"]
)
def test_nested_forward_boolean_annotations_are_checked(repo, annotation):
    _write(
        repo,
        "tmol/_impl.py",
        f"def good(value: int, no_cache: {annotation} = None) -> None: pass",
    )
    found = check_api_style.collect_violations(repo)
    assert {v.rule for v in found if v.owner == "good"} >= {"API002", "API006"}


def test_type_names_handle_forward_references_and_all_containers(repo):
    _write(
        repo,
        "tmol/_impl.py",
        "def good(poses: set[PoseStack], other: Optional['PoseStack']) -> None: pass",
    )
    found = [
        v
        for v in check_api_style.collect_violations(repo)
        if v.rule == "API005" and v.owner == "good"
    ]
    assert len(found) == 1
    assert "'other'" in found[0].detail


def test_diamond_inheritance_checks_the_method_python_selects(repo):
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
class Base:
    def run(self, value: int, *, verbose: bool = False) -> None: pass
class Left(Base): pass
class Right(Base):
    def run(self, value: int, verbose: bool = False) -> None: pass
class Thing(Left, Right): pass
""",
    )
    found = check_api_style.collect_violations(repo)
    assert any(v.owner == "Right.run" and v.rule == "API002" for v in found)


def test_class_overloads_are_checked_even_when_implementation_complies(repo):
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
class Base:
    @overload
    def run(self, value: int, verbose: bool = False) -> None: ...
    def run(self, value: int, *, verbose: bool = False) -> None: pass
class Thing(Base): pass
""",
    )
    found = check_api_style.collect_violations(repo)
    assert any(v.owner == "Base.run" and v.rule == "API002" for v in found)


def test_property_accessors_are_all_checked(repo):
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
class Thing:
    @property
    def value(self): return 1
    @value.setter
    def value(self, value: int) -> None: pass
""",
    )
    found = check_api_style.collect_violations(repo)
    assert any(
        v.owner == "Thing.value"
        and v.rule == "API001"
        and v.detail == "no return annotation"
        for v in found
    )


def test_inherited_fields_and_destructured_assignments_are_checked(repo):
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
class Base:
    rt = None
    def __init__(self):
        self.ff, self.mm = None, None
        self.skip_cache: bool = False
class Thing(Base): pass
""",
    )
    found = check_api_style.collect_violations(repo)
    assert {v.detail for v in found if v.rule == "API008"} >= {
        "field 'rt'",
        "field 'ff'",
        "field 'mm'",
    }
    assert any(v.rule == "API006" and v.detail == "field 'skip_cache'" for v in found)


def test_unexported_nested_classes_do_not_define_public_fields(repo):
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
class Thing:
    def run(self) -> None:
        class Helper:
            def __init__(self):
                self.ff = None
""",
    )
    found = check_api_style.collect_violations(repo)
    assert not [v for v in found if v.rule == "API008" and v.detail == "field 'ff'"]


@pytest.mark.parametrize(
    "decorator", ["attr.s(auto_attribs=True)", "attrs.define", "dataclass"]
)
def test_generated_constructors_follow_signature_rules(repo, decorator):
    _write(
        repo,
        "tmol/sub/_thing.py",
        f"""
@{decorator}
class Thing:
    value: int
    verbose: bool = False
    device: torch.device = torch.device('cpu')
""",
    )
    found = check_api_style.collect_violations(repo)
    assert {v.rule for v in found if v.owner == "Thing"} >= {"API002", "API004"}
    assert [v.detail for v in found if v.owner == "Thing" and v.rule == "API003"] == [
        "boolean option 'verbose' before the '*'"
    ]


def test_generated_constructors_preserve_inherited_fields_and_factories(repo):
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
@attr.s(auto_attribs=True)
class Base:
    verbose: bool = attr.ib()
    @verbose.default
    def _verbose(self): return False
@attr.s(auto_attribs=True)
class Thing(Base):
    values: list[int] = attr.ib(factory=list)
""",
    )
    found = check_api_style.collect_violations(repo)
    assert any(v.owner == "Thing" and v.rule == "API002" for v in found)


@pytest.mark.parametrize("field", ["attr.ib", "attrs.field", "dataclasses.field"])
def test_generated_keyword_only_fields_and_non_init_fields(repo, field):
    decorator = "dataclass" if field == "dataclasses.field" else "attrs.define"
    _write(
        repo,
        "tmol/sub/_thing.py",
        f"""
@{decorator}
class Thing:
    class_option: ClassVar[bool] = False
    cache: bool = {field}(default=False, init=False)
    verbose: bool = {field}(default=False, kw_only=True)
    device: torch.device | None = {field}(default=None, kw_only=True)
""",
    )
    found = check_api_style.collect_violations(repo)
    assert not [v for v in found if v.owner == "Thing"]


@pytest.mark.parametrize("decorator", ["attrs.define", "dataclass"])
def test_generated_required_keyword_only_fields(repo, decorator):
    field = "dataclasses.field" if decorator == "dataclass" else "attrs.field"
    _write(
        repo,
        "tmol/sub/_thing.py",
        f"""
@{decorator}
class Thing:
    pose_stack: object
    task: object = {field}(kw_only=True)
""",
    )
    found = check_api_style.collect_violations(repo)
    assert [v.detail for v in found if v.owner == "Thing" and v.rule == "API003"] == [
        "required parameter 'task' is keyword-only"
    ]


def test_generated_constructor_parameters_keep_the_field_exemptions(repo):
    # Fields are exempt from API007, including through a constructor alias.
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
@attrs.define
class Thing:
    hash: str
    _value: int = attrs.field(alias='type')
""",
    )
    found = check_api_style.collect_violations(repo)
    assert not [v for v in found if v.owner == "Thing" and v.rule == "API007"]


def test_explicit_constructor_takes_precedence_over_field_defaults(repo):
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
@attrs.define
class Thing:
    verbose: bool = False
    def __init__(self, *, verbose: bool = False) -> None:
        self.verbose = verbose
""",
    )
    found = check_api_style.collect_violations(repo)
    assert not [v for v in found if v.owner == "Thing"]


def test_generated_constructor_import_aliases_and_inherited_kw_only(repo):
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
from attrs import define as record, field as option
@record
class Base:
    verbose: bool = False
@record(kw_only=True)
class Thing(Base):
    device: torch.device | None = option(default=None)
""",
    )
    found = check_api_style.collect_violations(repo)
    assert not [v for v in found if v.owner == "Thing"]


def test_dataclass_keyword_only_marker_is_not_a_parameter(repo):
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
from dataclasses import dataclass as record, KW_ONLY as keyword_only
@record
class Thing:
    value: int
    _: keyword_only
    verbose: bool = False
""",
    )
    found = check_api_style.collect_violations(repo)
    assert not [v for v in found if v.owner == "Thing"]


def test_undecorated_class_inherits_a_generated_constructor(repo):
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
@attrs.define
class Base:
    verbose: bool = False
class Thing(Base): pass
""",
    )
    found = check_api_style.collect_violations(repo)
    assert any(v.owner == "Thing" and v.rule == "API002" for v in found)


def test_legacy_baseline_cannot_suppress_violations(repo, capsys):
    found = check_api_style.collect_violations(repo)
    _write(repo, "scripts/api_style_baseline.txt", "\n".join(v.key for v in found))
    assert check_api_style.main(["--root", str(repo)]) == 1
    assert "API001" in capsys.readouterr().out
    assert check_api_style.main(["--root", str(repo), "--all"]) == 1


def test_checked_annotations_have_no_legacy_exceptions():
    root = check_api_style.REPO_ROOT
    assert not (root / "scripts/api_style_baseline.txt").exists()
    assert check_api_style.collect_violations(root) == []


@pytest.mark.parametrize("flag", ["--baseline", "--update-baseline", "--baseline-ref"])
def test_removed_suppression_options_are_rejected(repo, flag):
    with pytest.raises(SystemExit) as error:
        check_api_style.main(["--root", str(repo), flag])
    assert error.value.code == 2


def test_extended_rules_remain_informational(repo, capsys):
    _write(repo, "tmol/sub/_thing.py", "class Thing: pass")
    _write(
        repo, "tmol/_impl.py", "def good(*, return_context: bool = False) -> None: pass"
    )
    assert check_api_style.main(["--root", str(repo), "--extended"]) == 0
    assert "Provisional rules (1; informational" in capsys.readouterr().out


@pytest.mark.parametrize(
    "decorator", ["attr.s(auto_attribs=True)", "attrs.define", "dataclass"]
)
def test_generated_optional_fields_are_keyword_only(repo, decorator):
    field = "dataclasses.field" if decorator == "dataclass" else "attr.ib"
    _write(
        repo,
        "tmol/sub/_thing.py",
        f"""
@{decorator}
class Thing:
    name: str
    limit: int = 4
    cache: dict = {field}(default=None, init=False)
    scale: float = {field}(default=1.0, kw_only=True)
""",
    )
    found = check_api_style.collect_violations(repo)
    assert [v.detail for v in found if v.owner == "Thing" and v.rule == "API009"] == [
        "optional field 'limit' is positional"
    ]


def test_generated_optional_fields_include_decorator_defaults(repo):
    _write(
        repo,
        "tmol/sub/_thing.py",
        """
@attr.s(auto_attribs=True)
class Thing:
    names: set = attr.ib()
    @names.default
    def _names(self): return set()
""",
    )
    found = check_api_style.collect_violations(repo)
    assert [v.detail for v in found if v.owner == "Thing" and v.rule == "API009"] == [
        "optional field 'names' is positional"
    ]


@pytest.mark.parametrize(
    "source, rule",
    [
        (
            "from collections import defaultdict as buckets\nx = buckets(list)",
            "CODE001",
        ),
        ("import collections as c\nx = c.defaultdict(list)", "CODE001"),
        ("from typing import DefaultDict as Buckets\nx = Buckets(list)", "CODE001"),
        ("import typing as t\nx = t.DefaultDict(list)", "CODE001"),
        ("value = settings.get('charge', 0)", "CODE002"),
        ("lookup = settings.get\nvalue = lookup('charge', 0)", "CODE002"),
        (
            "lookup: object = settings.get\nother = lookup\nvalue = other('charge', 0)",
            "CODE002",
        ),
        ("value = dict.get(settings, 'charge', 0)", "CODE002"),
        ("lookup = dict.get\nvalue = lookup(settings, 'charge', 0)", "CODE002"),
        ("value = settings.get(*args)", "CODE002"),
        ("value = settings.get('charge', **options)", "CODE002"),
        ("value = settings.get('charge') or 1", "CODE002"),
        ("value = dict.get(settings, 'charge') or 1", "CODE002"),
        ("lookup = settings.get\nvalue = lookup('charge') or 1", "CODE002"),
        ("if (settings.get('charge') or 1) == 1: pass", "CODE002"),
        ("value = (settings.get('charge') or 1) and enabled", "CODE002"),
        ("class Implicit(dict):\n def __missing__(self, key): return 0", "CODE001"),
    ],
)
@pytest.mark.parametrize(
    "path", ["tmol/_private.py", "tmol/tests/test_local.py", "scripts/helper.py"]
)
def test_dictionary_rules_cover_private_code_tests_and_tools(repo, source, rule, path):
    _write(repo, path, source)
    found = check_api_style.collect_violations(repo)
    assert any(v.path == path and v.rule == rule for v in found)


def test_dictionary_rules_check_notebook_python_after_magics(repo):
    import json

    _write(
        repo,
        "docs/example.ipynb",
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": [
                            "%matplotlib inline\n",
                            "value = record.get('charge', 0)\n",
                        ],
                    }
                ]
            }
        ),
    )
    found = check_api_style.collect_violations(repo)
    assert any(
        v.path == "docs/example.ipynb#cell-1" and v.rule == "CODE002" for v in found
    )


def test_dictionary_rules_allow_explicit_absence_and_ignore_vendored_code(repo):
    _write(
        repo,
        "tmol/extern/vendor.py",
        "from collections import defaultdict\nx = data.get('x', 1)",
    )
    _write(
        repo,
        "tmol/_private.py",
        """
required = record['charge']
optional = record['labels'] if 'labels' in record else ()
maybe = record.get('optional')
other = dict.get(record, 'optional')
groups.setdefault(name, []).append(atom)
if record.get('flag') or ready: pass
while record.get('flag') or ready: break
assert record.get('flag') or ready
enabled = True if record.get('flag') or ready else False
enabled = not (record.get('flag') or ready)
enabled = bool(record.get('flag') or ready)
enabled = [x for x in values if record.get('flag') or ready]
if (record.get('flag') or ready) and available: pass
""",
    )
    found = check_api_style.collect_violations(repo)
    assert not any(v.rule.startswith("CODE") for v in found)


def test_dictionary_violations_report_each_line(repo):
    _write(repo, "tmol/_private.py", "x = data.get('x', 0)\ny = data.get('y', 0)")
    found = check_api_style.collect_violations(repo)
    assert [
        v.line for v in found if v.path == "tmol/_private.py" and v.rule == "CODE002"
    ] == [1, 2]
