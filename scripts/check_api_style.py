#!/usr/bin/env python3
"""Check TMol's public API against the API rules in docs/style_guide.md.

The public API is every name listed in an ``__all__`` of a ``tmol`` package,
followed to the module that defines it. For each public function, class,
public method and public class field, the checker applies the rules below.
It reads source with ``ast`` only, so it needs neither a build nor an import
of TMol, and runs in well under a second.

Rules (IDs match docs/style_guide.md):

  API001  Public parameters, except ``self``, ``cls``, ``*args`` and
          ``**kwargs``, and return values, except ``__init__``'s, are
          annotated.
  API002  Boolean parameters with a default are keyword-only, except a
          method's sole parameter and ``_``-prefixed parameters.
  API003  Arguments follow the standard group order (ORDER_GROUPS), required
          parameters and operators precede ``param_db``, private parameters
          come next to last, and ``dtype``, ``device``, ``requires_grad`` come last in
          that order.
  API004  ``device``, ``dtype`` and ``requires_grad`` are keyword-only and
          default to ``None``, ``None`` and ``False``, except in ``to``
          methods and as a function's only parameter.
  API005  A parameter's name matches its annotated type: ``ParameterDatabase``
          is ``param_db``; ``torch.device`` is ``device`` or ends in
          ``_device``; ``PoseStack`` is ``pose_stack`` or ends in
          ``_pose_stack``.
  API006  Boolean parameters and fields have positive names: none starts
          with a prefix in NEGATIVE_PREFIXES.
  API007  Public parameters don't hide built-in names.
  API008  Public names are not one of the banned names in BANNED_NAMES.

Provisional rules (reported only with --extended; never fail, never baselined):

  API011  Boolean ``return_*`` parameters don't change the return type,
          unless the function declares ``@overload`` signatures.
  API013  Public classes that hold tensors, directly or through another
          tmol class, define or inherit ``to(device)``.

Violations that predate a rule live in scripts/api_style_baseline.txt so the
check fails only on new ones. Fix a baselined violation, then run with
``--update-baseline`` to drop it from the file.

Usage:
  python scripts/check_api_style.py                    # pre-commit mode
  python scripts/check_api_style.py --all              # ignore the baseline
  python scripts/check_api_style.py --extended         # also report provisional rules
  python scripts/check_api_style.py --update-baseline  # rewrite the baseline
  python scripts/check_api_style.py --guide-fingerprint  # values for a new guide version

Before checking anything, the script confirms it implements the current
docs/style_guide.md: the guide's "Version: N" must equal STYLE_GUIDE_VERSION,
and its API rules and Provisional rules sections must hash to
STYLE_GUIDE_FINGERPRINT. Otherwise it exits
with status 2 and asks for the script to be updated.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import hashlib
import re
import subprocess
import sys
from dataclasses import dataclass
from functools import cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE = REPO_ROOT / "scripts" / "api_style_baseline.txt"
EXCLUDED_DIRS = {"tests", "extern"}

# The docs/style_guide.md version this checker implements, and the fingerprint
# of that guide's API rules and Provisional rules sections (see "Versioning" in
# the guide). After
# changing the rules, update both; --guide-fingerprint prints the new values.
STYLE_GUIDE = Path("docs") / "style_guide.md"
STYLE_GUIDE_VERSION = 13
STYLE_GUIDE_FINGERPRINT = (
    "fbabaa53d4e99fb4d9347a95a1c5f946ea8dcdea63469683fdf89a611cb1315a"
)

# Sections of the guide whose text the fingerprint covers.
GUIDE_RULE_SECTIONS = ("API rules", "Provisional rules")

# Rules from the guide's Provisional rules section: reported only with --extended.
PROVISIONAL_RULES = {
    "API011",
    "API013",
}

# Names of "the" device. *_device names such as anneal_device are not included.
DEVICE_NAMES = {"device", "torch_device"}

# API003: argument-order ranks for the names whose role is unambiguous: the
# primary input, then the operators (sub-group 4a) in pipeline order, with
# score_type right after the score function it addresses. Lower ranks come
# first. Other addressing, values and options are ordered in review.
ORDER_GROUPS = {
    "pose_stack": (1, "primary input"),
    "biotite_structure": (1, "primary input"),
    "atom_array": (1, "primary input"),
    "score_function": (2, "operator"),
    "sfxn": (2, "operator"),
    "score_type": (3, "score type"),  # addresses the score function
    "task": (4, "operator"),
    "fold_forest": (5, "operator"),
    "move_map": (6, "operator"),
}
# API004: tensor-creation options that are keyword-only, as in torch factories.
TENSOR_OPTION_NAMES = DEVICE_NAMES | {"dtype", "requires_grad"}

# API003: tensor options come last, in torch's order.
TENSOR_OPTION_RANK = {"dtype": 0, "device": 1, "torch_device": 1, "requires_grad": 2}

# API007: built-in names that a public parameter must not hide.
BUILTIN_NAMES = {n for n in dir(builtins) if not n.startswith("_")}

# API013: annotations that hold tensors, assignments that create them, and
# base classes that already provide to().
TENSOR_ANNOTATION = re.compile(r"\b(Tensor|TensorGroup)\b")
TENSOR_FACTORY = re.compile(
    r"^torch\.(zeros|ones|full|empty|tensor|as_tensor|arange|from_numpy)\b"
)
BASES_WITH_TO = {"TensorGroup", "Module"}

# API006: leading name parts that make a flag negative. "non" is deliberately
# absent: non_ideal and noncanonical name properties, not disabled behaviour.
NEGATIVE_PREFIXES = {"no", "not", "disable", "dont", "without", "skip"}

# API008: banned whole names, mapped to the replacement.
BANNED_NAMES = {
    "torch_device": "device",
    "co": "canonical_ordering",
    "ff": "fold_forest",
    "mm": "move_map",
    "fn": "constraint_function",
    "st": "score_type",
    "rt": "residue_type",
    "bt": "block_type",
    "ps": "pose_stack",
}

# API005: annotated type -> (exact name, allowed suffix or None, banned names).
TYPED_NAMES = {
    "ParameterDatabase": ("param_db", None, set()),
    "device": ("device", "_device", {"torch_device"}),
    "PoseStack": ("pose_stack", "_pose_stack", set()),
}


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str  # repo-relative source file
    line: int
    owner: str  # "func", "Class.method" or "Class"
    detail: str  # what is wrong, e.g. "parameter 'rt'"
    hint: str

    @property
    def key(self) -> str:
        """Line-number-free identity used by the baseline file."""
        return f"{self.rule} {self.path}::{self.owner} {self.detail}"

    def format(self) -> str:
        return f"{self.path}:{self.line}: {self.rule} {self.owner}: {self.detail}; {self.hint}"


# --------------------------------------------------------------------------
# Locating the public API
# --------------------------------------------------------------------------


@cache
def _parse_source(path: Path):
    return ast.parse(path.read_text(), filename=str(path))


def _module_file(root: Path, module: str) -> Path | None:
    base = root.joinpath(*module.split("."))
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return None


def _resolve_relative(package: str, level: int, module: str | None) -> str:
    parts = package.split(".")
    if level > 1:
        parts = parts[: len(parts) - (level - 1)]
    return ".".join(parts + ([module] if module else []))


def _string_list(node: ast.AST) -> list[str] | None:
    if isinstance(node, (ast.List, ast.Tuple)) and all(
        isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts
    ):
        return [e.value for e in node.elts]
    return None


def _package_exports(init_file: Path, package: str) -> dict[str, tuple[str, str]]:
    """Map each name in the package's ``__all__`` to the module that provides it."""
    tree = _parse_source(init_file)
    exported: list[str] = []
    source: dict[str, tuple[str, str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            exported = _string_list(node.value) or []
        elif (
            isinstance(node, ast.AugAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
            and isinstance(node.op, ast.Add)
        ):
            exported += _string_list(node.value) or []
        elif isinstance(node, ast.ImportFrom):
            module = (
                _resolve_relative(package, node.level, node.module)
                if node.level
                else node.module
            )
            for alias in node.names:
                source[alias.asname or alias.name] = (module, alias.name)
        elif isinstance(node, ast.Dict):
            # lazy maps: {"Name": "tmol.module"}
            for k, v in zip(node.keys, node.values):
                if (
                    isinstance(k, ast.Constant)
                    and isinstance(v, ast.Constant)
                    and isinstance(k.value, str)
                    and isinstance(v.value, str)
                    and v.value.startswith("tmol")
                ):
                    source[k.value] = (v.value, k.value)
        elif isinstance(node, ast.Tuple) and len(node.elts) == 2:
            # lazy maps: ("tmol.module", ("Name", ...))
            first, names = node.elts
            listed = _string_list(names)
            if (
                isinstance(first, ast.Constant)
                and isinstance(first.value, str)
                and first.value.startswith("tmol")
                and listed
            ):
                for name in listed:
                    source[name] = (first.value, name)
    return {name: source.get(name, (package, name)) for name in exported}


def _find_definition(root: Path, module: str, name: str, depth: int = 0):
    """Return (file, node) for the def/class ``name`` provided by ``module``."""
    path = _module_file(root, module)
    if path is None or depth > 5:
        return None
    tree = _parse_source(path)
    # The implementation comes after any @overload declarations.
    for node in reversed(tree.body):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and node.name == name
        ):
            return path, node
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
            and isinstance(node.value, ast.Name)
        ):
            return _find_definition(root, module, node.value.id, depth + 1)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if (alias.asname or alias.name) == name:
                    target = (
                        _resolve_relative(package, node.level, node.module)
                        if node.level
                        else node.module
                    )
                    return _find_definition(root, target, alias.name, depth + 1)
    return None


def _exported_definitions(root: Path):
    """Yield (exported name, file, definition) without importing TMol."""
    for init_file in sorted(root.glob("tmol/**/__init__.py")):
        rel = init_file.relative_to(root)
        if EXCLUDED_DIRS & set(rel.parts):
            continue
        package = ".".join(rel.parts[:-1])
        for name, (module, original) in _package_exports(init_file, package).items():
            found = _find_definition(root, module, original)
            if found is None:
                continue
            path, node = found
            yield name, path, node


def public_definitions(root: Path):
    """Yield (file, node) for every public def/class, each source object once."""
    seen = set()
    for _, path, node in _exported_definitions(root):
        key = (path, node.lineno)
        if key not in seen:
            seen.add(key)
            yield path, node


# --------------------------------------------------------------------------
# Rules
# --------------------------------------------------------------------------


def _parameters(func: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    a = func.args
    params = a.posonlyargs + a.args + a.kwonlyargs
    return [p for p in params if p.arg not in ("self", "cls")]


def _annotation_alternatives(annotation):
    """Unwrap forward references and optional/union types, but not containers."""
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return []
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return _annotation_alternatives(annotation.left) + _annotation_alternatives(
            annotation.right
        )
    if isinstance(annotation, ast.Subscript):
        kind = ast.unparse(annotation.value).rpartition(".")[2]
        if kind == "Optional":
            return _annotation_alternatives(annotation.slice) + [
                ast.Constant(value=None)
            ]
        if kind == "Union" and isinstance(annotation.slice, ast.Tuple):
            return [
                part
                for element in annotation.slice.elts
                for part in _annotation_alternatives(element)
            ]
    return [annotation]


def _type_name(annotation):
    if isinstance(annotation, ast.Name):
        return annotation.id
    if isinstance(annotation, ast.Attribute):
        return annotation.attr
    if isinstance(annotation, ast.Constant) and annotation.value is None:
        return "None"
    return None


def _annotation_type(annotation: ast.AST | None) -> str | None:
    """The TYPED_NAMES key an annotation refers to, if any."""
    names = {_type_name(part) for part in _annotation_alternatives(annotation)}
    return next((name for name in TYPED_NAMES if name in names), None)


def _name_rules(name: str, what: str):
    """API008 for one name or its underscore-separated parts, plurals included.

    Yields (rule, detail, hint).
    """
    if name.startswith("_"):
        return
    parts = name.split("_")
    fixed = list(parts)
    for banned, replacement in BANNED_NAMES.items():
        banned_parts = banned.split("_")
        n = len(banned_parts)
        i = 0
        while i <= len(fixed) - n:
            window = fixed[i : i + n]
            if window == banned_parts:
                fixed[i : i + n] = [replacement]
            elif (
                window[:-1] == banned_parts[:-1]
                and window[-1] == banned_parts[-1] + "s"
            ):
                fixed[i : i + n] = [replacement + "s"]
            i += 1
    if fixed != parts:
        yield "API008", f"{what} {name!r}", f"use {'_'.join(fixed)!r}"


def _check_function(func, owner: str):
    for rule, detail, hint in _name_rules(func.name, "name"):
        yield func.lineno, owner, rule, detail, hint
    params = _parameters(func)
    for p in params:
        for rule, detail, hint in _name_rules(p.arg, "parameter"):
            yield p.lineno, owner, rule, detail, hint
        type_name = _annotation_type(p.annotation)
        if type_name:
            exact, suffix, banned = TYPED_NAMES[type_name]
            ok = p.arg == exact or (
                suffix and p.arg.endswith(suffix) and p.arg not in banned
            )
            if not ok and p.arg not in BANNED_NAMES:  # API008 already reports those
                want = repr(exact) + (f" or '*{suffix}'" if suffix else "")
                yield p.lineno, owner, "API005", f"parameter {p.arg!r} ({type_name})", f"name it {want}"
    yield from _check_annotations(func, owner)
    yield from _check_keyword_only_flags(func, owner)
    yield from _check_negative_flags(func, owner)
    yield from _check_argument_order(func, owner)
    yield from _check_builtin_names(func, owner)
    yield from _check_return_flags(func, owner)
    yield from _check_keyword_only_tensor_options(func, owner)


def _check_keyword_only_tensor_options(func, owner: str):
    """API004: device, dtype and requires_grad are keyword-only, with torch's defaults."""
    params = _parameters(func)
    if func.name == "to" or len(params) == 1:
        return
    a = func.args
    for p in a.posonlyargs + a.args:
        if p.arg in TENSOR_OPTION_NAMES:
            yield p.lineno, owner, "API004", f"parameter {p.arg!r} is positional", (
                f"make it keyword-only: put '*' before {p.arg!r}"
            )
    positional = a.posonlyargs + a.args
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    pairs = list(zip(positional, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))
    for p, default in pairs:
        if p.arg not in TENSOR_OPTION_NAMES:
            continue
        expected = False if p.arg == "requires_grad" else None
        if not (isinstance(default, ast.Constant) and default.value is expected):
            yield p.lineno, owner, "API004", (
                f"parameter {p.arg!r} doesn't default to {expected}"
            ), f"give it PyTorch's default: {p.arg}={expected}"


def _check_builtin_names(func, owner: str):
    """API007: public parameters don't hide built-in names."""
    for p in _parameters(func):
        if p.arg in BUILTIN_NAMES:
            yield p.lineno, owner, "API007", f"parameter {p.arg!r} hides a built-in", (
                f"rename it so {p.arg!r} keeps meaning the built-in"
            )


def _check_return_flags(func, owner: str):
    """API011 (provisional): no boolean return_* flags that change the return type."""
    a = func.args
    positional = a.posonlyargs + a.args
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    pairs = list(zip(positional, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))
    for p, default in pairs:
        if p.arg.startswith("return_") and _is_bool_parameter(p, default):
            yield p.lineno, owner, "API011", (
                f"parameter {p.arg!r} changes the return type"
            ), "declare @overload signatures for each value, or split the function"


def _is_overload(func) -> bool:
    return any(
        (isinstance(d, ast.Name) and d.id == "overload")
        or (isinstance(d, ast.Attribute) and d.attr == "overload")
        for d in func.decorator_list
    )


def _overloaded_names(body) -> set[str]:
    """Names of the functions in ``body`` that declare typing.overload signatures."""
    return {
        item.name
        for item in body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        and _is_overload(item)
    }


def _check_tensor_options_last(pairs, owner: str):
    """API003: dtype, device and requires_grad come last, in that order."""
    first_option = None
    for p, _ in pairs:
        if p.arg in TENSOR_OPTION_RANK:
            first_option = first_option or p.arg
        elif first_option:
            yield p.lineno, owner, "API003", (
                f"parameter {p.arg!r} after tensor option {first_option!r}"
            ), "put dtype, device and requires_grad last"
            break
    options = [p for p, _ in pairs if p.arg in TENSOR_OPTION_RANK]
    for earlier, later in zip(options, options[1:]):
        if TENSOR_OPTION_RANK[later.arg] < TENSOR_OPTION_RANK[earlier.arg]:
            yield later.lineno, owner, "API003", (
                f"tensor option {later.arg!r} after {earlier.arg!r}"
            ), "order tensor options dtype, device, requires_grad"


def _check_argument_order(func, owner: str):
    """API003: arguments follow the standard group order."""
    a = func.args
    positional = a.posonlyargs + a.args
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    pairs = list(zip(positional, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))
    pairs = [(p, d) for p, d in pairs if p.arg not in ("self", "cls")]
    names = [p.arg for p, _ in pairs]

    # Known roles in group order: report each name placed after a later group.
    latest = None  # (group, name) of the highest group seen so far
    previous_kind = None
    for p, default in pairs:
        # Python's positional-only, required/defaulted positional and keyword-only
        # boundaries take precedence over semantic ordering (API003).
        kind = (
            "posonly"
            if p in a.posonlyargs
            else "positional" if p in a.args else "keyword"
        )
        if kind != "keyword":
            kind = (kind, default is not None)
        if kind != previous_kind:
            latest = None
        previous_kind = kind
        if p.arg not in ORDER_GROUPS:
            continue
        group, role = ORDER_GROUPS[p.arg]
        if latest and group < latest[0]:
            yield p.lineno, owner, "API003", (
                f"{role} {p.arg!r} after {latest[1]!r}"
            ), f"move {p.arg!r} before {latest[1]!r}"
        elif not latest or group > latest[0]:
            latest = (group, p.arg)

    # param_db comes after the other required parameters and the operators,
    # unless it is itself the primary input (the first parameter).
    for i, (p, _) in enumerate(pairs):
        if p.arg == "param_db" and i > 0:
            for q, d in pairs[i + 1 :]:
                role = ORDER_GROUPS.get(q.arg, (0, None))[1]
                if role in ("operator", "score type"):
                    yield q.lineno, owner, "API003", (
                        f"{role} {q.arg!r} after 'param_db'"
                    ), "move 'param_db' after the operators"
                elif d is None and q.arg not in TENSOR_OPTION_RANK:
                    if not q.arg.startswith("_"):
                        yield q.lineno, owner, "API003", (
                            f"required parameter {q.arg!r} after 'param_db'"
                        ), "move 'param_db' after the other required parameters"
            break

    # Tensor options come last, in the order dtype, device, requires_grad.
    # to() methods follow torch.Tensor.to(device, dtype) instead.
    if func.name != "to":
        yield from _check_tensor_options_last(pairs, owner)

    # Private parameters come after everything but the tensor options.
    private = next((n for n in names if n.startswith("_")), None)
    if private:
        for p, _ in pairs[names.index(private) + 1 :]:
            if not p.arg.startswith("_") and p.arg not in TENSOR_OPTION_RANK:
                yield p.lineno, owner, "API003", (
                    f"parameter {p.arg!r} after private {private!r}"
                ), "put private parameters last, before tensor options"


def _check_annotations(func, owner: str):
    """API001: parameters other than *args and **kwargs, and the return value, are annotated."""
    for p in _parameters(func):
        if p.annotation is None:
            yield p.lineno, owner, "API001", (
                f"parameter {p.arg!r} has no type annotation"
            ), "annotate it"
    if func.returns is None and func.name != "__init__":
        yield func.lineno, owner, "API001", "no return annotation", (
            "annotate the return type ('-> None' if nothing is returned)"
        )


def _is_bool_annotation(annotation: ast.AST | None) -> bool:
    names = {_type_name(part) for part in _annotation_alternatives(annotation)}
    return "bool" in names and names <= {"bool", "None"}


def _is_bool_parameter(arg: ast.arg, default: ast.AST | None) -> bool:
    if arg.annotation is None:
        return isinstance(default, ast.Constant) and isinstance(default.value, bool)
    return _is_bool_annotation(arg.annotation)


def _is_negative_name(name: str) -> bool:
    return not name.startswith("_") and name.split("_")[0].lower() in NEGATIVE_PREFIXES


_NEGATIVE_HINT = "name the behaviour it turns on and flip the default"


def _check_negative_flags(func, owner: str):
    """API006: boolean parameters have positive names."""
    a = func.args
    positional = a.posonlyargs + a.args
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    pairs = list(zip(positional, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))
    for p, default in pairs:
        if _is_negative_name(p.arg) and _is_bool_parameter(p, default):
            yield p.lineno, owner, "API006", f"parameter {p.arg!r}", _NEGATIVE_HINT


def _check_keyword_only_flags(func, owner: str):
    """API002: defaulted boolean parameters are keyword-only."""
    a = func.args
    positional = a.posonlyargs + a.args
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    pairs = [
        (p, d) for p, d in zip(positional, defaults) if p.arg not in ("self", "cls")
    ]
    is_method = bool(a.posonlyargs + a.args) and (a.posonlyargs + a.args)[0].arg in (
        "self",
        "cls",
    )
    if is_method and func.name != "__init__" and len(pairs) == 1 and not a.kwonlyargs:
        return  # the boolean is the method's only parameter, e.g. or_bump_check(setting)
    for p, default in pairs:
        if default is None or p.arg.startswith("_"):
            continue
        if _is_bool_parameter(p, default):
            yield p.lineno, owner, "API002", f"parameter {p.arg!r} is positional", (
                f"put '*' before {p.arg!r} so it must be passed by keyword"
            )


# --------------------------------------------------------------------------
# API013: tensor-holding classes move with to(device)
# --------------------------------------------------------------------------


_CLASS_INDEX: dict[Path, dict[str, ast.ClassDef]] = {}


def _class_index(root: Path) -> dict[str, ast.ClassDef]:
    """Every class defined under tmol/ (outside tests and extern), by name."""
    if root not in _CLASS_INDEX:
        index = {}
        for path in sorted(root.glob("tmol/**/*.py")):
            if EXCLUDED_DIRS & set(path.relative_to(root).parts):
                continue
            try:
                tree = ast.parse(path.read_text())
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    index.setdefault(node.name, node)
        _CLASS_INDEX[root] = index
    return _CLASS_INDEX[root]


def _base_names(node: ast.ClassDef) -> list[str]:
    return [ast.unparse(b).split("[")[0].rpartition(".")[2] for b in node.bases]


def _class_fields(node: ast.ClassDef):
    """(name, annotation text or None, value) for class and self.* fields."""
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            yield item.target.id, ast.unparse(item.annotation), item.value
    for item in ast.walk(node):
        if isinstance(item, ast.AnnAssign):
            target, annotation, value = (
                item.target,
                ast.unparse(item.annotation),
                item.value,
            )
        elif isinstance(item, ast.Assign) and len(item.targets) == 1:
            target, annotation, value = item.targets[0], None, item.value
        else:
            continue
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == "self"
        ):
            yield target.attr, annotation, value


def _tensor_field(node: ast.ClassDef, index, seen: frozenset = frozenset()):
    """The first field of ``node`` that holds a tensor, or None."""
    seen = seen | {node.name}
    for name, annotation, value in _class_fields(node):
        if annotation and TENSOR_ANNOTATION.search(annotation):
            return name
        if value is not None and TENSOR_FACTORY.match(ast.unparse(value)):
            return name
        if annotation:
            for word in re.findall(r"\b[A-Z]\w*", annotation):
                other = index.get(word)
                if other is not None and word not in seen:
                    if _tensor_field(other, index, seen):
                        return name
    return None


def _has_to(node: ast.ClassDef, index, seen: frozenset = frozenset()) -> bool:
    if any(
        isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == "to"
        for item in node.body
    ):
        return True
    for base in _base_names(node):
        if base in BASES_WITH_TO:
            return True
        other = index.get(base)
        if (
            other is not None
            and base not in seen
            and _has_to(other, index, seen | {base})
        ):
            return True
    return False


def _check_tensor_class_moves(node: ast.ClassDef, root: Path):
    """API013 (provisional): public classes that hold tensors define to(device)."""
    index = _class_index(root)
    field = _tensor_field(node, index)
    if field and not _has_to(node, index):
        yield node.lineno, node.name, "API013", (
            f"holds tensors (field {field!r}) but has no to(device)"
        ), "add to(device) returning a copy with every tensor on device"


def _class_mro(path: Path, node: ast.ClassDef, root: Path, seen=frozenset()):
    """Compute Python's C3 order for the TMol bases that can be resolved statically."""
    key = (path, node.name)
    if key in seen:
        return []
    relative = path.relative_to(root).with_suffix("")
    module = ".".join(relative.parts).removesuffix(".__init__")
    bases = []
    for base in node.bases:
        if isinstance(base, ast.Name):
            found = _find_definition(root, module, base.id)
            if found and isinstance(found[1], ast.ClassDef):
                bases.append(found)
    sequences = [_class_mro(*base, root, seen | {key}) for base in bases] + [
        list(bases)
    ]
    order = [(path, node)]
    while any(sequences):
        sequences = [sequence for sequence in sequences if sequence]
        candidate = next(
            (
                sequence[0]
                for sequence in sequences
                if not any(sequence[0] in other[1:] for other in sequences)
            ),
            None,
        )
        if candidate is None:
            raise ValueError(f"Cannot resolve method order for {path}:{node.name}")
        order.append(candidate)
        for sequence in sequences:
            if sequence[0] == candidate:
                sequence.pop(0)
    return order


def _class_members(path: Path, node: ast.ClassDef, root: Path):
    """Resolve inherited TMol members, respecting overrides and diamond inheritance."""
    members = {}
    for source, parent in reversed(_class_mro(path, node, root)):
        local = {}
        for item in parent.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                previous = local.get(item.name, [])
                accessor = any(
                    isinstance(decorator, ast.Attribute)
                    and decorator.attr in {"setter", "getter", "deleter"}
                    for decorator in item.decorator_list
                )
                # Overloads and property accessors are separate public signatures.
                # An ordinary redefinition replaces the previous implementation.
                if (
                    previous
                    and not accessor
                    and not all(
                        isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and _is_overload(part)
                        for part in previous
                    )
                ):
                    previous = []
                local[item.name] = previous + [item]
            elif isinstance(item, (ast.Assign, ast.AnnAssign)):
                targets = (
                    item.targets if isinstance(item, ast.Assign) else [item.target]
                )
                for target in targets:
                    for leaf in _assignment_leaves(target):
                        if isinstance(leaf, ast.Name):
                            local[leaf.id] = [item]
        members.update(
            (name, (source, parent.name, items)) for name, items in local.items()
        )
    return members


def _imported_name(path, expression):
    """Resolve a qualified name through the module's explicit import aliases."""
    name = ast.unparse(expression)
    first, dot, rest = name.partition(".")
    for item in _parse_source(path).body:
        if isinstance(item, ast.Import):
            for alias in item.names:
                if first == (alias.asname or alias.name.split(".")[0]):
                    target = alias.name if alias.asname else first
                    return target + (dot + rest if dot else "")
        elif isinstance(item, ast.ImportFrom) and item.level == 0 and item.module:
            for alias in item.names:
                if first == (alias.asname or alias.name):
                    return item.module + "." + alias.name + (dot + rest if dot else "")
    return name


def _record_options(path, node):
    """Options for the attrs/dataclass decorators used to generate constructors."""
    for decorator in node.decorator_list:
        call = decorator if isinstance(decorator, ast.Call) else None
        name = _imported_name(path, call.func if call else decorator)
        if name in {
            "attr.s",
            "attr.attrs",
            "attr.define",
            "attr.frozen",
            "attrs.define",
            "attrs.frozen",
            "attrs.mutable",
            "attr.mutable",
            "dataclass",
            "dataclasses.dataclass",
        }:
            options = {kw.arg: kw.value for kw in call.keywords} if call else {}
            dataclass = name in {"dataclass", "dataclasses.dataclass"}
            auto = dataclass or name.endswith((".define", ".frozen", ".mutable"))
            return dataclass, auto, options
    return None


def _literal_option(options, name, default):
    value = options.get(name)
    return value.value if isinstance(value, ast.Constant) else default


def _record_fields(source, parent, config):
    """Constructor fields declared by one record, before inheritance is applied."""
    fields = {}
    dataclass, auto, options = config
    auto = _literal_option(options, "auto_attribs", auto)
    class_kw_only = _literal_option(options, "kw_only", False)
    factories = {
        decorator.value.id
        for item in parent.body
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        for decorator in item.decorator_list
        if isinstance(decorator, ast.Attribute)
        and decorator.attr == "default"
        and isinstance(decorator.value, ast.Name)
    }
    for item in parent.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            name, annotation, value = item.target.id, item.annotation, item.value
            type_text = ast.unparse(annotation).strip("'\"")
            if isinstance(annotation, ast.Subscript):
                type_text = _imported_name(source, annotation.value)
            if re.match(r"(?:typing\.)?ClassVar\b", type_text):
                continue
            if dataclass and _imported_name(source, annotation) in {
                "KW_ONLY",
                "dataclasses.KW_ONLY",
            }:
                class_kw_only = True
                continue
        elif (
            isinstance(item, ast.Assign)
            and len(item.targets) == 1
            and isinstance(item.targets[0], ast.Name)
        ):
            name, annotation, value = item.targets[0].id, None, item.value
        else:
            continue
        field_call = isinstance(value, ast.Call) and _imported_name(
            source, value.func
        ) in {
            "attr.ib",
            "attr.attrib",
            "attr.field",
            "attrs.field",
            "field",
            "dataclasses.field",
        }
        if not field_call and not (auto and annotation is not None):
            continue
        field_options = (
            {kw.arg: kw.value for kw in value.keywords} if field_call else {}
        )
        if not _literal_option(field_options, "init", True):
            fields[name] = None
            continue
        annotation = annotation or field_options.get("type")
        default = field_options.get("default") if field_call else value
        if field_call and value.args:
            default = value.args[0]
        if (
            name in factories
            or "factory" in field_options
            or "default_factory" in field_options
        ):
            default = ast.Name(id="_factory_default", ctx=ast.Load())
        alias = _literal_option(
            field_options, "alias", name if dataclass else name.lstrip("_")
        )
        kw_only = _literal_option(field_options, "kw_only", class_kw_only)
        fields[name] = (alias, annotation, default, kw_only)
    return fields


def _generated_constructor(path, node, root):
    """Build a source-only signature for an attrs/dataclass-generated __init__."""
    config = _record_options(path, node)
    if any(
        isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
        and item.name == "__init__"
        for item in node.body
    ):
        return None
    if config is None or not _literal_option(config[2], "init", True):
        # An undecorated subclass can inherit a generated constructor too.
        for source, parent in _class_mro(path, node, root)[1:]:
            if any(
                isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                and item.name == "__init__"
                for item in parent.body
            ):
                return None
            parent_config = _record_options(source, parent)
            if parent_config and _literal_option(parent_config[2], "init", True):
                inherited = _generated_constructor(source, parent, root)
                inherited.lineno = node.lineno
                for parameter in _parameters(inherited):
                    parameter.lineno = node.lineno
                return inherited
        return None

    fields = {}
    for source, parent in reversed(_class_mro(path, node, root)):
        parent_config = _record_options(source, parent)
        if parent_config is not None:
            fields.update(_record_fields(source, parent, parent_config))

    arguments = ast.arguments(
        posonlyargs=[], args=[], kwonlyargs=[], kw_defaults=[], defaults=[]
    )
    for name, annotation, default, kw_only in (
        f for f in fields.values() if f is not None
    ):
        if not config[0] and _literal_option(config[2], "kw_only", False):
            kw_only = True  # attrs also makes inherited fields keyword-only.
        parameter = ast.arg(
            arg=name, annotation=annotation, lineno=node.lineno, col_offset=0
        )
        if kw_only:
            arguments.kwonlyargs.append(parameter)
            arguments.kw_defaults.append(default)
        else:
            arguments.args.append(parameter)
            if default is not None:
                arguments.defaults.append(default)
    return ast.FunctionDef(
        name="__init__",
        args=arguments,
        body=[],
        decorator_list=[],
        returns=None,
        lineno=node.lineno,
        col_offset=0,
    )


def _assignment_leaves(target):
    if isinstance(target, (ast.Tuple, ast.List)):
        for item in target.elts:
            yield from _assignment_leaves(item)
    elif isinstance(target, ast.Starred):
        yield from _assignment_leaves(target.value)
    else:
        yield target


def _scope_nodes(node):
    """Walk a method's own scope without visiting nested definitions' self fields."""
    yield node
    for child in ast.iter_child_nodes(node):
        if not isinstance(
            child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        ):
            yield from _scope_nodes(child)


def _check_instance_fields(node, owner):
    """Apply field naming rules to attributes assigned on self."""
    for item in _scope_nodes(node):
        if not isinstance(item, (ast.Assign, ast.AnnAssign)):
            continue
        targets = item.targets if isinstance(item, ast.Assign) else [item.target]
        for target in (
            leaf for target in targets for leaf in _assignment_leaves(target)
        ):
            if not (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
            ):
                continue
            for rule, detail, hint in _name_rules(target.attr, "field"):
                yield item.lineno, owner, rule, detail, hint
            if (
                isinstance(item, ast.AnnAssign)
                and _is_negative_name(target.attr)
                and _is_bool_annotation(item.annotation)
            ):
                yield item.lineno, owner, "API006", f"field {target.attr!r}", _NEGATIVE_HINT


def check_definition(path: Path, node, root: Path, extended=False) -> list[Violation]:
    result = []

    def add(source, findings, overloaded=()):
        result.extend(
            Violation(
                rule, source.relative_to(root).as_posix(), line, owner, detail, hint
            )
            for line, owner, rule, detail, hint in findings
            if not (rule == "API011" and owner in overloaded)
        )

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        module = _parse_source(path)
        add(path, _check_function(node, node.name), _overloaded_names(module.body))
        # Check every overload as well as the runtime implementation.
        for item in module.body:
            if (
                isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                and item.name == node.name
                and item.lineno != node.lineno
            ):
                add(path, _check_function(item, item.name), {item.name})
        return result

    if extended:
        add(path, _check_tensor_class_moves(node, root))
    for rule, detail, hint in _name_rules(node.name, "name"):
        add(path, [(node.lineno, node.name, rule, detail, hint)])
    constructor = _generated_constructor(path, node, root)
    if constructor is not None:
        add(path, _check_function(constructor, node.name))
    for name, (source, class_name, items) in _class_members(path, node, root).items():
        if name == "__init__" and constructor is not None:
            continue
        owner = class_name if name == "__init__" else f"{class_name}.{name}"
        overloaded = {owner} if _overloaded_names(items) else set()
        for item in items:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not name.startswith("_") or name in {"__init__", "__call__"}:
                    add(source, _check_function(item, owner), overloaded)
                add(source, _check_instance_fields(item, class_name))
            else:
                for rule, detail, hint in _name_rules(name, "field"):
                    add(source, [(item.lineno, class_name, rule, detail, hint)])
                if (
                    isinstance(item, ast.AnnAssign)
                    and _is_negative_name(name)
                    and _is_bool_annotation(item.annotation)
                ):
                    add(
                        source,
                        [
                            (
                                item.lineno,
                                class_name,
                                "API006",
                                f"field {name!r}",
                                _NEGATIVE_HINT,
                            )
                        ],
                    )

    return result


def collect_violations(root: Path, extended: bool = False) -> list[Violation]:
    """Violations of the checked rules, plus provisional ones if ``extended``."""
    _CLASS_INDEX.pop(root, None)
    _parse_source.cache_clear()
    violations = []
    for name, path, node in _exported_definitions(root):
        if name != node.name:
            for rule, detail, hint in _name_rules(name, "exported name"):
                violations.append(
                    Violation(
                        rule,
                        path.relative_to(root).as_posix(),
                        node.lineno,
                        name,
                        detail,
                        hint,
                    )
                )
    for path, node in public_definitions(root):
        violations += check_definition(path, node, root, extended)
    if not extended:
        violations = [v for v in violations if v.rule not in PROVISIONAL_RULES]
    unique = {v.key: v for v in violations}
    return sorted(unique.values(), key=lambda v: (v.path, v.line, v.key))


# --------------------------------------------------------------------------
# Style guide version
# --------------------------------------------------------------------------


class GuideMismatch(Exception):
    """The checker does not implement the rules in the current style guide."""


def guide_version(text: str) -> int:
    match = re.search(r"^Version:\s*(\d+)\s*$", text, re.MULTILINE)
    if match is None:
        raise GuideMismatch(f"{STYLE_GUIDE} has no 'Version: N' line")
    return int(match.group(1))


def guide_fingerprint(text: str) -> str:
    """SHA-256 of the guide's rule sections (GUIDE_RULE_SECTIONS), in order.

    Collapsed <details> blocks are left out: they hold each rule's explanation,
    which can change without changing what the checker enforces.
    """
    text = re.sub(r"<details>.*?</details>", "", text, flags=re.DOTALL)
    lines = []
    for title in GUIDE_RULE_SECTIONS:
        match = re.search(
            rf"^## {re.escape(title)}\s*$(.*?)(?=^## |\Z)",
            text,
            re.MULTILINE | re.DOTALL,
        )
        if match is None:
            raise GuideMismatch(f"{STYLE_GUIDE} has no '## {title}' section")
        lines.append(f"## {title}")
        lines += [line.rstrip() for line in match.group(1).strip().splitlines()]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def check_guide(root: Path) -> None:
    """Raise GuideMismatch unless this script matches the guide under ``root``."""
    path = root / STYLE_GUIDE
    if not path.is_file():
        raise GuideMismatch(f"{STYLE_GUIDE} not found under {root}")
    text = path.read_text()
    version = guide_version(text)
    fingerprint = guide_fingerprint(text)
    update = (
        "Update scripts/check_api_style.py to implement it, then set "
        "STYLE_GUIDE_VERSION and STYLE_GUIDE_FINGERPRINT to the values printed "
        "by: python scripts/check_api_style.py --guide-fingerprint"
    )
    if version != STYLE_GUIDE_VERSION:
        raise GuideMismatch(
            f"{STYLE_GUIDE} is version {version}, but scripts/check_api_style.py "
            f"implements version {STYLE_GUIDE_VERSION}. {update}"
        )
    if fingerprint != STYLE_GUIDE_FINGERPRINT:
        raise GuideMismatch(
            f"The API rules or Provisional rules section of {STYLE_GUIDE} changed, "
            f"but its version is still {version}. Increase the version in "
            f"{STYLE_GUIDE} (if you already did, only STYLE_GUIDE_FINGERPRINT is "
            f"stale). {update}"
        )


# --------------------------------------------------------------------------
# Baseline and CLI
# --------------------------------------------------------------------------

BASELINE_HEADER = """\
# Known violations of scripts/check_api_style.py that predate the rules.
# The pre-commit check fails only on violations NOT listed here.
# Fix an entry, then run: python scripts/check_api_style.py --update-baseline
# Never add entries by hand to get a new violation past the check.
"""


def read_baseline(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    return _baseline_entries(path.read_text())


def _baseline_entries(text: str) -> set[str]:
    return {
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.startswith("#")
    }


def _baseline_additions(root: Path, path: Path, ref: str) -> set[str]:
    """Compare a PR's baseline against its base commit, including hand edits."""
    commit = subprocess.check_output(
        [
            "git",
            "-C",
            str(root),
            "rev-parse",
            "--verify",
            "--end-of-options",
            ref + "^{commit}",
        ],
        text=True,
        stderr=subprocess.PIPE,
    ).strip()
    relative = path.resolve().relative_to(root).as_posix()
    existed = subprocess.check_output(
        ["git", "-C", str(root), "ls-tree", "--name-only", commit, "--", relative],
        text=True,
    ).strip()
    if not existed:
        return set()  # Initial adoption of the guide has no previous baseline.
    previous = subprocess.check_output(
        ["git", "-C", str(root), "show", f"{commit}:{relative}"], text=True
    )
    return read_baseline(path) - _baseline_entries(previous)


def write_baseline(path: Path, violations: list[Violation]) -> None:
    body = "\n".join(sorted(v.key for v in violations))
    path.write_text(BASELINE_HEADER + body + ("\n" if body else ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument(
        "--baseline-ref", help="reject baseline entries added since this git commit"
    )
    parser.add_argument("--all", action="store_true", help="ignore the baseline")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="rewrite the baseline to the current violations",
    )
    parser.add_argument(
        "--extended",
        action="store_true",
        help="also report provisional rules (informational; never fails)",
    )
    parser.add_argument(
        "--guide-fingerprint",
        action="store_true",
        help="print the style guide's version and rule-section fingerprint",
    )
    args, _ = parser.parse_known_args(argv)  # pre-commit may pass filenames
    root = args.root.resolve()
    baseline_path = args.baseline or root / "scripts" / "api_style_baseline.txt"

    if args.guide_fingerprint:
        text = (root / STYLE_GUIDE).read_text()
        print(f"STYLE_GUIDE_VERSION = {guide_version(text)}")
        print(f'STYLE_GUIDE_FINGERPRINT = "{guide_fingerprint(text)}"')
        return 0
    try:
        check_guide(root)
    except GuideMismatch as error:
        print(f"error: checker out of date with style guide: {error}", file=sys.stderr)
        return 2

    if args.baseline_ref:
        try:
            additions = _baseline_additions(root, baseline_path, args.baseline_ref)
        except (subprocess.CalledProcessError, ValueError) as error:
            print(
                f"error: cannot compare the API style baseline: {error}",
                file=sys.stderr,
            )
            return 2
        if additions:
            print(
                "error: new API style baseline exceptions are forbidden:",
                file=sys.stderr,
            )
            for entry in sorted(additions):
                print(entry, file=sys.stderr)
            return 1

    found = collect_violations(root, extended=args.extended)
    violations = [v for v in found if v.rule not in PROVISIONAL_RULES]
    provisional = [v for v in found if v.rule in PROVISIONAL_RULES]
    if args.update_baseline:
        # the baseline only ever holds checked rules
        if baseline_path.exists():
            known = read_baseline(baseline_path)
            new = [v for v in violations if v.key not in known]
            if new:
                for violation in new:
                    print(violation.format())
                print(
                    "error: refusing to add new violations to the baseline; "
                    "fix them before updating it",
                    file=sys.stderr,
                )
                return 1
        write_baseline(baseline_path, violations)
        print(f"wrote {len(violations)} entries to {baseline_path}")
        return 0

    baseline = set() if args.all else read_baseline(baseline_path)
    new = [v for v in violations if v.key not in baseline]
    stale = baseline - {v.key for v in violations}

    for v in new:
        print(v.format())
    if provisional:
        print(f"\nProvisional rules ({len(provisional)}; informational, not enforced):")
        for v in provisional:
            print(v.format())
    if stale:
        print(
            f"note: {len(stale)} baseline entr{'y is' if len(stale) == 1 else 'ies are'} "
            "fixed; run with --update-baseline to remove them",
            file=sys.stderr,
        )
    if new:
        print(
            f"\n{len(new)} API style violation(s); see docs/style_guide.md",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
