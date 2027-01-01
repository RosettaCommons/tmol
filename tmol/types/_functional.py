"""Runtime type validation and conversion."""

from functools import update_wrapper
import inspect
import typing

from ._converters import _get_converter
from ._validators import _get_validator

_EMPTY = inspect.Parameter.empty
_P_POS_ONLY = inspect.Parameter.POSITIONAL_ONLY
_P_POS_KW = inspect.Parameter.POSITIONAL_OR_KEYWORD
_P_VAR_POS = inspect.Parameter.VAR_POSITIONAL
_P_KW_ONLY = inspect.Parameter.KEYWORD_ONLY
_P_VAR_KW = inspect.Parameter.VAR_KEYWORD


def _safe_prefix(sig: inspect.Signature) -> str:
    """Return an identifier prefix guaranteed not to collide with any parameter name."""
    params = tuple(sig.parameters)
    prefix = "__tmol_"
    while any(p.startswith(prefix) for p in params):
        prefix += "_"
    return prefix


def _format_signature(sig: inspect.Signature, ns: dict, prefix: str):
    """Build parameter declaration list and forwarding call list from ``sig``."""
    decl, call = [], []
    pos_only = var_pos = kw_only = False
    for i, param in enumerate(sig.parameters.values()):
        kind, name = param.kind, param.name
        if pos_only and kind != _P_POS_ONLY:
            decl.append("/")
            pos_only = False
        if kind == _P_KW_ONLY and not var_pos and not kw_only:
            decl.append("*")
            kw_only = True
        default = ""
        if param.default is not _EMPTY:
            ns[dname := f"{prefix}d{i}"] = param.default
            default = f"={dname}"
        if kind == _P_POS_KW:
            decl.append(f"{name}{default}")
            call.append(name)
        elif kind == _P_KW_ONLY:
            decl.append(f"{name}{default}")
            call.append(f"{name}={name}")
        elif kind == _P_POS_ONLY:
            pos_only = True
            decl.append(f"{name}{default}")
            call.append(name)
        elif kind == _P_VAR_POS:
            var_pos = True
            decl.append(f"*{name}")
            call.append(f"*{name}")
        elif kind == _P_VAR_KW:
            decl.append(f"**{name}")
            call.append(f"**{name}")
    if pos_only:
        decl.append("/")
    return ", ".join(decl), ", ".join(call)


def _check_block(p: str, target: str, op_name: str, msg: str, convert: bool):
    stmt = f"{target} = {op_name}({target})" if convert else f"{op_name}({target})"
    return [
        "    try:",
        f"        {stmt}",
        f"    except {p}Exception as {p}err:",
        f"        raise {p}TypeError({msg!r}) from {p}err",
    ]


def _compile_wrapper(f, sig: inspect.Signature, hints: dict, resolve, convert: bool):
    """Compile a signature-preserving wrapper performing validation or conversion."""
    p = _safe_prefix(sig)
    ns = {f"{p}fn": f, f"{p}Exception": Exception, f"{p}TypeError": TypeError}
    decl, call = _format_signature(sig, ns, p)
    lines = [f"def {p}wrap({decl}):"]
    for i, name in enumerate(sig.parameters):
        if name in hints:
            ns[op := f"{p}op{i}"] = resolve(hints[name])
            lines.extend(
                _check_block(p, name, op, f"Invalid argument: {name}", convert)
            )
    if "return" in hints:
        ns[f"{p}ret"] = resolve(hints["return"])
        lines.append(f"    {p}res = {p}fn({call})")
        lines.extend(
            _check_block(p, f"{p}res", f"{p}ret", "Invalid return value", convert)
        )
        lines.append(f"    return {p}res")
    else:
        lines.append(f"    return {p}fn({call})")
    exec("\n".join(lines), ns)
    return update_wrapper(ns[f"{p}wrap"], f)


def _compile_lazy_validator(f, sig: inspect.Signature):
    """Compile a signature-preserving wrapper that resolves forward refs on first call."""
    p = _safe_prefix(sig)
    ns = {f"{p}resolved": None}
    decl, call = _format_signature(sig, ns, p)

    def _resolve():
        ns[f"{p}resolved"] = resolved = _compile_wrapper(
            f, sig, typing.get_type_hints(f), _get_validator, convert=False
        )
        return resolved

    ns[f"{p}resolve"] = _resolve
    exec(
        f"def {p}wrap({decl}):\n"
        f"    {p}w = {p}resolved\n"
        f"    if {p}w is None:\n"
        f"        {p}w = {p}resolve()\n"
        f"    return {p}w({call})\n",
        ns,
    )
    return update_wrapper(ns[f"{p}wrap"], f)


def _validate_args(f):
    """Decorate a callable with runtime validation of annotated values."""
    sig = inspect.signature(f)
    try:
        hints = typing.get_type_hints(f)
    except NameError:
        # Resolve self-referential classmethod forward references on first call.
        return _compile_lazy_validator(f, sig)
    return _compile_wrapper(f, sig, hints, _get_validator, convert=False)


def _convert_args(f):
    """Decorate a callable with runtime conversion of annotated values."""
    sig = inspect.signature(f)
    return _compile_wrapper(
        f, sig, typing.get_type_hints(f), _get_converter, convert=True
    )
