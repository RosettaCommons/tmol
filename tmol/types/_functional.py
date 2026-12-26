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
    decl = []
    call = []
    saw_pos_only = False
    saw_var_pos = False
    saw_kw_only = False

    for i, param in enumerate(sig.parameters.values()):
        kind = param.kind
        name = param.name
        if saw_pos_only and kind != _P_POS_ONLY:
            decl.append("/")
            saw_pos_only = False
        if kind == _P_KW_ONLY and not saw_var_pos and not saw_kw_only:
            decl.append("*")
            saw_kw_only = True

        default_expr = ""
        if param.default is not _EMPTY:
            dname = f"{prefix}d{i}"
            ns[dname] = param.default
            default_expr = f"={dname}"

        if kind == _P_POS_ONLY:
            saw_pos_only = True
            decl.append(f"{name}{default_expr}")
            call.append(name)
        elif kind == _P_POS_KW:
            decl.append(f"{name}{default_expr}")
            call.append(name)
        elif kind == _P_VAR_POS:
            saw_var_pos = True
            decl.append(f"*{name}")
            call.append(f"*{name}")
        elif kind == _P_KW_ONLY:
            decl.append(f"{name}{default_expr}")
            call.append(f"{name}={name}")
        elif kind == _P_VAR_KW:
            decl.append(f"**{name}")
            call.append(f"**{name}")

    if saw_pos_only:
        decl.append("/")
    return ", ".join(decl), ", ".join(call)


def _compile_wrapper(f, sig: inspect.Signature, hints: dict, resolve, convert: bool):
    """Compile a signature-preserving wrapper performing validation or conversion."""
    prefix = _safe_prefix(sig)
    fn_var = f"{prefix}fn"
    err_var = f"{prefix}err"
    exc_var = f"{prefix}Exception"
    type_err_var = f"{prefix}TypeError"
    res_var = f"{prefix}res"
    ret_var = f"{prefix}ret"
    wrap_name = f"{prefix}wrap"

    ns = {fn_var: f, exc_var: Exception, type_err_var: TypeError}
    decl_str, call_str = _format_signature(sig, ns, prefix)

    lines = [f"def {wrap_name}({decl_str}):"]
    for i, param in enumerate(sig.parameters.values()):
        name = param.name
        if name not in hints:
            continue
        op_name = f"{prefix}op{i}"
        ns[op_name] = resolve(hints[name])
        lines.append("    try:")
        if convert:
            lines.append(f"        {name} = {op_name}({name})")
        else:
            lines.append(f"        {op_name}({name})")
        lines.append(f"    except {exc_var} as {err_var}:")
        lines.append(
            f"        raise {type_err_var}('Invalid argument: {name}') from {err_var}"
        )

    if "return" in hints:
        ns[ret_var] = resolve(hints["return"])
        lines.append(f"    {res_var} = {fn_var}({call_str})")
        lines.append("    try:")
        if convert:
            lines.append(f"        {res_var} = {ret_var}({res_var})")
        else:
            lines.append(f"        {ret_var}({res_var})")
        lines.append(f"    except {exc_var} as {err_var}:")
        lines.append(
            f"        raise {type_err_var}('Invalid return value') from {err_var}"
        )
        lines.append(f"    return {res_var}")
    else:
        lines.append(f"    return {fn_var}({call_str})")

    exec("\n".join(lines), ns)
    wrapper = ns[wrap_name]
    update_wrapper(wrapper, f)
    return wrapper


def _compile_lazy_validator(f, sig: inspect.Signature):
    """Compile a signature-preserving wrapper that resolves forward refs on first call."""
    prefix = _safe_prefix(sig)
    resolved_var = f"{prefix}resolved"
    resolve_var = f"{prefix}resolve"
    w_var = f"{prefix}w"
    wrap_name = f"{prefix}wrap"

    ns = {f"{prefix}fn": f, resolved_var: None}
    decl_str, call_str = _format_signature(sig, ns, prefix)

    def _resolve():
        resolved = _compile_wrapper(
            f, sig, typing.get_type_hints(f), _get_validator, convert=False
        )
        ns[resolved_var] = resolved
        return resolved

    ns[resolve_var] = _resolve
    code = (
        f"def {wrap_name}({decl_str}):\n"
        f"    {w_var} = {resolved_var}\n"
        f"    if {w_var} is None:\n"
        f"        {w_var} = {resolve_var}()\n"
        f"    return {w_var}({call_str})\n"
    )
    exec(code, ns)
    wrapper = ns[wrap_name]
    update_wrapper(wrapper, f)
    return wrapper


def _validate_args(f):
    """Decorate a callable with runtime validation of annotated values."""
    sig = inspect.signature(f)
    try:
        hints = typing.get_type_hints(f)
    except NameError:
        # A classmethod can return its own class, which does not exist until
        # the class body finishes. Resolve that forward reference on first use.
        return _compile_lazy_validator(f, sig)
    return _compile_wrapper(f, sig, hints, _get_validator, convert=False)


def _convert_args(f):
    """Decorate a callable with runtime conversion of annotated values."""
    sig = inspect.signature(f)
    hints = typing.get_type_hints(f)
    return _compile_wrapper(f, sig, hints, _get_converter, convert=True)
