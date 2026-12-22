"""Generate native score entry points from the public, append-only registry."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from .channels import _TERMS


def _header(terms):
    groups = {}
    includes = {}
    checks = {}

    def add(group, *fields):
        row = ", ".join(map(str, fields))
        groups.setdefault(group, []).append(f"V({row})")

    for op, (key, term) in enumerate(terms.items()):
        spec = term.native
        if spec is None:
            continue
        if not term.kernel:
            raise ValueError(f"{key} needs a native kernel")
        layout = spec.pair_layout
        kernel = term.kernel
        if spec.family == "atom_pair":
            # A term's potential lives in its own directory; its layout's
            # tables live in the layout's directory.
            kernel = f"tmol::score::{key}::potentials::{kernel}"
            pair = f"tmol::score::{layout}::potentials::AtomPairLayout"
            includes[f"tmol/score/{layout}/potentials/atom_pair_layout.hh"] = None
            includes[f"tmol/score/{key}/potentials/{key}.hh"] = None
            group = "CHARGE_PAIR" if spec.charged else "ATOM_PAIR"
            add(group, key, kernel, op, pair)
            add("PAIR", key, kernel, op, pair)
            checks[f"{pair}::charged == {str(spec.charged).lower()}"] = None
            continue
        if layout:
            kernel = f"tmol::score::{layout}::potentials::{kernel}"
        if spec.family == "lk_ball":
            add("WATER_PAIR", key, kernel)
            continue
        if spec.family == "hbond":
            add("HBOND", key, kernel, op)
        else:
            add("EXACT", key, op)
            if spec.family == "connection":
                add("CONNECTION", key, kernel, op, spec.pose_name or key)
            elif spec.family == "bonded":
                add("BONDED", key, kernel, op)
            else:
                add(
                    "TORSION",
                    key,
                    kernel,
                    op,
                    spec.family,
                    spec.rotamer_name or key,
                    "REACH" if spec.lockstep else "SIMPLE",
                )

    lines = ["#pragma once", "// Generated from tmol_core/scoring/channels.py"]
    lines += [f"#include <{path}>" for path in includes]
    for group, rows in groups.items():
        lines.append(f"#define TMOL_{group}_SCORES(V) " + " \\\n  ".join(rows))
    lines += [f'static_assert({c}, "registry charge policy");' for c in checks]
    return "\n".join(lines) + "\n"


def write_header(directory):
    """Update atomically so concurrent JIT workers always see a complete file."""
    path = Path(directory) / "tmol/native_scores.hh"
    text = _header(_TERMS)
    if path.is_file() and path.read_text() == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    Path(tmp.name).replace(path)


if __name__ == "__main__":
    import sys

    write_header(sys.argv[1])
