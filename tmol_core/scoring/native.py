"""Generate native score entry points from the public, append-only registry."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from .channels import _TERMS


def _header(terms):
    groups = {}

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
        if layout:
            kernel = f"tmol::score::{layout}::potentials::{kernel}"
        if spec.family == "lk_ball":
            add("WATER_PAIR", key, kernel)
            continue
        if spec.family == "atom_pair":
            charged = spec.charged
            add("CHARGE_PAIR" if charged else "ATOM_PAIR", key, kernel, op)
            add("PAIR", key, kernel, op, "true" if charged else "false")
        elif spec.family == "hbond":
            add("HBOND", key, kernel, op)
        else:
            add("EXACT", key, op)
            if spec.family == "connection":
                add("CONNECTION", key, kernel, op, spec.pose_name or key)
            elif spec.family == "bonded":
                add("BONDED", key, kernel, op)
            else:
                add("TORSION", key, kernel, op)

    lines = ["#pragma once", "// Generated from tmol_core/scoring/channels.py"]
    for group, rows in groups.items():
        lines.append(f"#define TMOL_{group}_SCORES(V) " + " \\\n  ".join(rows))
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
