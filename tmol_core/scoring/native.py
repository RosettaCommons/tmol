"""Generate native score entry points from the public, append-only registry."""

from pathlib import Path
from tempfile import NamedTemporaryFile

from .channels import _TERMS


def _header(terms):
    groups = {}
    seen = set()

    def add(group, *fields):
        row = ", ".join(map(str, fields))
        groups.setdefault(group, []).append(f"V({row})")

    for index, (key, term) in enumerate(terms.items()):
        spec = term.native
        if spec is None:
            continue
        if not term.kernel:
            raise ValueError(f"{key} needs a native kernel")
        # Existing Torch graphs use separate numeric spaces for pairs and
        # exact scores. New terms inherit their permanent registry position.
        op = index if term.legacy_id is None else term.legacy_id
        layout = spec.pair_layout
        kernel = term.kernel
        if layout:
            kernel = f"tmol::score::{layout}::potentials::{kernel}"
        if spec.family == "lk_ball":
            add("WATER_PAIR", key, kernel)
            continue
        slot = (bool(layout), op)
        if slot in seen:
            raise ValueError(f"{key} reuses native operation ID {op}")
        seen.add(slot)

        if spec.family == "atom_pair":
            charged = layout == "elec"
            add("CHARGE_PAIR" if charged else "ATOM_PAIR", key, kernel, op)
            add("PAIR", key, kernel, op, "true" if charged else "false")
        elif spec.family == "hbond":
            add("HBOND", key, kernel, op)
        else:
            extra = ()
            if spec.family == "connection":
                extra = (spec.pose_name or key, int(spec.block_type_prefix))
            add("EXACT", key, kernel, op, *extra)
            if spec.family in ("bonded", "connection"):
                add(spec.family.upper(), key, kernel, op, *extra)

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
