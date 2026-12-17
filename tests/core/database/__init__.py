"""Shared synthetic residue types for database and annotation checks."""

import attr

from tmol_core.chemical.restypes import refined_from_raw


def lysine(chemical, references):
    raw = next(r for r in chemical.residues if r.name == "LYS")
    return refined_from_raw(
        attr.evolve(
            raw,
            atoms=tuple(
                attr.evolve(a, genbonded_type=references.get(a.name)) for a in raw.atoms
            ),
        )
    )
