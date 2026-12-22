"""Shared residue patching followed by JAX host-topology refinement."""

import attr
from tmol_core.chemical.patching import (
    PatchedChemicalDatabase as _PatchedChemicalDatabase,
)
from tmol_jax.chemical.restypes import _refined_from_raw


class PatchedChemicalDatabase(_PatchedChemicalDatabase):
    """Patched records materialized as JAX host residue types."""

    @classmethod
    def from_chem_db(cls, chemdb):
        patched = _PatchedChemicalDatabase.from_chem_db(chemdb)
        fields = attr.asdict(patched, recurse=False)
        fields["residues"] = tuple(_refined_from_raw(r) for r in patched.residues)
        return cls(**fields)


def default_patched_chemdb():
    from tmol_jax.database import ParameterDatabase

    return ParameterDatabase.get_default().chemical
