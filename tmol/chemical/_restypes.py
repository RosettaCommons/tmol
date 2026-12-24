"""Torch residue-set wrapper around shared chemical refinement."""

import attr
from tmol.database import ParameterDatabase
from tmol_core.chemical.restypes import (  # noqa: F401
    AtomIndex,
    ConnectionIndex,
    BondCount,
    BondType,
    BOND_TYPE_FROM_STR,
    _bond_type,
    UnresolvedAtomID,
    uaid_t,
    ResName3,
    IcoorIndex,
    RefinedResidueType,
    ResidueTypeSet as _CoreResidueTypeSet,
    refined_from_raw,
    _l_base_name,
    _ONE_LETTER_CODE,
    _THREE_LETTER_CODE,
    _three2one,
    _one2three,
    _get_element_from_atom_name,
)


@attr.s(auto_attribs=True)
class ResidueTypeSet(_CoreResidueTypeSet):
    """Collection of residue types refined from one chemical database."""

    _tmol_host_only = True
    __default = None
    _copy_derived = False

    @classmethod
    def get_default(cls) -> "ResidueTypeSet":
        """Load and return the residue type set constructed from the default param db."""
        if cls.__default is None:
            cls.__default = cls.from_database(ParameterDatabase.get_default().chemical)
        return cls.__default
