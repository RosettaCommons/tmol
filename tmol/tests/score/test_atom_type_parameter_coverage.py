"""Used chemical types must have real, finite scoring parameters."""

import attr
import numpy
import pytest

from tmol.score._atom_type_dependent_term import AtomTypeDependentTerm
from tmol.score import HBondEnergyTerm, LJLKEnergyTerm, LKBallEnergyTerm
from tmol.score.ljlk._params import LJLKParamResolver


@pytest.fixture
def ala(fresh_default_restype_set):
    return next(
        rt for rt in fresh_default_restype_set.residue_types if rt.name == "ALA"
    )


@pytest.mark.parametrize(
    "term_class",
    [AtomTypeDependentTerm, HBondEnergyTerm, LJLKEnergyTerm, LKBallEnergyTerm],
)
def test_used_unregistered_chemical_type_rejected(
    default_database, ala, torch_device, term_class
):
    database = attr.evolve(
        default_database,
        chemical=attr.evolve(
            default_database.chemical,
            atom_types=tuple(
                a for a in default_database.chemical.atom_types if a.name != "CH3"
            ),
        ),
    )
    term = term_class(database, device=torch_device)
    with pytest.raises(ValueError, match="ALA.*CB.*CH3"):
        term.setup_block_type(ala)


def test_low_level_invalid_parameter_row_preserved(default_database, torch_device):
    resolver = LJLKParamResolver.from_database(
        default_database.chemical, default_database.scoring.ljlk, torch_device
    )
    assert resolver.atom_type_index.isna()[-1]
    assert numpy.isnan(resolver.type_params.lj_radius[-1].cpu().item())
