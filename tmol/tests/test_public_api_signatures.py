"""Check the actual signatures attrs generates, alongside the source-only lint."""

import inspect

import pytest

from tmol import ConstraintSet, PackedBlockTypes, PoseStack
from tmol.chemical import RefinedResidueType
from tmol.database.scoring import CartBondedDatabase
from tmol.ligand import NonStandardResidueInfo
from tmol.pack import NaChiRotamerSampler, OptHSampler


@pytest.mark.parametrize(
    "constructor, names",
    [
        (
            RefinedResidueType,
            ("hydrogens_regenerated", "is_ligand_fragment", "reference_mirrored"),
        ),
        (
            NonStandardResidueInfo,
            ("covalently_linked", "protonate", "in_polymer_entity"),
        ),
        (NaChiRotamerSampler, ("sample_syn", "device")),
        (OptHSampler, ("flip_NHQ",)),
        (ConstraintSet, ("device",)),
        (PackedBlockTypes, ("device",)),
        (PoseStack, ("device",)),
    ],
)
def test_generated_options_are_keyword_only(constructor, names):
    parameters = inspect.signature(constructor).parameters
    for name in names:
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
    if "device" in parameters:
        assert parameters["device"].default is None


def test_old_positional_sampler_flag_cannot_become_a_budget():
    with pytest.raises(TypeError):
        OptHSampler(False)
    assert OptHSampler(flip_NHQ=False).flip_NHQ is False


def test_database_hash_has_a_clear_constructor_name_and_preserves_read_alias():
    database = CartBondedDatabase(residue_params={}, database_hash="content-key")
    assert "hash" not in inspect.signature(CartBondedDatabase).parameters
    assert database.database_hash == database.hash == "content-key"
