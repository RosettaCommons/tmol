"""Boolean options of attrs-generated constructors are keyword-only (API002)."""

import inspect

import pytest

from tmol.chemical import RefinedResidueType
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
            ("covalently_linked", "skip_protonation", "in_polymer_entity"),
        ),
        (NaChiRotamerSampler, ("sample_syn",)),
        (OptHSampler, ("flip_NHQ",)),
    ],
)
def test_generated_boolean_options_are_keyword_only(constructor, names):
    parameters = inspect.signature(constructor).parameters
    for name in names:
        assert parameters[name].kind is inspect.Parameter.KEYWORD_ONLY
