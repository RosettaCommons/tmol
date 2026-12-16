from __future__ import annotations
import biotite.structure.info as info
import numpy as np
import pytest
from tmol_core.ligand._polymer_profile import _na_backbone_kind, _profile_for_atom_array


def _component(code: str, drop=()):
    """A CCD component as it appears mid-chain, with its bond table."""
    component = info.residue(code)
    component.res_name[:] = code
    leaving = ["OP3", "HOP3", "HO3'", "HO5'", *drop]
    return component[~np.isin(component.atom_name, leaving)]


# code -> the class its backbone puts it in. Everything but the last keeps a
# five-membered sugar with the mainchain closed on it, however modified the
# base, the 2' position or the phosphate is.
_CLASSES = {
    "DA": "dna",
    "DT": "dna",
    "A": "rna",
    "U": "rna",
    "5CM": "dna",
    "8OG": "dna",
    "PSU": "rna",
    "OMG": "rna",
    "1MA": "rna",
    "3DR": "dna",
    "TTD": None,
}


@pytest.mark.parametrize("code", sorted(_CLASSES))
def test_a_standard_nucleotide_backbone_is_recognized(code: str) -> None:
    """The sugar and the mainchain closed on it, never the residue's name.

    Pseudouridine is the case a name cannot reach and an element test gets
    wrong: its base hangs off the sugar through carbon rather than nitrogen,
    and it is the commonest modified nucleotide in the PDB.
    """
    component = _component(code)
    names = {str(n) for n in component.atom_name}
    connections = frozenset(a for a in ("P", "O3'") if a in names)
    assert connections, code
    assert _na_backbone_kind(component, connections) == _CLASSES[code]


def test_a_fused_dinucleotide_is_not_a_standard_backbone() -> None:
    """TTD is two nucleotides in one component, so no single sugar spans it."""
    component = _component("TTD")
    assert {"P", "PB"} <= {str(n) for n in component.atom_name}
    assert _na_backbone_kind(component, frozenset({"P", "O3'"})) is None


@pytest.mark.parametrize("code", ["DDG", "DOC"])
def test_a_3_prime_deoxy_nucleotide_ends_its_chain_at_c3(code: str) -> None:
    """A dideoxy chain terminator has no O3': the backbone stops at C3'."""
    profile = _profile_for_atom_array(_component(code), frozenset({"P"}))
    assert profile.down == ("down", "P") and profile.up is None
    assert profile.mainchain_atoms[-1] == "C3'"


def test_an_abasic_nucleotide_is_a_backbone_not_a_sugar() -> None:
    """AAB's C1' hydroxyl makes it look like a sugar; its backbone wins."""
    profile = _profile_for_atom_array(_component("AAB"), frozenset({"P", "O3'"}))
    assert profile is not None and profile.up == ("up", "O3'")
