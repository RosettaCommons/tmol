"""Declared links and detected attachment atoms in the input files."""

import pytest

from tmol_core.chemical.default import default_canonical_ordering
from tmol_core.ligand._detect import _detect_nonstandard_residues
from .covalent import EXPECTED_LINKS, FIXTURES, attachments, structure

# the atom pairs a polymer backbone link joins, in chain order
BACKBONE_LINKS = frozenset({("C", "N"), ("O3'", "P")})


def cross_residue_links(atom_array):
    """Declared bonds spanning two residues, minus the polymer backbone.

    Backbone links are told apart by their atoms rather than by their residue
    names, so a modified residue's peptide bonds are excluded too.
    """
    links = set()
    for i, j, _order in atom_array.bonds.as_array():
        key_i = (str(atom_array.chain_id[i]), int(atom_array.res_id[i]))
        key_j = (str(atom_array.chain_id[j]), int(atom_array.res_id[j]))
        if key_i == key_j:
            continue
        atom_i = str(atom_array.atom_name[i])
        atom_j = str(atom_array.atom_name[j])
        if (atom_i, atom_j) in BACKBONE_LINKS or (atom_j, atom_i) in BACKBONE_LINKS:
            continue
        links.add(
            (str(atom_array.res_name[i]), atom_i, str(atom_array.res_name[j]), atom_j)
        )
    return links


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_fixture_declares_its_covalent_links(fixture):
    """Guards the fixtures: the attachment bonds survive trimming."""
    stem = FIXTURES[fixture]
    assert cross_residue_links(structure(stem)) == EXPECTED_LINKS[stem]


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_attachment_atoms_are_detected(fixture):
    stem = FIXTURES[fixture]
    found = {
        lig.res_name: sorted(lig.connection_atom_names or [])
        for lig in _detect_nonstandard_residues(
            structure(stem), default_canonical_ordering()
        )
    }
    for name, atoms in attachments(stem).items():
        assert found.get(name) == atoms, (name, found.get(name))
