"""CCD components and noncanonical polymer fixtures used by both test suites."""

import biotite.structure as struc
import biotite.structure.info as info
import numpy

from tests.data import data_path
from tmol_core.io import atom_array_from_file

UNDEFINED_CODE = "X_"  # A component ID no dictionary defines.


def ncaa_structure(stem: str) -> struc.AtomArray:
    return atom_array_from_file(data_path("ncaa_fixtures", f"{stem}.cif"))


def first_residue(atom_array: struc.AtomArray, res_name: str) -> struc.AtomArray:
    """The first instance of ``res_name`` in ``atom_array``."""
    matches = numpy.nonzero(atom_array.res_name == res_name)[0]
    assert len(matches) > 0, f"{res_name} not present in fixture"
    start = matches[0]
    mask = (
        (atom_array.res_name == res_name)
        & (atom_array.res_id == atom_array.res_id[start])
        & (atom_array.chain_id == atom_array.chain_id[start])
    )
    return atom_array[mask]


# code -> (what the backbone is, whether it is an unmodified alpha backbone,
#          the atoms that bond to the neighbouring residues)
#
# The connection atoms are what a structure supplies and a bare component does
# not. Gamma-glutamate is the case that needs them: it carries an intact alpha
# fragment, and only the fact that the chain runs through CD says the residue
# is not an alpha amino acid.
BACKBONE_CLASSES: dict[str, tuple[str, bool, frozenset]] = {
    "MLE": ("N-methylated alpha (N-methylleucine)", False, frozenset({"N", "C"})),
    "SAR": (
        "peptoid, N-substituted glycine (sarcosine)",
        False,
        frozenset({"N", "C"}),
    ),
    "B3K": ("beta amino acid (beta-lysine)", False, frozenset({"N", "C"})),
    "FGA": (
        "gamma-linked peptide (gamma-D-glutamate)",
        False,
        frozenset({"N", "CD"}),
    ),
    "HAO": (
        "peptide-like, no amino-acid backbone at all",
        False,
        frozenset({"N", "C"}),
    ),
    "AC5": (
        "alpha, disubstituted at CA (aminocyclopentanecarboxylate)",
        True,
        frozenset({"N", "C"}),
    ),
    "HYP": (
        "alpha, ring closed onto N (hydroxyproline)",
        True,
        frozenset({"N", "C"}),
    ),
}


def adjacency(atom_array):
    names = {i: str(n) for i, n in enumerate(atom_array.atom_name)}
    adj: dict[str, set[str]] = {}
    for i, j, _order in atom_array.bonds.as_array():
        adj.setdefault(names[i], set()).add(names[j])
        adj.setdefault(names[j], set()).add(names[i])
    return adj


def _leaving_group(atom_array, connection_atom: str) -> set[str]:
    """Atoms the CCD carries that a residue in a chain gives up at this atom.

    A component is defined as the free molecule, so each connection point still
    holds what the peptide bond would displace: a proton on the amine, a
    hydroxyl on the acid. Which one depends on the atom the chain leaves from,
    and gamma-glutamate makes that concrete -- it links through CD, so its
    alpha carboxyl keeps its OXT.
    """
    adj = adjacency(atom_array)
    element = {str(n): str(e) for n, e in zip(atom_array.atom_name, atom_array.element)}
    neighbours = sorted(adj.get(connection_atom, ()))
    if element.get(connection_atom) == "N":
        protons = [n for n in neighbours if element.get(n) == "H"]
        return {protons[-1]} if protons else set()
    for neighbour in neighbours:
        if element.get(neighbour) != "O":
            continue
        protons = [n for n in adj.get(neighbour, ()) if element.get(n) == "H"]
        if protons:
            return {neighbour, *protons}
    return set()


def connection_atoms(code: str) -> frozenset:
    return BACKBONE_CLASSES[code][2]


def internal_residue(code: str):
    """A CCD component as it appears mid-chain, with its bond table."""
    atom_array = info.residue(code)
    atom_array.res_name[:] = code
    dropped: set[str] = set()
    for connection_atom in BACKBONE_CLASSES[code][2]:
        dropped |= _leaving_group(atom_array, connection_atom)
    keep = ~numpy.isin(atom_array.atom_name, sorted(dropped))
    return atom_array[keep]


def terminal_residue(code: str, connection_atom: str):
    """A component as it appears at a chain end: one connection open, one intact."""
    atom_array = info.residue(code)
    atom_array.res_name[:] = code
    dropped = _leaving_group(atom_array, connection_atom)
    return atom_array[~numpy.isin(atom_array.atom_name, sorted(dropped))]


def nucleotide(code: str, drop=()):
    """A CCD component as it appears mid-chain, with its bond table."""
    component = info.residue(code)
    component.res_name[:] = code
    leaving = ["OP3", "HOP3", "HO3'", "HO5'", *drop]
    return component[~numpy.isin(component.atom_name, leaving)]


# 3C3G resolves no sidechain for B3K, so a residue type built from its atoms
# alone would be a different, shorter molecule -- the pipeline protonates the
# truncation rather than leaving it open. What the residue actually is has to
# come from somewhere else, and there are three sources in decreasing
# authority: the file's own chem_comp_atom/chem_comp_bond, the component
# dictionary, and nothing at all.
TRUNCATED = ("B3K", 25, 4)


def serine_bonded_to_boronate():
    """A serine whose OG carries a boronic acid: tmol has no boron atom type."""
    serine = info.residue("SER")
    serine = serine[serine.element != "H"]
    serine.chain_id[:] = "A"
    serine.res_id[:] = 1

    boronate = serine[:3].copy()
    boronate.atom_name = numpy.array(["B", "O1", "O2"])
    boronate.element = numpy.array(["B", "O", "O"])
    boronate.res_name[:] = "BXX"
    boronate.res_id[:] = 2
    boronate.hetero[:] = True
    boronate.coord = serine.coord[serine.atom_name == "OG"] + numpy.array(
        [[1.5, 0.0, 0.0], [2.2, 1.2, 0.0], [2.2, -1.2, 0.0]]
    )
    boronate.bonds = struc.BondList(3, numpy.array([[0, 1, 1], [0, 2, 1]]))

    array = serine + boronate
    og = int(numpy.flatnonzero(array.atom_name == "OG")[0])
    boron = int(numpy.flatnonzero(array.element == "B")[0])
    array.bonds.add_bond(og, boron, struc.BondType.SINGLE)
    return array
