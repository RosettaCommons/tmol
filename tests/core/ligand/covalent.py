"""Expected non-backbone links in the three covalent component fixtures."""

from tests.data import data_path
from tmol_core.io import atom_array_from_file

AMINO_ACIDS = frozenset(
    "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR "
    "TRP TYR VAL".split()
)

FIXTURES = {
    "nglycan_tree": "nglycan_tree_1ax2",
    "oglycan_sia": "oglycan_sia_1g1s",
    "lys_ligand": "lys_biotin_1bdo",
}

EXPECTED_LINKS = {
    "nglycan_tree_1ax2": {
        ("ASN", "ND2", "NAG", "C1"),
        ("NAG", "O4", "NAG", "C1"),
        ("NAG", "O3", "FUC", "C1"),
        ("NAG", "O4", "BMA", "C1"),
        ("BMA", "O2", "XYP", "C1"),
        ("BMA", "O3", "MAN", "C1"),
        ("BMA", "O6", "MAN", "C1"),
        ("NDG", "O4", "GAL", "C1"),
    },
    "oglycan_sia_1g1s": {
        ("THR", "OG1", "NGA", "C1"),
        ("NGA", "O6", "NAG", "C1"),
        ("NGA", "O3", "GAL", "C1"),
        ("NAG", "O4", "GAL", "C1"),
        ("NAG", "O3", "FUC", "C1"),
        ("GAL", "O3", "SIA", "C2"),
    },
    "lys_biotin_1bdo": {
        ("LYS", "NZ", "BTN", "C11"),
    },
}


def structure(stem):
    return atom_array_from_file(data_path("covalent_fixtures", stem + ".cif"))


def attachments(stem):
    """Ligand connection sites implied by the independently specified links."""
    result = {}
    for left, a, right, b in EXPECTED_LINKS[stem]:
        for residue, atom in ((left, a), (right, b)):
            if residue not in AMINO_ACIDS:
                result.setdefault(residue, set()).add(atom)
    return {name: sorted(sites) for name, sites in result.items()}
