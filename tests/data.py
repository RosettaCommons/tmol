"""Fixture paths and readers shared by both frontend test suites."""

import io
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "tmol/tests/data"
COMT_MOL2 = DATA / "ligand_test/ligand_ground_truth/mol2/comt_2.mol2"


def data_path(*parts: str) -> Path:
    """Absolute path to a file/dir under ``tmol/tests/data``.

    Anchored to this package's own location, so it is robust to test modules
    moving between directories (unlike ``Path(__file__).parent.parent / ...``
    in a test file, which breaks if the file's depth changes).
    """
    return DATA.joinpath(*parts)


def read_text(path) -> str:
    """Read a text fixture, transparently decompressing ``.zst`` files.

    A ``.zst`` path falls back to the plain file when the repository keeps that
    fixture uncompressed (the tutorials download a few as plain files).
    """
    path = Path(path)
    if path.suffix == ".zst" and not path.exists():
        path = path.with_suffix("")
    raw = path.read_bytes()
    if path.suffix == ".zst":
        import zstandard

        raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read()
    return raw.decode()


def tile_examples(first_tile):
    """Known tile-local offsets and input positions for tiles of width eight."""
    dense = [0, 1, 2, 3, 4, 5, 8, 10, 11, 12, 13]
    sparse = first_tile + [8, 10, 11]
    n = len(first_tile)
    head = first_tile + [-1] * (8 - n)
    args = head + [n, n + 1, n + 2] + [-1] * 5
    local = [0, 1, 2, 3, 4, 5, -1, -1, 0, 2, 3, 4, 5, -1, -1, -1]
    mixed = [1, 4] + [-1] * 6 + [0, 3] + [-1] * 6
    positions = [0, 1, 2, 3, 4, 5, -1, -1, 6, 7, 8, 9, 10, -1, -1, -1]
    return pytest.mark.parametrize(
        "indices, return_args, limit, padded, counts",
        [
            (dense, False, None, local, [6, 5]),
            (sparse, False, None, head + [0, 2, 3] + [-1] * 5, [n, 3]),
            (dense, True, None, positions, [6, 5]),
            (sparse, True, None, args, [n, 3]),
            (sparse, True, 20, args + [-1] * 8, [n, 3, 0]),
            ([10, 5, -1, 8, 2], True, None, mixed, [2, 2]),
        ],
        ids=["local", "local-sparse", "args", "args-sparse", "args-trailing", "mixed"],
    )


def load_structure(directory, name):
    """Read all models with their experimental occupancies and B factors."""
    from biotite.structure.io import load_structure as read

    return read(data_path(directory, name), extra_fields=["occupancy", "b_factor"])


@pytest.fixture(scope="session")
def ubq_pdb():
    return read_text(data_path("pdb", "1ubq.pdb"))


@pytest.fixture(scope="session")
def disulfide_pdb():
    return read_text(data_path("pdb", "3plc.pdb"))


@pytest.fixture(scope="session")
def pdb_1r21():
    return read_text(data_path("pdb", "1R21.pdb"))


@pytest.fixture
def pertuzumab_and_nearby_erbb2_pdb_and_segments():
    """Both antibody chains and eight disconnected segments of the antigen."""
    import numpy as np

    lines = read_text(data_path("pdb", "1s78.pdb")).splitlines(keepends=True)
    windows = (
        (924, 945),
        (1151, 1176),
        (1724, 1753),
        (1804, 1924),
        (1984, 2035),
        (2107, 2158),
        (2173, 2221),
        (2297, 2360),
    )
    pdb = "".join(lines[4278:]) + "".join(
        "".join(lines[start - 1 : stop - 1]) for start, stop in windows
    )
    # Leave each antigen segment open at both ends, without terminal patches.
    ends = np.cumsum([214 + 222, 3, 3, 3, 15, 7, 8, 6, 9])
    gaps = np.zeros((1, ends[-1], 2), bool)
    gaps[0, ends[:-1], 0] = gaps[0, ends[1:] - 1, 1] = True
    return pdb, gaps


@pytest.fixture(scope="session")
def pertuzumab_pdb():
    """Chains C and D of the HER2–pertuzumab complex."""
    return "".join(
        line
        for line in read_text(data_path("pdb", "1s78.pdb")).splitlines(keepends=True)
        if line[21:22] in ("C", "D")
    )


@pytest.fixture(scope="session")
def dna_pdb():
    # 1BNA, the Dickerson dodecamer: two DNA chains, no protein.
    # Waters stripped and hydrogens added by Rosetta.
    return read_text(data_path("pdb", "1bna.pdb"))


@pytest.fixture(scope="session")
def rna_pdb():
    # 3ZP8, the full-length hammerhead ribozyme: chain A residues 2-43, a
    # single 42-nt RNA strand. The 5' GDP cap, the sodium ions, waters, and
    # chain B (which carries a 2'-O-methyl C and a deoxy C) are stripped.
    # Hydrogens added by Rosetta.
    return read_text(data_path("pdb", "3zp8.pdb"))


@pytest.fixture(scope="session")
def protein_dna_pdb():
    # 1YSA, the GCN4 bZIP dimer bound to DNA: two DNA chains and two protein
    # chains. Waters stripped and hydrogens added by Rosetta.
    return read_text(data_path("pdb", "1ysa.pdb"))


@pytest.fixture(scope="session")
def systems_bysize():
    return {
        40: read_text(data_path("pdb", "bysize_040_res_5uoi.pdb")),
        75: read_text(data_path("pdb", "bysize_075_res_2mtq.pdb")),
        150: read_text(data_path("pdb", "bysize_150_res_5yzf.pdb")),
        300: read_text(data_path("pdb", "bysize_300_res_6f8b.pdb")),
        600: read_text(data_path("pdb", "bysize_600_res_5m4a.pdb")),
    }


@pytest.fixture
def biotite_1ubq():
    return load_structure("pdb", "1ubq.pdb")


@pytest.fixture
def biotite_1ubq_err():
    return load_structure("pdb", "1ubq_err.pdb")


@pytest.fixture
def biotite_1ubq_cif():
    return load_structure("cif", "1UBQ.cif")


@pytest.fixture
def biotite_1r21():
    return load_structure("pdb", "1R21.pdb")


@pytest.fixture
def biotite_1bl8():
    return load_structure("pdb", "1BL8.pdb")


@pytest.fixture
def biotite_dna():
    return load_structure("pdb", "1bna.pdb")


@pytest.fixture
def biotite_protein_dna():
    return load_structure("pdb", "1ysa.pdb")


@pytest.fixture
def cif_184l_with_i4b():
    from tmol_core.io import atom_array_from_file

    return atom_array_from_file(data_path("cif", "184l__1__1.A__1.E.cif"))


@pytest.fixture
def cif_155c_with_hem():
    from tmol_core.io import atom_array_from_file

    return atom_array_from_file(data_path("cif", "155c__1__1.A__1.B.cif"))


@pytest.fixture
def cif_1a25_with_pse():
    from tmol_core.io import atom_array_from_file

    return atom_array_from_file(data_path("cif", "1a25__1__1.B__1.I.cif"))


def unpack_pdbbind(tmp_path, name):
    """A fixture decompressed under its own name, for readers that go by suffix."""
    import zstandard

    path = tmp_path / name.removesuffix(".zst")
    fixture = data_path("pdbbind_regressions", name)
    path.write_bytes(zstandard.decompress(fixture.read_bytes()))
    return path


def gapped_dipeptide():
    """A two-residue structure with a bond spanning a geometry gap."""
    import biotite.structure as struc
    from biotite.structure.io.pdb import PDBFile
    import numpy as np

    atoms = PDBFile.read(data_path("pdb", "1ubq.pdb")).get_structure(model=1)
    atoms = atoms[(atoms.chain_id == "A") & (atoms.res_id <= 2)]
    atoms.coord[atoms.res_id == 2] += [20, 0, 0]
    atoms.bonds = struc.connect_via_residue_names(atoms)
    carbon = int(np.flatnonzero((atoms.res_id == 1) & (atoms.atom_name == "C"))[0])
    nitrogen = int(np.flatnonzero((atoms.res_id == 2) & (atoms.atom_name == "N"))[0])
    return atoms, carbon, nitrogen


def load_cif_structure(path, **kwargs):
    """First model of a (possibly ``.zst``-compressed) CIF as an ``AtomArray``."""
    import biotite.structure.io.pdbx as pdbx

    cif = pdbx.CIFFile.read(io.StringIO(read_text(path)))
    structure = pdbx.get_structure(cif, model=1, **kwargs)
    return structure


def term_baseline(term_class, test, *, update=None):
    """Read the ordered term, pose and optional residue axes from a score fixture."""
    import numpy as np
    import yaml

    def values(node):
        return (
            [values(item) for item in node.values()] if isinstance(node, dict) else node
        )

    def labels(array, axes=("term", "pose", "res", "res")):
        if not array.ndim:
            return float(array)
        return {f"{axes[0]}{i}": labels(row, axes[1:]) for i, row in enumerate(array)}

    path = data_path("term_baselines", term_class, f"{test}.yaml")
    if update is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(labels(update), sort_keys=False))
    return np.array(values(yaml.safe_load(path.read_text())))


def ubiquitin_interaction_graph():
    """Reference one-body and two-body rotamer energies for 1UBQ."""
    import pickle

    with data_path("pack", "1ubq_ig").open("rb") as stream:
        return pickle.load(stream)
