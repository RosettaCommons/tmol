"""Fixture paths and readers shared by both frontend test suites."""

import io
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "tmol/tests/data"
COMT_MOL2 = DATA / "ligand_test/ligand_ground_truth/mol2/comt_2.mol2"


def data_path(*parts: str) -> Path:
    """Absolute path to a file/dir under ``tmol/tests/data``."""
    return DATA.joinpath(*parts)


def read_text(path) -> str:
    """Read a text fixture, transparently decompressing ``.zst`` files."""
    path = Path(path)
    if path.suffix == ".zst" and not path.exists():
        path = path.with_suffix("")
    raw = path.read_bytes()
    if path.suffix == ".zst":
        import zstandard

        raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read()
    return raw.decode()


def load_structure(directory, name):
    """Read all models with their experimental occupancies and B factors."""
    from biotite.structure.io import load_structure as read

    return read(data_path(directory, name), extra_fields=["occupancy", "b_factor"])


def _register_fixtures(specs, loader, *, scope="function"):
    def make(args):
        def _fixture():
            return loader(*args)

        return _fixture

    for name, *args in specs:
        fn = make(args)
        fn.__name__ = fn.__qualname__ = name
        globals()[name] = pytest.fixture(scope=scope)(fn)


def _load_atom_array(directory, name):
    from tmol_core.io import atom_array_from_file

    return atom_array_from_file(data_path(directory, name))


_register_fixtures(
    (
        ("ubq_pdb", "pdb", "1ubq.pdb"),
        ("disulfide_pdb", "pdb", "3plc.pdb"),
        ("pdb_1r21", "pdb", "1R21.pdb"),
        ("dna_pdb", "pdb", "1bna.pdb"),
        ("rna_pdb", "pdb", "3zp8.pdb"),
        ("protein_dna_pdb", "pdb", "1ysa.pdb"),
    ),
    lambda *parts: read_text(data_path(*parts)),
    scope="session",
)
_register_fixtures(
    (
        ("biotite_1ubq", "pdb", "1ubq.pdb"),
        ("biotite_1ubq_err", "pdb", "1ubq_err.pdb"),
        ("biotite_1ubq_cif", "cif", "1UBQ.cif"),
        ("biotite_1r21", "pdb", "1R21.pdb"),
        ("biotite_1bl8", "pdb", "1BL8.pdb"),
        ("biotite_dna", "pdb", "1bna.pdb"),
        ("biotite_protein_dna", "pdb", "1ysa.pdb"),
    ),
    lambda *parts: load_structure(*parts),
)
_register_fixtures(
    (
        ("cif_184l_with_i4b", "cif", "184l__1__1.A__1.E.cif"),
        ("cif_155c_with_hem", "cif", "155c__1__1.A__1.B.cif"),
        ("cif_1a25_with_pse", "cif", "1a25__1__1.B__1.I.cif"),
    ),
    _load_atom_array,
)
del _register_fixtures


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
        "".join(lines[a - 1 : b - 1]) for a, b in windows
    )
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
def systems_bysize():
    specs = ((40, "5uoi"), (75, "2mtq"), (150, "5yzf"), (300, "6f8b"), (600, "5m4a"))
    return {
        n: read_text(data_path("pdb", f"bysize_{n:03d}_res_{p}.pdb")) for n, p in specs
    }


def unpack_pdbbind(tmp_path, name):
    """A fixture decompressed under its own name, for readers that go by suffix."""
    import zstandard

    path = tmp_path / name.removesuffix(".zst")
    path.write_bytes(
        zstandard.decompress(data_path("pdbbind_regressions", name).read_bytes())
    )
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

    return pdbx.get_structure(
        pdbx.CIFFile.read(io.StringIO(read_text(path))), model=1, **kwargs
    )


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


def ubiquitin_pair_entries(two, offsets):
    """Sparse pair coordinates and values in the recorded rotamer order."""
    import itertools
    import numpy as np

    entries, energies = [], []
    for p, row in enumerate(offsets):
        for i, j in itertools.combinations(range(len(row)), 2):
            table = two.get(f"{i + 1}-{j + 1}")
            if table is not None:
                a, b = np.indices(table.shape, dtype=np.int32).reshape(2, -1)
                entries.append((np.full_like(a, p), row[i] + a, row[j] + b))
                energies.append(table.ravel())
    return np.concatenate(entries, axis=1), np.concatenate(energies)
