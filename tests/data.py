"""Fixture paths and readers shared by both frontend test suites."""

import io
from pathlib import Path

import zstandard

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
        raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read()
    return raw.decode()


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
