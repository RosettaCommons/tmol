"""The framework-neutral dataset must preserve historical scoring inputs."""

from pathlib import Path
import shutil

import numpy as np
import torch

from tmol.database.scoring import ScoringDatabase
from tmol.database.scoring._content_hash import _content_hash
from tmol_core.data import scoring_directory
from tmol_core.database.numpy_libraries import NumPyScoringDatabase


def test_legacy_and_portable_tables_match(tmp_path):
    legacy = Path(__file__).parents[3] / "database/default/scoring"
    for path in scoring_directory().glob("*.yaml"):
        shutil.copyfile(path, tmp_path / path.name)
    for name in ("rama.zip", "omega_bbdep.zip", "dunbrack.bin"):
        shutil.copyfile(legacy / name, tmp_path / name)
    old = ScoringDatabase.from_file(tmp_path)
    current = ScoringDatabase.from_file()
    numpy = NumPyScoringDatabase.from_file()
    for key in ("rama", "omega_bbdep", "dun"):
        # Compare every array, dtype and lookup, including variant mappings.
        original = _content_hash(getattr(old, key))
        assert _content_hash(getattr(current, key)) == original
        assert _content_hash(getattr(numpy, key)) == original


def test_torch_storage_cannot_mutate_portable_tables():
    from tmol.database.scoring import _torch_record

    host = NumPyScoringDatabase.from_file().rama.rama_tables[0]
    assert not host.table.flags.writeable
    expected = host.table.copy()
    table = _torch_record(host)
    assert table.table.device == torch.device("cpu")
    table.table.zero_()
    np.testing.assert_array_equal(host.table, expected)
