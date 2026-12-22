"""The binary scoring databases hold CPU tensors and load onto the CPU.

torch.save records each tensor's device and torch.load restores it, ignoring
PyTorch's default device. The shipped files must therefore hold CPU tensors,
and the converters that write them must build CPU tensors even under a GPU
default device.
"""

from concurrent.futures import ThreadPoolExecutor
import os
import pickle
import zipfile

import attr
import pytest
import torch

import tmol.database.scoring
from tmol.support.scoring._add_symmetric_gly_tables import (
    OMEGA_TABLES,
    RAMA_TABLES,
    _add_omega_tables,
    _add_rama_tables,
)

SCORING_DIR = os.path.join(
    os.path.dirname(tmol.database.scoring.__file__), "..", "default", "scoring"
)
BINARIES = ["dunbrack.bin", "rama.zip", "omega_bbdep.zip"]


class _Anything:
    """Stands in for every class in a pickle, so only storages are inspected."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass

    def __call__(self, *args, **kwargs):
        return _Anything()


class _StorageLocations(pickle.Unpickler):
    """Collect the device torch.save recorded for each storage."""

    def __init__(self, file):
        super().__init__(file)
        self.locations = set()

    def find_class(self, module, name):
        return _Anything

    def persistent_load(self, pid):
        # ("storage", storage_type, key, location, numel)
        self.locations.add(pid[3])
        return _Anything()


def _recorded_locations(path):
    with zipfile.ZipFile(path) as archive:
        (data_pkl,) = [n for n in archive.namelist() if n.endswith("/data.pkl")]
        with archive.open(data_pkl) as file:
            unpickler = _StorageLocations(file)
            unpickler.load()
    return unpickler.locations


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif attr.has(type(value)):
        for field in attr.fields(type(value)):
            yield from _tensors(getattr(value, field.name))
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _tensors(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _tensors(item)


@pytest.mark.parametrize("name", BINARIES)
def test_shipped_binary_records_only_cpu_storages(name):
    assert _recorded_locations(os.path.join(SCORING_DIR, name)) == {"cpu"}


def test_concurrent_explicit_reads_keep_torch_aliases():
    from tmol.database.scoring._rama import RamaDatabase

    path = os.path.join(SCORING_DIR, "rama.zip")
    with ThreadPoolExecutor(max_workers=4) as pool:
        tables = list(pool.map(RamaDatabase.from_file, [path] * 8))
    assert all(db.uniq_id == tables[0].uniq_id for db in tables)


def test_loaded_libraries_are_on_cpu_under_other_default_device(default_database):
    scoring = default_database.scoring
    with torch.device("meta"):
        loaded = type(scoring).from_file(SCORING_DIR)
    for library in (loaded.dun, loaded.rama, loaded.omega_bbdep):
        devices = {t.device for t in _tensors(library)}
        assert devices == {torch.device("cpu")}


def test_symmetric_gly_tables_are_built_on_cpu_under_other_default_device(
    default_database,
):
    rama = default_database.scoring.rama
    rama = attr.evolve(
        rama,
        rama_tables=tuple(
            t for t in rama.rama_tables if t.table_id not in RAMA_TABLES.values()
        ),
    )
    omega = default_database.scoring.omega_bbdep
    omega = attr.evolve(
        omega,
        bbdep_omega_tables=tuple(
            t
            for t in omega.bbdep_omega_tables
            if t.table_id not in OMEGA_TABLES.values()
        ),
    )
    with torch.device("meta"):
        rama = _add_rama_tables(rama)
        omega = _add_omega_tables(omega)
    for database in (rama, omega):
        devices = {t.device for t in _tensors(database)}
        assert devices == {torch.device("cpu")}


@pytest.mark.parametrize("library_name", ["dun", "rama", "omega_bbdep"])
def test_cuda_tagged_libraries_are_remapped_to_cpu(
    default_database, library_name, tmp_path, monkeypatch
):
    """Exercise map_location without needing a CUDA device to write the fixture."""
    source = getattr(default_database.scoring, library_name)
    path = tmp_path / f"{library_name}.pt"
    # Only the recorded location changes; the CPU tensor bytes stay real.
    # Restore PyTorch's process-wide registry before invoking the loader.
    with monkeypatch.context() as patch:
        patch.setattr(
            torch.serialization,
            "_package_registry",
            list(torch.serialization._package_registry),
        )
        torch.serialization.register_package(
            0, lambda storage: "cuda:0", lambda storage, location: None
        )
        torch.save(source, path)
    assert _recorded_locations(path) == {"cuda:0"}
    with torch.device("meta"):
        loaded = type(source).from_file(str(path))
    expected = list(_tensors(source))
    actual = list(_tensors(loaded))
    assert len(actual) == len(expected) > 0
    for got, want in zip(actual, expected):
        assert got.device == torch.device("cpu")
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_scoring_database_ignores_forced_unsafe_torch_load(monkeypatch):
    """RF-style process settings must not disable legacy pickle aliases."""
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    scoring = tmol.database.scoring.ScoringDatabase.from_file()
    assert scoring.dun.rotameric_libraries
    assert scoring.rama.rama_tables
    assert scoring.omega_bbdep.bbdep_omega_lookup
