"""Torch-specific device, block annotation and cache lifetime contracts."""

import attr
import pytest
import torch

from tests.core.database import lysine
from tests.scientific.score import scaled_genbonded
from tests.scientific.execution import prepare_torch_term
from tmol import extended_pose_stack_from_sequences
from tmol.score import GenBondedEnergyTerm


def test_smoke(default_database, torch_device: torch.device):
    genbonded_energy = GenBondedEnergyTerm(
        param_db=default_database, device=torch_device
    )

    assert genbonded_energy.device == torch_device


def test_annotate_restypes(
    fresh_default_packed_block_types, default_database, torch_device
):
    genbonded_energy = GenBondedEnergyTerm(
        param_db=default_database, device=torch_device
    )
    pbt = fresh_default_packed_block_types

    for bt in pbt.active_block_types:
        genbonded_energy.setup_block_type(bt)
        assert hasattr(bt, "genbonded_intra_subgraphs")
        assert hasattr(bt, "genbonded_intra_params")
        assert hasattr(bt, "genbonded_atom_type_hierarchy")

    genbonded_energy.setup_packed_block_types(pbt)
    assert hasattr(pbt, "genbonded_atom_is_rosetta")
    assert hasattr(pbt, "genbonded_conn_scored_elsewhere")
    assert pbt.genbonded_atom_is_rosetta.device == torch_device


@pytest.mark.parametrize("reference", ["missing_type", "HN", "C*", ""])
def test_invalid_reference_is_rejected(default_database, reference):
    term = GenBondedEnergyTerm(default_database, device=torch.device("cpu"))
    bt = lysine(default_database.chemical, {"CE": reference})
    for _ in range(2):
        with pytest.raises(ValueError, match="LYS atom CE: invalid genbonded_type"):
            term.setup_block_type(bt)
        assert not hasattr(bt, "genbonded_intra_subgraphs")


def test_block_annotation_tracks_ownership_and_elements(default_database):
    bt = lysine(default_database.chemical, {"CE": "CS2"})
    base = GenBondedEnergyTerm(default_database, device=torch.device("cpu"))
    generic = GenBondedEnergyTerm(
        scaled_genbonded(default_database, 1.0), device=torch.device("cpu")
    )
    base.setup_block_type(bt)
    assert len(bt.genbonded_intra_subgraphs) == 0
    generic.setup_block_type(bt)
    assert len(bt.genbonded_intra_subgraphs) > 0
    base.setup_block_type(bt)
    assert len(bt.genbonded_intra_subgraphs) == 0
    wrong_elements = attr.evolve(
        default_database,
        chemical=attr.evolve(
            default_database.chemical,
            atom_types=tuple(
                attr.evolve(a, element="N") if a.name == "CS2" else a
                for a in default_database.chemical.atom_types
            ),
        ),
    )
    term = GenBondedEnergyTerm(wrong_elements, device=torch.device("cpu"))
    for _ in range(2):
        with pytest.raises(ValueError, match="invalid genbonded_type"):
            term.setup_block_type(bt)


def test_database_tables_are_shared_bounded_and_do_not_retain_owner(
    default_database, torch_device, monkeypatch
):
    import gc
    import weakref
    import tmol.score.genbonded._genbonded_energy_term as implementation

    cache = implementation.WeakIdentityLRU(2)
    monkeypatch.setattr(implementation, "_INTER_TABLE_CACHE", cache)
    pose = extended_pose_stack_from_sequences(["KK"], device=torch_device)
    other = extended_pose_stack_from_sequences(["KKK"], device=torch_device)
    databases = [scaled_genbonded(default_database, f) for f in (1.0, 2.0, 3.0)]
    refs = [weakref.ref(d.scoring.genbonded) for d in databases]
    modules = []
    for database in databases:
        term = GenBondedEnergyTerm(database, device=torch_device)
        prepare_torch_term(term, pose)
        first = term.setup_packed_block_types(pose.packed_block_types)[-4:]
        prepare_torch_term(term, other)
        second = term.setup_packed_block_types(other.packed_block_types)[-4:]
        assert all(a is b for a, b in zip(first, second))
        modules.append(term.render_whole_pose_scoring_module(pose))
    assert len(cache) == 2
    # Annotation and rendered tensors may live longer than the source database.
    del database, databases, term
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert len(cache) == 0
    energies = [m(pose.coords) for m in modules]
    for factor, energy in enumerate(energies, 1):
        torch.testing.assert_close(energy, energies[0] * factor, atol=1e-4, rtol=1e-5)
