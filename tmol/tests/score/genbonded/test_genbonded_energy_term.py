"""Torch-specific device, block annotation and cache lifetime contracts."""

import attr
import pytest
import torch

from tests.core.database import lysine
from tests.scientific.score import scaled_genbonded
from tests.scientific.execution import prepare_torch_term
from tmol import extended_pose_stack_from_sequences
from tmol.score import GenBondedEnergyTerm
from tmol_core.scoring.genbonded import GenBondedPreparation


def test_annotate_restypes(
    fresh_default_packed_block_types, default_database, torch_device
):
    genbonded_energy = GenBondedEnergyTerm(
        param_db=default_database, device=torch_device
    )
    pbt = fresh_default_packed_block_types

    tables = genbonded_energy.setup_packed_block_types(pbt)
    assert hasattr(pbt, "_genbonded_annotation")
    assert all(t.device == torch_device for t in tables)


def test_block_annotation_tracks_ownership_and_elements(default_database):
    bt = lysine(default_database.chemical, {"CE": "CS2"})

    def subgraphs(database):
        prep = GenBondedPreparation(database.chemical, database.scoring.genbonded)
        return prep.prepare_block(bt)[0]

    assert len(subgraphs(default_database)) == 0
    assert len(subgraphs(scaled_genbonded(default_database, 1.0))) > 0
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
    for _ in range(2):
        with pytest.raises(ValueError, match="invalid genbonded_type"):
            subgraphs(wrong_elements)


def test_rendered_modules_do_not_retain_database(default_database, torch_device):
    import gc
    import weakref

    pose = extended_pose_stack_from_sequences(["KK"], device=torch_device)
    other = extended_pose_stack_from_sequences(["KKK"], device=torch_device)
    databases = [scaled_genbonded(default_database, f) for f in (1.0, 2.0, 3.0)]
    refs = [weakref.ref(d.scoring.genbonded) for d in databases]
    modules = []
    for database in databases:
        term = GenBondedEnergyTerm(database, device=torch_device)
        prepare_torch_term(term, pose)
        prepare_torch_term(term, other)
        modules.append(term.render_whole_pose_scoring_module(pose))
    # Annotation and rendered tensors may live longer than the source database.
    del database, databases, term
    gc.collect()
    assert all(ref() is None for ref in refs)
    energies = [m(pose.coords) for m in modules]
    for factor, energy in enumerate(energies, 1):
        torch.testing.assert_close(energy, energies[0] * factor, atol=1e-4, rtol=1e-5)
