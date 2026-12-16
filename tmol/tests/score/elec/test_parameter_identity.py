"""Torch electrostatics resolver and annotation cache lifetime."""

import gc
import weakref

from tmol import extended_pose_stack_from_sequences
from tmol.score.elec._params import ElecParamResolver
from tests.scientific.execution import setup_torch_term
from tests.scientific.score.elec import isolated_charge_database


def test_construct_elec_param_resolver_smoke(default_database, torch_device):
    params = ElecParamResolver.from_database(
        default_database.scoring.elec, torch_device
    )
    assert params is not None


def test_charge_switch_reuses_geometry_with_bounded_database_lifetime(
    default_database, torch_device
):
    pose = extended_pose_stack_from_sequences(["AA", "AAA"], device=torch_device)
    pbt = pose.packed_block_types
    owners, charges = [], []
    geometry = None
    for i in range(40):
        database = isolated_charge_database(default_database, 0.5 + 0.01 * i)
        term = setup_torch_term("ElecEnergyTerm", database, pose)
        params = term.setup_packed_block_types(pbt)
        owners.append(weakref.ref(database.scoring.elec))
        charges.append(weakref.ref(params.charges))
        if geometry is None:
            geometry = (params.inter, params.intra, params.block_geometry)
        else:
            assert params.inter is geometry[0] and params.intra is geometry[1]
            assert all(a is b for a, b in zip(params.block_geometry, geometry[2]))
        del term, database, params
    gc.collect()
    assert all(owner() is None for owner in owners)
    assert sum(charge() is not None for charge in charges) == 2
    assert len(pbt._elec_annotation) == 2
