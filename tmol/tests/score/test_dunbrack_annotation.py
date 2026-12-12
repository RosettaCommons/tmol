"""Host Dunbrack metadata can be reused without retaining device resolvers."""

from dataclasses import fields

import numpy as np
import torch

from tmol.score import DunbrackEnergyTerm


def test_host_annotations_use_database_identity_across_devices(
    fresh_default_packed_block_types, default_database, torch_device
):
    cpu = DunbrackEnergyTerm(default_database, device=torch.device("cpu"))
    target = DunbrackEnergyTerm(default_database, device=torch_device)
    for block in fresh_default_packed_block_types.active_block_types:
        expected = cpu.setup_block_type(block)
        # Independently compute device-resolver indices before claiming reuse.
        independent = target._create_block_attrs(block)
        for field in fields(expected):
            np.testing.assert_array_equal(
                getattr(independent, field.name), getattr(expected, field.name)
            )
        assert target.setup_block_type(block) is expected
        snapshot = block._dunbrack_annotation.snapshot_host()
        assert len(snapshot) == 1
        assert snapshot[0][0][0] is default_database.scoring.dun
        assert len(snapshot[0][0]) == 1
    # Packed annotation keys remain tied to the device-local resolver.
    assert target._annotation_key.sources[0]() is target.global_params
