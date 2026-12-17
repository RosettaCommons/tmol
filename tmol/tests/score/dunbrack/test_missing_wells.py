"""Missing wells must use the same representative in either handedness."""

import attr
import torch

from tmol.database.scoring._mirrored_dunbrack import _mirror_rotameric_library
from tmol.score.dunbrack._params import DunbrackParamResolver


def test_missing_well_lookup_preserves_mirrors_and_defined_rows(
    default_database, torch_device
):
    database = default_database.scoring.dun
    for library in database.rotameric_libraries:
        data = library.rotameric_data
        # Names are deliberately uninformative; reflection follows metadata.
        mirrored = attr.evolve(_mirror_rotameric_library(library), table_name="mirror")
        subset = attr.evolve(
            database,
            rotameric_libraries=(library, mirrored),
            semi_rotameric_libraries=(),
        )
        rot, _, all_chi = DunbrackParamResolver._create_rotind2tableinds(
            subset, torch_device
        )
        n = 3 ** data.rotamers.shape[1]
        assert bool((rot >= 0).all())
        assert bool((rot < data.rotamers.shape[0]).all())
        torch.testing.assert_close(rot[:n], rot[n:].flip(0))
        torch.testing.assert_close(rot, all_chi)
        strides = 3 ** torch.arange(data.rotamers.shape[1] - 1, -1, -1)
        indices = ((data.rotamers - 1) * strides).sum(1).to(torch_device)
        torch.testing.assert_close(
            rot[indices],
            torch.arange(data.nrotamers(), dtype=rot.dtype, device=torch_device),
        )
        aliases = data.rotamer_alias
        if aliases.numel():
            source, target = aliases.chunk(2, dim=1)
            source = ((source - 1) * strides).sum(1).long().to(torch_device)
            target = ((target - 1) * strides).sum(1).long().to(torch_device)
            torch.testing.assert_close(rot[source], rot[target])
