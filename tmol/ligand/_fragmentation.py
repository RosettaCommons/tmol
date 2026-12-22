"""Re-export unified ligand fragmentation runtime over ``tmol_core``."""

from __future__ import annotations

from tmol_core.ligand import _fragmentation as _core
from tmol_core.ligand._fragmentation import FragmentedLigandPoseMapping  # noqa: F401
from tmol_core.ligand.fragment_imposition import (  # noqa: F401
    apply_fragment_connections_to_pose as _apply_fragment_connections,
    build_split_block_mapping_for_pose as _build_split_block_mapping,
    recombine_fragmented_ligands_for_pose as recombine_fragmented_ligands,
    unsplit_pose_stack as _unsplit_pose_stack,
)
from tmol_core.ligand.fragment_reconstruction import (  # noqa: F401
    _unsplit_build_coords,
    _unsplit_group_entries,
    _unsplit_old_to_new,
    _unsplit_per_pose_blocks,
)
from tmol_core.runtime import get_runtime


def __getattr__(name):
    return getattr(_core, name)


def _unsplit_connections(*args):
    from tmol_core.ligand.fragment_reconstruction import _unsplit_connections as core_fn

    return get_runtime("torch").from_numpy(core_fn(*args), device=args[-1])


def _unsplit_chain_and_pdb(*args):
    from tmol_core.ligand.fragment_reconstruction import (
        _unsplit_chain_and_pdb as core_fn,
    )

    chain, pdb = core_fn(*args)
    return get_runtime("torch").from_numpy(chain, device=args[-1]), pdb
