import numpy
import torch

from tmol.types._torch import Tensor
from tmol.pose._pose_stack import PoseStack
from tmol.score._score_function import ScoreFunction
from tmol.pack._packer_task import PackerTask, PackerPalette
from tmol.pack._pack_rotamers import pack_rotamers
from tmol.pack.rotamer.dunbrack._dunbrack_chi_sampler import DunbrackChiSampler
from tmol.pack.rotamer._fixed_aa_chi_sampler import FixedAAChiSampler
from tmol.pack.rotamer._na_chi_sampler import NaChiRotamerSampler
from tmol.chemical import RefinedResidueType


def _atoms_placed_by_samplers(rt: RefinedResidueType, samplers) -> numpy.ndarray:
    """Boolean mask over ``rt``'s atoms that the samplers rebuild.

    A sampler that defines rotamers for ``rt`` places every atom downstream of
    its ``first_sc_atoms_for_rt`` in the residue's kinematic tree; all other
    atoms (the backbone) are copied from the input block. This is the packer's
    own definition of what it keeps and what it rebuilds, and it is
    all-or-nothing per sampler: an observed sidechain atom is rebuilt too.
    """
    from tmol.pack.rotamer._bfs_sidechain import _bfs_sidechain_atoms
    from tmol.pack.rotamer._single_residue_kinforest import (
        _construct_single_residue_kinforest,
    )

    placed = numpy.zeros(rt.n_atoms, dtype=bool)
    for sampler in samplers:
        if sampler is not None and sampler.defines_rotamers_for_residue_type(rt):
            _construct_single_residue_kinforest(rt)
            roots = [
                rt.atom_to_idx[a] for a in sampler.first_sc_atoms_for_residue_type(rt)
            ]
            placed |= _bfs_sidechain_atoms(rt, roots).astype(bool)
    return placed


def _build_missing_sidechains(
    pose_stack: PoseStack,
    sfxn: ScoreFunction,
    dunbrack_sampler: DunbrackChiSampler,
    block_has_missing_atoms: Tensor[torch.bool][:, :],
    optimize_hydrogens: bool = True,
    na_sampler: NaChiRotamerSampler = None,
    has_missing_atoms: bool | None = None,
    seed: int | None = None,
    flip_NHQ: bool = True,
) -> PoseStack:
    """Build missing sidechains and place hydrogens using per-block sampler assignment.

    Assigns samplers on a per-block basis in a single packing run:

    - Blocks with missing non-leaf (heavy) atoms: DunbrackChiSampler +
      FixedAAChiSampler for amino acids, NaChiRotamerSampler for nucleotides.
      The input conformation is not included as a rotamer because the sidechain
      is incomplete.
    - Complete blocks supported by OptHSampler: sample proton chi angles, and
      with flip_NHQ also flip ASN/GLN/HIS and choose the histidine tautomer.
      Otherwise heavy atoms and histidine tautomers stay as they are.
      The two sets are disjoint: NaChiRotamerSampler expands the RNA 2'-OH
      itself, exactly as DunbrackChiSampler expands protein proton chis, so a
      block must never be given both.
    - Complete blocks that OptHSampler cannot change (ALA, GLY, etc.) are
      frozen instead of becoming one-rotamer packing positions.

    When optimize_hydrogens=False the old behavior is preserved: only Dunbrack
    runs for blocks with missing heavy atoms; all other blocks are frozen.

    Note: IncludeCurrentSampler is intentionally not used.  For Dunbrack
    blocks the native conformation is broken and must not appear as a rotamer.
    For OptH blocks, OptH includes native as rotamer-0 for NHQ residues.

    Args:
        pose_stack: The pose stack to process.
        sfxn: Score function used for packing.
        dunbrack_sampler: DunbrackChiSampler configured from the parameter DB.
        na_sampler: NaChiRotamerSampler configured from the parameter DB; when
            omitted, nucleotides with missing atoms get no rotamers.
        block_has_missing_atoms: Boolean tensor [n_poses, max_n_blocks]; True
            for blocks that have missing non-leaf (heavy) atoms.
        optimize_hydrogens: When False, skip OptH and preserve old
            Dunbrack-only behavior.
        has_missing_atoms: Cached value of ``block_has_missing_atoms.any()``.
            Supplying it avoids a device synchronization in repeated builds.
        seed: Packer seed, as for :func:`~tmol.pack_rotamers`.
        flip_NHQ: Let OptHSampler flip ASN/GLN/HIS.

    Returns:
        PoseStack with missing sidechains built and (by default) hydrogens
        placed and optimized.
    """
    from tmol.pack.rotamer._opth_sampler import OptHSampler

    assert block_has_missing_atoms.device == pose_stack.device

    if has_missing_atoms is None:
        has_missing_atoms = bool(torch.any(block_has_missing_atoms))

    palette = PackerPalette()
    task = PackerTask(pose_stack, palette)
    task.restrict_to_repacking()

    fixed_sampler = FixedAAChiSampler()
    opth_sampler = OptHSampler(flip_NHQ=flip_NHQ) if optimize_hydrogens else None

    if has_missing_atoms:
        task.add_conformer_sampler_by_block_mask(
            dunbrack_sampler, block_has_missing_atoms
        )
        task.add_conformer_sampler_by_block_mask(fixed_sampler, block_has_missing_atoms)
    # An empty sampler mask still makes the general rotamer builder execute the
    # sampler's setup path. Avoid that overhead for complete protein batches.
    if na_sampler is not None and has_missing_atoms:
        block_type_ind = pose_stack.block_type_ind64
        real_blocks = block_type_ind >= 0
        na_blocks = na_sampler.defines_rotamers_for_block_types(
            pose_stack.packed_block_types, block_type_ind.clamp_min(0)
        )
        missing_na_blocks = block_has_missing_atoms & real_blocks & na_blocks
        if torch.any(missing_na_blocks):
            task.add_conformer_sampler_by_block_mask(na_sampler, missing_na_blocks)
    block_does_not_have_missing_atoms = torch.logical_not(block_has_missing_atoms)
    if optimize_hydrogens:
        block_type_ind = pose_stack.block_type_ind64
        real_blocks = block_type_ind >= 0
        complete_blocks = block_does_not_have_missing_atoms & real_blocks
        opth_blocks = complete_blocks & opth_sampler.defines_rotamers_for_block_types(
            pose_stack.packed_block_types, block_type_ind.clamp_min(0)
        )
        task.add_conformer_sampler_by_block_mask(opth_sampler, opth_blocks)
        # The fallback sampler would otherwise turn every complete ALA/GLY/etc.
        # into a one-rotamer molten position. Freezing blocks that OptH cannot
        # change gives identical coordinates and a smaller interaction graph.
        task.disable_packing_by_block_mask(complete_blocks & ~opth_blocks)
    else:
        task.disable_packing_by_block_mask(block_does_not_have_missing_atoms)

    return pack_rotamers(pose_stack, sfxn, task, verbose=False, seed=seed)
