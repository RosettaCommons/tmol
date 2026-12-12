"""Explicit tensor adapters for the two geometry-generating score terms.

The native kernels are the same ones used by ordinary rendered scorers. Only
the immutable argument binding changes; derived H-bond bases and waters still
follow the coordinates on every call.
"""

from __future__ import annotations

import torch


def _hbond_arguments(term) -> tuple:
    pose, hb = term.term_parameters
    pbt = pose.packed_block_types
    owner = term.term_score_poses.__self__
    return (
        pose.inter_residue_connections,
        pose.inter_block_bondsep.near_blocks,
        pose.inter_block_bondsep.bondsep,
        pbt.n_atoms,
        pbt.n_conn,
        pbt.conn_atom,
        pbt.n_all_bonds,
        pbt.all_bonds,
        pbt.atom_all_bond_ranges,
        pbt.bond_separation,
        hb.tile_n_donH,
        hb.tile_n_acc,
        hb.tile_donH_inds,
        hb.tile_acc_inds,
        hb.tile_donorH_type,
        hb.tile_acceptor_type,
        hb.tile_acceptor_hybridization,
        hb.is_hydrogen,
        *owner._param_tables(torch.float32),
        pose._hbond_allow_split_pairs,
    )


def _hbond_score_arguments(
    common: tuple, parameters: tuple, block_pairs: bool
) -> tuple:
    from tmol.score.hbond.potentials._compiled import (
        _gen_hbond_bases,
    )

    with torch.no_grad():
        derived, indices = _gen_hbond_bases(
            common[0],
            common[1],
            *common[3:8],
            parameters[0],
            *parameters[3:9],
            *parameters[10:14],
            *parameters[16:18],
        )
    return (
        *common,
        *parameters[:21],
        derived,
        indices,
        block_pairs,
    )


def _tensor_hbond(*args):
    from tmol.score.hbond.potentials._compiled import _hbond_pose_scores

    common, parameters = args[:13], args[13:-2]
    block_pairs, neighbors = args[-2:]
    return _hbond_pose_scores(
        *_hbond_score_arguments(common, parameters, block_pairs),
        neighbors,
        parameters[21],
    )


def _tensor_hbond_rotamers(*args):
    from tmol.score.hbond.potentials._compiled import (
        _hbond_rotamer_scores,
        _hbond_rotamer_scores_shared,
    )

    common, parameters = args[:14], args[14:-2]
    block_pairs, dispatch = args[-2:]
    prepared = _hbond_score_arguments(common, parameters, block_pairs)
    if dispatch.numel() != 0:
        return _hbond_rotamer_scores_shared(*prepared, dispatch)
    return _hbond_rotamer_scores(*prepared)


def _iter_tensor_hbond_rotamers(*args):
    from tmol.score.hbond._hbond_energy_term import _PACK_HBOND_ROTAMER_CANDIDATE_WINDOW
    from tmol.score.hbond.potentials._compiled import (
        _hbond_rotamer_dispatch_page,
        _hbond_rotamer_scores_shared,
        _hbond_rotamer_spheres,
    )

    common, parameters = args[:14], args[14:-2]
    block_pairs, topology_only = args[-2:]
    spheres, blocks = _hbond_rotamer_spheres(
        common[0],
        common[1],
        common[4],
        common[7],
        common[10],
        common[11],
        parameters[3],
    )
    n_poses, n_blocks = common[4].shape
    n_candidates = n_poses * n_blocks * (n_blocks + 1) // 2
    prepared = (
        None
        if topology_only
        else _hbond_score_arguments(common, parameters, block_pairs)
    )
    for begin in range(0, n_candidates, _PACK_HBOND_ROTAMER_CANDIDATE_WINDOW):
        indices = _hbond_rotamer_dispatch_page(
            common[4],
            blocks,
            common[10],
            common[11],
            spheres,
            common[12],
            5.5,
            begin,
            min(begin + _PACK_HBOND_ROTAMER_CANDIDATE_WINDOW, n_candidates),
        )
        if topology_only:
            yield None, indices
        else:
            yield _hbond_rotamer_scores_shared(*prepared, indices)


def _tensor_lk_ball_rotamers(*args):
    from tmol.score.lk_ball.potentials._compiled import (
        _gen_pose_waters,
        _lk_ball_rotamer_score_shared,
    )

    common, parameters = args[:14], args[14:-2]
    block_pairs, dispatch = args[-2:]
    waters = _gen_pose_waters(*common, *parameters[:20])
    return _lk_ball_rotamer_score_shared(
        *common,
        parameters[0],
        *parameters[20:22],
        *parameters[1:4],
        *parameters[22:29],
        waters,
        block_pairs,
        dispatch,
    )


def _lk_ball_arguments(term) -> tuple:
    pose, hb, lk = term.term_parameters
    pbt = pose.packed_block_types
    owner = term.term_score_poses.__self__
    global_params = owner.ljlk_param_resolver.global_params
    return (
        pose.inter_residue_connections,
        pbt.n_atoms,
        pbt.n_conn,
        pbt.conn_atom,
        pbt.n_all_bonds,
        pbt.all_bonds,
        pbt.atom_all_bond_ranges,
        hb.tile_n_donH,
        hb.tile_n_acc,
        hb.tile_donH_inds,
        hb.tile_donH_hvy_inds,
        hb.tile_which_donH_of_donH_hvy,
        hb.tile_acc_inds,
        hb.tile_acceptor_hybridization,
        hb.tile_acceptor_n_attached_H,
        hb.is_hydrogen,
        owner._lk_ball_water_gen_global_params,
        global_params.lkb_water_tors_sp2,
        global_params.lkb_water_tors_sp3,
        global_params.lkb_water_tors_ring,
        pose.inter_block_bondsep.near_blocks,
        pose.inter_block_bondsep.bondsep,
        lk.tile_n_polar_atoms,
        lk.tile_n_occluder_atoms,
        lk.tile_pol_occ_inds,
        lk.tile_lk_ball_params,
        pbt.bond_separation,
        owner._lk_ball_global_params,
        owner._max_dis,
        pose._lk_ball_no_lockstep,
        pose._lk_ball_allow_split_backward,
    )


def _tensor_lk_ball(*args):
    from tmol.score.lk_ball.potentials._compiled import (
        _gen_pose_waters,
        _lk_ball_pose_score,
    )

    common, parameters = args[:13], args[13:-2]
    block_pairs, neighbors = args[-2:]
    waters = _gen_pose_waters(
        *common[:12], parameters[29], common[12], *parameters[:20]
    )
    return _lk_ball_pose_score(
        *common,
        parameters[0],
        *parameters[20:22],
        *parameters[1:4],
        *parameters[22:29],
        waters,
        block_pairs,
        neighbors,
        parameters[30],
    )


def _score_kernels(*, rotamers: bool = False) -> dict:
    """Allowlist kernel bindings; never import names supplied by an archive."""
    if rotamers:
        return _rotamer_kernels()
    from tmol.score.backbone_torsion.potentials._compiled import (
        _backbone_torsion_pose_score,
    )
    from tmol.score.cartbonded.potentials._compiled import _cartbonded_pose_scores
    from tmol.score.disulfide.potentials._compiled import _disulfide_pose_scores
    from tmol.score.dunbrack.potentials._compiled import _dunbrack_pose_scores
    from tmol.score.elec.potentials._compiled import _elec_pose_scores
    from tmol.score.genbonded.potentials._compiled import genbonded_pose_scores
    from tmol.score.ljlk.potentials._compiled import _ljlk_pose_scores
    from tmol.score.metal.potentials._compiled import _metal_coordination_pose_scores
    from tmol.score.na_torsion._na_torsion_energy_term import _eval_na_torsion_for_pose
    from tmol.score.ref._ref_energy_term import _eval_ref_energy_for_pose

    return {
        "BackboneTorsion": _backbone_torsion_pose_score,
        "CartBonded": _cartbonded_pose_scores,
        "Disulfide": _disulfide_pose_scores,
        "Dunbrack": _dunbrack_pose_scores,
        "Elec": _elec_pose_scores,
        "GenBonded": genbonded_pose_scores,
        "HBond": _tensor_hbond,
        "LJLK": _ljlk_pose_scores,
        "LKBall": _tensor_lk_ball,
        "MetalCoordination": _metal_coordination_pose_scores,
        "NaTorsion": _eval_na_torsion_for_pose,
        "Ref": _eval_ref_energy_for_pose,
    }


def _export_term_arguments(
    term, *, rotamers: bool = False, share_block_types: bool = False
) -> tuple[tuple, frozenset[int]]:
    """Return exact arguments and the indices of reusable shared tables.

    Global force-field tables are always shared. Residue-type tables are shared
    only when ``share_block_types`` confirms the pose uses a canonical default
    chemical database without custom ligands, keeping the shared parameter
    bundle bounded independently of dataset ligand diversity.
    """
    from tmol.score.hbond._hbond_energy_term import HBondEnergyTerm
    from tmol.score.lk_ball._lk_ball_energy_term import LKBallEnergyTerm

    if term.classname in ("HBond", "LKBall"):
        cls, function, extract, global_shared, block_shared = {
            "HBond": (
                HBondEnergyTerm,
                (
                    HBondEnergyTerm.rotamer_score_hbond
                    if rotamers
                    else HBondEnergyTerm.pose_score_hbond
                ),
                _hbond_arguments,
                (18, 19, 20),
                tuple(range(3, 18)),
            ),
            "LKBall": (
                LKBallEnergyTerm,
                (
                    LKBallEnergyTerm.rotamer_score_lk_ball
                    if rotamers
                    else LKBallEnergyTerm.pose_score_lk_ball
                ),
                _lk_ball_arguments,
                (16, 17, 18, 19, 27),
                tuple(range(1, 16)) + (22, 23, 24, 25, 26),
            ),
        }[term.classname]
        if (
            getattr(term.term_score_poses, "__func__", None) is not function
            or type(term.term_score_poses.__self__) is not cls
        ):
            raise ValueError(f"Unsupported custom score kernel: {term.classname}")
        shared = global_shared + block_shared if share_block_types else global_shared
        return extract(term), frozenset(shared)
    kernels = _score_kernels(rotamers=rotamers)
    if (
        term.classname not in kernels
        or term.term_score_poses is not kernels[term.classname]
    ):
        raise ValueError(f"Unsupported score kernel: {term.classname}")
    arguments = tuple(term.term_parameters)
    # The sizeable Dunbrack database precedes its eight packed-type tensors.
    import attr
    from tmol.score.dunbrack._params import ScoringDunbrackDatabaseView

    n_dun = len(attr.fields(ScoringDunbrackDatabaseView))
    global_shared = {
        "LJLK": (10, 11),
        "Elec": (9,),
        "BackboneTorsion": (9, 10, 11, 12),
        "Dunbrack": tuple(range(2, 2 + n_dun)),
        "CartBonded": (),
        "Disulfide": (),
        "GenBonded": (),
        "MetalCoordination": (),
        "NaTorsion": tuple(range(15, 32)),
        "Ref": (),
    }[term.classname]
    if not share_block_types:
        return arguments, frozenset(global_shared)
    block_shared = {
        "LJLK": tuple(range(2, 10)),
        "Elec": tuple(range(2, 9)),
        "BackboneTorsion": tuple(range(2, 9)),
        "Dunbrack": (1,) + tuple(range(2 + n_dun, len(arguments))),
        "CartBonded": tuple(range(1, len(arguments))),
        "Disulfide": (2, 3, 4),
        "GenBonded": tuple(range(1, len(arguments))),
        "MetalCoordination": tuple(range(1, len(arguments))),
        "NaTorsion": tuple(range(8, 13)),
        "Ref": (2,),
    }[term.classname]
    return arguments, frozenset(global_shared + block_shared)


def _rotamer_kernels() -> dict:
    from tmol.score.backbone_torsion.potentials._compiled import (
        _backbone_torsion_rotamer_score,
    )
    from tmol.score.cartbonded.potentials._compiled import _cartbonded_rotamer_scores
    from tmol.score.disulfide.potentials._compiled import _disulfide_rotamer_scores
    from tmol.score.dunbrack.potentials._compiled import _dunbrack_rotamer_scores
    from tmol.score.elec.potentials._compiled import _elec_rotamer_scores_shared
    from tmol.score.genbonded.potentials._compiled import genbonded_rotamer_scores
    from tmol.score.ljlk.potentials._compiled import _ljlk_rotamer_scores
    from tmol.score.metal.potentials._compiled import _metal_coordination_rotamer_scores
    from tmol.score.na_torsion._na_torsion_energy_term import (
        _eval_na_torsion_for_rotamers,
    )
    from tmol.score.ref._ref_energy_term import _eval_ref_energy_for_rotamers

    return {
        "BackboneTorsion": _backbone_torsion_rotamer_score,
        "CartBonded": _cartbonded_rotamer_scores,
        "Disulfide": _disulfide_rotamer_scores,
        "Dunbrack": _dunbrack_rotamer_scores,
        "Elec": _elec_rotamer_scores_shared,
        "GenBonded": genbonded_rotamer_scores,
        "HBond": _tensor_hbond_rotamers,
        "LJLK": _ljlk_rotamer_scores,
        "LKBall": _tensor_lk_ball_rotamers,
        "MetalCoordination": _metal_coordination_rotamer_scores,
        "NaTorsion": _eval_na_torsion_for_rotamers,
        "Ref": _eval_ref_energy_for_rotamers,
    }


def _packing_iterators() -> dict:
    from tmol.score.backbone_torsion.potentials._compiled import (
        _iter_packing_rotamer_scores as backbone,
    )
    from tmol.score.cartbonded.potentials._compiled import (
        _iter_packing_rotamer_scores as cartbonded,
    )
    from tmol.score.genbonded.potentials._compiled import (
        _iter_packing_rotamer_scores as genbonded,
    )

    return {
        "BackboneTorsion": backbone,
        "CartBonded": cartbonded,
        "GenBonded": genbonded,
        "HBond": _iter_tensor_hbond_rotamers,
    }
