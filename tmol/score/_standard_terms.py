"""All 12 standard native/Torch energy terms over shared ``tmol_core.scoring``."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import attr
import attrs
import numpy
import torch

from tmol.chemical import RefinedResidueType
from tmol.database import ParameterDatabase
from tmol.pose._constraint_set import ConstraintSet
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._annotation_cache import (
    AnnotationKey,
    _cached_annotation,
    _latest_annotation,
    _store_annotation,
)
from tmol.score._atom_type_dependent_term import AtomTypeDependentTerm
from tmol.score._bond_dependent_term import BondDependentTerm
from tmol.score._energy_term import EnergyTerm
from tmol.score.backbone_torsion._params import BackboneTorsionParamResolver
from tmol.score.common._convert_float64 import _convert_float64
from tmol.score.common._scoring_module import _coordinate_independent_score
from tmol.score.common._stack_condense import _tile_subset_indices
from tmol.score.disulfide._params import DisulfideGlobalParams
from tmol.score.dunbrack._params import (
    DunbrackParamResolver,
    ScoringDunbrackDatabaseView,
)
from tmol.score.elec._params import ElecParamResolver
from tmol.score.hbond._hbond_dependent_term import (
    HBondDependentTerm,
    HBondPackedBlockTypesParams,
)
from tmol.score.hbond._params import CompactedHBondDatabase
from tmol.score.ljlk._params import LJLKGlobalParams, LJLKParamResolver, LJLKTypeParams
from tmol.score.lk_ball._params import (
    LKBallBlockTypeParams,
    LKBallPackedBlockTypesParams,
)
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol.utility.weak_identity_cache import WeakIdentityLRU
from tmol_core.scoring import constraints as _cphys
from tmol_core.scoring.backbone_torsion import (  # noqa: F401
    BackboneTorsionBlockTypeParams,
    invert_flags,
)
from tmol_core.scoring.cartbonded import (  # noqa: F401
    CROSS_RES_PREFIX,
    CartBondedBlockAnnotations,
    CartBondedPreparation,
)
from tmol_core.scoring.count_pair import packed_ljlk_distances
from tmol_core.scoring.disulfide import (
    DisulfideParameter as _DisulfideParameter,
    disulfide_connections,
    disulfide_parameter_signs,
    pack_disulfide_connections,
)
from tmol_core.scoring.dunbrack_topology import (  # noqa: F401
    DunbrackBlockAttrs,
    _empty_dunbrack_attrs,
    dunbrack_torsion,
    pack_dunbrack_blocks,
    pack_dunbrack_field,
    prepare_dunbrack_block,
)
from tmol_core.scoring.elec import (  # noqa: F401
    ElecBlockGeometry as _BlockGeometry,
    ElecBlockParameters as _BlockParameters,
    native_elec_global_parameters,
    pack_elec_parameters,
    prepare_elec_block,
)
from tmol_core.scoring.genbonded import (  # noqa: F401
    MAX_HIER_DEPTH,
    GenBondedPreparation,
    _linear_centers,
)
from tmol_core.scoring.lk_ball import (
    LK_BALL_TYPE_FIELDS,
    native_lk_ball_global_parameters,
    native_lk_ball_type_parameters,
    native_water_gen_global_parameters,
    pack_lk_ball_blocks,
    prepare_lk_ball_block,
)
from tmol_core.scoring.metal import (  # noqa: F401
    MAX_INTERNAL_METALS,
    NOT_A_SITE,
    NO_VIRTUAL,
    MetalCoordinationPreparation,
    validate_donors,
)
from tmol_core.scoring.ref import reference_energies, reference_weight

_PACK_HBOND_ROTAMER_CANDIDATE_WINDOW = 32 * 1024
_INTER_TABLE_CACHE = WeakIdentityLRU()


def _dev_tensor(arr: numpy.ndarray, device: torch.device, dtype=None) -> torch.Tensor:
    if arr.size == 0:
        dt = dtype if dtype is not None else torch.from_numpy(arr).dtype
        return torch.empty(arr.shape, dtype=dt, device=device)
    t = torch.from_numpy(numpy.ascontiguousarray(arr))
    return t.to(device=device, dtype=dtype or t.dtype)


# ---------------------------------------------------------------------------
# LJLK
# ---------------------------------------------------------------------------


class LJLKEnergyTerm(AtomTypeDependentTerm, BondDependentTerm):
    _class_name = "LJLK"
    _term_key = "ljlk"
    _n_bodies = 2
    _rotamer_dispatch_key = "sphere_overlap"
    _pose_op = ("tmol.score.ljlk.potentials._compiled", "_ljlk_pose_scores")
    _rotamer_op = ("tmol.score.ljlk.potentials._compiled", "_ljlk_rotamer_scores")
    type_params: LJLKTypeParams
    global_params: LJLKGlobalParams
    tile_size: int = 32

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        resolver = LJLKParamResolver.from_database(
            param_db.chemical, param_db.scoring.ljlk, device=device
        )
        super().__init__(param_db=param_db, device=device)
        self._ljlk_param_resolver = resolver
        self.type_params, self.global_params = (
            resolver.type_params,
            resolver.global_params,
        )
        self._max_dis = float(param_db.scoring.ljlk.global_parameters.max_dis)
        self.tile_size = LJLKEnergyTerm.tile_size
        self.soft_repulsive = False
        self.rosetta_typed = frozenset(param_db.scoring.genbonded.rosetta_typed)
        self._ljlk_block_key = AnnotationKey.from_sources(
            param_db.chemical, settings=(self.tile_size,)
        )
        self._ljlk_packed_key = AnnotationKey.from_sources(
            param_db.chemical,
            param_db.scoring.ljlk,
            settings=(
                self.type_params.lj_radius.device,
                self.tile_size,
                self.rosetta_typed,
            ),
        )

    def set_options(self, options: dict) -> None:
        self.soft_repulsive = options.get("soft_rep", False)

    def get_block_neighbor_cutoff(self) -> float:
        return self._max_dis

    def setup_block_type(
        self, block_type: RefinedResidueType
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        self._ljlk_param_resolver.validate_block_type(block_type)
        atom_params = super().setup_block_type(block_type)
        cached = _cached_annotation(
            block_type, "_ljlk_annotation", self._ljlk_block_key
        )
        if cached is not None:
            return cached
        heavy, counts = _tile_subset_indices(atom_params[1], self.tile_size)
        block_type.ljlk_heavy_atoms_in_tile, block_type.ljlk_n_heavy_atoms_in_tile = (
            heavy,
            counts,
        )
        return _store_annotation(
            block_type,
            "_ljlk_annotation",
            self._ljlk_block_key,
            (heavy, counts),
            fields=("ljlk_heavy_atoms_in_tile", "ljlk_n_heavy_atoms_in_tile"),
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> tuple[torch.Tensor, ...]:
        atom_params = super().setup_packed_block_types(packed_block_types)
        cached = _cached_annotation(
            packed_block_types, "_ljlk_annotation", self._ljlk_packed_key
        )
        if cached is not None:
            return cached
        blocks = [
            self.setup_block_type(bt) for bt in packed_block_types.active_block_types
        ]
        max_tiles = (packed_block_types.max_n_atoms - 1) // self.tile_size + 1
        heavy = numpy.full(
            (packed_block_types.n_types, max_tiles * self.tile_size),
            -1,
            dtype=numpy.int32,
        )
        n_heavy = numpy.zeros(
            (packed_block_types.n_types, max_tiles), dtype=numpy.int32
        )
        for i, (h, c) in enumerate(blocks):
            heavy[i, : c.shape[0] * self.tile_size] = h
            n_heavy[i, : c.shape[0]] = c
        distances, all_lig = packed_ljlk_distances(
            packed_block_types.active_block_types,
            packed_block_types.max_n_atoms,
            self.rosetta_typed,
        )
        vals = {
            "ljlk_heavy_atoms_in_tile": torch.as_tensor(heavy, device=self.device),
            "ljlk_n_heavy_atoms_in_tile": torch.as_tensor(n_heavy, device=self.device),
            "ljlk_bond_separation": torch.from_numpy(distances).to(self.device),
            "ljlk_all_atoms_ligand_typed": torch.from_numpy(all_lig).to(self.device),
        }
        for k, v in vals.items():
            setattr(packed_block_types, k, v)
        return _store_annotation(
            packed_block_types,
            "_ljlk_annotation",
            self._ljlk_packed_key,
            (
                vals["ljlk_n_heavy_atoms_in_tile"],
                vals["ljlk_heavy_atoms_in_tile"],
                atom_params[0],
                vals["ljlk_bond_separation"],
                vals["ljlk_all_atoms_ligand_typed"],
            ),
            fields=tuple(vals),
            bindings=tuple(
                (bt, f)
                for bt in packed_block_types.active_block_types
                for f in ("ljlk_heavy_atoms_in_tile", "ljlk_n_heavy_atoms_in_tile")
            ),
        )

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | float]:
        ann = self.setup_packed_block_types(pose_stack.packed_block_types)
        tp, gp = self.type_params, self.global_params
        dgfree, lam = tp.lk_dgfree.to(torch.float32), tp.lk_lambda.to(torch.float32)
        type_params = torch.stack(
            [
                tp.lj_radius.to(torch.float32),
                torch.sqrt(tp.lj_wdepth.to(torch.float32)),
                dgfree,
                lam,
                tp.lk_volume.to(torch.float32),
                tp.is_donor.to(torch.float32),
                tp.is_hydroxyl.to(torch.float32),
                tp.is_polarh.to(torch.float32),
                tp.is_acceptor.to(torch.float32),
                tp.is_carbon_lk.to(torch.float32),
                tp.is_hydrogen.to(torch.float32),
                -dgfree / (2 * 5.56832799683 * lam),
                1 / (lam * lam),
            ],
            dim=1,
        )
        dlin = (
            gp.lj_dlin_sigma_factor_soft
            if self.soft_repulsive
            else gp.lj_dlin_sigma_factor
        )
        global_params = torch.stack(
            [
                torch.atleast_1d(v.to(torch.float32))
                for v in (
                    gp.max_dis,
                    dlin,
                    gp.lj_hbond_dis,
                    gp.lj_hbond_OH_donor_dis,
                    gp.lj_hbond_hdis,
                )
            ],
            dim=1,
        )
        pbt = pose_stack.packed_block_types
        return [
            pose_stack.inter_block_bondsep.near_blocks,
            pose_stack.inter_block_bondsep.bondsep,
            pbt.n_atoms,
            ann[0],
            ann[1],
            ann[2],
            pbt.n_conn,
            pbt.conn_atom,
            ann[3],
            ann[4],
            type_params,
            global_params,
            self._max_dis,
        ]


# ---------------------------------------------------------------------------
# Elec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _PackedElecParameters:
    rosetta_typed: frozenset
    charges: torch.Tensor
    inter: torch.Tensor
    intra: torch.Tensor
    all_ligand_typed: torch.Tensor
    block_geometry: tuple


class ElecEnergyTerm(AtomTypeDependentTerm, BondDependentTerm):
    _class_name = "Elec"
    _term_key = "elec"
    _n_bodies = 2
    _rotamer_dispatch_key = "sphere_overlap"
    _shared_rotamer_dispatch = True
    score_only_in_no_grad = True
    _pose_op = ("tmol.score.elec.potentials._compiled", "_elec_pose_scores")
    _rotamer_op = (
        "tmol.score.elec.potentials._compiled",
        "_elec_rotamer_scores_shared",
    )
    param_resolver: ElecParamResolver

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        resolver = ElecParamResolver.from_database(
            param_db.scoring.elec, device=device, chem_db=param_db.chemical
        )
        super().__init__(param_db=param_db, device=device)
        self.param_resolver = resolver
        self.global_params = resolver.global_params
        self.rosetta_typed = frozenset(param_db.scoring.genbonded.rosetta_typed)
        self.elec_database = param_db.scoring.elec
        self._block_annotation_key = AnnotationKey.from_sources(
            self.elec_database, param_db.scoring.genbonded, param_db.chemical
        )
        self._packed_annotation_key = AnnotationKey.from_sources(
            self.elec_database,
            param_db.scoring.genbonded,
            param_db.chemical,
            settings=(self.device,),
        )
        self._scoring_global_params = None
        self._max_dis = float(self.elec_database.global_parameters.elec_max_dis)

    def get_block_neighbor_cutoff(self) -> float:
        return self._max_dis

    def setup_block_type(self, block_type: RefinedResidueType) -> _BlockParameters:
        super().setup_block_type(block_type)
        cached = _cached_annotation(
            block_type, "_elec_annotation", self._block_annotation_key
        )
        if cached is not None:
            return cached
        previous = _latest_annotation(block_type, "_elec_annotation")
        pc = self.param_resolver.get_partial_charges_for_block(block_type)
        rep = self.param_resolver.get_bonded_path_length_mapping_for_block(block_type)
        ann = prepare_elec_block(
            block_type, pc, rep, self.rosetta_typed, previous=previous
        )
        block_type.elec_partial_charge = pc
        block_type.elec_inter_repr_path_distance = ann.geometry.inter
        block_type.elec_intra_repr_path_distance = ann.geometry.intra
        return _store_annotation(
            block_type,
            "_elec_annotation",
            self._block_annotation_key,
            ann,
            fields=(
                "elec_partial_charge",
                "elec_inter_repr_path_distance",
                "elec_intra_repr_path_distance",
            ),
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> _PackedElecParameters:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types
        cached = _cached_annotation(
            pbt, "_elec_annotation", self._packed_annotation_key
        )
        if cached is not None:
            return cached
        prev = _latest_annotation(pbt, "_elec_annotation")
        if prev is not None and (
            prev.all_ligand_typed.device != self.device
            or prev.rosetta_typed != self.rosetta_typed
        ):
            prev = None
        blocks = [self.setup_block_type(bt) for bt in pbt.active_block_types]
        geom = tuple(p.geometry for p in blocks)
        reuse_geom = (
            prev is not None
            and len(geom) == len(prev.block_geometry)
            and all(a is b for a, b in zip(geom, prev.block_geometry))
        )
        reuse_lig = prev is not None and prev.rosetta_typed == self.rosetta_typed
        packed = pack_elec_parameters(
            pbt.active_block_types,
            blocks,
            pbt.max_n_atoms,
            include_geometry=not reuse_geom,
            include_ligand_flags=not reuse_lig,
        )
        charges = torch.as_tensor(packed.charges, device=self.device)
        inter = (
            prev.inter
            if reuse_geom
            else torch.as_tensor(packed.inter, device=self.device)
        )
        intra = (
            prev.intra
            if reuse_geom
            else torch.as_tensor(packed.intra, device=self.device)
        )
        all_lig = (
            prev.all_ligand_typed
            if reuse_lig
            else torch.as_tensor(packed.all_ligand_typed, device=self.device)
        )
        pbt.elec_partial_charge = charges
        pbt.elec_inter_repr_path_distance = inter
        pbt.elec_intra_repr_path_distance = intra
        pbt.elec_all_atoms_ligand_typed = all_lig
        ann = _PackedElecParameters(
            self.rosetta_typed, charges, inter, intra, all_lig, geom
        )
        return _store_annotation(
            pbt,
            "_elec_annotation",
            self._packed_annotation_key,
            ann,
            fields=(
                "elec_partial_charge",
                "elec_inter_repr_path_distance",
                "elec_intra_repr_path_distance",
                "elec_all_atoms_ligand_typed",
            ),
            bindings=tuple(
                (bt, f)
                for bt in pbt.active_block_types
                for f in (
                    "elec_partial_charge",
                    "elec_inter_repr_path_distance",
                    "elec_intra_repr_path_distance",
                )
            ),
        )

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | float]:
        if self._scoring_global_params is None:
            self._scoring_global_params = torch.from_numpy(
                native_elec_global_parameters(self.elec_database.global_parameters)
            ).to(pose_stack.device)
            self._max_dis = float(self.elec_database.global_parameters.elec_max_dis)
        p = self.setup_packed_block_types(pose_stack.packed_block_types)
        pbt = pose_stack.packed_block_types
        return [
            pose_stack.inter_block_bondsep.near_blocks,
            pose_stack.inter_block_bondsep.bondsep,
            pbt.n_atoms,
            p.charges,
            pbt.n_conn,
            pbt.conn_atom,
            p.inter,
            p.intra,
            p.all_ligand_typed,
            self._scoring_global_params,
            self._max_dis,
        ]


# ---------------------------------------------------------------------------
# HBond
# ---------------------------------------------------------------------------


class HBondEnergyTerm(AtomTypeDependentTerm, HBondDependentTerm):
    _class_name = "HBond"
    _term_key = "hbond"
    _n_bodies = 2
    _rotamer_dispatch_key = "sphere_overlap"
    _shared_rotamer_dispatch = True
    tile_size: int = 32
    hb_param_db: CompactedHBondDatabase

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.tile_size = HBondEnergyTerm.tile_size
        self.hb_param_db = CompactedHBondDatabase.from_database(
            param_db.chemical, param_db.scoring.hbond, device
        )
        self._param_tables_by_dtype: dict = {}

    @property
    def score_only_in_no_grad(self) -> bool:
        return self.device.type == "cuda"

    def get_block_neighbor_cutoff(self) -> float:
        return 5.5

    def get_pose_score_term_function(
        self,
    ) -> Callable[..., Sequence[torch.Tensor | None]]:
        return self.pose_score_hbond

    def get_rotamer_score_term_function(
        self,
    ) -> Callable[..., Sequence[torch.Tensor | None]]:
        return self.rotamer_score_hbond

    def get_packing_rotamer_score_term_function(
        self,
    ) -> Callable[..., Iterator[tuple[torch.Tensor | None, torch.Tensor]]]:
        return self.iter_packing_rotamer_scores

    def _param_tables(self, coords_dtype):
        tables = self._param_tables_by_dtype.get(coords_dtype)
        if tables is None:
            poly = self.hb_param_db.pair_poly_table
            if poly.device.type != "mps":
                poly = poly.to(torch.float64)
            tables = (
                self.hb_param_db.pair_param_table.to(coords_dtype),
                poly,
                self.hb_param_db.global_param_table.to(coords_dtype),
            )
            self._param_tables_by_dtype[coords_dtype] = tables
        return tables

    def setup_poses(self, pose_stack: PoseStack) -> None:
        super().setup_poses(pose_stack)
        pose_stack._hbond_allow_split_pairs = (
            pose_stack.device.type == "cuda"
            and pose_stack.block_type_ind.numel() >= 4096
            and int((pose_stack.block_type_ind >= 0).sum()) >= 2048
        )

    @staticmethod
    def _base_arguments(common_args, pose_stack, hb):
        pbt = pose_stack.packed_block_types
        return (
            common_args[0],
            common_args[1],
            common_args[3],
            common_args[4],
            common_args[5],
            common_args[6],
            common_args[7],
            pose_stack.inter_residue_connections,
            pbt.n_atoms,
            pbt.n_conn,
            pbt.conn_atom,
            pbt.n_all_bonds,
            pbt.all_bonds,
            pbt.atom_all_bond_ranges,
            hb.tile_n_donH,
            hb.tile_n_acc,
            hb.tile_donH_inds,
            hb.tile_acc_inds,
            hb.tile_acceptor_hybridization,
            hb.is_hydrogen,
        )

    def _prepare_base_indices(self, pose_stack, hb, rotamer_set=None):
        if pose_stack.device.type == "mps":
            return None
        from tmol.score.hbond.potentials._compiled import _gen_hbond_base_indices

        if rotamer_set is None:
            common = (
                pose_stack.coords.reshape(-1, 3),
                pose_stack.rot_coord_offset,
                None,
                pose_stack.first_rot_for_block,
                pose_stack.block_type_ind,
                pose_stack.block_ind_for_rot,
                pose_stack.pose_ind_for_rot,
                pose_stack.block_type_ind_for_rot,
            )
        else:
            common = (
                rotamer_set.coords.reshape(-1, 3),
                rotamer_set.coord_offset_for_rot.to(torch.int32),
                None,
                rotamer_set.rot_offset_for_block.to(torch.int32),
                rotamer_set.first_rot_block_type.to(torch.int32),
                rotamer_set.block_ind_for_rot.to(torch.int32),
                rotamer_set.pose_for_rot.to(torch.int32),
                rotamer_set.block_type_ind_for_rot.to(torch.int32),
            )
        with torch.no_grad():
            return _gen_hbond_base_indices(
                *self._base_arguments(common, pose_stack, hb)
            )[1]

    def _hbond_score_args(
        self, common_args, pose_stack, hb, block_pair_scoring, base_indices
    ):
        from tmol.score.hbond.potentials._compiled import (
            _gather_hbond_bases,
            _gen_hbond_bases,
        )

        pair_param, pair_poly, global_param = self._param_tables(common_args[0].dtype)
        with torch.no_grad():
            if base_indices is None:
                derived_coords, derived_atom_inds = _gen_hbond_bases(
                    *self._base_arguments(common_args, pose_stack, hb)
                )
            else:
                derived_atom_inds = base_indices
                derived_coords = _gather_hbond_bases(common_args[0], base_indices)
        pbt = pose_stack.packed_block_types
        return (
            *common_args,
            pose_stack.inter_residue_connections,
            pose_stack.inter_block_bondsep.near_blocks,
            pose_stack.inter_block_bondsep.bondsep,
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
            pair_param,
            pair_poly,
            global_param,
            derived_coords,
            derived_atom_inds,
            block_pair_scoring,
        )

    def pose_score_hbond(self, *args) -> list[torch.Tensor]:
        from tmol.score.hbond.potentials._compiled import _hbond_pose_scores

        common = args[:-5]
        pose_stack, hb, base_inds, block_pair, shared_nbrs = args[-5:]
        return _hbond_pose_scores(
            *self._hbond_score_args(common, pose_stack, hb, block_pair, base_inds),
            shared_nbrs,
            getattr(pose_stack, "_hbond_allow_split_pairs", False),
        )

    def rotamer_score_hbond(self, *args) -> list[torch.Tensor]:
        from tmol.score.hbond.potentials._compiled import (
            _hbond_rotamer_scores,
            _hbond_rotamer_scores_shared,
        )

        common = args[:-5]
        pose_stack, hb, base_inds, block_pair, shared_idx = args[-5:]
        sargs = self._hbond_score_args(common, pose_stack, hb, block_pair, base_inds)
        if shared_idx.numel() != 0:
            return _hbond_rotamer_scores_shared(*sargs, shared_idx)
        return _hbond_rotamer_scores(*sargs)

    def iter_packing_rotamer_scores(
        self, *args
    ) -> Iterator[tuple[torch.Tensor | None, torch.Tensor]]:
        from tmol.score.hbond.potentials._compiled import (
            _hbond_rotamer_dispatch_page,
            _hbond_rotamer_scores_shared,
            _hbond_rotamer_spheres,
        )

        *score_args, topology_only = args
        common = score_args[:-4]
        pose_stack, hb, base_inds, block_pair = score_args[-4:]
        first_bt, n_rots, rot_off, lockstep = (
            common[4],
            common[10],
            common[11],
            common[12],
        )
        rot_sph, blk_sph = _hbond_rotamer_spheres(
            common[0],
            common[1],
            first_bt,
            common[7],
            n_rots,
            rot_off,
            pose_stack.packed_block_types.n_atoms,
        )
        n_poses, max_b = first_bt.shape
        n_cand = n_poses * (max_b * (max_b + 1) // 2)
        prep = (
            None
            if topology_only
            else self._hbond_score_args(common, pose_stack, hb, block_pair, base_inds)
        )
        for begin in range(0, n_cand, _PACK_HBOND_ROTAMER_CANDIDATE_WINDOW):
            end = min(begin + _PACK_HBOND_ROTAMER_CANDIDATE_WINDOW, n_cand)
            idx = _hbond_rotamer_dispatch_page(
                first_bt,
                blk_sph,
                n_rots,
                rot_off,
                rot_sph,
                lockstep,
                self.get_block_neighbor_cutoff(),
                begin,
                end,
            )
            if topology_only:
                yield None, idx
            else:
                yield _hbond_rotamer_scores_shared(*prep, idx)

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[PoseStack | HBondPackedBlockTypesParams]:
        self.setup_packed_block_types(pose_stack.packed_block_types)
        ann = HBondDependentTerm.setup_packed_block_types(
            self, pose_stack.packed_block_types
        )
        return [pose_stack, ann, self._prepare_base_indices(pose_stack, ann)]

    def get_rotamer_score_term_attributes(
        self, pose_stack: PoseStack, rotamer_set: Any
    ) -> list[Any]:
        self.setup_packed_block_types(pose_stack.packed_block_types)
        ann = HBondDependentTerm.setup_packed_block_types(
            self, pose_stack.packed_block_types
        )
        return [
            pose_stack,
            ann,
            self._prepare_base_indices(pose_stack, ann, rotamer_set),
        ]


# ---------------------------------------------------------------------------
# LKBall
# ---------------------------------------------------------------------------


class LKBallEnergyTerm(AtomTypeDependentTerm, HBondDependentTerm):
    _class_name = "LKBall"
    _term_key = "lk_ball"
    _n_bodies = 2
    _rotamer_dispatch_key = "sphere_overlap"
    _shared_rotamer_dispatch = True
    tile_size: int = HBondDependentTerm.tile_size
    ljlk_param_resolver: LJLKParamResolver

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.ljlk_param_resolver = LJLKParamResolver.from_database(
            param_db.chemical, param_db.scoring.ljlk, device=device
        )
        tp_cpu = self.ljlk_param_resolver.type_params.to(torch.device("cpu"))
        self._lk_ball_type_params = native_lk_ball_type_parameters(
            {n: getattr(tp_cpu, n).numpy() for n in LK_BALL_TYPE_FIELDS}
        )
        self.tile_size = LKBallEnergyTerm.tile_size
        self._lk_ball_block_key = AnnotationKey.from_sources(
            param_db.chemical,
            param_db.scoring.hbond,
            param_db.scoring.ljlk,
            settings=(self.tile_size,),
        )
        self._lk_ball_packed_key = AnnotationKey.from_sources(
            param_db.chemical,
            param_db.scoring.hbond,
            param_db.scoring.ljlk,
            settings=(
                self.ljlk_param_resolver.type_params.lj_radius.device,
                self.tile_size,
            ),
        )
        gp = param_db.scoring.ljlk.global_parameters
        self._max_dis = float(gp.max_dis)
        self._lk_ball_global_params = torch.from_numpy(
            native_lk_ball_global_parameters(gp)
        ).to(device)
        self._lk_ball_water_gen_global_params = torch.from_numpy(
            native_water_gen_global_parameters(gp)
        ).to(device)

    def get_block_neighbor_cutoff(self) -> float:
        return self._max_dis

    def get_pose_score_term_function(
        self,
    ) -> Callable[..., Sequence[torch.Tensor | None]]:
        return self.pose_score_lk_ball

    def get_rotamer_score_term_function(
        self,
    ) -> Callable[..., Sequence[torch.Tensor | None]]:
        return self.rotamer_score_lk_ball

    def setup_block_type(self, block_type: RefinedResidueType) -> LKBallBlockTypeParams:
        self.ljlk_param_resolver.validate_block_type(block_type)
        atom_params = super().setup_block_type(block_type)
        cached = _cached_annotation(
            block_type, "_lk_ball_annotation", self._lk_ball_block_key
        )
        if cached is not None:
            return cached
        hbbt = HBondDependentTerm.setup_block_type(self, block_type)
        prep = prepare_lk_ball_block(
            block_type, hbbt, atom_params[0], self._lk_ball_type_params, self.tile_size
        )
        block_type.lk_ball_params = params = LKBallBlockTypeParams(**vars(prep))
        return _store_annotation(
            block_type,
            "_lk_ball_annotation",
            self._lk_ball_block_key,
            params,
            fields=("lk_ball_params",),
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> LKBallPackedBlockTypesParams:
        super().setup_packed_block_types(packed_block_types)
        cached = _cached_annotation(
            packed_block_types, "_lk_ball_annotation", self._lk_ball_packed_key
        )
        if cached is not None:
            return cached
        blocks = [
            self.setup_block_type(bt) for bt in packed_block_types.active_block_types
        ]
        prep = pack_lk_ball_blocks(
            blocks,
            packed_block_types.hbpbt_params.tile_donH_inds.shape[1],
            self.tile_size,
        )
        params = LKBallPackedBlockTypesParams(
            **{
                k: torch.tensor(v, device=packed_block_types.device)
                for k, v in prep.items()
            }
        )
        packed_block_types.lk_ball_params = params
        return _store_annotation(
            packed_block_types,
            "_lk_ball_annotation",
            self._lk_ball_packed_key,
            params,
            fields=("lk_ball_params",),
            bindings=tuple(
                (bt, "lk_ball_params") for bt in packed_block_types.active_block_types
            ),
        )

    def setup_poses(self, pose_stack: PoseStack) -> None:
        super().setup_poses(pose_stack)
        pose_stack._lk_ball_no_lockstep = torch.full_like(pose_stack.block_type_ind, -1)
        blocks = pose_stack.max_n_blocks
        pose_stack._lk_ball_allow_split_backward = (
            pose_stack.device.type == "cuda"
            and pose_stack.block_type_ind.numel() >= 512
            and pose_stack.n_poses * blocks * (blocks + 1) // 2 >= 32768
            and int((pose_stack.block_type_ind >= 0).sum()) >= 512
        )

    def _water_generation_args(self, common_args, pose_stack, hb):
        pbt, gp = pose_stack.packed_block_types, self.ljlk_param_resolver.global_params
        args = [
            *common_args,
            pose_stack.inter_residue_connections,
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
            self._lk_ball_water_gen_global_params,
            gp.lkb_water_tors_sp2,
            gp.lkb_water_tors_sp3,
            gp.lkb_water_tors_ring,
        ]
        if common_args[0].dtype == torch.float64:
            _convert_float64(args)
        return args

    def _score_base_args(self, common_args, pose_stack, lk, water_coords, block_pair):
        pbt = pose_stack.packed_block_types
        return [
            *common_args,
            pose_stack.inter_residue_connections,
            pose_stack.inter_block_bondsep.near_blocks,
            pose_stack.inter_block_bondsep.bondsep,
            pbt.n_atoms,
            pbt.n_conn,
            pbt.conn_atom,
            lk.tile_n_polar_atoms,
            lk.tile_n_occluder_atoms,
            lk.tile_pol_occ_inds,
            lk.tile_lk_ball_params,
            pbt.bond_separation,
            self._lk_ball_global_params,
            self._max_dis,
            water_coords,
            block_pair,
        ]

    def pose_score_lk_ball(self, *args) -> list[torch.Tensor]:
        from tmol.score.lk_ball.potentials._compiled import (
            _gen_pose_waters,
            _lk_ball_pose_score,
            _lk_ball_pose_score_water,
        )

        common = args[:-5]
        pose_stack, hb, lk, block_pair, shared_nbrs = args[-5:]
        wargs = self._water_generation_args(
            (*common[:12], pose_stack._lk_ball_no_lockstep, *common[12:]),
            pose_stack,
            hb,
        )
        joint = common[0].is_cuda and common[0].dtype == torch.float32
        if joint:
            with torch.no_grad():
                waters = _gen_pose_waters(*wargs)
        else:
            waters = _gen_pose_waters(*wargs)
        sargs = self._score_base_args(common, pose_stack, lk, waters, block_pair) + [
            shared_nbrs,
            getattr(pose_stack, "_lk_ball_allow_split_backward", False),
        ]
        if common[0].dtype == torch.float64:
            _convert_float64(sargs)
        if joint:
            return _lk_ball_pose_score_water(
                sargs[0],
                waters,
                sargs[1:12] + sargs[13:25] + [sargs[28]],
                wargs[:13] + wargs[14:],
                sargs[12],
                sargs[25],
                sargs[27],
                sargs[29],
            )
        return _lk_ball_pose_score(*sargs)

    def rotamer_score_lk_ball(self, *args) -> list[torch.Tensor]:
        from tmol.score.lk_ball.potentials._compiled import (
            _gen_pose_waters,
            _lk_ball_rotamer_score_shared,
        )

        common = args[:-5]
        pose_stack, hb, lk, block_pair, shared_idx = args[-5:]
        waters = _gen_pose_waters(*self._water_generation_args(common, pose_stack, hb))
        sargs = self._score_base_args(common, pose_stack, lk, waters, block_pair)
        if common[0].dtype == torch.float64:
            _convert_float64(sargs)
        return _lk_ball_rotamer_score_shared(*sargs, shared_idx)

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[PoseStack | HBondPackedBlockTypesParams | LKBallPackedBlockTypesParams]:
        ann = self.setup_packed_block_types(pose_stack.packed_block_types)
        hb = HBondDependentTerm.setup_packed_block_types(
            self, pose_stack.packed_block_types
        )
        return [pose_stack, hb, ann]


# ---------------------------------------------------------------------------
# CartBonded & GenBonded
# ---------------------------------------------------------------------------


@attrs.define(auto_attribs=True, slots=True, frozen=True)
class CartBondedPackedBlockTypesAnnotations:
    cartbonded_subgraphs: torch.Tensor
    cartbonded_subgraph_offsets: torch.Tensor
    cartbonded_subgraph_type_counts: torch.Tensor
    cartbonded_subgraph_type_offsets: torch.Tensor
    cartbonded_subgraph_param_indices: torch.Tensor
    cartbonded_max_subgraphs_per_block: int
    cartbonded_atom_unique_id_index: dict
    atom_unique_ids: torch.Tensor
    atom_wildcard_ids: torch.Tensor
    atom_cross_ids: torch.Tensor
    cartbonded_params_hash_keys: torch.Tensor
    cartbonded_params_hash_values: torch.Tensor
    connection_hash_keys: torch.Tensor
    connection_spans: torch.Tensor
    connection_paths: torch.Tensor
    atom_is_rosetta: torch.Tensor
    rosetta_typed: frozenset


class CartBondedEnergyTerm(AtomTypeDependentTerm, CartBondedPreparation):
    _class_name = "CartBonded"
    _term_key = "cartbonded"
    _n_bodies = 2
    _takes_movable_blocks = True
    _pose_op = ("tmol.score.cartbonded.potentials._compiled", "_cartbonded_pose_scores")
    _rotamer_op = (
        "tmol.score.cartbonded.potentials._compiled",
        "_cartbonded_rotamer_scores",
    )
    _packing_op = (
        "tmol.score.cartbonded.potentials._compiled",
        "_iter_packing_rotamer_scores",
    )
    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        CartBondedPreparation.__init__(
            self, param_db.scoring.cartbonded, param_db.scoring.genbonded.rosetta_typed
        )
        self._block_annotation_key = AnnotationKey.from_sources(self.cart_database)
        self._packed_annotation_key = AnnotationKey.from_sources(
            param_db.chemical,
            self.cart_database,
            param_db.scoring.genbonded,
            settings=(self.device,),
        )
        self._fragment_annotation_key = AnnotationKey.from_sources(
            settings=(self.device,)
        )
        self._ownership_annotation_key = AnnotationKey.from_sources(
            param_db.scoring.genbonded, settings=(self.device,)
        )

    def setup_block_type(
        self, block_type: RefinedResidueType
    ) -> CartBondedBlockAnnotations:
        super().setup_block_type(block_type)
        cached = _cached_annotation(
            block_type, "_cartbonded_annotation", self._block_annotation_key
        )
        if cached is not None:
            return cached
        return _store_annotation(
            block_type,
            "_cartbonded_annotation",
            self._block_annotation_key,
            self.prepare_block(block_type),
        )

    def _ownership_mask(self, pbt, prepared=None):
        cached = _cached_annotation(
            pbt, "_cartbonded_ownership_annotation", self._ownership_annotation_key
        )
        if cached is not None:
            return cached
        mask = (
            self.ownership_mask(pbt.active_block_types)
            if prepared is None
            else prepared
        )
        return _store_annotation(
            pbt,
            "_cartbonded_ownership_annotation",
            self._ownership_annotation_key,
            torch.tensor(mask, dtype=torch.int32, device=self.device),
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> CartBondedPackedBlockTypesAnnotations:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types
        if (
            _cached_annotation(
                pbt, "_cartbonded_fragment_annotation", self._fragment_annotation_key
            )
            is None
        ):
            frag = torch.as_tensor(
                numpy.asarray(
                    [bt.is_ligand_fragment for bt in pbt.active_block_types],
                    dtype=numpy.int32,
                ),
                device=self.device,
            )
            pbt.cartbonded_is_fragment = frag
            _store_annotation(
                pbt,
                "_cartbonded_fragment_annotation",
                self._fragment_annotation_key,
                frag,
                fields=("cartbonded_is_fragment",),
            )
        prev = _cached_annotation(
            pbt, "_cartbonded_annotation", self._packed_annotation_key
        )
        if prev is not None:
            return prev
        host = self.prepare_packed(
            pbt.active_block_types,
            [self.setup_block_type(bt) for bt in pbt.active_block_types],
            atom_ids=pbt.atom_unique_id_data,
        )

        def on_dev(name, val):
            if name == "atom_is_rosetta":
                return self._ownership_mask(pbt, val)
            if isinstance(val, numpy.ndarray):
                if name in (
                    "atom_unique_ids",
                    "atom_wildcard_ids",
                    "atom_cross_ids",
                ) and val is getattr(pbt.atom_unique_id_data, name):
                    return getattr(pbt, name)
                return torch.from_numpy(val).to(self.device)
            return val

        ann = CartBondedPackedBlockTypesAnnotations(
            **{
                f.name: on_dev(f.name, getattr(host, f.name))
                for f in attrs.fields(CartBondedPackedBlockTypesAnnotations)
            }
        )
        pbt.cartbonded_atom_is_rosetta = ann.atom_is_rosetta
        return _store_annotation(
            pbt,
            "_cartbonded_annotation",
            self._packed_annotation_key,
            ann,
            fields=("cartbonded_atom_is_rosetta",),
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        a = self.setup_packed_block_types(pbt)
        return [
            pose_stack.inter_residue_connections,
            pbt.atom_paths_from_conn,
            a.atom_unique_ids,
            a.atom_wildcard_ids,
            a.atom_is_rosetta,
            pbt.cartbonded_is_fragment,
            a.atom_cross_ids,
            a.connection_hash_keys,
            a.connection_spans,
            a.connection_paths,
            a.cartbonded_params_hash_keys,
            a.cartbonded_params_hash_values,
            a.cartbonded_subgraphs,
            a.cartbonded_subgraph_offsets,
            a.cartbonded_subgraph_type_counts,
            a.cartbonded_subgraph_type_offsets,
            a.cartbonded_subgraph_param_indices,
        ]


_GENBONDED_PACKED_FIELDS = (
    "genbonded_intra_subgraphs",
    "genbonded_intra_subgraph_offsets",
    "genbonded_intra_params",
    "genbonded_atom_type_hierarchy",
    "genbonded_atom_is_rosetta",
    "genbonded_connection_bond_bins",
    "genbonded_conn_scored_elsewhere",
    "genbonded_source_atom_index",
    "genbonded_source_block_type_index",
    "genbonded_inter_torsion_hash_keys",
    "genbonded_inter_torsion_hash_values",
    "genbonded_inter_improper_hash_keys",
    "genbonded_inter_improper_hash_values",
)
_GENBONDED_BLOCK_FIELDS = (
    "genbonded_intra_subgraphs",
    "genbonded_intra_params",
    "genbonded_atom_type_hierarchy",
)


class GenBondedEnergyTerm(AtomTypeDependentTerm, GenBondedPreparation):
    _class_name = "GenBonded"
    _term_key = "genbonded"
    _n_bodies = 2
    _takes_movable_blocks = True
    score_only_in_no_grad = True
    _pose_op = ("tmol.score.genbonded.potentials._compiled", "genbonded_pose_scores")
    _rotamer_op = (
        "tmol.score.genbonded.potentials._compiled",
        "genbonded_rotamer_scores",
    )
    _packing_op = (
        "tmol.score.genbonded.potentials._compiled",
        "_iter_packing_rotamer_scores",
    )
    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        GenBondedPreparation.__init__(
            self, param_db.chemical, param_db.scoring.genbonded
        )
        self._block_annotation_key = AnnotationKey.from_sources(
            param_db.chemical, self.gen_database
        )
        self._packed_annotation_key = AnnotationKey.from_sources(
            param_db.chemical, self.gen_database, settings=(self.device,)
        )

    def setup_block_type(
        self, block_type: RefinedResidueType
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        super().setup_block_type(block_type)
        prev = _cached_annotation(
            block_type, "_genbonded_annotation", self._block_annotation_key
        )
        if prev is not None:
            return prev
        ann = self.prepare_block(block_type)
        for name, val in zip(_GENBONDED_BLOCK_FIELDS, ann):
            setattr(block_type, name, val)
        return _store_annotation(
            block_type,
            "_genbonded_annotation",
            self._block_annotation_key,
            ann,
            fields=_GENBONDED_BLOCK_FIELDS,
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> tuple[torch.Tensor, ...]:
        super().setup_packed_block_types(packed_block_types)
        prev = _cached_annotation(
            packed_block_types, "_genbonded_annotation", self._packed_annotation_key
        )
        if prev is not None:
            return prev
        bts = packed_block_types.active_block_types
        block_vals = [self.setup_block_type(bt) for bt in bts]
        inter = _INTER_TABLE_CACHE.get_or_create(
            self.gen_database,
            self.device,
            lambda: tuple(
                torch.from_numpy(a).to(device=self.device) for a in self.inter_tables()
            ),
        )
        vals = (
            tuple(
                torch.from_numpy(a).to(device=self.device)
                for a in self.prepare_packed(bts, block_vals)
            )
            + inter
        )
        for name, val in zip(_GENBONDED_PACKED_FIELDS, vals):
            setattr(packed_block_types, name, val)
        return _store_annotation(
            packed_block_types,
            "_genbonded_annotation",
            self._packed_annotation_key,
            vals,
            fields=_GENBONDED_PACKED_FIELDS,
            bindings=tuple((bt, f) for bt in bts for f in _GENBONDED_BLOCK_FIELDS),
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        return [
            pose_stack.inter_residue_connections,
            pbt.atom_paths_from_conn,
            *self.setup_packed_block_types(pbt),
        ]


# ---------------------------------------------------------------------------
# BackboneTorsion, Disulfide, Dunbrack, MetalCoordination, Ref
# ---------------------------------------------------------------------------


@attr.s(frozen=True, slots=True, auto_attribs=True)
class BackboneTorsionPackedBlockTypesParams:
    bt_rama_table: Tensor[torch.int32][:, 2]
    bt_omega_table: Tensor[torch.int32][:, 2]
    bt_lower_conn_ind: Tensor[torch.int32][:]
    bt_upper_conn_ind: Tensor[torch.int32][:]
    bt_is_pro: Tensor[torch.int32][:]
    bt_backbone_torsion_atoms: Tensor[torch.int32][:, 12, 3]


def _invert_flag(found, block_type_name):
    return invert_flags(
        found["invert_phi"].values, found["invert_psi"].values, block_type_name
    )


class BackboneTorsionEnergyTerm(EnergyTerm):
    _class_name = "BackboneTorsion"
    _term_key = "backbone_torsion"
    _n_bodies = 2
    _takes_movable_blocks = True
    _pose_op = (
        "tmol.score.backbone_torsion.potentials._compiled",
        "_backbone_torsion_pose_score",
    )
    _rotamer_op = (
        "tmol.score.backbone_torsion.potentials._compiled",
        "_backbone_torsion_rotamer_score",
    )
    _packing_op = (
        "tmol.score.backbone_torsion.potentials._compiled",
        "_iter_packing_rotamer_scores",
    )
    device: torch.device
    param_resolver: BackboneTorsionParamResolver

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.device = device
        self.param_resolver = BackboneTorsionParamResolver.from_database(
            param_db.scoring.rama, param_db.scoring.omega_bbdep, device
        )
        self._block_annotation_key = AnnotationKey.from_sources(
            param_db.scoring.rama, param_db.scoring.omega_bbdep
        )
        self._packed_annotation_key = AnnotationKey.from_sources(
            param_db.scoring.rama, param_db.scoring.omega_bbdep, settings=(self.device,)
        )
        rp, op = self.param_resolver.rama_params, self.param_resolver.omega_params
        self.rama_tables = rp.tables
        self.rama_table_params = torch.cat(
            (rp.bbstarts.to(torch.float32), rp.bbsteps.to(torch.float32)), dim=1
        )
        self.omega_tables = op.tables
        self.omega_table_params = torch.cat(
            (op.bbstarts.to(torch.float32), op.bbsteps.to(torch.float32)), dim=1
        )

    def setup_block_type(
        self, block_type: RefinedResidueType
    ) -> BackboneTorsionBlockTypeParams:
        super().setup_block_type(block_type)
        cached = _cached_annotation(
            block_type, "_backbone_torsion_annotation", self._block_annotation_key
        )
        if cached is not None:
            return cached
        block_type.backbone_torsion_params = p = (
            self.param_resolver.host_preparation.prepare_block(block_type)
        )
        return _store_annotation(
            block_type,
            "_backbone_torsion_annotation",
            self._block_annotation_key,
            p,
            fields=("backbone_torsion_params",),
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> BackboneTorsionPackedBlockTypesParams:
        super().setup_packed_block_types(packed_block_types)
        cached = _cached_annotation(
            packed_block_types,
            "_backbone_torsion_annotation",
            self._packed_annotation_key,
        )
        if cached is not None:
            return cached
        blocks = [
            self.setup_block_type(bt) for bt in packed_block_types.active_block_types
        ]
        host = self.param_resolver.host_preparation.prepare_packed(blocks)
        p = BackboneTorsionPackedBlockTypesParams(
            **{
                k: torch.tensor(v, device=packed_block_types.device)
                for k, v in host.items()
            }
        )
        packed_block_types.backbone_torsion_params = p
        return _store_annotation(
            packed_block_types,
            "_backbone_torsion_annotation",
            self._packed_annotation_key,
            p,
            fields=("backbone_torsion_params",),
            bindings=tuple(
                (bt, "backbone_torsion_params")
                for bt in packed_block_types.active_block_types
            ),
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        bp = pbt.backbone_torsion_params
        return [
            pose_stack.block_type_ind,
            pose_stack.inter_residue_connections,
            pbt.atom_downstream_of_conn,
            bp.bt_rama_table,
            bp.bt_omega_table,
            bp.bt_lower_conn_ind,
            bp.bt_upper_conn_ind,
            bp.bt_is_pro,
            bp.bt_backbone_torsion_atoms,
            self.rama_tables,
            self.rama_table_params,
            self.omega_tables,
            self.omega_table_params,
        ]


class DisulfideEnergyTerm(EnergyTerm):
    _class_name = "Disulfide"
    _term_key = "disulfide"
    _n_bodies = 2
    _pose_op = ("tmol.score.disulfide.potentials._compiled", "_disulfide_pose_scores")
    _rotamer_op = (
        "tmol.score.disulfide.potentials._compiled",
        "_disulfide_rotamer_scores",
    )
    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.global_params = DisulfideGlobalParams.from_database(
            param_db.scoring.disulfide, device
        )
        self.device = device
        self._block_annotation_key = AnnotationKey.from_sources()
        self._packed_annotation_key = AnnotationKey.from_sources(
            settings=(self.device,)
        )

    @property
    def score_only_in_no_grad(self) -> bool:
        return self.device.type == "cuda"

    def setup_block_type(self, block_type: RefinedResidueType) -> numpy.ndarray:
        super().setup_block_type(block_type)
        cached = _cached_annotation(
            block_type, "_disulfide_annotation", self._block_annotation_key
        )
        if cached is not None:
            return cached
        block_type.disulfide_connections = conns = disulfide_connections(block_type)
        return _store_annotation(
            block_type,
            "_disulfide_annotation",
            self._block_annotation_key,
            conns,
            fields=("disulfide_connections",),
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> tuple[torch.Tensor, torch.Tensor]:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types
        cached = _cached_annotation(
            pbt, "_disulfide_annotation", self._packed_annotation_key
        )
        if cached is not None:
            return cached
        conns, mirrored = pack_disulfide_connections(
            pbt.active_block_types,
            pbt.max_n_conn,
            [self.setup_block_type(bt) for bt in pbt.active_block_types],
        )
        pbt.disulfide_conns = dc = torch.tensor(conns, device=self.device)
        pbt.disulfide_bt_is_mirrored = dm = torch.tensor(mirrored, device=self.device)
        pbt._disulfide_parameter_signs = torch.tensor(
            disulfide_parameter_signs(mirrored), device=self.device
        )
        return _store_annotation(
            pbt,
            "_disulfide_annotation",
            self._packed_annotation_key,
            (dc, dm),
            fields=(
                "disulfide_conns",
                "disulfide_bt_is_mirrored",
                "_disulfide_parameter_signs",
            ),
            bindings=tuple(
                (bt, "disulfide_connections") for bt in pbt.active_block_types
            ),
        )

    def pose_score_term_is_invariant_zero(self, pose_stack: PoseStack) -> bool:
        bti = pose_stack.block_type_ind64
        dslf = pose_stack.packed_block_types.disulfide_conns[bti.clamp_min(0)]
        return not bool(
            (
                dslf
                & (pose_stack.inter_residue_connections[..., 0] >= 0)
                & (bti >= 0).unsqueeze(-1)
            ).any()
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        values = torch.stack(
            [
                (
                    torch.ones_like(self.global_params.shift)
                    if p.attribute is None
                    else getattr(self.global_params, p.attribute)
                ).to(torch.float)
                for p in _DisulfideParameter
            ],
            dim=1,
        )
        pbt = pose_stack.packed_block_types
        return [
            pose_stack.block_type_ind,
            pose_stack.inter_residue_connections,
            pbt.disulfide_conns,
            pbt.atom_downstream_of_conn,
            values * pbt._disulfide_parameter_signs,
        ]


class DunbrackEnergyTerm(EnergyTerm):
    _class_name = "Dunbrack"
    _term_key = "dunbrack"
    _n_bodies = 1
    _takes_movable_blocks = True
    score_only_in_no_grad = True
    _pose_op = ("tmol.score.dunbrack.potentials._compiled", "_dunbrack_pose_scores")
    _rotamer_op = (
        "tmol.score.dunbrack.potentials._compiled",
        "_dunbrack_rotamer_scores",
    )
    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.global_params = DunbrackParamResolver.from_database(
            param_db.scoring.dun, device
        )
        self.dunbrack_db = [
            getattr(self.global_params.scoring_db, f.name)
            for f in attr.fields(ScoringDunbrackDatabaseView)
        ]
        self.device = device
        self._block_annotation_key = AnnotationKey.from_sources(param_db.scoring.dun)
        self._annotation_key = AnnotationKey.from_sources(self.global_params)
        self._table_indices = []
        for name in (
            "all_table_indices",
            "rotameric_table_indices",
            "semirotameric_table_indices",
        ):
            tbl = getattr(self.global_params, name)
            if not tbl.index.is_unique:
                raise ValueError("Dunbrack residue lookup names must be unique")
            self._table_indices.append(dict(tbl["dun_table_name"].items()))
        self._aux = {
            f.name: getattr(self.global_params.scoring_db_aux, f.name).cpu().tolist()
            for f in attr.fields(type(self.global_params.scoring_db_aux))
        }

    def _create_block_attrs(self, block_type: RefinedResidueType) -> DunbrackBlockAttrs:
        return prepare_dunbrack_block(block_type, self._table_indices, self._aux)

    def setup_block_type(self, block_type: RefinedResidueType) -> DunbrackBlockAttrs:
        super().setup_block_type(block_type)
        cached = _cached_annotation(
            block_type, "_dunbrack_annotation", self._block_annotation_key
        )
        if cached is None:
            cached = _store_annotation(
                block_type,
                "_dunbrack_annotation",
                self._block_annotation_key,
                self._create_block_attrs(block_type),
            )
        block_type.dunbrack_attrs = cached
        return cached

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> list[torch.Tensor]:
        super().setup_packed_block_types(packed_block_types)
        cached = _cached_annotation(
            packed_block_types, "_dunbrack_packed_annotation", self._annotation_key
        )
        if cached is None:
            for bt in packed_block_types.active_block_types:
                self.setup_block_type(bt)
            prep = pack_dunbrack_blocks(
                [bt.dunbrack_attrs for bt in packed_block_types.active_block_types]
            )
            cached = [_dev_tensor(v, self.device, torch.int32) for v in prep.values()]
            _store_annotation(
                packed_block_types,
                "_dunbrack_packed_annotation",
                self._annotation_key,
                cached,
                bindings=tuple(
                    (bt, "dunbrack_attrs")
                    for bt in packed_block_types.active_block_types
                ),
            )
        packed_block_types.dunbrack_packed_block_data = cached
        return cached

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        return [
            pose_stack.inter_residue_connections,
            pbt.atom_downstream_of_conn,
            *self.dunbrack_db,
            *self.setup_packed_block_types(pbt),
        ]

    def pack_data_keyed_on_block_type(
        self,
        active_block_types: Sequence[RefinedResidueType],
        field_getter: Callable[[RefinedResidueType], numpy.ndarray | int | None],
        default_fill: int = -1,
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        return torch.as_tensor(
            pack_dunbrack_field(
                [field_getter(bt) for bt in active_block_types], default_fill
            ),
            dtype=torch.int32,
            device=device or self.device,
        )


class MetalCoordinationEnergyTerm(EnergyTerm, MetalCoordinationPreparation):
    _class_name = "MetalCoordination"
    _term_key = "metal"
    _n_bodies = 2
    _takes_movable_blocks = True
    _pose_op = (
        "tmol.score.metal.potentials._compiled",
        "_metal_coordination_pose_scores",
    )
    _rotamer_op = (
        "tmol.score.metal.potentials._compiled",
        "_metal_coordination_rotamer_scores",
    )

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.device = device
        MetalCoordinationPreparation.__init__(self, param_db.scoring.metal_coordination)
        self._packed_annotation_key = AnnotationKey.from_sources(
            self.params, settings=(self.device,)
        )

    def setup_packed_block_types(self, packed_block_types: PackedBlockTypes):
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types
        cached = _cached_annotation(
            pbt, "_metal_coordination_annotation", self._packed_annotation_key
        )
        if cached is not None:
            return cached
        host = self.prepare_packed(
            pbt.active_block_types, pbt.chem_db.atom_types, pbt.max_n_conn
        )
        fields: dict[str, Any] = {
            k: torch.from_numpy(v).to(self.device) for k, v in host.items()
        }
        fields["metal_coordination_host"] = host
        for k, v in fields.items():
            setattr(pbt, k, v)
        return _store_annotation(
            pbt,
            "_metal_coordination_annotation",
            self._packed_annotation_key,
            tuple(fields[k] for k in host),
            fields=tuple(fields),
        )

    def pose_score_term_is_invariant_zero(self, pose_stack: PoseStack) -> bool:
        bti = pose_stack.block_type_ind64
        is_metal = (
            pose_stack.packed_block_types.metal_coordination_conn_metal[
                bti.clamp_min(0)
            ]
            >= 0
        ).any(-1)
        return not bool((is_metal & (bti >= 0)).any())

    def check_donors(self, pose_stack: PoseStack) -> None:
        host = pose_stack.packed_block_types.metal_coordination_host
        validate_donors(
            pose_stack.block_type_ind64.detach().cpu().numpy(),
            pose_stack.inter_residue_connections64.detach().cpu().numpy(),
            host["metal_coordination_conn_virt"],
            host["metal_coordination_conn_key"],
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        self.check_donors(pose_stack)
        return [
            pose_stack.inter_residue_connections,
            pbt.conn_atom,
            pbt.metal_coordination_conn_metal,
            pbt.metal_coordination_conn_virt,
            pbt.metal_coordination_conn_key,
            pbt.metal_coordination_site_params,
            pbt.metal_coordination_fan_atoms,
            pbt.metal_coordination_fan_params,
            pbt.metal_coordination_bridge_internal_metal,
            pbt.metal_coordination_bridge_internal_d0,
            pbt.metal_coordination_bridge_params,
        ]


class _RefAnnotationSource:
    pass


class RefEnergyTerm(EnergyTerm):
    _class_name = "Ref"
    _term_key = "ref"
    _n_bodies = 1
    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.ref_weights = param_db.scoring.ref.weights
        self.weights_override = None
        self.device = device
        self._default_annotation_source = param_db.scoring.ref
        self._override_annotation_source = None

    def set_options(self, options: dict) -> None:
        override = options.get("ref_weights")
        if override is not self.weights_override:
            self._override_annotation_source = (
                _RefAnnotationSource() if override else None
            )
        self.weights_override = override

    def _resolved_weights(self) -> dict:
        return self.weights_override if self.weights_override else self.ref_weights

    def _annotation_key(self, *, packed: bool = False):
        src = self._override_annotation_source or self._default_annotation_source
        sig = tuple(sorted(self._resolved_weights().items()))
        if not packed:
            c = getattr(self, "_block_annotation_key", None)
            if c is not None and c.sources[0]() is src and c.settings == (sig,):
                return c
        key = AnnotationKey.from_sources(
            src, settings=(sig, self.device) if packed else (sig,)
        )
        if not packed:
            self._block_annotation_key = key
        return key

    def setup_block_type(self, block_type: RefinedResidueType) -> float:
        super().setup_block_type(block_type)
        key = self._annotation_key()
        cached = _cached_annotation(block_type, "_ref_annotation", key)
        if cached is not None:
            return cached
        block_type.ref_weight = w = reference_weight(
            block_type, self._resolved_weights()
        )
        return _store_annotation(
            block_type, "_ref_annotation", key, w, fields=("ref_weight",)
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> torch.Tensor:
        super().setup_packed_block_types(packed_block_types)
        key = self._annotation_key(packed=True)
        cached = _cached_annotation(packed_block_types, "_ref_annotation", key)
        if cached is not None:
            return cached
        weights = torch.as_tensor(
            [self.setup_block_type(bt) for bt in packed_block_types.active_block_types],
            dtype=torch.float32,
            device=self.device,
        )
        packed_block_types.ref_weights = weights
        return _store_annotation(
            packed_block_types,
            "_ref_annotation",
            key,
            weights,
            fields=("ref_weights",),
            bindings=tuple(
                (bt, "ref_weight") for bt in packed_block_types.active_block_types
            ),
        )

    def get_pose_score_term_function(
        self,
    ) -> Callable[..., Sequence[torch.Tensor | None]]:
        return _eval_ref_energy_for_pose

    def get_rotamer_score_term_function(
        self,
    ) -> Callable[..., Sequence[torch.Tensor | None]]:
        return _eval_ref_energy_for_rotamers

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        ref_w = pose_stack.packed_block_types.ref_weights
        block_ref, pose_ref = reference_energies(
            pose_stack.block_type_ind.detach().cpu().numpy(),
            ref_w.detach().cpu().numpy(),
        )
        return [
            torch.as_tensor(block_ref, device=self.device),
            torch.as_tensor(pose_ref, device=self.device).unsqueeze(0),
            ref_w,
        ]


def _eval_ref_energy_for_pose(*args):
    coords, block_ref, pose_ref, _, output_bp = (
        args[0],
        args[13],
        args[14],
        args[15],
        args[16],
    )
    score = torch.diag_embed(block_ref).unsqueeze(0) if output_bp else pose_ref
    return _coordinate_independent_score(coords, score), None


def _eval_ref_energy_for_rotamers(*args):
    rot_coords, pose_ind, bt_ind, n_rots = args[0], args[6], args[7], args[8]
    ref_w, output_bp = args[16], args[17]
    bt64 = bt_ind.to(torch.int64)
    assert rot_coords.dtype == ref_w.dtype
    rot_ref = ref_w[bt64.clamp_min(0)]
    rot_scores = torch.where(bt64 >= 0, rot_ref, torch.zeros_like(rot_ref))
    dev = rot_coords.device
    if output_bp:
        n = pose_ind.shape[0]
        r = torch.arange(n, dtype=torch.int32, device=dev)
        return _coordinate_independent_score(
            rot_coords, rot_scores.unsqueeze(0)
        ), torch.stack((pose_ind, r, r))
    out = torch.zeros_like(n_rots, dtype=ref_w.dtype)
    out.index_add_(0, pose_ind.to(torch.int64), rot_scores)
    return _coordinate_independent_score(rot_coords, out.unsqueeze(0)), torch.zeros(
        (0,), dtype=torch.int32, device=dev
    )


# ---------------------------------------------------------------------------
# Constraint
# ---------------------------------------------------------------------------


def _constraint_torsion(atoms):
    from tmol.score.constraint.potentials._compiled import _get_torsion_angle

    return _get_torsion_angle(atoms)


_CONSTRAINT_OPS = _cphys.ConstraintOps(
    norm=lambda v: torch.linalg.norm(v, dim=-1),
    where=torch.where,
    trunc=torch.trunc,
    sign=torch.sign,
    torsion=_constraint_torsion,
)


@attr.s(frozen=True, slots=True, auto_attribs=True)
class _ConstraintScoringPlan:
    function_rows: tuple[tuple[int, torch.Tensor], ...]
    pose_rows: torch.Tensor

    @classmethod
    def build(cls, cs: ConstraintSet, n_poses: int):
        fn_inds = cs.constraint_function_inds
        fn_rows = tuple(
            (i, rows)
            for i in range(len(cs.constraint_functions))
            if (rows := torch.nonzero(fn_inds == i).flatten()).numel()
        )
        n = fn_inds.shape[0]
        pose = cs.constraint_unique_blocks[:, 0].long()
        counts = torch.bincount(pose, minlength=n_poses)
        order = torch.argsort(pose, stable=True)
        starts = torch.cumsum(counts, 0) - counts
        slot = torch.arange(n, device=pose.device) - starts[pose[order]]
        pose_rows = torch.full(
            (n_poses, int(counts.max()) if n else 0),
            n,
            dtype=torch.long,
            device=pose.device,
        )
        pose_rows[pose[order], slot] = order
        return cls(fn_rows, pose_rows)


class ConstraintEnergyTerm(EnergyTerm):
    """Score coordinate and geometric constraints attached to a pose stack."""

    _class_name = "Constraint"
    _term_key = "constraint"
    _n_bodies = 1
    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.device = device

    @classmethod
    def get_torsion_angle_test(cls, tensor: torch.Tensor) -> torch.Tensor:
        return _constraint_torsion(tensor)

    @classmethod
    def harmonic(cls, atoms: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        return _cphys.harmonic(atoms, params, _CONSTRAINT_OPS)

    @classmethod
    def harmonic_coordinate(
        cls, atoms: torch.Tensor, params: torch.Tensor
    ) -> torch.Tensor:
        return _cphys.harmonic_coordinate(atoms, params, _CONSTRAINT_OPS)

    @classmethod
    def bounded(cls, atoms: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        return _cphys.bounded(atoms, params, _CONSTRAINT_OPS)

    @classmethod
    def harmonic_angle(cls, atoms: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        return _cphys.harmonic_angle(atoms, params, _CONSTRAINT_OPS)

    @classmethod
    def circular_harmonic(
        cls, atoms: torch.Tensor, params: torch.Tensor
    ) -> torch.Tensor:
        return _cphys.circularharmonic(atoms, params, _CONSTRAINT_OPS)

    circularharmonic = circular_harmonic

    def get_pose_score_term_function(
        self,
    ) -> Callable[..., Sequence[torch.Tensor | None]]:
        return self._constraint_pose_scores_positional

    def get_rotamer_score_term_function(
        self,
    ) -> Callable[..., Sequence[torch.Tensor | None]]:
        return self.constraint_rotamer_scores

    def constraint_rotamer_scores(self, *args) -> tuple[torch.Tensor, torch.Tensor]:
        *score_args, output_bp = (*args[:12], *args[13:])
        return self.constraint_pose_scores(
            *score_args, output_block_pair_energies=output_bp, _sparse_rotamers=True
        )

    def _constraint_pose_scores_positional(self, *args):
        *score_args, output_bp = args
        return self.constraint_pose_scores(
            *score_args, output_block_pair_energies=output_bp
        )

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[ConstraintSet | _ConstraintScoringPlan | None]:
        cs = pose_stack.get_constraint_set()
        return [
            cs,
            (
                None
                if cs is None
                else _ConstraintScoringPlan.build(cs, pose_stack.n_poses)
            ),
        ]

    def constraint_pose_scores(
        self,
        coords: torch.Tensor,
        rot_coord_offset: torch.Tensor,
        pose_ind_for_atom: torch.Tensor,
        rot_offset_for_block: torch.Tensor,
        first_rot_block_type: torch.Tensor,
        block_ind_for_rot: torch.Tensor,
        pose_for_rot: torch.Tensor,
        block_type_ind_for_rot: torch.Tensor,
        n_rots_for_pose: torch.Tensor,
        rot_offset_for_pose: torch.Tensor,
        n_rots_for_block: torch.Tensor,
        rot_offset_for_block_2: torch.Tensor,
        max_n_rots_per_pose: int,
        constraint_set: ConstraintSet | None,
        plan: _ConstraintScoringPlan | None,
        *,
        output_block_pair_energies: bool = False,
        _sparse_rotamers: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dev = coords.device
        empty_idx = torch.zeros((3, 0), dtype=torch.int32, device=dev)
        if constraint_set is None:
            if _sparse_rotamers:
                return torch.zeros((1, 0), dtype=coords.dtype, device=dev), empty_idx
            n_poses, max_b = first_rot_block_type.shape
            if not output_block_pair_energies:
                return (
                    torch.zeros((1, n_poses), dtype=coords.dtype, device=dev),
                    empty_idx,
                )
            if n_rots_for_block.max().item() > 1:
                return torch.zeros((1, 0), dtype=coords.dtype, device=dev), empty_idx
            return (
                torch.zeros((1, n_poses, max_b, max_b), dtype=coords.dtype, device=dev),
                empty_idx,
            )

        has_rotamers = _sparse_rotamers or (
            output_block_pair_energies and bool((n_rots_for_block.max() > 1).item())
        )
        from tmol.score.constraint.potentials._compiled import (
            _expand_constraint_candidates,
        )

        exec_dev = dev if dev.type in ("cpu", "cuda") else torch.device("cpu")
        inputs = (
            constraint_set.constraint_atoms,
            constraint_set.constraint_num_unique_blocks,
            constraint_set.constraint_unique_blocks,
            rot_coord_offset,
            n_rots_for_block,
            rot_offset_for_block,
        )
        rot_atoms, src_rows, rot_inds = (
            v.to(dev)
            for v in _expand_constraint_candidates(
                *(v.to(exec_dev) for v in inputs), has_rotamers
            )
        )
        fn_inds = constraint_set.constraint_function_inds[src_rows]
        params = constraint_set.constraint_params[src_rows]
        atom_coords = coords[rot_atoms.flatten()].view(
            rot_atoms.size(0), rot_atoms.size(1), 3
        )

        scores = torch.zeros((len(fn_inds),), dtype=coords.dtype, device=dev)
        fn_rows = (
            plan.function_rows
            if plan is not None and not has_rotamers
            else [
                (i, torch.nonzero(fn_inds == i).flatten())
                for i in range(len(constraint_set.constraint_functions))
            ]
        )
        for ind, rows in fn_rows:
            res = constraint_set.constraint_functions[ind](
                atom_coords[rows], params[rows]
            )
            scores = scores.index_put((rows,), res.to(scores.dtype))

        if not has_rotamers and not output_block_pair_energies and plan is not None:
            scores = torch.cat((scores, scores.new_zeros(1)))[plan.pose_rows].sum(dim=1)
        elif not has_rotamers:
            n_poses, max_b = first_rot_block_type.shape
            scores = torch.sparse_coo_tensor(
                rot_inds.transpose(0, 1), scores, size=(n_poses, max_b, max_b)
            ).to_dense()
            if not output_block_pair_energies:
                scores = scores.sum(dim=(1, 2))
        return scores.unsqueeze(0), rot_inds.transpose(0, 1)
