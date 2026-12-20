"""Standard native/Torch energy terms over shared ``tmol_core.scoring``."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from operator import attrgetter
from typing import Any
import weakref

import attr
import numpy
import torch

from tmol.chemical import RefinedResidueType
from tmol.database import ParameterDatabase
from tmol.pose._constraint_set import ConstraintSet
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.constraints import prepare_geometric_constraint_groups
from tmol_core.pose.pose_stack import PoseStack
from tmol.score._annotation_cache import (
    AnnotationKey,
    _cached_annotation,
    _get_or_store_annotation,
    _latest_annotation,
    _store_annotation,
)
from tmol.score._atom_type_dependent_term import AtomTypeDependentTerm
from tmol.score._bond_dependent_term import BondDependentTerm
from tmol.score._chemical_database import AtomTypeParamResolver
from tmol.score._energy_term import EnergyTerm, _score_bridge, _ScoreKernels
from tmol_core.scoring.channels import bind_score_terms
from tmol.score.backbone_torsion._params import BackboneTorsionParamResolver
from tmol.score.common._convert_float64 import _convert_float64
from tmol.score.common._scoring_module import (
    _coordinate_independent_score,
    _iter_rotamer_dispatches,
    _parameter_versions,
    _parameters_changed,
)
from tmol.score.disulfide._params import DisulfideGlobalParams
from tmol.score.dunbrack._params import DunbrackParamResolver
from tmol.score.elec._params import ElecParamResolver
from tmol.score.hbond._hbond_dependent_term import HBondDependentTerm
from tmol.score.hbond._params import CompactedHBondDatabase
from tmol.score.ljlk._params import LJLKGlobalParams, LJLKParamResolver, LJLKTypeParams
from tmol.score.lk_ball._params import (
    LKBallBlockTypeParams,
    LKBallPackedBlockTypesParams,
)
from tmol.utility import resolve_device
from tmol.utility.weak_identity_cache import WeakIdentityLRU
from tmol_core.chemical.bonds import native_bond_inputs
from tmol_core.pack.rotamer_set import RotamerSet
from tmol_core.pack.streaming import block_pair_count
from tmol_core.scoring.tiling import tile_subset_indices
from tmol_core.scoring import constraints as _cphys
from tmol_core.scoring.backbone_torsion import (  # noqa: F401
    BackboneTorsionBlockTypeParams,
    BackboneTorsionPackedBlockTypesParams,
)
from tmol_core.scoring.cartbonded import (  # noqa: F401
    CROSS_RES_PREFIX,
    CartBondedBlockAnnotations,
    CartBondedPackedData,
    CartBondedPreparation,
)
from tmol_core.scoring.count_pair import packed_ljlk_distances
from tmol_core.scoring.disulfide import (
    disulfide_parameter_columns,
    DisulfidePreparation,
    disulfide_connections,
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
    charge_override_settings,
    native_elec_global_parameters,
    pack_elec_parameters,
    prepare_elec_block,
)
from tmol_core.scoring.genbonded import (  # noqa: F401
    MAX_HIER_DEPTH,
    GenBondedPreparation,
    has_generic_atoms,
    _linear_centers,
)
from tmol_core.scoring.hbond import (
    HBOND_TILE_FIELDS,
    LK_BALL_TILE_FIELDS,
    hbond_base_tiles,
)
from tmol_core.scoring.ljlk import (
    LJLK_NATIVE_TYPE_FIELDS,
    LJLKOptions,
    ljlk_global_columns,
    ljlk_type_columns,
    ljlk_type_parameters,
)
from tmol_core.scoring.lk_ball import (
    LK_BALL_SCORING_FIELDS,
    WATER_TORSION_FIELDS,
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
from tmol_core.scoring.plan import (
    RotamerScoreInputs,
    elec_tables,
    ljlk_tables,
    pose_score_inputs,
    rotamer_score_indices,
)
from tmol_core.scoring.ref import reference_energies

_PACK_HBOND_ROTAMER_CANDIDATE_WINDOW = 32 * 1024
_INTER_TABLE_CACHE = WeakIdentityLRU()


def _dev_tensor(arr: numpy.ndarray, device: torch.device, dtype=None) -> torch.Tensor:
    if arr.size == 0:
        return torch.empty(
            arr.shape,
            dtype=dtype if dtype is not None else torch.from_numpy(arr).dtype,
            device=device,
        )
    t = torch.from_numpy(numpy.ascontiguousarray(arr))
    return t.to(device=device, dtype=dtype or t.dtype)


_hbond_tiles = attrgetter(*HBOND_TILE_FIELDS)
_lk_ball_tiles = attrgetter(*LK_BALL_TILE_FIELDS)
_lk_ball_scoring_tiles = attrgetter(*LK_BALL_SCORING_FIELDS)
_water_torsions = attrgetter(*WATER_TORSION_FIELDS)


def _set_attrs(obj, mapping: dict[str, Any]):
    for k, v in mapping.items():
        setattr(obj, k, v)


def _scoring_annotation(term, pbt, name, key):
    """Reuse the active tables without republishing every residue attribute."""
    cached = _latest_annotation(pbt, name, key)
    return term.setup_packed_block_types(pbt) if cached is None else cached


def _pair_parameters(*args):
    """Share integer topology, but isolate editable tables from cached chemistry."""
    tables = list(args)
    for i, t in enumerate(tables):
        if torch.is_tensor(t) and t.is_floating_point() and not t.requires_grad:
            tables[i] = t.clone()
    return tables


def _direct_pair_args(args, prepare):
    """Accept the original pose and annotation arguments in direct term calls."""
    if isinstance(args[-4], PoseStack):
        # HBond callers can omit the precomputed base indices.
        args = (*args[:-2], None, *args[-2:])
    if isinstance(args[-5], PoseStack):
        args = (*args[:-5], *prepare(*args[-5:-2]), *args[-2:])
    if args[0].dtype == torch.float64:
        args = list(args)
        _convert_float64(args)
    return args


# ---------------------------------------------------------------------------
# LJLK
# ---------------------------------------------------------------------------


class LJLKEnergyTerm(LJLKOptions, AtomTypeDependentTerm, BondDependentTerm):
    _term_key = "ljlk"
    _rotamer_dispatch_key = "sphere_overlap"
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

    def get_block_neighbor_cutoff(self) -> float:
        return self._max_dis

    def setup_block_type(
        self, block_type: RefinedResidueType
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        self._ljlk_param_resolver.validate_block_type(block_type)
        atom_params = super().setup_block_type(block_type)

        def build():
            heavy, counts = tile_subset_indices(atom_params[1], self.tile_size)
            block_type.ljlk_heavy_atoms_in_tile = heavy
            block_type.ljlk_n_heavy_atoms_in_tile = counts
            return (heavy, counts)

        return _get_or_store_annotation(
            block_type,
            "_ljlk_annotation",
            self._ljlk_block_key,
            build,
            fields=("ljlk_heavy_atoms_in_tile", "ljlk_n_heavy_atoms_in_tile"),
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> tuple[torch.Tensor, ...]:
        atom_params = super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types
        fields = (
            "ljlk_heavy_atoms_in_tile",
            "ljlk_n_heavy_atoms_in_tile",
            "ljlk_bond_separation",
            "ljlk_all_atoms_ligand_typed",
        )

        def build():
            blocks = [self.setup_block_type(bt) for bt in pbt.active_block_types]
            max_tiles = (pbt.max_n_atoms - 1) // self.tile_size + 1
            heavy = numpy.full(
                (pbt.n_types, max_tiles * self.tile_size), -1, dtype=numpy.int32
            )
            n_heavy = numpy.zeros((pbt.n_types, max_tiles), dtype=numpy.int32)
            for i, (h, c) in enumerate(blocks):
                heavy[i, : c.shape[0] * self.tile_size] = h
                n_heavy[i, : c.shape[0]] = c
            distances, all_lig = packed_ljlk_distances(
                pbt.active_block_types, pbt.max_n_atoms, self.rosetta_typed
            )
            vals = {
                "ljlk_heavy_atoms_in_tile": torch.as_tensor(heavy, device=self.device),
                "ljlk_n_heavy_atoms_in_tile": torch.as_tensor(
                    n_heavy, device=self.device
                ),
                "ljlk_bond_separation": torch.from_numpy(distances).to(self.device),
                "ljlk_all_atoms_ligand_typed": torch.from_numpy(all_lig).to(
                    self.device
                ),
            }
            _set_attrs(pbt, vals)
            return (
                vals["ljlk_n_heavy_atoms_in_tile"],
                vals["ljlk_heavy_atoms_in_tile"],
                atom_params[0],
                vals["ljlk_bond_separation"],
                vals["ljlk_all_atoms_ligand_typed"],
            )

        return _get_or_store_annotation(
            pbt,
            "_ljlk_annotation",
            self._ljlk_packed_key,
            build,
            fields=fields,
            block_fields=("ljlk_heavy_atoms_in_tile", "ljlk_n_heavy_atoms_in_tile"),
        )

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | float]:
        pbt = pose_stack.packed_block_types
        ann = _scoring_annotation(self, pbt, "_ljlk_annotation", self._ljlk_packed_key)
        fields = {
            name: getattr(self.type_params, name).to(torch.float32)
            for name in LJLK_NATIVE_TYPE_FIELDS
        }
        type_params = torch.stack(ljlk_type_columns(fields, torch.sqrt), dim=1)
        global_params = torch.stack(
            ljlk_global_columns(self.global_params, self.soft_repulsive), dim=1
        )
        sep = pose_stack._ensure_bondsep()
        return [
            sep.near_blocks,
            sep.bondsep,
            pbt.n_atoms,
            *ann[:2],
            *ljlk_tables(pbt, *ann[2:], type_params),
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


_ELEC_FIELDS = (
    "elec_partial_charge",
    "elec_inter_repr_path_distance",
    "elec_intra_repr_path_distance",
)


def _elec_key(key, block_types):
    settings = charge_override_settings(block_types)
    return AnnotationKey(key.sources, key.settings + settings) if settings else key


class ElecEnergyTerm(AtomTypeDependentTerm, BondDependentTerm):
    _term_key = "elec"
    _rotamer_dispatch_key = "sphere_overlap"
    _shared_rotamer_dispatch = True
    score_only_in_no_grad = True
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

        def build():
            prev = _latest_annotation(block_type, "_elec_annotation")
            pc = self.param_resolver.get_partial_charges_for_block(block_type)
            rep = self.param_resolver.get_bonded_path_length_mapping_for_block(
                block_type
            )
            ann = prepare_elec_block(
                block_type, pc, rep, self.rosetta_typed, previous=prev
            )
            block_type.elec_partial_charge = pc
            block_type.elec_inter_repr_path_distance = ann.geometry.inter
            block_type.elec_intra_repr_path_distance = ann.geometry.intra
            return ann

        return _get_or_store_annotation(
            block_type,
            "_elec_annotation",
            _elec_key(self._block_annotation_key, (block_type,)),
            build,
            fields=_ELEC_FIELDS,
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> _PackedElecParameters:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types

        def build():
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
            packed = pack_elec_parameters(
                pbt.active_block_types,
                blocks,
                pbt.max_n_atoms,
                include_geometry=not reuse_geom,
                include_ligand_flags=prev is None,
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
                if prev is not None
                else torch.as_tensor(packed.all_ligand_typed, device=self.device)
            )
            pbt.elec_partial_charge, pbt.elec_inter_repr_path_distance = charges, inter
            pbt.elec_intra_repr_path_distance, pbt.elec_all_atoms_ligand_typed = (
                intra,
                all_lig,
            )
            return _PackedElecParameters(
                self.rosetta_typed, charges, inter, intra, all_lig, geom
            )

        return _get_or_store_annotation(
            pbt,
            "_elec_annotation",
            _elec_key(self._packed_annotation_key, pbt.active_block_types),
            build,
            fields=(*_ELEC_FIELDS, "elec_all_atoms_ligand_typed"),
            block_fields=_ELEC_FIELDS,
        )

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | float]:
        if self._scoring_global_params is None:
            self._scoring_global_params = torch.from_numpy(
                native_elec_global_parameters(self.elec_database.global_parameters)
            ).to(pose_stack.device)
            self._max_dis = float(self.elec_database.global_parameters.elec_max_dis)
        pbt = pose_stack.packed_block_types
        key = _elec_key(self._packed_annotation_key, pbt.active_block_types)
        p = _scoring_annotation(self, pbt, "_elec_annotation", key)
        sep = pose_stack._ensure_bondsep()
        return _pair_parameters(
            sep.near_blocks,
            sep.bondsep,
            pbt.n_atoms,
            *elec_tables(pbt, p),
            self._scoring_global_params,
            self._max_dis,
        )


# ---------------------------------------------------------------------------
# HBond
# ---------------------------------------------------------------------------


def _hbond_bases(common, connections, bonds, tiles, is_hydrogen):
    args = (
        *common[:2],
        *common[3:8],
        connections,
        *bonds,
        *hbond_base_tiles(tiles),
        is_hydrogen,
    )
    with torch.no_grad():
        return _score_bridge("hbond_bases")(False, args)[1]


def _hbond_base_indices(pose_stack, hb, rotamer_set=None):
    if rotamer_set is None:
        common = (
            pose_stack.coords.reshape(-1, 3).contiguous(),
            *pose_score_inputs(pose_stack),
        )
    else:
        common = (
            rotamer_set.coords.reshape(-1, 3),
            *(t.to(torch.int32) for t in rotamer_score_indices(rotamer_set)),
        )
    return _hbond_bases(
        common,
        pose_stack.inter_residue_connections,
        native_bond_inputs(pose_stack.packed_block_types),
        _hbond_tiles(hb),
        hb.is_hydrogen,
    )


class HBondEnergyTerm(AtomTypeDependentTerm, HBondDependentTerm):
    _term_key = "hbond"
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
        self._max_dis = _score_bridge("hbond_neighbor_reach")()

    score_only_in_no_grad = property(lambda self: self.device.type == "cuda")

    def get_block_neighbor_cutoff(self) -> float:
        return self._max_dis

    @classmethod
    def _prepared_kernels(cls):
        return _ScoreKernels(
            cls._score_hbond_pose, cls._score_hbond_rotamers, cls._iter_hbond_scores
        )

    def get_pose_score_term_function(self) -> Callable:
        return self.pose_score_hbond

    def get_rotamer_score_term_function(self) -> Callable:
        return self.rotamer_score_hbond

    def get_packing_rotamer_score_term_function(self) -> Callable:
        return self.iter_packing_rotamer_scores

    def _param_tables(self, coords_dtype):
        db = self.hb_param_db
        return (
            db.pair_param_table.to(coords_dtype),
            db.pair_poly_table,
            db.global_param_table.to(coords_dtype),
        )

    def setup_poses(self, pose_stack: PoseStack) -> None:
        super().setup_poses(pose_stack)
        pose_stack._hbond_allow_split_pairs = (
            pose_stack.device.type == "cuda"
            and pose_stack.block_type_ind.numel() >= 4096
            and int((pose_stack.block_type_ind >= 0).sum()) >= 2048
        )

    @staticmethod
    def _hbond_score_args(common, params, block_pair):
        # The native score gathers the current base coordinates by index.
        bases = params[22]
        if bases is None:
            bases = _hbond_bases(
                common, params[0], params[3:9], params[10:17], params[17]
            )
        return (
            *common,
            *params[:21],
            common[0].new_empty((0, 3, 3)),
            bases,
            _score_bridge("hbond_neighbor_reach")(),
            block_pair,
        )

    def pose_score_hbond(self, *args) -> list[torch.Tensor]:
        return self._score_hbond_pose(*_direct_pair_args(args, self._hbond_parameters))

    def rotamer_score_hbond(self, *args) -> list[torch.Tensor]:
        return self._score_hbond_rotamers(
            *_direct_pair_args(args, self._hbond_parameters)
        )

    def iter_packing_rotamer_scores(
        self, *args
    ) -> Iterator[Sequence[torch.Tensor | None]]:
        return self._iter_hbond_scores(*_direct_pair_args(args, self._hbond_parameters))

    @classmethod
    def _score_hbond_pose(cls, *args):
        common, params, (pairs, neighbors) = args[:13], args[13:-2], args[-2:]
        return cls._score_ops.pose(
            *cls._hbond_score_args(common, params, pairs),
            neighbors,
            split_pairs=params[21],
        )

    @classmethod
    def _score_hbond_rotamers(cls, *args):
        common, params, (pairs, indices) = args[:14], args[14:-2], args[-2:]
        return cls._score_ops.rotamer(
            *cls._hbond_score_args(common, params, pairs), indices
        )

    @classmethod
    def _iter_hbond_scores(cls, *args):
        common, params, (pairs, topology_only) = args[:14], args[14:-2], args[-2:]
        prep = None if topology_only else cls._hbond_score_args(common, params, pairs)
        for idx in _iter_rotamer_dispatches(
            common,
            params[3],
            _score_bridge("hbond_neighbor_reach")(),
            _PACK_HBOND_ROTAMER_CANDIDATE_WINDOW,
        ):
            yield (None, idx) if topology_only else cls._score_ops.rotamer(*prep, idx)

    def _hbond_attrs(self, pose_stack: PoseStack, rotamer_set=None):
        pbt = pose_stack.packed_block_types
        hb = _latest_annotation(pbt, "_hbond_annotation", self._hbond_packed_key)
        if hb is None:
            self.setup_packed_block_types(pbt)
            hb = pbt.hbpbt_params
        bases = _hbond_base_indices(pose_stack, hb, rotamer_set)
        return self._hbond_parameters(pose_stack, hb, bases)

    def _hbond_parameters(self, pose_stack, hb, bases):
        pbt = pose_stack.packed_block_types
        sep = pose_stack._ensure_bondsep()
        return _pair_parameters(
            pose_stack.inter_residue_connections,
            sep.near_blocks,
            sep.bondsep,
            *native_bond_inputs(pbt),
            pbt.bond_separation,
            *_hbond_tiles(hb),
            hb.is_hydrogen,
            *self._param_tables(torch.float32),
            getattr(pose_stack, "_hbond_allow_split_pairs", False),
            bases,
        )

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | bool | None]:
        return self._hbond_attrs(pose_stack)

    def get_rotamer_score_term_attributes(
        self, pose_stack: PoseStack, rotamer_set: RotamerSet
    ) -> list[torch.Tensor | bool | None]:
        return self._hbond_attrs(pose_stack, rotamer_set)


# ---------------------------------------------------------------------------
# LKBall
# ---------------------------------------------------------------------------


def _lk_ball_args(common, params, pairs):
    # The first 20 parameters generate waters. Scoring reuses their connection tables.
    return (*common, params[0], *params[20:22], *params[1:4], *params[22:29], pairs)


@dataclass
class _LKBallRotamers:
    """Reuse waters across packing pages within one rendered scorer."""

    ops: _ScoreKernels
    _cache = None

    def _discard(self, owner):
        if self._cache is not None and self._cache[0] is owner:
            self._cache = None

    def __call__(self, *args):
        common, params, (pairs, indices) = args[:14], args[14:-2], args[-2:]
        coords = common[0]
        keep = not coords.is_inference() and not (
            torch.is_grad_enabled() and coords.requires_grad
        )
        # Water geometry depends on the global parameters and three torsion
        # tables. Double-precision calls can also replace these tensors.
        if keep:
            tables = _parameter_versions(params[16:20])
            keep = not _parameters_changed(tables)
        cached = self._cache if keep else None
        if (
            cached is not None
            and cached[0]() is coords
            and cached[1] == coords._version
            and cached[2] == tables
        ):
            waters = cached[3]
        else:
            waters = LKBallEnergyTerm._generate_waters((*common[:-1], *params[:20]))
            if keep:
                self._cache = (
                    weakref.ref(coords, self._discard),
                    coords._version,
                    tables,
                    waters,
                )
        return self.ops.rotamer(
            *_lk_ball_args(common, params, pairs), indices, waters=waters
        )


class LKBallEnergyTerm(AtomTypeDependentTerm, HBondDependentTerm):
    _term_key = "lk_ball"
    _rotamer_dispatch_key = "sphere_overlap"
    _shared_rotamer_dispatch = True
    tile_size: int = HBondDependentTerm.tile_size
    ljlk_param_resolver: LJLKParamResolver

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        # Block annotation uses the host rows. Keep the device tensors for
        # water generation and the live grid without a device-to-host copy.
        host = ljlk_type_parameters(self.atom_type_index, param_db.scoring.ljlk)
        self._lk_ball_type_params = native_lk_ball_type_parameters(
            host.fields(attr.asdict(self.atom_type_resolver.params, recurse=False))
        )
        atoms = AtomTypeParamResolver.from_database(param_db.chemical, device=device)
        self.ljlk_param_resolver = LJLKParamResolver._from_host(
            atoms, param_db.scoring.ljlk, host
        )
        self.tile_size = LKBallEnergyTerm.tile_size
        srcs = (param_db.chemical, param_db.scoring.hbond, param_db.scoring.ljlk)
        self._lk_ball_block_key = AnnotationKey.from_sources(
            *srcs, settings=(self.tile_size,)
        )
        self._lk_ball_packed_key = AnnotationKey.from_sources(
            *srcs,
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

    @classmethod
    def _prepared_kernels(cls):
        return _ScoreKernels(cls._score_lk_ball_pose, _LKBallRotamers(cls._score_ops))

    def get_pose_score_term_function(self) -> Callable:
        return self.pose_score_lk_ball

    def get_rotamer_score_term_function(self) -> Callable:
        return self.rotamer_score_lk_ball

    def setup_block_type(self, block_type: RefinedResidueType) -> LKBallBlockTypeParams:
        self.ljlk_param_resolver.validate_block_type(block_type)
        atom_params = super().setup_block_type(block_type)
        return _get_or_store_annotation(
            block_type,
            "_lk_ball_annotation",
            self._lk_ball_block_key,
            lambda: LKBallBlockTypeParams(
                **vars(
                    prepare_lk_ball_block(
                        block_type,
                        block_type.hbbt_params,
                        atom_params[0],
                        self._lk_ball_type_params,
                        self.tile_size,
                    )
                )
            ),
            attr="lk_ball_params",
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> LKBallPackedBlockTypesParams:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types

        def build():
            blocks = [self.setup_block_type(bt) for bt in pbt.active_block_types]
            prep = pack_lk_ball_blocks(
                blocks, pbt.hbpbt_params.tile_donH_inds.shape[1], self.tile_size
            )
            return LKBallPackedBlockTypesParams(
                **{k: torch.tensor(v, device=pbt.device) for k, v in prep.items()}
            )

        return _get_or_store_annotation(
            pbt,
            "_lk_ball_annotation",
            self._lk_ball_packed_key,
            build,
            attr="lk_ball_params",
            block_fields=("lk_ball_params",),
        )

    def setup_poses(self, pose_stack: PoseStack) -> None:
        super().setup_poses(pose_stack)
        pose_stack._lk_ball_no_lockstep = torch.full_like(pose_stack.block_type_ind, -1)
        blocks = pose_stack.max_n_blocks
        pose_stack._lk_ball_allow_split_backward = (
            pose_stack.device.type == "cuda"
            and pose_stack.block_type_ind.numel() >= 512
            and block_pair_count(pose_stack.n_poses, blocks) >= 32768
            and int((pose_stack.block_type_ind >= 0).sum()) >= 512
        )

    def _water_parameters(self, pose_stack, hb, global_params=None):
        return (
            pose_stack.inter_residue_connections,
            *native_bond_inputs(pose_stack.packed_block_types),
            *_lk_ball_tiles(hb),
            hb.is_hydrogen,
            (
                self._lk_ball_water_gen_global_params
                if global_params is None
                else global_params
            ),
            *_water_torsions(self.ljlk_param_resolver.global_params),
        )

    def _water_generation_args(
        self, common_args, pose_stack, hb, *, global_params=None
    ):
        args = [
            *common_args[:-1],
            *self._water_parameters(pose_stack, hb, global_params),
        ]
        if common_args[0].dtype == torch.float64:
            _convert_float64(args)
        return args

    @staticmethod
    def _generate_waters(args):
        return _score_bridge("water_gen")(args[0], args[1:])

    def pose_score_lk_ball(self, *args) -> list[torch.Tensor]:
        return self._score_lk_ball_pose(
            *_direct_pair_args(args, self._lk_ball_parameters)
        )

    def rotamer_score_lk_ball(self, *args) -> list[torch.Tensor]:
        return self._prepared_kernels().rotamer(
            *_direct_pair_args(args, self._lk_ball_parameters)
        )

    @classmethod
    def _score_lk_ball_pose(cls, *args):
        common, params, (pairs, neighbors) = args[:13], args[13:-2], args[-2:]
        groups = params[29]
        if groups is False:
            groups = torch.full_like(common[4], -1)
        wargs = (*common[:-1], groups, *params[:20])
        joint = common[0].is_cuda and common[0].dtype == torch.float32
        with torch.set_grad_enabled(torch.is_grad_enabled() and not joint):
            waters = cls._generate_waters(wargs)
        return cls._score_ops.pose(
            *_lk_ball_args(common, params, pairs),
            neighbors,
            waters=waters,
            water_meta=wargs if joint else (),
            split_pairs=params[30],
        )

    def get_score_term_attributes(
        self, pose_stack: PoseStack
    ) -> list[torch.Tensor | float | bool]:
        pbt = pose_stack.packed_block_types
        hb = _latest_annotation(pbt, "_hbond_annotation", self._hbond_packed_key)
        lk = _latest_annotation(pbt, "_lk_ball_annotation", self._lk_ball_packed_key)
        if hb is None or lk is None:
            lk = self.setup_packed_block_types(pbt)
            hb = pbt.hbpbt_params
        return self._lk_ball_parameters(pose_stack, hb, lk)

    def _lk_ball_parameters(self, pose_stack, hb, lk):
        pbt = pose_stack.packed_block_types
        sep = pose_stack._ensure_bondsep()
        return _pair_parameters(
            *self._water_parameters(pose_stack, hb),
            sep.near_blocks,
            sep.bondsep,
            *_lk_ball_scoring_tiles(lk),
            pbt.bond_separation,
            self._lk_ball_global_params,
            self._max_dis,
            getattr(pose_stack, "_lk_ball_no_lockstep", False),
            getattr(pose_stack, "_lk_ball_allow_split_backward", False),
        )


# ---------------------------------------------------------------------------
# CartBonded & GenBonded
# ---------------------------------------------------------------------------


class CartBondedEnergyTerm(AtomTypeDependentTerm, CartBondedPreparation):
    _term_key = "cartbonded"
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
        self._ownership_annotation_key = AnnotationKey.from_sources(
            param_db.scoring.genbonded, settings=(self.device,)
        )

    def setup_block_type(
        self, block_type: RefinedResidueType
    ) -> CartBondedBlockAnnotations:
        super().setup_block_type(block_type)
        return _get_or_store_annotation(
            block_type,
            "_cartbonded_annotation",
            self._block_annotation_key,
            lambda: self.prepare_block(block_type),
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> CartBondedPackedData[torch.Tensor]:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types

        def build():
            host = self.prepare_packed(
                pbt.active_block_types,
                [self.setup_block_type(bt) for bt in pbt.active_block_types],
                atom_ids=pbt.atom_unique_id_data,
            )

            def on_dev(name, val):
                if name == "atom_is_rosetta":
                    # Ownership is shared even when Cartesian parameters change.
                    return _get_or_store_annotation(
                        pbt,
                        "_cartbonded_ownership_annotation",
                        self._ownership_annotation_key,
                        lambda: torch.from_numpy(val).to(self.device),
                    )
                if isinstance(val, numpy.ndarray):
                    if name in (
                        "atom_unique_ids",
                        "atom_wildcard_ids",
                        "atom_cross_ids",
                    ) and val is getattr(pbt.atom_unique_id_data, name):
                        return getattr(pbt, name)
                    return torch.from_numpy(val).to(self.device)
                return val

            ann = CartBondedPackedData(
                **{
                    f.name: on_dev(f.name, getattr(host, f.name))
                    for f in attr.fields(CartBondedPackedData)
                }
            )
            pbt.cartbonded_is_fragment = ann.is_fragment
            pbt.cartbonded_atom_is_rosetta = ann.atom_is_rosetta
            return ann

        return _get_or_store_annotation(
            pbt,
            "_cartbonded_annotation",
            self._packed_annotation_key,
            build,
            fields=("cartbonded_atom_is_rosetta", "cartbonded_is_fragment"),
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        a = _scoring_annotation(
            self, pbt, "_cartbonded_annotation", self._packed_annotation_key
        )
        return [
            pose_stack.inter_residue_connections,
            pbt.atom_paths_from_conn,
            *a.native_arrays(),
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
    _term_key = "genbonded"
    score_only_in_no_grad = True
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

        def build():
            ann = self.prepare_block(block_type)
            _set_attrs(block_type, dict(zip(_GENBONDED_BLOCK_FIELDS, ann)))
            return ann

        return _get_or_store_annotation(
            block_type,
            "_genbonded_annotation",
            self._block_annotation_key,
            build,
            fields=_GENBONDED_BLOCK_FIELDS,
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> tuple[torch.Tensor, ...]:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types

        def build():
            bts = pbt.active_block_types
            block_vals = [self.setup_block_type(bt) for bt in bts]
            inter = _INTER_TABLE_CACHE.get_or_create(
                self.gen_database,
                self.device,
                lambda: tuple(
                    torch.from_numpy(a).to(device=self.device)
                    for a in self.inter_tables()
                ),
            )
            vals = (
                tuple(
                    torch.from_numpy(a).to(device=self.device)
                    for a in self.prepare_packed(
                        bts, block_vals, max_n_conn=pbt.max_n_conn
                    )
                )
                + inter
            )
            _set_attrs(pbt, dict(zip(_GENBONDED_PACKED_FIELDS, vals)))
            return vals

        return _get_or_store_annotation(
            pbt,
            "_genbonded_annotation",
            self._packed_annotation_key,
            build,
            fields=_GENBONDED_PACKED_FIELDS,
            block_fields=_GENBONDED_BLOCK_FIELDS,
        )

    def pose_score_term_is_invariant_zero(self, pose_stack: PoseStack) -> bool:
        return not has_generic_atoms(
            pose_stack.packed_block_types.active_block_types,
            pose_stack.block_type_ind.detach().cpu().numpy(),
            self.gen_database.rosetta_typed,
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        return [
            pose_stack.inter_residue_connections,
            pbt.atom_paths_from_conn,
            *_scoring_annotation(
                self, pbt, "_genbonded_annotation", self._packed_annotation_key
            ),
        ]


# ---------------------------------------------------------------------------
# BackboneTorsion, Disulfide, Dunbrack, MetalCoordination, Ref
# ---------------------------------------------------------------------------


class BackboneTorsionEnergyTerm(EnergyTerm):
    _term_key = "backbone_torsion"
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
        srcs = (param_db.scoring.rama, param_db.scoring.omega_bbdep)
        self._block_annotation_key = AnnotationKey.from_sources(*srcs)
        self._packed_annotation_key = AnnotationKey.from_sources(
            *srcs, settings=(self.device,)
        )
        rp, op = self.param_resolver.rama_params, self.param_resolver.omega_params
        self.rama_tables, self.omega_tables = rp.tables, op.tables
        self.rama_table_params = torch.cat(
            (rp.bbstarts.to(torch.float32), rp.bbsteps.to(torch.float32)), dim=1
        )
        self.omega_table_params = torch.cat(
            (op.bbstarts.to(torch.float32), op.bbsteps.to(torch.float32)), dim=1
        )

    def setup_block_type(
        self, block_type: RefinedResidueType
    ) -> BackboneTorsionBlockTypeParams:
        super().setup_block_type(block_type)
        return _get_or_store_annotation(
            block_type,
            "_backbone_torsion_annotation",
            self._block_annotation_key,
            lambda: self.param_resolver.host_preparation.prepare_block(block_type),
            attr="backbone_torsion_params",
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> BackboneTorsionPackedBlockTypesParams[torch.Tensor]:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types

        def build():
            host = self.param_resolver.host_preparation.prepare_packed(
                [self.setup_block_type(bt) for bt in pbt.active_block_types]
            )
            return BackboneTorsionPackedBlockTypesParams(
                *(torch.from_numpy(v).to(pbt.device) for v in host)
            )

        return _get_or_store_annotation(
            pbt,
            "_backbone_torsion_annotation",
            self._packed_annotation_key,
            build,
            attr="backbone_torsion_params",
            block_fields=("backbone_torsion_params",),
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        bp = _scoring_annotation(
            self, pbt, "_backbone_torsion_annotation", self._packed_annotation_key
        )
        return [
            *self._native.connection_inputs(
                pose_stack.block_type_ind, pose_stack.inter_residue_connections
            ),
            pbt.atom_downstream_of_conn,
            *bp,
            self.rama_tables,
            self.rama_table_params,
            self.omega_tables,
            self.omega_table_params,
        ]


class DunbrackEnergyTerm(EnergyTerm):
    _term_key = "dunbrack"
    score_only_in_no_grad = True
    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.global_params = DunbrackParamResolver.from_database(
            param_db.scoring.dun, device
        )
        self.dunbrack_db = attr.astuple(
            self.global_params.scoring_db, recurse=False, tuple_factory=list
        )
        self.device = device
        self._block_annotation_key = AnnotationKey.from_sources(param_db.scoring.dun)
        self._annotation_key = AnnotationKey.from_sources(self.global_params)

    def get_torsion(
        self, name: str, block_type: RefinedResidueType
    ) -> numpy.ndarray | None:
        return dunbrack_torsion(name, block_type)

    def _create_block_attrs(self, block_type: RefinedResidueType) -> DunbrackBlockAttrs:
        return prepare_dunbrack_block(block_type, *self.global_params.block_parameters)

    def setup_block_type(self, block_type: RefinedResidueType) -> DunbrackBlockAttrs:
        super().setup_block_type(block_type)
        cached = _get_or_store_annotation(
            block_type,
            "_dunbrack_annotation",
            self._block_annotation_key,
            lambda: self._create_block_attrs(block_type),
        )
        block_type.dunbrack_attrs = cached
        return cached

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> list[torch.Tensor]:
        super().setup_packed_block_types(packed_block_types)
        pbt = packed_block_types

        def build():
            prep = pack_dunbrack_blocks(
                [self.setup_block_type(bt) for bt in pbt.active_block_types]
            )
            return [_dev_tensor(v, self.device, torch.int32) for v in prep.values()]

        cached = _get_or_store_annotation(
            pbt,
            "_dunbrack_packed_annotation",
            self._annotation_key,
            build,
            block_fields=("dunbrack_attrs",),
        )
        pbt.dunbrack_packed_block_data = cached
        return cached

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        return [
            pose_stack.inter_residue_connections,
            pbt.atom_downstream_of_conn,
            *self.dunbrack_db,
            *_scoring_annotation(
                self, pbt, "_dunbrack_packed_annotation", self._annotation_key
            ),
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


class _PaletteEnergyTerm(EnergyTerm):
    """Bind shared palette tables with device-aware Torch annotation lifetimes."""

    _block_fields = ()

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        self.device = resolve_device(device)
        self._init_preparations(param_db)
        self.setup_native(param_db)
        name = self._native.pose_name or self._term_key
        self._annotation = f"_{name}_annotation"
        self._host = f"{name}_host"

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> tuple[torch.Tensor, ...]:
        tables = self._tables(packed_block_types)
        return tuple(tables.values()) if isinstance(tables, dict) else tables

    def _tables(self, pbt):
        key = AnnotationKey.from_sources(
            self.param_db, settings=(self.device, *self.preparation_settings)
        )
        cached = _cached_annotation(pbt, self._annotation, key)
        if cached is not None:
            return cached
        host = self.prepare_native(pbt)
        if self._native.family == "bonded":
            arrays = tuple(_dev_tensor(v, self.device) for v in host)
            return _store_annotation(pbt, self._annotation, key, arrays)
        fields = {k: _dev_tensor(v, self.device) for k, v in host.items()}
        _set_attrs(pbt, fields)
        setattr(pbt, self._host, host)
        return _store_annotation(
            pbt,
            self._annotation,
            key,
            fields,
            fields=(*fields, self._host),
            block_fields=self._block_fields,
        )

    def pose_score_term_is_invariant_zero(self, pose_stack: PoseStack) -> bool:
        if not self.applies_to_pose(
            pose_stack.packed_block_types, pose_stack.block_type_ind
        ):
            return True
        if self._native.family == "bonded":
            return False
        return not self.active(
            pose_stack.block_type_ind64,
            pose_stack.inter_residue_connections,
            self._tables(pose_stack.packed_block_types),
        )

    def _validate_pose(self, pose_stack: PoseStack) -> None:
        self.validate(
            pose_stack.block_type_ind64.detach().cpu().numpy(),
            pose_stack.inter_residue_connections64.detach().cpu().numpy(),
            getattr(pose_stack.packed_block_types, self._host),
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        pbt = pose_stack.packed_block_types
        if self._native.family == "bonded":
            return [
                pose_stack.inter_residue_connections,
                pbt.atom_paths_from_conn,
                *self.setup_packed_block_types(pbt),
            ]
        tables = self._tables(pbt)
        if self.validate is not None:
            self._validate_pose(pose_stack)
        inputs = self.native_inputs(
            tables,
            connection_atoms=pbt.conn_atom,
            downstream=lambda: pbt.atom_downstream_of_conn,
        )
        topology = self._native.connection_inputs(
            pose_stack.block_type_ind, pose_stack.inter_residue_connections
        )
        return [*topology, *inputs]


class DisulfideEnergyTerm(_PaletteEnergyTerm, DisulfidePreparation):
    _term_key = "disulfide"
    _block_fields = ("disulfide_connections",)
    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        super().__init__(param_db, device=device)
        self.global_params = DisulfideGlobalParams.from_database(
            param_db.scoring.disulfide, self.device
        )
        self._block_annotation_key = AnnotationKey.from_sources()

    score_only_in_no_grad = property(lambda self: self.device.type == "cuda")

    def setup_block_type(self, block_type: RefinedResidueType) -> numpy.ndarray:
        super().setup_block_type(block_type)
        return _get_or_store_annotation(
            block_type,
            "_disulfide_annotation",
            self._block_annotation_key,
            lambda: disulfide_connections(block_type),
            attr="disulfide_connections",
        )

    def prepare_native(self, pbt: PackedBlockTypes) -> dict[str, numpy.ndarray]:
        return self._connection_tables(
            pbt, map(self.setup_block_type, pbt.active_block_types)
        )

    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tables = self._tables(packed_block_types)
        return tables["disulfide_conns"], tables["disulfide_bt_is_mirrored"]

    def _parameter_values(self, tables):
        # Keep edits to the live Torch parameters visible at render time.
        return torch.stack(
            disulfide_parameter_columns(
                self.global_params, torch.ones_like(self.global_params.shift)
            ),
            dim=1,
        )


class MetalCoordinationEnergyTerm(_PaletteEnergyTerm, MetalCoordinationPreparation):
    _term_key = "metal"
    check_donors = _PaletteEnergyTerm._validate_pose


class _ResidueEnergyTerm(EnergyTerm):
    """Materialize one shared residue value per type and preserve annotation identity."""

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        self.device = resolve_device(device)
        self.setup_residue(param_db)
        self._annotation = f"_{self._term_key}_annotation"
        self._field = f"{self._term_key}_weight"
        self._packed_field = self._field + "s"

    def setup_block_type(self, block_type: RefinedResidueType) -> float:
        value = self.block_type_value(block_type)
        setattr(block_type, self._field, value)
        return value

    @torch.inference_mode(False)
    def setup_packed_block_types(
        self, packed_block_types: PackedBlockTypes
    ) -> torch.Tensor:
        pbt = packed_block_types
        return _get_or_store_annotation(
            pbt,
            self._annotation,
            self._annotation_key(self.device),
            lambda: torch.as_tensor(
                [self.setup_block_type(bt) for bt in pbt.active_block_types],
                dtype=torch.float32,
                device=self.device,
            ),
            attr=self._packed_field,
            block_fields=(self._field,),
        )

    @classmethod
    def _prepared_kernels(cls):
        return _ScoreKernels(
            _eval_residue_energy_for_pose, _eval_residue_energy_for_rotamers
        )

    def get_score_term_attributes(self, pose_stack: PoseStack) -> list[torch.Tensor]:
        values = _scoring_annotation(
            self,
            pose_stack.packed_block_types,
            self._annotation,
            self._annotation_key(self.device),
        )
        block_values, pose_values = reference_energies(
            pose_stack.block_type_ind.detach().cpu().numpy(),
            values.detach().cpu().numpy(),
        )
        return [
            torch.as_tensor(block_values, device=self.device),
            torch.as_tensor(pose_values, device=self.device).unsqueeze(0),
            values,
        ]


bind_score_terms(globals(), _PaletteEnergyTerm, _ResidueEnergyTerm)


def _eval_residue_energy_for_pose(*args):
    block_values, pose_values, _, output_bp = args[13:17]
    score = torch.diag_embed(block_values).unsqueeze(0) if output_bp else pose_values
    return _coordinate_independent_score(args[0], score), None


def _eval_residue_energy_for_rotamers(*args):
    rot_coords, pose_ind, bt_ind, n_rots = args[0], args[6], args[7], args[8]
    values, output_bp = args[16:18]
    bt64 = bt_ind.to(torch.int64)
    assert rot_coords.dtype == values.dtype
    rot_ref = values[bt64.clamp_min(0)]
    rot_scores = torch.where(bt64 >= 0, rot_ref, torch.zeros_like(rot_ref))
    dev = rot_coords.device
    if output_bp:
        r = torch.arange(pose_ind.shape[0], dtype=torch.int32, device=dev)
        return _coordinate_independent_score(
            rot_coords, rot_scores.unsqueeze(0)
        ), torch.stack((pose_ind, r, r))
    out = torch.zeros_like(n_rots, dtype=values.dtype)
    out.index_add_(0, pose_ind.to(torch.int64), rot_scores)
    return _coordinate_independent_score(rot_coords, out.unsqueeze(0)), torch.zeros(
        (0,), dtype=torch.int32, device=dev
    )


# ---------------------------------------------------------------------------
# Constraint
# ---------------------------------------------------------------------------


def _constraint_torsion(tensor: torch.Tensor) -> torch.Tensor:
    from tmol.score.constraint.potentials._compiled import _get_torsion_angle

    return _get_torsion_angle(tensor)


_CONSTRAINT_OPS = _cphys.ConstraintOps(
    norm=lambda v: torch.linalg.norm(v, dim=-1),
    where=torch.where,
    trunc=torch.trunc,
    sign=torch.sign,
    torsion=_constraint_torsion,
    cross=torch.linalg.cross,
    atan2=torch.atan2,
)


@attr.s(frozen=True, slots=True, auto_attribs=True)
class _ConstraintScoringPlan:
    groups: tuple[tuple[Callable, torch.Tensor], ...]
    atoms: torch.Tensor
    pose_rows: torch.Tensor
    fixed_counts: torch.Tensor

    @classmethod
    def build(cls, pose_stack: PoseStack, cs: ConstraintSet):
        groups, atoms, poses = prepare_geometric_constraint_groups(pose_stack, cs)
        indices = _dev_tensor(atoms, pose_stack.device)
        if indices.numel():
            # Legacy Torch callbacks index (-1, -1, -1) relative to the last block.
            indices = torch.where(
                indices < 0, pose_stack.rot_coord_offset[-1] - 1, indices
            )
        fn_rows = tuple(
            (fn, _dev_tensor(rows, pose_stack.device)) for fn, rows in groups
        )
        # Pad each pose with a sentinel row whose score is zero.
        counts = numpy.bincount(poses, minlength=pose_stack.n_poses)
        width = counts.max(initial=0)
        pose_rows = numpy.full((pose_stack.n_poses, width), len(poses), numpy.int64)
        pose_rows[numpy.arange(width) < counts[:, None]] = numpy.argsort(
            poses, kind="stable"
        )
        return cls(
            fn_rows,
            indices,
            _dev_tensor(pose_rows, pose_stack.device),
            pose_stack.n_rots_for_block,
        )


def _constraint_scores(coords, params, atoms, groups):
    """Gather in input row order so repeated atoms accumulate gradients in that order."""
    xyz = coords[atoms]
    scores = coords.new_zeros(len(params))
    for fn, rows in groups:
        values = _cphys.constraint_scores(fn, xyz[rows], params[rows])
        scores = scores.index_put((rows,), values.to(scores.dtype))
    return scores


def _empty_constraints(coords, shape):
    return (
        _coordinate_independent_score(
            coords, coords.new_zeros(shape), materialize=True
        ),
        torch.empty((3, 0), dtype=torch.int32, device=coords.device),
    )


def _constraint_candidates(
    coords, cs, offsets, counts, starts, *, expanded, groups=None
):
    """Expand a rotamer layout or a direct call without a prepared pose."""
    from tmol.score.constraint.potentials._compiled import _expand_constraint_candidates

    if cs is None or cs.n_constraints == 0:
        return _empty_constraints(coords, (1, 0))
    dev = coords.device
    exec_dev = dev if dev.type in ("cpu", "cuda") else torch.device("cpu")
    inputs = [
        cs.constraint_atoms,
        cs.constraint_num_unique_blocks,
        cs.constraint_unique_blocks,
        offsets,
        counts,
        starts,
    ]
    if groups is not None:
        inputs.append(groups)
    atoms, sources, indices = (
        v.to(dev)
        for v in _expand_constraint_candidates(
            [v.to(exec_dev) for v in inputs], expanded
        )
    )
    functions = cs.constraint_function_inds[sources]
    callbacks = (
        (fn, rows)
        for i, fn in enumerate(cs.constraint_functions)
        if (rows := torch.nonzero(functions == i).flatten()).numel()
    )
    scores = _constraint_scores(coords, cs.constraint_params[sources], atoms, callbacks)
    return scores.unsqueeze(0), indices.T


class ConstraintEnergyTerm(EnergyTerm, _cphys.ConstraintFunctions):
    """Score coordinate and geometric constraints attached to a pose stack."""

    _term_key = "constraint"
    device: torch.device

    def __init__(
        self, param_db: ParameterDatabase, *, device: torch.device | None = None
    ):
        device = resolve_device(device)
        super().__init__(param_db=param_db, device=device)
        self.device = device

    _constraint_set_type = ConstraintSet
    _constraint_ops = _CONSTRAINT_OPS
    get_torsion_angle_test = staticmethod(_constraint_torsion)

    def block_pair_score_term_is_invariant_zero_off_diagonal(
        self, pose_stack: PoseStack
    ) -> bool:
        # A distance or angle restraint may connect different blocks.
        return pose_stack.get_constraint_set() is None

    def get_pose_score_term_function(self) -> Callable:
        return self._constraint_pose_scores_positional

    def get_rotamer_score_term_function(self) -> Callable:
        return self.constraint_rotamer_scores

    def constraint_rotamer_scores(self, *args) -> tuple[torch.Tensor, torch.Tensor]:
        coords, *common, cs, _, _ = args
        rot = RotamerScoreInputs(*common)
        return _constraint_candidates(
            coords,
            cs,
            rot.coord_offset_for_rot,
            rot.n_rots_for_block,
            rot.rot_offset_for_block,
            expanded=True,
            groups=rot.group_for_block,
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
            None if cs is None else _ConstraintScoringPlan.build(pose_stack, cs),
        ]

    def get_rotamer_score_term_attributes(
        self, pose_stack: PoseStack, rotamer_set: RotamerSet
    ) -> list[ConstraintSet | None]:
        cs = pose_stack.get_constraint_set()
        if cs is not None:
            prepare_geometric_constraint_groups(pose_stack, cs, rotamers=rotamer_set)
        return [cs, None]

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
        rot_offset_for_block______2: torch.Tensor,
        max_n_rots_per_pose: int,
        constraint_set: ConstraintSet | None,
        plan: _ConstraintScoringPlan | None,
        *,
        output_block_pair_energies: bool = False,
        _sparse_rotamers: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # A rendered pose has exactly one conformer per block. Only direct
        # calls with a different layout need to inspect the device counts.
        has_rotamers = _sparse_rotamers or (
            output_block_pair_energies
            and (plan is None or n_rots_for_block is not plan.fixed_counts)
            and n_rots_for_block.numel()
            and n_rots_for_block.max().item() > 1
        )
        n_poses, max_b = first_rot_block_type.shape
        if constraint_set is None or constraint_set.n_constraints == 0:
            shape = (1, 0) if has_rotamers else (1, n_poses)
            if output_block_pair_energies and not has_rotamers:
                shape += (max_b, max_b)
            return _empty_constraints(coords, shape)

        if plan is None or has_rotamers:
            values, indices = _constraint_candidates(
                coords,
                constraint_set,
                rot_coord_offset,
                n_rots_for_block,
                rot_offset_for_block,
                expanded=has_rotamers,
            )
            if has_rotamers:
                return values, indices
            scores = values[0]
        else:
            scores = _constraint_scores(
                coords, constraint_set.constraint_params, plan.atoms, plan.groups
            )
            indices = constraint_set.constraint_unique_blocks.T
        if not output_block_pair_energies and plan is not None:
            scores = torch.cat((scores, scores.new_zeros(1)))[plan.pose_rows].sum(dim=1)
        else:
            scores = scores.new_zeros((n_poses, max_b, max_b)).index_put_(
                indices.unbind(), scores, accumulate=True
            )
            if not output_block_pair_energies:
                scores = scores.sum(dim=(1, 2))
        return scores.unsqueeze(0), indices
