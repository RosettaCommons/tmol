"""Torch structure I/O: Biotite, Atom37, AtomWorks, file, and sequence pose builders."""

from collections.abc import Mapping, Sequence
import copy
import logging
from pathlib import Path
from typing import Any, Literal, Optional, TYPE_CHECKING, Union

import attr
import biotite.structure
import numpy
import toolz
import torch

from tmol.chemical import ResidueTypeSet
from tmol.database import ParameterDatabase
from tmol.io._canonical import (
    CanonicalForm,
    CanonicalOrdering,
    _default_canonical_ordering,
    _default_packed_block_types,
)
from tmol.io._pose_stack_construction import (
    _pose_stack_from_canonical_form,
    _pose_stack_from_host_canonical_form,
)
from tmol.io.details import (
    _canonical_details as _cd,
    _missing_atoms as _missing,
)
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.pose_stack import PoseStack
from tmol.types._functional import _validate_args
from tmol.utility import resolve_device
from tmol.utility._device import _check_same_device, _numpy_from_tensors
from tmol.utility.weak_identity_cache import WeakIdentityLRU
from tmol_core.io import (
    atom37 as _atom37,
    atom_array as _atom_array,
    atomworks_encoding as _aw,
    canonical_atom_array as _canonical_atom_array,
    extended as _extended,
    optimize_hydrogens as _opt_h,
    polymer_gaps as _polymer_gaps,
    structure_context as _structure_context,
    structure_export as _structure_export,
    structure_io as _structure_io_shared,
)
from tmol_core.io.build_context import PoseBuildContext
from tmol_core.io.structure_io import (  # noqa: F401
    StructureFormat,
    StructureSource,
    atom_array_from_file,
    file_from_atom_array,
)

ATOMWORKS_ATOM37_NAMES = _aw.ATOMWORKS_ATOM37_NAMES

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from tmol.ligand._fragmentation import FragmentedLigandPoseMapping

_MAX_PREPARED_BATCH_SIZES = 4
_LIGAND_OPTIONS = (
    "prepare_ligands",
    "ligand_ph",
    "strict_atom_types",
    "strict_ligands",
    "ligand_params_files",
    "ligand_params_output",
    "chem_comp_types",
    "ligand_seed",
    "ligand_hydrogens",
)


def _ligand_options(args):
    return {name: args[name] for name in _LIGAND_OPTIONS}


_filter_supported_atoms_and_connectivity = (
    _structure_context._filter_supported_atoms_and_connectivity
)


def __getattr__(name):
    return getattr(_structure_io_shared, name)


_DEVICE_PLAN_FIELDS = (
    "chain_id",
    "res_types",
    "res_not_connected",
    "disulfides",
    "covalent_bonds",
    "metal_coordination",
    "protonation_variants",
    "methyl_branch_is_equivalent",
)


def _pbt_from_rts(rts: ResidueTypeSet, device: torch.device) -> PackedBlockTypes:
    return PackedBlockTypes.from_restype_list(
        rts.chem_db, rts, rts.residue_types, device=device
    )


def _lazy_prepare_ligands(*args, **kwargs):
    from tmol.ligand import prepare_ligands

    return prepare_ligands(*args, **kwargs)


def _mapped_block_atoms(
    pose_stack: PoseStack,
    canonical_atom_mapping: torch.Tensor,
    pose_atom_mapping: torch.Tensor,
):
    pose_ind, pose_atom = pose_atom_mapping.unbind(dim=1)
    block_ind = canonical_atom_mapping[:, 1]
    offsets = pose_stack.block_coord_offset64[pose_ind, block_ind]
    block_type = pose_stack.block_type_ind64[pose_ind, block_ind]
    return pose_ind, pose_atom, block_ind, offsets, block_type, pose_atom - offsets


def _clone_pose_topology(pose_stack: PoseStack) -> PoseStack:
    result = pose_stack.clone()
    result.pdb_info = copy.deepcopy(pose_stack.pdb_info)
    result.split_block_mapping = copy.deepcopy(pose_stack.split_block_mapping)
    return result


# ---- Prepared Atom37 pose topology & builder ----


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _PreparedAtom37PoseTopology:
    pose_stack: PoseStack
    canonical_atom_mapping: torch.Tensor
    pose_atom_mapping: torch.Tensor
    block_atom: torch.Tensor
    block_has_missing_atoms: torch.Tensor
    nonleaf_check: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    methyl: tuple[torch.Tensor, ...] | None
    pdb_meta: tuple[tuple[str, numpy.ndarray], ...]

    @classmethod
    def from_pose(
        cls,
        pose_stack: PoseStack,
        details: dict[str, torch.Tensor],
        cf: CanonicalForm,
    ) -> "_PreparedAtom37PoseTopology":
        dev, pbt = pose_stack.device, pose_stack.packed_block_types
        can_map_rows = details["can_atom_mapping"].to(torch.int64).clone()
        ps_map_rows = details["ps_atom_mapping"].to(torch.int64)
        pose_ind, pose_atom, block_ind, offsets, block_type, block_atom = (
            _mapped_block_atoms(pose_stack, can_map_rows, ps_map_rows)
        )
        can_map = pbt.canonical_ordering_annotation.bt_canonical_atom_ind_map
        can_map_rows[:, 2] = can_map[block_type, block_atom]
        sibling = pbt.terminal_chi_sibling[block_type, block_atom]
        pose_to_map = torch.full(
            pose_stack.coords.shape[:2], -1, dtype=torch.int64, device=dev
        )
        pose_to_map[pose_ind, pose_atom] = torch.arange(len(can_map_rows), device=dev)
        sibling_map = pose_to_map[pose_ind, (offsets + sibling).clamp_min(0)]

        definitions, desired_signs, swaps = _cd._methyl_type_tables(pbt)
        btypes = pose_stack.block_type_ind64
        eligible = (btypes >= 0) & (desired_signs[btypes.clamp_min(0)] != 0)
        if cf.methyl_branch_is_equivalent is not None:
            eligible = eligible & cf.methyl_branch_is_equivalent
        epi, ebi = torch.nonzero(eligible, as_tuple=True)
        def_map = pose_to_map[
            epi[:, None],
            pose_stack.block_coord_offset64[epi, ebi, None]
            + definitions[btypes[epi, ebi]],
        ]
        all_mapped = (def_map >= 0).all(dim=-1)
        epi, ebi, def_map = epi[all_mapped], ebi[all_mapped], def_map[all_mapped]
        methyl = None
        if len(epi):
            block_slot = torch.full_like(btypes, -1)
            block_slot[epi, ebi] = torch.arange(len(epi), device=dev)
            row_slot = block_slot[pose_ind, block_ind]
            swapped_ba = swaps[block_type, block_atom]
            swap_rows = torch.nonzero(
                (row_slot >= 0) & (swapped_ba != block_atom), as_tuple=True
            )[0]
            methyl = (
                def_map,
                desired_signs[btypes[epi, ebi]],
                row_slot[swap_rows],
                swap_rows,
                can_map[block_type[swap_rows], swapped_ba[swap_rows]],
            )
        pdb_meta = tuple(
            (name, val)
            for name in ("atom_occupancy", "atom_b_factor")
            if (val := getattr(cf, name)) is not None
        )
        return cls(
            pose_stack=_clone_pose_topology(pose_stack),
            canonical_atom_mapping=can_map_rows,
            pose_atom_mapping=ps_map_rows,
            block_atom=block_atom,
            block_has_missing_atoms=details["block_has_missing_atoms"],
            nonleaf_check=(
                ~pbt.is_leaf_atom[block_type, block_atom],
                (sibling >= 0) & (sibling_map >= 0),
                sibling_map.clamp_min(0),
            ),
            methyl=methyl,
            pdb_meta=pdb_meta,
        )

    def pose_from_canonical(
        self, canonical_coords: torch.Tensor
    ) -> tuple[PoseStack, torch.Tensor]:
        ps = self.pose_stack
        mapping, pose_mapping = self.canonical_atom_mapping, self.pose_atom_mapping
        source_coords = canonical_coords[mapping.unbind(1)]
        pose_ind, pose_atom = pose_mapping.unbind(1)
        block_ind = mapping[:, 1]
        if self.methyl is not None:
            def_map, desired_sign, swap_block, swap_rows, swap_can = self.methyl
            defining = source_coords[def_map]
            present = torch.isfinite(defining).all(dim=(-1, -2))
            if bool(present.any()):
                swap_present = _cd._methyl_swap_mask(
                    defining[present], desired_sign[present]
                )
                if bool(swap_present.any()):
                    swapped = torch.zeros_like(present)
                    swapped[present] = swap_present
                    active = swapped[swap_block]
                    mapping = mapping.clone()
                    mapping[swap_rows[active], 2] = swap_can[active]
                    source_coords = canonical_coords[mapping.unbind(1)]

        missing = ~torch.isfinite(source_coords).all(dim=-1)
        block_leaf_missing = missing.new_zeros(
            (*ps.block_type_ind.shape, ps.max_n_block_atoms)
        )
        block_leaf_missing[pose_ind, block_ind, self.block_atom] = missing
        pose_missing = missing.new_zeros(ps.coords.shape[:2])
        pose_missing[pose_ind, pose_atom] = missing
        coords = torch.zeros_like(ps.coords)
        coords[pose_ind, pose_atom] = source_coords.masked_fill(missing[:, None], 0)

        common = (
            ps.block_coord_offset,
            ps.block_type_ind,
            ps.inter_residue_connections,
        )
        coords = _missing._build_coords_from_icoors(
            ps.packed_block_types, coords, block_leaf_missing, pose_missing, *common
        )
        coords = _missing._apply_h_geometric_completion(
            ps.packed_block_types, coords, block_leaf_missing, *common
        )
        pose_stack = _clone_pose_topology(ps)
        pose_stack.coords = coords
        if self.pdb_meta:
            src, dst = _numpy_from_tensors(mapping, pose_mapping)
            src_rows, pose_rows = tuple(src.T), tuple(dst.T)
            for name, values in self.pdb_meta:
                getattr(pose_stack.pdb_info, name)[pose_rows] = values[src_rows]
        return pose_stack, mapping

    def has_missing_nonleaf(self, canonical_coords: torch.Tensor) -> bool:
        missing = ~torch.isfinite(
            canonical_coords[self.canonical_atom_mapping.unbind(1)]
        ).all(dim=-1)
        is_nonleaf, has_sibling, sibling = self.nonleaf_check
        return bool((missing & is_nonleaf & ~(has_sibling & ~missing[sibling])).any())


@attr.s(auto_attribs=True, frozen=True, slots=True)
class PreparedAtom37PoseBuilder:
    """Bind immutable Biotite topology for repeated Atom37 pose construction."""

    context: PoseBuildContext
    canonical_template: CanonicalForm
    mapped_token_id: torch.Tensor
    mapped_slot: torch.Tensor
    mapped_residue: torch.Tensor
    mapped_atom: torch.Tensor
    max_token_id: int
    required_mainchain_entries: tuple[tuple[int, int, str], ...]
    fragment_mapping: "FragmentedLigandPoseMapping | None" = None
    _topology_cache_safe: bool = True
    _pose_topologies: dict[int, _PreparedAtom37PoseTopology] = attr.ib(
        factory=dict, eq=False, repr=False
    )
    _mainchain_indices: tuple[torch.Tensor, torch.Tensor] | None = attr.ib(
        init=False, default=None, eq=False, repr=False
    )

    def __attrs_post_init__(self):
        if self.required_mainchain_entries:
            idx = torch.tensor(
                [(e[0], e[1]) for e in self.required_mainchain_entries],
                dtype=torch.int64,
                device=self.canonical_template.coords.device,
            )
            object.__setattr__(self, "_mainchain_indices", (idx[:, 0], idx[:, 1]))

    def __call__(
        self,
        atom37_coords: torch.Tensor,
        *,
        optimize_hydrogens: bool = True,
        opt_h_minimize: bool = False,
        backprop_compatible_rebuild: bool = True,
    ) -> PoseStack:
        canonical_coords = self._canonical_coords(atom37_coords)

        def _build(cf=None, *, prepare=False):
            return _pose_stack_from_canonical_form_and_context(
                self._canonical_form(canonical_coords) if cf is None else cf,
                self.context,
                optimize_hydrogens=False if prepare else optimize_hydrogens,
                return_atom_mapping=prepare,
                optH_minimize=False if prepare else opt_h_minimize,
                backprop_compatible_rebuild=backprop_compatible_rebuild,
                atom37_coords=atom37_coords,
                fragment_mapping=self.fragment_mapping,
            )

        if not self._topology_cache_safe:
            return _build()
        n_poses = atom37_coords.shape[0]
        topology = self._pose_topologies.pop(n_poses, None)
        topology_was_cached = topology is not None
        if topology is None:
            cf = self._canonical_form(canonical_coords)
            pose_stack, details = _build(cf, prepare=True)
            if bool(details["block_has_missing_atoms"].any()):
                return _build(cf) if optimize_hydrogens else pose_stack
            topology = _PreparedAtom37PoseTopology.from_pose(pose_stack, details, cf)
        elif topology.has_missing_nonleaf(canonical_coords):
            self._pose_topologies[n_poses] = topology
            return _build()

        pose_stack, source_mapping = topology.pose_from_canonical(canonical_coords)
        if len(self._pose_topologies) >= _MAX_PREPARED_BATCH_SIZES:
            self._pose_topologies.pop(next(iter(self._pose_topologies)))
        self._pose_topologies[n_poses] = topology

        if optimize_hydrogens:
            pose_stack = _pack_after_construction(
                pose_stack,
                self.context,
                topology.block_has_missing_atoms,
                False,
                backprop=backprop_compatible_rebuild,
                optH_minimize=opt_h_minimize,
            )
            pose_stack = _restore_canonical_input_coords(
                pose_stack,
                canonical_coords,
                source_mapping,
                topology.pose_atom_mapping,
            )
            if not topology_was_cached:
                _assert_no_nan_coords(pose_stack, topology.pose_stack.real_atoms)
        return pose_stack

    def _canonical_coords(self, atom37_coords: torch.Tensor) -> torch.Tensor:
        _validate_atom37_coords(atom37_coords, self.context.packed_block_types.device)
        if self.max_token_id >= atom37_coords.shape[1]:
            raise _atom37.Atom37MappingError(
                f"token_id {self.max_token_id} exceeds atom37_coords token count "
                f"{atom37_coords.shape[1]}"
            )
        n_poses = atom37_coords.shape[0]
        t_coords = self.canonical_template.coords
        if t_coords.shape[0] not in (1, n_poses):
            raise ValueError(
                f"Biotite structure has {t_coords.shape[0]} poses but "
                f"atom37_coords has {n_poses}"
            )
        coords = t_coords.expand(n_poses, *t_coords.shape[1:]).clone()
        source_coords = atom37_coords[:, self.mapped_token_id, self.mapped_slot]
        has_inf = torch.isinf(source_coords).any(dim=-1)
        nan_count = torch.isnan(source_coords).sum(dim=-1)
        malformed = has_inf | ((nan_count > 0) & (nan_count < 3))
        coords[:, self.mapped_residue, self.mapped_atom] = source_coords
        if self._mainchain_indices is not None:
            req_res, req_atom = self._mainchain_indices
            absent = ~torch.isfinite(coords[:, req_res, req_atom]).all(dim=-1)
            any_malformed, any_absent = (
                torch.stack((malformed.any(), absent.any())).cpu().tolist()
            )
        else:
            absent, any_malformed, any_absent = None, bool(malformed.any()), False
        if any_malformed:
            _atom37.raise_malformed_atom37_triplets(
                malformed, has_inf, (self.mapped_token_id, self.mapped_slot)
            )
        if any_absent:
            _atom37.raise_missing_mainchain_coords(
                absent, self.required_mainchain_entries
            )
        return coords

    def _canonical_form(self, coords: torch.Tensor) -> CanonicalForm:
        template = self.canonical_template
        n_poses = coords.shape[0]
        fields = attr.asdict(template, recurse=False)
        if template.coords.shape[0] != n_poses:
            for name, val in fields.items():
                if name == "coords" or val is None:
                    continue
                if name in _atom37._BOND_TEMPLATE_FIELDS:
                    bonds = val.repeat(n_poses, 1)
                    bonds[:, 0] = torch.arange(
                        n_poses, device=coords.device
                    ).repeat_interleave(len(val))
                    fields[name] = bonds
                elif isinstance(val, torch.Tensor):
                    fields[name] = val.expand(n_poses, *val.shape[1:]).clone()
                else:
                    fields[name] = numpy.repeat(val, n_poses, axis=0)
        fields["coords"] = coords
        return CanonicalForm(**fields)


@_validate_args
def prepare_atom37_pose_builder(
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    context: PoseBuildContext,
    *,
    unknown_residues: str = "drop",
) -> PreparedAtom37PoseBuilder:
    """Prepare a callable for repeatedly binding Atom37 coordinates to topology."""
    device = context.packed_block_types.device
    topology = _atom37.prepare_atom37_biotite_topology(
        biotite_structure, context, unknown_residues=unknown_residues
    )
    names = ("mapped_token_id", "mapped_slot", "mapped_residue", "mapped_atom")
    routing = dict(zip(names, topology.routing, strict=True))
    return PreparedAtom37PoseBuilder(
        context=context,
        canonical_template=_canonical_form_from_host_plan(topology.plan, device),
        **_cd._pack_numpy_to_device(routing, device),
        max_token_id=int(routing["mapped_token_id"].max()),
        required_mainchain_entries=topology.required_mainchain_entries,
        fragment_mapping=topology.fragment_mapping,
        topology_cache_safe=(
            not _atom37.has_ambiguous_his_template(
                topology.plan, context.canonical_ordering
            )
            and not topology.has_metals
        ),
    )


# ---- Context & Biotite pose construction ----


@_validate_args
def build_context_from_atom_array(
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    ligand_ph: float = 7.4,
    ligand_params_files: list[str] | None = None,
    ligand_params_output: str | None = None,
    chem_comp_types: dict | None = None,
    ligand_hydrogens: str = "names",
    ligand_seed: int | None = None,
    param_db: ParameterDatabase | None = None,
    *,
    prepare_ligands: bool = False,
    strict_atom_types: bool = False,
    strict_ligands: bool = True,
    device: torch.device | None = None,
) -> PoseBuildContext:
    """Prepare a reusable PoseBuildContext for structures sharing chemistry."""
    device = resolve_device(device)
    prepared = _structure_context.prepare_structure_context(
        biotite_structure,
        parameter_database=param_db,
        default_database=ParameterDatabase.get_default,
        ligand_preparer=_lazy_prepare_ligands,
        **_ligand_options(locals()),
    )
    if prepared.use_default_context:
        return _default_pose_build_context(
            device, bool(_atom_array.is_metal(prepared.structure).any())
        )
    db = prepared.parameter_database
    co, rts, pbt = _derived_types_for_param_db(
        db, device, canonical_ordering=prepared.canonical_ordering
    )
    return PoseBuildContext(
        canonical_ordering=co,
        packed_block_types=pbt,
        parameter_database=db,
        restype_set=rts,
        fragment_definitions=prepared.fragment_definitions,
        cut_covalent_partners=prepared.cut_covalent_partners,
    )


@_validate_args
def pose_stack_from_atom_array(  # noqa: C901
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    missing_density_distance_threshold: float = 2.4,
    atom37_coords: torch.Tensor | None = None,
    ligand_ph: float = 7.4,
    ligand_params_files: list[str] | None = None,
    ligand_params_output: str | None = None,
    chem_comp_types: dict | None = None,
    ligand_hydrogens: str = "names",
    ligand_seed: int | None = None,
    packer_seed: int | None = None,
    context: PoseBuildContext | None = None,
    param_db: ParameterDatabase | None = None,
    *,
    unknown_residues: str = "drop",
    optimize_hydrogens: bool = True,
    optH_minimize: bool = False,
    backprop_compatible_rebuild: bool | None = None,
    prepare_ligands: bool = False,
    strict_atom_types: bool = False,
    strict_ligands: bool = True,
    return_context: bool = False,
    device: torch.device | str | None = None,
    **kwargs: object,
) -> PoseStack | tuple[PoseStack, dict] | tuple[PoseStack, PoseBuildContext]:
    """Build a PoseStack from a Biotite AtomArray or AtomArrayStack."""
    device = _check_same_device(
        ("device", device),
        ("context", None if context is None else context.packed_block_types.device),
        ("atom37_coords", atom37_coords),
    )
    biotite_structure, context = _structure_context.prepare_pose_input(
        biotite_structure,
        context,
        build_context=build_context_from_atom_array,
        default_database=ParameterDatabase.get_default,
        atom37_coords=atom37_coords,
        find_metal_coordination=kwargs.get("find_additional_metal_coordination", True),
        device=device,
        param_db=param_db,
        **_ligand_options(locals()),
    )
    fragment_mapping = None
    if context.fragment_definitions:
        from tmol.ligand._fragmentation import _expand_fragmented_ligands

        biotite_structure, fragment_mapping = _expand_fragmented_ligands(
            biotite_structure, context.fragment_definitions
        )
    plan, coordinates = _canonical_plan(
        biotite_structure,
        context.canonical_ordering,
        atom37_coords,
        device,
        missing_density_distance_threshold=missing_density_distance_threshold,
        filter_missing_mainchain=True,
        cut_partners=context.cut_covalent_partners,
        chemical_database=(
            context.parameter_database.chemical if atom37_coords is not None else None
        ),
        unknown_residues=unknown_residues,
    )
    host_fields = plan.fields.copy()
    disconnected = kwargs.pop("res_not_connected", None)
    if disconnected is not None:
        if (
            disconnected.shape != (*host_fields["chain_id"].shape, 2)
            or disconnected.dtype != torch.bool
            or disconnected.device != device
        ):
            raise ValueError(
                "res_not_connected must be a boolean [pose, residue, 2] tensor on the pose device"
            )
        disconnected_np = disconnected.detach().cpu().numpy()
        bonds_np = _polymer_gaps.filter_disconnected_bonds(
            context.canonical_ordering,
            host_fields["res_types"],
            host_fields["covalent_bonds"],
            disconnected_np,
        )
        host_fields["res_not_connected"] = disconnected_np
        host_fields["covalent_bonds"] = bonds_np

    return _pose_stack_from_canonical_form_and_context(
        None,
        context,
        optimize_hydrogens=optimize_hydrogens,
        optH_minimize=optH_minimize,
        backprop_compatible_rebuild=backprop_compatible_rebuild,
        atom37_coords=atom37_coords,
        fragment_mapping=fragment_mapping,
        return_context=return_context,
        packer_seed=packer_seed,
        ligand_hydrogens=ligand_hydrogens,
        _host_fields=host_fields,
        _coords_tensor=coordinates,
        **kwargs,
    )


def _pose_stack_from_canonical_form_and_context(
    cf: CanonicalForm | None,
    context: PoseBuildContext,
    *,
    optimize_hydrogens: bool,
    atom37_coords: torch.Tensor | None,
    optH_minimize: bool = False,
    backprop_compatible_rebuild: bool | None = None,
    fragment_mapping=None,
    return_context: bool = False,
    packer_seed: int | None = None,
    _host_fields: dict | None = None,
    _coords_tensor: torch.Tensor | None = None,
    **kwargs: object,
) -> PoseStack | tuple[PoseStack, dict] | tuple[PoseStack, PoseBuildContext]:
    caller_requested_mapping = bool(kwargs.get("return_atom_mapping", False))
    if atom37_coords is not None:
        kwargs.setdefault("find_additional_disulfides", False)
        kwargs.setdefault("find_additional_cyclic_closures", False)
        kwargs["return_atom_mapping"] = True
    return_missing = bool(kwargs.pop("return_block_has_missing_atoms", False))

    ordering, pbt = context.canonical_ordering, context.packed_block_types
    if _host_fields is None:
        assert cf is not None
        build, args = _pose_stack_from_canonical_form, cf
        options = dict(_return_pose_at_is_real=True)
    else:
        build, args = _pose_stack_from_host_canonical_form, (_host_fields,)
        options = dict(coords_tensor=_coords_tensor, return_pose_at_is_real=True)
    pose_stack, opt_return_vals = build(
        ordering,
        pbt,
        *args,
        return_block_has_missing_atoms=True,
        packer_atoms=_opt_h.input_packer_atoms_for_context(context),
        **options,
        **kwargs,
    )
    real_atoms = opt_return_vals.pop("_pose_at_is_real", None)
    if fragment_mapping is not None:
        from tmol.ligand._fragmentation import _apply_fragment_connections

        pose_stack = _apply_fragment_connections(pose_stack, fragment_mapping)
        fragment_mapping = pose_stack.split_block_mapping

    block_has_missing = opt_return_vals["block_has_missing_atoms"]
    nan_mask = has_nan = None
    if (
        not optimize_hydrogens
        and atom37_coords is None
        and block_has_missing is not None
    ):
        real = pose_stack.real_atoms if real_atoms is None else real_atoms
        nan_mask = torch.isnan(pose_stack.coords).any(dim=-1) & real
        has_missing, has_nan = (
            torch.stack((torch.any(block_has_missing), torch.any(nan_mask)))
            .cpu()
            .tolist()
        )
    else:
        has_missing = block_has_missing is not None and bool(
            torch.any(block_has_missing)
        )
    if has_missing and (
        msg := _opt_h.format_missing_ligand_atoms_error(pose_stack, block_has_missing)
    ):
        raise RuntimeError(msg)
    if backprop_compatible_rebuild is None:
        backprop_compatible_rebuild = atom37_coords is not None
    if backprop_compatible_rebuild and has_missing:
        raise ValueError(
            _opt_h.format_missing_heavy_atoms_for_pose(pose_stack, block_has_missing)
        )

    if (has_missing or optimize_hydrogens) and (
        backprop_compatible_rebuild or block_has_missing is not None
    ):
        pose_stack = _pack_after_construction(
            pose_stack,
            context,
            block_has_missing,
            has_missing,
            optimize_hydrogens=optimize_hydrogens,
            optH_minimize=optH_minimize,
            packer_seed=packer_seed,
            flip_NHQ=atom37_coords is None,
            backprop=backprop_compatible_rebuild,
            details=opt_return_vals,
        )

    if atom37_coords is not None:
        from tmol.pack import FixedAAChiSampler

        can_coords, can_res_types = (
            (_coords_tensor, _host_fields["res_types"])
            if _host_fields is not None
            else (cf.coords, cf.res_types)
        )
        pose_stack = _restore_canonical_input_coords(
            pose_stack,
            can_coords,
            opt_return_vals["can_atom_mapping"],
            opt_return_vals["ps_atom_mapping"],
            canonical_res_types=can_res_types,
            repacked_blocks=block_has_missing if has_missing else None,
            samplers=(
                context._dunbrack_sampler,
                FixedAAChiSampler(),
                context._na_sampler if has_missing else None,
            ),
        )
        if not caller_requested_mapping:
            opt_return_vals.pop("can_atom_mapping", None)
            opt_return_vals.pop("ps_atom_mapping", None)

    if fragment_mapping is not None:
        pose_stack.split_block_mapping = fragment_mapping
    _assert_no_nan_coords(
        pose_stack,
        real_atoms if not optimize_hydrogens and not has_missing else None,
        nan_mask=nan_mask if not has_missing else None,
        has_nan=has_nan if not has_missing else None,
    )
    return _structure_context.pose_build_result(
        pose_stack,
        opt_return_vals,
        context=context if return_context else None,
        return_missing=return_missing,
    )


def _pack_after_construction(
    pose_stack: PoseStack,
    context: PoseBuildContext,
    block_has_missing_atoms: torch.Tensor | None,
    has_missing_atoms: bool,
    *,
    backprop: bool,
    optimize_hydrogens: bool = True,
    optH_minimize: bool,
    packer_seed: int | None = None,
    flip_NHQ: bool = False,
    details: dict | None = None,
) -> PoseStack:
    if backprop:
        pose_stack, new_for_old = _missing._optimize_hydrogens(
            pose_stack,
            context._opth_score_function,
            packer_seed,
            minimize=optH_minimize,
            flip_NHQ=flip_NHQ,
        )
        if details is not None:
            _opt_h.remap_atom_mapping(details, new_for_old)
        return pose_stack

    from tmol.pack._pack_rotamers import _build_missing_sidechains

    sfxn = (
        context._packing_score_function
        if has_missing_atoms
        else context._opth_score_function
    )
    if has_missing_atoms:
        logger.info(
            "%i blocks with missing heavy atoms",
            torch.count_nonzero(block_has_missing_atoms),
        )
    pose_stack = _build_missing_sidechains(
        pose_stack,
        sfxn,
        context._dunbrack_sampler,
        block_has_missing_atoms,
        optimize_hydrogens=optimize_hydrogens,
        na_sampler=context._na_sampler if has_missing_atoms else None,
        has_missing_atoms=has_missing_atoms,
        seed=packer_seed,
        flip_NHQ=flip_NHQ,
    )
    if optH_minimize and optimize_hydrogens:
        pose_stack = _missing._minimize_proton_chis(
            pose_stack, context._opth_score_function
        )
    return pose_stack


def _restore_canonical_input_coords(
    pose_stack: PoseStack,
    canonical_coords: torch.Tensor,
    canonical_atom_mapping: torch.Tensor,
    pose_atom_mapping: torch.Tensor,
    repacked_blocks: torch.Tensor | None = None,
    samplers: tuple = (),
    *,
    canonical_res_types: torch.Tensor | numpy.ndarray | None = None,
) -> PoseStack:
    if canonical_res_types is not None and canonical_res_types.shape[1] != 1:
        padding = canonical_res_types == -1
        if bool(padding.any()):
            if isinstance(padding, numpy.ndarray):
                order = torch.as_tensor(
                    numpy.argsort(padding, axis=1, kind="stable"),
                    dtype=torch.int64,
                    device=canonical_coords.device,
                )
            else:
                order = torch.argsort(padding.to(torch.int8), dim=1, stable=True)
            canonical_coords = torch.gather(
                canonical_coords, 1, order[..., None, None].expand_as(canonical_coords)
            )
    can_map = canonical_atom_mapping.to(torch.int64)
    ps_map = pose_atom_mapping.to(torch.int64)
    source_coords = canonical_coords[can_map.unbind(1)]
    finite = torch.isfinite(source_coords).all(dim=-1)
    if repacked_blocks is not None and bool(torch.any(repacked_blocks)):
        finite = finite & ~_atom_is_rebuilt_by_packer(
            pose_stack, can_map, ps_map, repacked_blocks, samplers
        )
    coords = pose_stack.coords.clone()
    coords[ps_map[finite, 0], ps_map[finite, 1]] = source_coords[finite]
    result = copy.copy(pose_stack)
    result.coords = coords
    return result


def _atom_is_rebuilt_by_packer(
    pose_stack: PoseStack,
    canonical_atom_mapping: torch.Tensor,
    pose_atom_mapping: torch.Tensor,
    repacked_blocks: torch.Tensor,
    samplers: tuple,
) -> torch.Tensor:
    from tmol.pack._pack_rotamers import _atoms_placed_by_samplers
    from tmol_core.pack.input_completion import packer_atom_table

    pbt = pose_stack.packed_block_types
    pose_ind, _, block_ind, _, block_type, block_atom = _mapped_block_atoms(
        pose_stack, canonical_atom_mapping, pose_atom_mapping
    )
    repacked = repacked_blocks[pose_ind, block_ind]
    types = torch.unique(block_type[repacked]).tolist()
    table = packer_atom_table(
        pbt, types, lambda bt: _atoms_placed_by_samplers(bt, samplers)
    )
    placed = torch.from_numpy(table).to(pbt.device)
    return repacked & placed[block_type.clamp_min(0), block_atom]


def _assert_no_nan_coords(
    pose_stack: PoseStack,
    real_atoms: torch.Tensor | None = None,
    *,
    nan_mask: torch.Tensor | None = None,
    has_nan: bool | None = None,
) -> None:
    if nan_mask is None:
        real = pose_stack.real_atoms if real_atoms is None else real_atoms
        nan_mask = torch.isnan(pose_stack.coords).any(dim=-1) & real
    if torch.any(nan_mask) if has_nan is None else has_nan:
        raise RuntimeError(_opt_h.format_nan_coords_error(pose_stack, nan_mask))


# ---- Biotite / Atom37 / AtomWorks / File / Sequence adapters ----


def _validate_atom37_coords(
    atom37_coords: torch.Tensor, torch_device: torch.device
) -> None:
    _atom37.validate_atom37_shape(atom37_coords)
    if atom37_coords.dtype != torch.float32:
        raise TypeError(
            f"atom37_coords must have dtype torch.float32; got {atom37_coords.dtype}"
        )
    _check_same_device(("torch_device", torch_device), ("atom37_coords", atom37_coords))


def canonical_form_from_biotite(
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    missing_density_distance_threshold: float = 2.4,
    atom37_coords: torch.Tensor | None = None,
    canonical_ordering: CanonicalOrdering | None = None,
    *,
    unknown_residues: str = "drop",
    device: torch.device | None = None,
    _filter_missing_mainchain: bool = True,
    _cut_covalent_partners: frozenset[str] = frozenset(),
    _chemical_database: Any | None = None,
) -> CanonicalForm:
    """Convert a Biotite AtomArray or AtomArrayStack to a CanonicalForm."""
    device = _check_same_device(("device", device), ("atom37_coords", atom37_coords))
    if canonical_ordering is None:
        canonical_ordering = _default_canonical_ordering()
    plan, coordinates = _canonical_plan(
        biotite_structure,
        canonical_ordering,
        atom37_coords,
        device,
        missing_density_distance_threshold=missing_density_distance_threshold,
        filter_missing_mainchain=_filter_missing_mainchain,
        cut_partners=_cut_covalent_partners,
        chemical_database=_chemical_database,
        unknown_residues=unknown_residues,
    )
    return _canonical_form_from_host_plan(plan, device, coordinates)


def _canonical_plan(structure, ordering, coords, device, **options):
    if coords is not None:
        _validate_atom37_coords(coords, device)
    plan = _canonical_atom_array.prepare_canonical_atom_array(
        structure,
        ordering,
        atom37_n_poses=None if coords is None else coords.shape[0],
        **options,
    )
    if coords is None:
        return plan, None
    return plan, _atom37.canonical_atom37_coords(plan, ordering, coords)


def _canonical_form_from_host_plan(plan, device, coordinates=None):
    fields = plan.fields.copy()
    to_upload = {k: fields[k] for k in _DEVICE_PLAN_FIELDS if fields[k] is not None}
    if coordinates is None:
        to_upload["coords"] = fields["coords"]
    else:
        fields["coords"] = coordinates
    fields.update(_cd._pack_numpy_to_device(to_upload, device))
    return CanonicalForm(**fields)


@_validate_args
@toolz.functoolz.memoize
def _default_pose_build_context(
    device: torch.device, with_metals: bool
) -> PoseBuildContext:
    rts = ResidueTypeSet.get_default()
    pbt = (
        _pbt_from_rts(rts, device)
        if with_metals
        else _default_packed_block_types(device)
    )
    return PoseBuildContext(
        canonical_ordering=_default_canonical_ordering(),
        packed_block_types=pbt,
        parameter_database=ParameterDatabase.get_default(),
        restype_set=rts,
    )


_DERIVED_TYPES_CACHE = WeakIdentityLRU(capacity=16)


def _derived_types_for_param_db(
    param_db: ParameterDatabase,
    device: torch.device,
    *,
    canonical_ordering: CanonicalOrdering | None = None,
) -> tuple[CanonicalOrdering, ResidueTypeSet, PackedBlockTypes]:
    def _build():
        co = (
            CanonicalOrdering.from_chemdb(param_db.chemical)
            if canonical_ordering is None
            else canonical_ordering
        )
        try:
            rts = ResidueTypeSet.get_default().extended(param_db.chemical)
        except ValueError:
            rts = ResidueTypeSet.from_database(param_db.chemical)
        return co, rts, _pbt_from_rts(rts, device)

    co, rts, template_pbt = _DERIVED_TYPES_CACHE.get_or_create(
        param_db, (device,), _build
    )
    # Return a shallow copy of the pristine template so per-pose score-term
    # annotations attached to PackedBlockTypes never leak across poses.
    return co, rts, copy.copy(template_pbt)


@_validate_args
def atom_array_from_pose_stack(
    pose_stack: PoseStack,
    canonical_ordering: CanonicalOrdering | None = None,
    *,
    merge_fragments: bool = True,
    include_virtual_atoms: bool = False,
) -> biotite.structure.AtomArray | biotite.structure.AtomArrayStack:
    """Convert a PoseStack to a Biotite AtomArray or AtomArrayStack."""
    return _structure_export.atom_array_from_pose_stack(
        pose_stack,
        canonical_ordering=canonical_ordering,
        merge_fragments=merge_fragments,
        include_virtual_atoms=include_virtual_atoms,
    )


def pose_stack_from_file(
    source: StructureSource,
    file_format: Optional[StructureFormat] = None,
    *,
    model: int = 1,
    assembly_id: Optional[str] = None,
    residue_start: Optional[int] = None,
    residue_end: Optional[int] = None,
    device: Optional[torch.device | str] = None,
    **kwargs,
) -> PoseStack | tuple[PoseStack, dict] | tuple[PoseStack, object]:
    """Build a PoseStack from a PDB, CIF, MOL2 or SDF structure."""
    return _structure_io_shared.pose_stack_from_file(
        source,
        file_format,
        model=model,
        assembly_id=assembly_id,
        residue_start=residue_start,
        residue_end=residue_end,
        device=device,
        _backend="torch",
        **kwargs,
    )


def file_from_pose_stack(
    pose_stack: PoseStack,
    path: Optional[Union[str, Path]] = None,
    file_format: Optional[Literal["pdb", "cif"]] = None,
    **kwargs,
) -> Union[str, Path]:
    """Write a PoseStack as PDB or CIF; return the text when path is None."""
    return _structure_io_shared.file_from_pose_stack(
        pose_stack, path, file_format, **kwargs
    )


def atom37_slot_map_for_ordering(
    canonical_ordering: CanonicalOrdering,
    atom_names_by_slot: Mapping[str, Sequence[str]],
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Map each residue type's Atom37 slots to canonical atom indices."""
    return torch.as_tensor(
        _atom37.atom37_slot_map_for_ordering(canonical_ordering, atom_names_by_slot),
        device=resolve_device(device),
    )


def _canonical_form_from_atom37(
    atom37_coords: torch.Tensor,
    res_types: torch.Tensor,
    chain_id: torch.Tensor,
    canonical_ordering: CanonicalOrdering,
    *,
    slot_map: Optional[torch.Tensor] = None,
    disulfides: Optional[torch.Tensor] = None,
    cyclic_bonds: Optional[torch.Tensor] = None,
    covalent_bonds: Optional[torch.Tensor] = None,
    res_not_connected: Optional[torch.Tensor] = None,
) -> CanonicalForm:
    device = atom37_coords.device
    if not atom37_coords.is_floating_point():
        raise TypeError(
            f"atom37_coords must be a floating-point tensor, got {atom37_coords.dtype}"
        )
    if atom37_coords.ndim != 4 or atom37_coords.shape[-1] != 3:
        raise ValueError("atom37_coords must have shape [pose, token, slot, 3]")
    if tuple(res_types.shape) != tuple(atom37_coords.shape[:2]):
        raise ValueError("res_types must match the coordinate pose and token axes")
    routing = _atom37.prepare_atom37_routing(
        res_types.detach().cpu().numpy(),
        None if slot_map is None else slot_map.detach().cpu().numpy(),
        atom37_coords.shape[2],
        canonical_ordering,
    )
    pose, token, slot, atom = torch.as_tensor(
        numpy.stack((*routing.source_indices, routing.target_indices[2])), device=device
    ).unbind(0)
    coords = torch.full(
        (*routing.canonical_shape, 3), float("nan"), dtype=torch.float32, device=device
    )
    coords[pose, token, atom] = atom37_coords[pose, token, slot].to(dtype=torch.float32)
    return CanonicalForm(
        chain_id=chain_id.to(torch.int32),
        res_types=res_types.to(torch.int32),
        coords=coords,
        disulfides=disulfides,
        res_not_connected=res_not_connected,
        cyclic_bonds=cyclic_bonds,
        covalent_bonds=covalent_bonds,
    )


def pose_stack_from_atom37(
    atom37_coords: torch.Tensor,
    res_types: torch.Tensor,
    chain_id: torch.Tensor,
    context: PoseBuildContext,
    *,
    slot_map: Optional[torch.Tensor] = None,
    disulfides: Optional[torch.Tensor] = None,
    cyclic_bonds: Optional[torch.Tensor] = None,
    covalent_bonds: Optional[torch.Tensor] = None,
    res_not_connected: Optional[torch.Tensor] = None,
    optimize_hydrogens: bool = True,
    backprop_compatible_rebuild: bool = True,
    **kwargs: object,
) -> PoseStack | tuple[PoseStack, dict] | tuple[PoseStack, PoseBuildContext]:
    """Build a differentiable PoseStack from Atom37 tensors alone."""
    topology = dict(
        slot_map=slot_map,
        disulfides=disulfides,
        cyclic_bonds=cyclic_bonds,
        covalent_bonds=covalent_bonds,
        res_not_connected=res_not_connected,
    )
    _check_same_device(
        ("atom37_coords", atom37_coords),
        ("res_types", res_types),
        ("chain_id", chain_id),
        ("context", context.packed_block_types.device),
        *topology.items(),
    )
    cf = _canonical_form_from_atom37(
        atom37_coords, res_types, chain_id, context.canonical_ordering, **topology
    )
    return _pose_stack_from_canonical_form_and_context(
        cf,
        context,
        optimize_hydrogens=optimize_hydrogens,
        backprop_compatible_rebuild=backprop_compatible_rebuild,
        atom37_coords=atom37_coords,
        **kwargs,
    )


@toolz.functoolz.memoize
def _paramdb_for_atomworks() -> ParameterDatabase:
    return _aw.atomworks_parameter_database(ParameterDatabase.get_default())


@_validate_args
@toolz.functoolz.memoize
def _canonical_ordering_for_atomworks() -> CanonicalOrdering:
    return CanonicalOrdering.from_chemdb(_paramdb_for_atomworks().chemical)


@_validate_args
@toolz.functoolz.memoize
def _packed_block_types_for_atomworks(device: torch.device) -> PackedBlockTypes:
    return _pbt_from_rts(
        ResidueTypeSet.from_database(_paramdb_for_atomworks().chemical), device
    )


@toolz.functoolz.memoize
def _aw_2_tmol_restype_map(device: torch.device):
    return torch.as_tensor(
        _aw.atomworks_restype_map(_canonical_ordering_for_atomworks()), device=device
    )


@_validate_args
def _canonical_form_from_atomworks(
    coords: torch.Tensor, residue_type: torch.Tensor, chain_iid: torch.Tensor
) -> CanonicalForm:
    lo, hi = _aw._ATOMWORKS_MIN_PROTEIN_IDX, _aw._ATOMWORKS_MAX_PROTEIN_IDX
    out_of_range = (residue_type != 0) & ((residue_type < lo) | (residue_type > hi))
    if out_of_range.any():
        bad = residue_type[out_of_range]
        raise ValueError(
            f"residue_type must be in range [{lo}, {hi}] (protein only) or 0 (padding). "
            f"Got out-of-range values: {bad.unique().tolist()}"
        )
    assert (
        coords.ndim == 4
        and residue_type.ndim == 2
        and chain_iid.ndim == 2
        and coords.device == residue_type.device == chain_iid.device
    )
    return _canonical_form_from_atom37(
        coords,
        _aw_2_tmol_restype_map(coords.device)[residue_type],
        chain_iid,
        _canonical_ordering_for_atomworks(),
    )


@_validate_args
def pose_stack_from_canonical_aa_atom37(
    coords: torch.Tensor,
    residue_type: torch.Tensor,
    chain_iid: torch.Tensor,
    *,
    optimize_hydrogens: bool = True,
    backprop_compatible_rebuild: bool = True,
    **kwargs,
) -> PoseStack | tuple[PoseStack, dict]:
    """Build a PoseStack from AtomWorks ``UNIFIED_ATOM37_ENCODING`` tensors.

    Supply ``[pose, token, 37, 3]`` coordinates, residue tokens 1–20 (0 for
    padding) and a chain ID per token. For a custom residue ordering, use
    :func:`tmol.io.pose_stack_from_atom37`.
    """
    _check_same_device(
        ("coords", coords), ("residue_type", residue_type), ("chain_iid", chain_iid)
    )
    cf = _canonical_form_from_atomworks(coords, residue_type, chain_iid)
    pbt = _packed_block_types_for_atomworks(cf.coords.device)
    ctx = PoseBuildContext(
        canonical_ordering=_canonical_ordering_for_atomworks(),
        packed_block_types=pbt,
        parameter_database=_paramdb_for_atomworks(),
        restype_set=pbt.restype_set,
    )
    return _pose_stack_from_canonical_form_and_context(
        cf,
        ctx,
        optimize_hydrogens=optimize_hydrogens,
        backprop_compatible_rebuild=backprop_compatible_rebuild,
        atom37_coords=coords,
        **kwargs,
    )


@_validate_args
def pose_stack_from_atom37_and_topology(
    atom37_coords: torch.Tensor,
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    context: PoseBuildContext,
    *,
    optimize_hydrogens: bool = True,
    backprop_compatible_rebuild: bool = True,
    **kwargs,
) -> PoseStack | tuple[PoseStack, dict] | tuple[PoseStack, PoseBuildContext]:
    """Build a differentiable PoseStack from Atom37 coordinates and a topology."""
    _check_same_device(
        ("atom37_coords", atom37_coords),
        ("context", context.packed_block_types.device),
    )
    return pose_stack_from_atom_array(
        biotite_structure,
        device=atom37_coords.device,
        context=context,
        missing_density_distance_threshold=0.0,
        atom37_coords=atom37_coords,
        optimize_hydrogens=optimize_hydrogens,
        backprop_compatible_rebuild=backprop_compatible_rebuild,
        **kwargs,
    )


def atomworks_from_pose_stack(pose_stack: PoseStack) -> tuple:
    """Return AtomWorks coordinates, residue tokens and chain IDs on the pose device.

    Coordinates have shape ``[pose, token, 37, 3]``. Unused slots contain zeros.
    """
    return _aw.atomworks_from_pose_stack(pose_stack)


# ---- Sequence construction ----


def extended_pose_stack_from_sequences(
    seqs: str | Sequence[str],
    context: PoseBuildContext | None = None,
    param_db: ParameterDatabase | None = None,
    *,
    termini: bool = True,
    return_context: bool = False,
    device: Optional[torch.device] = None,
) -> PoseStack | tuple[PoseStack, PoseBuildContext]:
    """Build a PoseStack from sequences with ideal geometry and extended torsions."""
    return _extended.extended_pose_stack_from_sequences(
        seqs,
        context=context,
        param_db=param_db,
        termini=termini,
        return_context=return_context,
        device=device,
        backend="torch",
    )
