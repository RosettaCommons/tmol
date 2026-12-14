"""Torch structure I/O: Biotite, Atom37, AtomWorks, file, and sequence pose builders."""

from collections.abc import Mapping, Sequence
import copy
import logging
from pathlib import Path
from typing import Any, Literal, Optional, TYPE_CHECKING, Union

import attr
import biotite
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
from tmol.io._methyl_branches import (
    _ORIENTATION_ROUNDOFF_BOUND,
    _normalized_methyl_volume,
)
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form
from tmol.io.details._canonical_details import _methyl_type_tables
from tmol.io.details._missing_atoms import (
    _apply_h_geometric_completion,
    _minimize_proton_chis,
    _optimize_hydrogens,
)
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.pose.pose_stack import PoseStack
from tmol.types._functional import _validate_args
from tmol.utility import resolve_device
from tmol.utility._device import _check_same_device
from tmol_core.io import extended as _extended
from tmol_core.io import structure_context as _structure_context
from tmol_core.io import structure_io as _structure_io_shared
from tmol_core.io.atom37 import (
    Atom37MappingError,
    atom37_mapping as _atom37_mapping,
    atom37_slot_map_for_ordering as _core_atom37_slot_map,
    has_ambiguous_his_template as _has_ambiguous_his_template,
    prepare_atom37_biotite_topology as _prepare_atom37_biotite_topology,
    prepare_atom37_routing as _prepare_atom37_routing,
    required_mainchain_entries as _required_mainchain_entries,
)
from tmol_core.io.atom_array import (  # noqa: F401
    covalent_bonds_from_biotite as _covalent_bonds_from_biotite,
    is_metal as _is_metal,
)
from tmol_core.io.atomworks_encoding import (  # noqa: F401
    ATOMWORKS_ATOM37_NAMES,
    ATOMWORKS_NAME3S,
    _ATOMWORKS_MAX_PROTEIN_IDX,
    _ATOMWORKS_MIN_PROTEIN_IDX,
    atomworks_from_pose_stack as _core_atomworks_from_pose_stack,
    atomworks_parameter_database,
    atomworks_restype_map,
)
from tmol_core.io.build_context import PoseBuildContext
from tmol_core.io.canonical_atom_array import (
    canonical_reference_coords,
    prepare_canonical_atom_array,
)
from tmol_core.io.canonical_atom_mapping import (  # noqa: F401
    map_atoms_to_canonical as _map_atoms_to_canonical,
)
from tmol_core.io.extended import EXTENDED_BACKBONE_TORSIONS  # noqa: F401
from tmol_core.io.optimize_hydrogens import (
    format_missing_heavy_atoms_for_pose,
    format_missing_ligand_atoms_error,
    format_nan_coords_error,
)
from tmol_core.io.structure_export import (
    _biotite_from_canonical_form_impl,
    _renumbered_for_cif as _core_renumbered_for_cif,
    atom_array_from_pose_stack as _core_atom_array_from_pose_stack,
)
from tmol_core.io.structure_io import (  # noqa: F401
    READ_FORMATS,
    WRITE_FORMATS,
    StructureFormat,
    StructureSource,
    atom_array_from_file,
    file_from_atom_array,
    load_sliced_atom_array,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from tmol.ligand._fragmentation import FragmentedLigandPoseMapping

_MAX_PREPARED_BATCH_SIZES = 4
RESIDUE_ANNOTATIONS = ("hetero", "is_polymer", "chain_type")
_filter_supported_atoms_and_connectivity = (
    _structure_context._filter_supported_atoms_and_connectivity
)


def __getattr__(name):
    return getattr(_structure_io_shared, name)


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
    block_leaf_atom_is_missing: torch.Tensor
    pose_atom_is_missing: torch.Tensor
    block_has_missing_atoms: torch.Tensor
    real_atoms: torch.Tensor
    mapped_is_nonleaf: torch.Tensor
    mapped_has_sibling: torch.Tensor
    mapped_sibling: torch.Tensor
    methyl_def_mapping: torch.Tensor
    methyl_desired_sign: torch.Tensor
    methyl_swap_block: torch.Tensor
    methyl_swap_rows: torch.Tensor
    methyl_swap_canonical_atom: torch.Tensor
    canonical_atom_occupancy: numpy.ndarray | None
    canonical_atom_b_factor: numpy.ndarray | None

    @classmethod
    def from_pose(
        cls,
        pose_stack: PoseStack,
        canonical_coords: torch.Tensor,
        canonical_atom_mapping: torch.Tensor,
        pose_atom_mapping: torch.Tensor,
        block_has_missing_atoms: torch.Tensor,
        methyl_branch_is_equivalent: torch.Tensor | None = None,
        atom_occupancy: numpy.ndarray | None = None,
        atom_b_factor: numpy.ndarray | None = None,
    ) -> "_PreparedAtom37PoseTopology":
        dev = pose_stack.device
        canonical_atom_mapping = canonical_atom_mapping.to(torch.int64).clone()
        pose_atom_mapping = pose_atom_mapping.to(torch.int64)
        pose_ind, pose_atom = pose_atom_mapping.unbind(dim=1)
        block_ind = canonical_atom_mapping[:, 1]
        offsets = pose_stack.block_coord_offset64[pose_ind, block_ind]
        block_atom = pose_atom - offsets
        block_type = pose_stack.block_type_ind64[pose_ind, block_ind]
        pbt = pose_stack.packed_block_types
        can_map = pbt.canonical_ordering_annotation.bt_canonical_atom_ind_map
        canonical_atom_mapping[:, 2] = can_map[block_type, block_atom]
        sibling = pbt.terminal_chi_sibling[block_type, block_atom]
        pose_to_mapping = torch.full(
            pose_stack.coords.shape[:2], -1, dtype=torch.int64, device=dev
        )
        pose_to_mapping[pose_ind, pose_atom] = torch.arange(
            len(canonical_atom_mapping), device=dev
        )
        sibling_mapping = pose_to_mapping[pose_ind, (offsets + sibling).clamp_min(0)]

        definitions, desired_signs, swaps = _methyl_type_tables(pbt)
        btypes = pose_stack.block_type_ind64
        eligible = (btypes >= 0) & (desired_signs[btypes.clamp_min(0)] != 0)
        if methyl_branch_is_equivalent is not None:
            eligible = eligible & methyl_branch_is_equivalent
        epi, ebi = torch.nonzero(eligible, as_tuple=True)
        empty1 = torch.empty((0,), dtype=torch.int64, device=dev)
        if len(epi):
            def_pose_atoms = (
                pose_stack.block_coord_offset64[epi, ebi].unsqueeze(-1)
                + definitions[btypes[epi, ebi]]
            )
            def_map = pose_to_mapping[epi.unsqueeze(-1), def_pose_atoms]
            all_mapped = (def_map >= 0).all(dim=-1)
            epi, ebi, def_map = epi[all_mapped], ebi[all_mapped], def_map[all_mapped]
            desired_for_blocks = desired_signs[btypes[epi, ebi]]
        else:
            def_map = torch.empty((0, 4), dtype=torch.int64, device=dev)
            desired_for_blocks = empty1
        if len(epi):
            block_slot = torch.full(btypes.shape, -1, dtype=torch.int64, device=dev)
            block_slot[epi, ebi] = torch.arange(len(epi), device=dev)
            row_slot = block_slot[pose_ind, block_ind]
            swapped_ba = swaps[block_type, block_atom]
            swap_rows = torch.nonzero(
                (row_slot >= 0) & (swapped_ba != block_atom), as_tuple=True
            )[0]
            swap_block = row_slot[swap_rows]
            swap_canonical = can_map[block_type[swap_rows], swapped_ba[swap_rows]]
        else:
            swap_block = swap_rows = swap_canonical = empty1
        return cls(
            pose_stack=_clone_pose_topology(pose_stack),
            canonical_atom_mapping=canonical_atom_mapping,
            pose_atom_mapping=pose_atom_mapping,
            block_leaf_atom_is_missing=torch.zeros(
                (
                    pose_stack.n_poses,
                    pose_stack.max_n_blocks,
                    pose_stack.max_n_block_atoms,
                ),
                dtype=torch.bool,
                device=dev,
            ),
            pose_atom_is_missing=torch.zeros(
                pose_stack.coords.shape[:2], dtype=torch.bool, device=dev
            ),
            block_has_missing_atoms=block_has_missing_atoms,
            real_atoms=pose_stack.real_atoms,
            mapped_is_nonleaf=~pbt.is_leaf_atom[block_type, block_atom],
            mapped_has_sibling=(sibling >= 0) & (sibling_mapping >= 0),
            mapped_sibling=sibling_mapping.clamp_min(0),
            methyl_def_mapping=def_map,
            methyl_desired_sign=desired_for_blocks,
            methyl_swap_block=swap_block,
            methyl_swap_rows=swap_rows,
            methyl_swap_canonical_atom=swap_canonical,
            canonical_atom_occupancy=atom_occupancy,
            canonical_atom_b_factor=atom_b_factor,
        )

    def pose_from_canonical(
        self, canonical_coords: torch.Tensor
    ) -> tuple[PoseStack, torch.Tensor]:
        from tmol.io.details.compiled._compiled import _gen_pose_leaf_atoms

        mapping, pose_mapping = self.canonical_atom_mapping, self.pose_atom_mapping
        source_coords = canonical_coords[mapping[:, 0], mapping[:, 1], mapping[:, 2]]
        finite = torch.isfinite(source_coords).all(dim=-1)
        pose_ind, pose_atom = pose_mapping[:, 0], pose_mapping[:, 1]
        block_ind = mapping[:, 1]
        block_atom = (
            pose_atom - self.pose_stack.block_coord_offset64[pose_ind, block_ind]
        )
        if len(self.methyl_desired_sign):
            defining = source_coords[self.methyl_def_mapping]
            present = torch.isfinite(defining).all(dim=(-1, -2))
            if bool(present.any()):
                # Compute in float64 on CPU when on MPS (MPS lacks float64 support).
                def_present = defining[present].detach()
                vol_src = (
                    def_present.cpu().to(torch.float64)
                    if def_present.device.type == "mps"
                    else def_present.to(torch.float64)
                )
                volume = _normalized_methyl_volume(vol_src)
                if bool((volume.abs() <= _ORIENTATION_ROUNDOFF_BOUND).any()):
                    raise ValueError(
                        "Cannot canonically name a planar or numerically unresolved methyl-branch center"
                    )
                desired = (
                    self.methyl_desired_sign[present].cpu()
                    if def_present.device.type == "mps"
                    else self.methyl_desired_sign[present]
                )
                swap_present = (volume * desired < 0).to(present.device)
                if bool(swap_present.any()):
                    swapped = torch.zeros_like(present)
                    swapped[present] = swap_present
                    active = swapped[self.methyl_swap_block]
                    mapping = mapping.clone()
                    mapping[self.methyl_swap_rows[active], 2] = (
                        self.methyl_swap_canonical_atom[active]
                    )
                    source_coords = canonical_coords[
                        mapping[:, 0], mapping[:, 1], mapping[:, 2]
                    ]
                    finite = torch.isfinite(source_coords).all(dim=-1)

        block_leaf_missing = self.block_leaf_atom_is_missing.clone()
        block_leaf_missing[
            pose_ind[~finite], block_ind[~finite], block_atom[~finite]
        ] = True
        pose_missing = self.pose_atom_is_missing.clone()
        pose_missing[pose_ind[~finite], pose_atom[~finite]] = True
        coords = torch.zeros_like(self.pose_stack.coords)
        coords[pose_ind[finite], pose_atom[finite]] = source_coords[finite]

        pbt = self.pose_stack.packed_block_types
        ann = pbt.build_missing_leaf_atom_icoor_ann
        coords = _gen_pose_leaf_atoms(
            coords,
            block_leaf_missing,
            pose_missing,
            self.pose_stack.block_coord_offset,
            self.pose_stack.block_type_ind,
            self.pose_stack.inter_residue_connections,
            pbt.n_atoms,
            pbt.atom_downstream_of_conn,
            ann.anc_uaids,
            ann.geom,
            ann.anc_uaids_backup,
            ann.geom_backup,
            coords.new_empty((0, 0)),
        )
        coords = _apply_h_geometric_completion(
            pbt,
            coords,
            block_leaf_missing,
            self.pose_stack.block_coord_offset,
            self.pose_stack.block_type_ind,
            self.pose_stack.inter_residue_connections,
        )
        pose_stack = _clone_pose_topology(self.pose_stack)
        pose_stack.coords = coords
        if (
            self.canonical_atom_occupancy is not None
            or self.canonical_atom_b_factor is not None
        ):
            src_rows = tuple(mapping.cpu().numpy().T)
            pose_rows = tuple(pose_mapping.cpu().numpy().T)
            for name, values in (
                ("atom_occupancy", self.canonical_atom_occupancy),
                ("atom_b_factor", self.canonical_atom_b_factor),
            ):
                if values is not None:
                    getattr(pose_stack.pdb_info, name)[pose_rows] = values[src_rows]
        return pose_stack, mapping

    def has_missing_nonleaf(self, canonical_coords: torch.Tensor) -> bool:
        mapping = self.canonical_atom_mapping
        missing = ~torch.isfinite(
            canonical_coords[mapping[:, 0], mapping[:, 1], mapping[:, 2]]
        ).all(dim=-1)
        if not bool(torch.any(missing)):
            return False
        sibling_present = self.mapped_has_sibling & ~missing[self.mapped_sibling]
        return bool(torch.any(missing & self.mapped_is_nonleaf & ~sibling_present))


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
            device = self.canonical_template.coords.device
            object.__setattr__(
                self,
                "_mainchain_indices",
                (
                    torch.tensor(
                        [e[0] for e in self.required_mainchain_entries],
                        dtype=torch.int64,
                        device=device,
                    ),
                    torch.tensor(
                        [e[1] for e in self.required_mainchain_entries],
                        dtype=torch.int64,
                        device=device,
                    ),
                ),
            )

    def __call__(
        self,
        atom37_coords: torch.Tensor,
        *,
        optimize_hydrogens: bool = True,
        opt_h_minimize: bool = False,
        backprop_compatible_rebuild: bool = True,
    ) -> PoseStack:
        canonical_coords = self._canonical_coords(atom37_coords)
        fallback_kw = dict(
            optimize_hydrogens=optimize_hydrogens,
            optH_minimize=opt_h_minimize,
            backprop_compatible_rebuild=backprop_compatible_rebuild,
            atom37_coords=atom37_coords,
            fragment_mapping=self.fragment_mapping,
        )
        if not self._topology_cache_safe:
            return _pose_stack_from_canonical_form_and_context(
                self._canonical_form(canonical_coords), self.context, **fallback_kw
            )
        n_poses = atom37_coords.shape[0]
        topology = self._pose_topologies.pop(n_poses, None)
        topology_was_cached = topology is not None
        if topology is None:
            cf = self._canonical_form(canonical_coords)
            pose_stack, details = _pose_stack_from_canonical_form_and_context(
                cf,
                self.context,
                optimize_hydrogens=False,
                backprop_compatible_rebuild=backprop_compatible_rebuild,
                atom37_coords=atom37_coords,
                fragment_mapping=self.fragment_mapping,
                return_atom_mapping=True,
            )
            missing_blocks = details["block_has_missing_atoms"]
            if bool(torch.any(missing_blocks)):
                if not optimize_hydrogens:
                    return pose_stack
                return _pose_stack_from_canonical_form_and_context(
                    cf, self.context, **fallback_kw
                )
            topology = _PreparedAtom37PoseTopology.from_pose(
                pose_stack,
                canonical_coords,
                details["can_atom_mapping"],
                details["ps_atom_mapping"],
                missing_blocks,
                cf.methyl_branch_is_equivalent,
                cf.atom_occupancy,
                cf.atom_b_factor,
            )
        elif topology.has_missing_nonleaf(canonical_coords):
            self._pose_topologies[n_poses] = topology
            return _pose_stack_from_canonical_form_and_context(
                self._canonical_form(canonical_coords), self.context, **fallback_kw
            )

        pose_stack, source_mapping = topology.pose_from_canonical(canonical_coords)
        if len(self._pose_topologies) >= _MAX_PREPARED_BATCH_SIZES:
            self._pose_topologies.pop(next(iter(self._pose_topologies)))
        self._pose_topologies[n_poses] = topology

        if optimize_hydrogens:
            if backprop_compatible_rebuild:
                pose_stack, _ = _optimize_hydrogens(
                    pose_stack,
                    self.context._opth_score_function,
                    minimize=opt_h_minimize,
                )
            else:
                from tmol.pack._pack_rotamers import _build_missing_sidechains

                pose_stack = _build_missing_sidechains(
                    pose_stack,
                    self.context._opth_score_function,
                    self.context._dunbrack_sampler,
                    topology.block_has_missing_atoms,
                    optimize_hydrogens=True,
                    has_missing_atoms=False,
                    flip_NHQ=False,
                )
                if opt_h_minimize:
                    pose_stack = _minimize_proton_chis(
                        pose_stack, self.context._opth_score_function
                    )
            pose_stack = _restore_canonical_input_coords(
                pose_stack,
                canonical_coords,
                source_mapping,
                topology.pose_atom_mapping,
            )
        if optimize_hydrogens and not topology_was_cached:
            _assert_no_nan_coords(pose_stack, topology.real_atoms)
        return pose_stack

    def _canonical_coords(self, atom37_coords: torch.Tensor) -> torch.Tensor:
        device = self.context.packed_block_types.device
        _validate_atom37_coords(atom37_coords, device)
        if self.max_token_id >= atom37_coords.shape[1]:
            raise Atom37MappingError(
                f"token_id {self.max_token_id} exceeds atom37_coords token count "
                f"{atom37_coords.shape[1]}"
            )
        n_poses = atom37_coords.shape[0]
        template = self.canonical_template
        t_poses = template.coords.shape[0]
        if t_poses not in (1, n_poses):
            raise ValueError(
                f"Biotite structure has {t_poses} poses but atom37_coords has {n_poses}"
            )
        coords = (
            template.coords.clone()
            if t_poses == n_poses
            else template.coords.expand(n_poses, *template.coords.shape[1:]).clone()
        )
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
            _raise_malformed_atom37_triplets(
                malformed, has_inf, self.mapped_token_id, self.mapped_slot
            )
        if any_absent:
            _raise_missing_mainchain_coords(absent, self.required_mainchain_entries)
        return coords

    def _canonical_form(self, coords: torch.Tensor) -> CanonicalForm:
        template = self.canonical_template
        n_poses = coords.shape[0]
        same = template.coords.shape[0] == n_poses
        bond_fields = (
            "disulfides",
            "cyclic_bonds",
            "covalent_bonds",
            "metal_coordination",
        )
        fields = {}
        for f in attr.fields(CanonicalForm):
            val = getattr(template, f.name)
            if f.name == "coords":
                fields[f.name] = coords
            elif val is None or same:
                fields[f.name] = val
            elif f.name in bond_fields:
                bonds = val.repeat(n_poses, 1)
                bonds[:, 0] = torch.arange(
                    n_poses, device=coords.device
                ).repeat_interleave(val.shape[0])
                fields[f.name] = bonds
            elif isinstance(val, torch.Tensor):
                fields[f.name] = val.expand(n_poses, *val.shape[1:]).clone()
            else:
                fields[f.name] = numpy.repeat(val, n_poses, axis=0)
        return CanonicalForm(**fields)


@_validate_args
def prepare_atom37_pose_builder(
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    context: PoseBuildContext,
) -> PreparedAtom37PoseBuilder:
    """Prepare a callable for repeatedly binding Atom37 coordinates to topology."""
    device = context.packed_block_types.device
    topology = _prepare_atom37_biotite_topology(biotite_structure, context)
    canonical_template = _canonical_form_from_host_plan(topology.plan, device)
    token_id, slot, mapped_res, mapped_at = topology.routing
    ambiguous_his = _has_ambiguous_his_template(
        topology.plan, context.canonical_ordering
    )
    return PreparedAtom37PoseBuilder(
        context=context,
        canonical_template=canonical_template,
        mapped_token_id=torch.as_tensor(token_id, device=device),
        mapped_slot=torch.as_tensor(slot, device=device),
        mapped_residue=torch.as_tensor(mapped_res, device=device),
        mapped_atom=torch.as_tensor(mapped_at, device=device),
        max_token_id=int(token_id.max()),
        required_mainchain_entries=topology.required_mainchain_entries,
        fragment_mapping=topology.fragment_mapping,
        topology_cache_safe=not ambiguous_his and not topology.has_metals,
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
    """Build the structure-independent construction context."""
    device = resolve_device(device)

    def _prepare_ligands(*args, **kwargs):
        from tmol.ligand import prepare_ligands as prepare

        return prepare(*args, **kwargs)

    prepared = _structure_context.prepare_structure_context(
        biotite_structure,
        parameter_database=param_db,
        default_database=ParameterDatabase.get_default,
        prepare_ligands=prepare_ligands,
        ligand_ph=ligand_ph,
        strict_atom_types=strict_atom_types,
        strict_ligands=strict_ligands,
        ligand_params_files=ligand_params_files,
        ligand_params_output=ligand_params_output,
        chem_comp_types=chem_comp_types,
        ligand_seed=ligand_seed,
        ligand_hydrogens=ligand_hydrogens,
        input_hydrogens=_with_input_hydrogens,
        ligand_preparer=_prepare_ligands,
    )
    if prepared.use_default_context:
        return _default_pose_build_context_for(prepared.structure, device)
    db = prepared.parameter_database
    if prepare_ligands:
        co = prepared.canonical_ordering
        rts = _restype_set_sharing_default(db.chemical)
        pbt = PackedBlockTypes.from_restype_list(
            rts.chem_db, rts, rts.residue_types, device=device
        )
    else:
        co, rts, pbt = _derived_types_for_param_db(db, device)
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
    if context is not None:
        if param_db is not None or ligand_params_files:
            raise ValueError(
                "Pass either context= or param_db=/ligand_params_files, not both; the context "
                "already carries its parameter database."
            )
        if prepare_ligands:
            raise ValueError(
                "context= already contains prepared ligands; do not also pass prepare_ligands=True."
            )
    else:
        if prepare_ligands and atom37_coords is None:
            biotite_structure = _with_input_hydrogens(
                biotite_structure,
                ligand_ph,
                None,
                (param_db or _paramdb_for_biotite()).chemical,
                kwargs.get("find_additional_metal_coordination", True),
            )
        context = build_context_from_atom_array(
            biotite_structure,
            device=device,
            param_db=param_db,
            prepare_ligands=prepare_ligands,
            ligand_ph=ligand_ph,
            strict_atom_types=strict_atom_types,
            strict_ligands=strict_ligands,
            ligand_params_files=ligand_params_files,
            chem_comp_types=chem_comp_types,
            ligand_seed=ligand_seed,
            ligand_hydrogens=ligand_hydrogens,
            ligand_params_output=ligand_params_output,
        )
    if atom37_coords is None:
        biotite_structure = _with_input_hydrogens(
            biotite_structure,
            ligand_ph,
            context.canonical_ordering,
            context.parameter_database.chemical,
            kwargs.get("find_additional_metal_coordination", True),
        )
    fragment_mapping = None
    if context.fragment_definitions:
        from tmol.ligand._fragmentation import _expand_fragmented_ligands

        biotite_structure, fragment_mapping = _expand_fragmented_ligands(
            biotite_structure, context.fragment_definitions
        )
    cf = canonical_form_from_biotite(
        biotite_structure,
        device=device,
        canonical_ordering=context.canonical_ordering,
        missing_density_distance_threshold=missing_density_distance_threshold,
        atom37_coords=atom37_coords,
        _cut_covalent_partners=context.cut_covalent_partners,
        _chemical_database=(
            context.parameter_database.chemical if atom37_coords is not None else None
        ),
    )
    disconnected = kwargs.pop("res_not_connected", None)
    if disconnected is not None:
        if (
            disconnected.shape != (*cf.chain_id.shape, 2)
            or disconnected.dtype != torch.bool
            or disconnected.device != device
        ):
            raise ValueError(
                "res_not_connected must be a boolean [pose, residue, 2] tensor on the pose device"
            )
        bonds = cf.covalent_bonds
        if bonds is not None:
            ports = context.canonical_ordering.polymer_conn_inds
            remove = torch.zeros(len(bonds), dtype=torch.bool, device=device)
            for direction, names in enumerate(
                (ports.down_atom_for_co_restype, ports.up_atom_for_co_restype)
            ):
                lookup = torch.tensor(names, device=device)
                for column in (1, 3):
                    pose, residue = bonds[:, 0], bonds[:, column]
                    remove |= disconnected[pose, residue, direction] & (
                        bonds[:, column + 1] == lookup[cf.res_types[pose, residue]]
                    )
            bonds = bonds[~remove]
        cf = attr.evolve(cf, res_not_connected=disconnected, covalent_bonds=bonds)

    return _pose_stack_from_canonical_form_and_context(
        cf,
        context,
        optimize_hydrogens=optimize_hydrogens,
        optH_minimize=optH_minimize,
        backprop_compatible_rebuild=backprop_compatible_rebuild,
        atom37_coords=atom37_coords,
        fragment_mapping=fragment_mapping,
        return_context=return_context,
        packer_seed=packer_seed,
        ligand_hydrogens=ligand_hydrogens,
        **kwargs,
    )


def _pose_stack_from_canonical_form_and_context(
    cf: CanonicalForm,
    context: PoseBuildContext,
    *,
    optimize_hydrogens: bool,
    atom37_coords: torch.Tensor | None,
    optH_minimize: bool = False,
    backprop_compatible_rebuild: bool | None = None,
    fragment_mapping=None,
    return_context: bool = False,
    packer_seed: int | None = None,
    **kwargs: object,
) -> PoseStack | tuple[PoseStack, dict] | tuple[PoseStack, PoseBuildContext]:
    from tmol.pack import FixedAAChiSampler
    from tmol_core.io.optimize_hydrogens import input_packer_atoms_for_context

    samplers = (context._dunbrack_sampler, FixedAAChiSampler())
    packer_atoms = input_packer_atoms_for_context(context)

    if atom37_coords is not None:
        kwargs.setdefault("find_additional_disulfides", False)
        kwargs.setdefault("find_additional_cyclic_closures", False)
    caller_requested_mapping = bool(kwargs.get("return_atom_mapping", False))
    if atom37_coords is not None:
        kwargs["return_atom_mapping"] = True
    return_missing = bool(kwargs.pop("return_block_has_missing_atoms", False))

    pose_stack, opt_return_vals = _pose_stack_from_canonical_form(
        context.canonical_ordering,
        context.packed_block_types,
        *cf,
        return_block_has_missing_atoms=True,
        packer_atoms=packer_atoms,
        **kwargs,
    )
    if fragment_mapping is not None:
        from tmol.ligand._fragmentation import _apply_fragment_connections

        pose_stack = _apply_fragment_connections(pose_stack, fragment_mapping)
        fragment_mapping = pose_stack.split_block_mapping

    block_has_missing = opt_return_vals["block_has_missing_atoms"]
    has_missing = block_has_missing is not None and bool(torch.any(block_has_missing))
    if has_missing:
        _assert_no_ligand_with_missing_atoms(pose_stack, block_has_missing)
    if backprop_compatible_rebuild is None:
        backprop_compatible_rebuild = atom37_coords is not None
    if backprop_compatible_rebuild and has_missing:
        _raise_missing_heavy_atoms_for_backprop(pose_stack, block_has_missing)

    flip_NHQ = atom37_coords is None
    if backprop_compatible_rebuild and optimize_hydrogens:
        pose_stack, new_for_old = _optimize_hydrogens(
            pose_stack,
            context._opth_score_function,
            packer_seed,
            minimize=optH_minimize,
            flip_NHQ=flip_NHQ,
        )
        if new_for_old is not None and "ps_atom_mapping" in opt_return_vals:
            _remap_atom_mapping(opt_return_vals, new_for_old)
    elif (
        not backprop_compatible_rebuild
        and block_has_missing is not None
        and (has_missing or optimize_hydrogens)
    ):
        pose_stack = _pack_after_construction(
            pose_stack,
            context,
            block_has_missing,
            has_missing,
            optimize_hydrogens=optimize_hydrogens,
            optH_minimize=optH_minimize,
            packer_seed=packer_seed,
            flip_NHQ=flip_NHQ,
        )

    if atom37_coords is not None:
        pose_stack = _restore_canonical_input_coords(
            pose_stack,
            cf.coords,
            opt_return_vals["can_atom_mapping"],
            opt_return_vals["ps_atom_mapping"],
            canonical_res_types=cf.res_types,
            repacked_blocks=block_has_missing if has_missing else None,
            samplers=(*samplers, context._na_sampler if has_missing else None),
        )
        if not caller_requested_mapping:
            del opt_return_vals["can_atom_mapping"]
            del opt_return_vals["ps_atom_mapping"]

    if fragment_mapping is not None:
        pose_stack.split_block_mapping = fragment_mapping
    _assert_no_nan_coords(pose_stack)
    if return_context:
        return pose_stack, context
    if len(opt_return_vals) > (0 if return_missing else 1):
        return pose_stack, opt_return_vals
    return pose_stack


def _pack_after_construction(
    pose_stack: PoseStack,
    context: PoseBuildContext,
    block_has_missing_atoms: torch.Tensor,
    has_missing_atoms: bool,
    *,
    optimize_hydrogens: bool,
    optH_minimize: bool,
    packer_seed: int | None,
    flip_NHQ: bool,
) -> PoseStack:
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
        pose_stack = _minimize_proton_chis(pose_stack, context._opth_score_function)
    return pose_stack


def _remap_atom_mapping(opt_return_vals: dict, new_for_old: torch.Tensor) -> None:
    can, ps = opt_return_vals["can_atom_mapping"], opt_return_vals["ps_atom_mapping"]
    new = new_for_old[ps[:, 0].long(), ps[:, 1].long()]
    kept = new >= 0
    opt_return_vals["can_atom_mapping"] = can[kept]
    opt_return_vals["ps_atom_mapping"] = torch.stack(
        (ps[kept, 0], new[kept].to(ps.dtype)), dim=1
    )


def _restore_canonical_input_coords(
    pose_stack: PoseStack,
    canonical_coords: torch.Tensor,
    canonical_atom_mapping: torch.Tensor,
    pose_atom_mapping: torch.Tensor,
    repacked_blocks: torch.Tensor | None = None,
    samplers: tuple = (),
    *,
    canonical_res_types: torch.Tensor | None = None,
) -> PoseStack:
    if (
        canonical_res_types is not None
        and canonical_res_types.shape[1] != 1
        and bool((canonical_res_types == -1).any())
    ):
        order = torch.argsort(
            (canonical_res_types == -1).to(torch.int8), dim=1, stable=True
        )
        canonical_coords = torch.gather(
            canonical_coords,
            1,
            order.unsqueeze(-1).unsqueeze(-1).expand_as(canonical_coords),
        )
    can_map = canonical_atom_mapping.to(torch.int64)
    ps_map = pose_atom_mapping.to(torch.int64)
    source_coords = canonical_coords[can_map[:, 0], can_map[:, 1], can_map[:, 2]]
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

    pbt = pose_stack.packed_block_types
    pose_ind, block_ind = pose_atom_mapping[:, 0], canonical_atom_mapping[:, 1]
    block_type = pose_stack.block_type_ind64[pose_ind, block_ind]
    block_atom = (
        pose_atom_mapping[:, 1] - pose_stack.block_coord_offset64[pose_ind, block_ind]
    )
    repacked = repacked_blocks[pose_ind, block_ind]
    placed = torch.zeros(
        (pbt.n_types, pbt.max_n_atoms), dtype=torch.bool, device=pbt.device
    )
    for bt_ind in torch.unique(block_type[repacked]).tolist():
        rt = pbt.active_block_types[bt_ind]
        placed[bt_ind, : rt.n_atoms] = torch.from_numpy(
            _atoms_placed_by_samplers(rt, samplers)
        ).to(pbt.device)
    return repacked & placed[block_type.clamp_min(0), block_atom]


def _assert_no_ligand_with_missing_atoms(
    pose_stack: PoseStack, block_has_missing_atoms: "torch.Tensor"
) -> None:
    msg = format_missing_ligand_atoms_error(pose_stack, block_has_missing_atoms)
    if msg is not None:
        raise RuntimeError(msg)


def _raise_missing_heavy_atoms_for_backprop(
    pose_stack: PoseStack, block_has_missing_atoms: torch.Tensor
) -> None:
    raise ValueError(
        format_missing_heavy_atoms_for_pose(pose_stack, block_has_missing_atoms)
    )


def _assert_no_nan_coords(
    pose_stack: PoseStack, real_atoms: torch.Tensor | None = None
) -> None:
    real = pose_stack.real_atoms if real_atoms is None else real_atoms
    nan_mask = torch.isnan(pose_stack.coords).any(dim=-1) & real
    if torch.any(nan_mask):
        raise RuntimeError(format_nan_coords_error(pose_stack, nan_mask))


# ---- Biotite / Atom37 / AtomWorks / File / Sequence adapters ----


def _renumbered_for_cif(structure):
    return _core_renumbered_for_cif(structure)


def _validate_atom37_coords(
    atom37_coords: torch.Tensor, torch_device: torch.device
) -> None:
    if atom37_coords.ndim != 4 or atom37_coords.shape[-2:] != (37, 3):
        raise ValueError(
            "atom37_coords must have shape [n_poses, n_tokens, 37, 3]; "
            f"got {tuple(atom37_coords.shape)}"
        )
    if atom37_coords.dtype != torch.float32:
        raise TypeError(
            f"atom37_coords must have dtype torch.float32; got {atom37_coords.dtype}"
        )
    _check_same_device(("torch_device", torch_device), ("atom37_coords", atom37_coords))


def _raise_malformed_atom37_triplets(
    malformed: torch.Tensor,
    has_infinity: torch.Tensor,
    mapped_token_id: torch.Tensor,
    mapped_slot: torch.Tensor,
) -> None:
    details = [
        f"pose={pose} token_id={int(mapped_token_id[ma])} "
        f"atom37_slot={int(mapped_slot[ma])} "
        f"({'contains infinity' if has_infinity[pose, ma] else 'partial NaN'})"
        for pose, ma in torch.nonzero(malformed, as_tuple=False).cpu().tolist()[:20]
    ]
    count = int(torch.count_nonzero(malformed))
    tail = f"; ... and {count - 20} more" if count > 20 else ""
    raise Atom37MappingError(
        "Malformed mapped Atom37 coordinate triplet(s): "
        + "; ".join(details)
        + tail
        + ". Each mapped triplet must be wholly finite or exactly "
        "[NaN, NaN, NaN] for a missing atom."
    )


def _validate_mapped_atom37_triplets(
    source_coords: torch.Tensor,
    mapped_token_id: torch.Tensor,
    mapped_slot: torch.Tensor,
) -> None:
    has_inf = torch.isinf(source_coords).any(dim=-1)
    nan_count = torch.isnan(source_coords).sum(dim=-1)
    malformed = has_inf | ((nan_count > 0) & (nan_count < 3))
    if bool(torch.any(malformed)):
        _raise_malformed_atom37_triplets(
            malformed, has_inf, mapped_token_id, mapped_slot
        )


def _raise_missing_mainchain_coords(
    absent: torch.Tensor, required_mainchain_entries: tuple[tuple[int, int, str], ...]
) -> None:
    missing = [
        f"pose={pose} residue={required_mainchain_entries[entry][2]}"
        for entry, pose in torch.nonzero(absent.t(), as_tuple=False).cpu().tolist()
    ]
    tail = f"; ... and {len(missing) - 20} more" if len(missing) > 20 else ""
    raise Atom37MappingError(
        "Required mainchain coordinates are missing from both usable "
        "Atom37/Biotite coordinate sources: "
        + "; ".join(missing[:20])
        + tail
        + ". Supply a wholly finite mapped Atom37 triplet or, for an unmapped "
        "atom, a finite Biotite reference coordinate. Mapped all-NaN triplets "
        "are missing and never fall back to the reference."
    )


def _validate_effective_mainchain_coords(
    canonical_coords: torch.Tensor,
    required_mainchain_entries: tuple[tuple[int, int, str], ...],
) -> None:
    if not required_mainchain_entries:
        return
    device = canonical_coords.device
    residues = torch.tensor(
        [e[0] for e in required_mainchain_entries], dtype=torch.int64, device=device
    )
    atoms = torch.tensor(
        [e[1] for e in required_mainchain_entries], dtype=torch.int64, device=device
    )
    absent = ~torch.isfinite(canonical_coords[:, residues, atoms]).all(dim=-1)
    if bool(absent.any()):
        _raise_missing_mainchain_coords(absent, required_mainchain_entries)


def _populate_canonical_coords_from_atom37(
    atom37_coords: torch.Tensor,
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    torch_device: torch.device,
    co: CanonicalOrdering,
    biotite_residues,
    valid_atom_mask: numpy.ndarray,
    valid_res_inds: numpy.ndarray,
    valid_atom_inds: numpy.ndarray,
) -> tuple[torch.Tensor, int]:
    _validate_atom37_coords(atom37_coords, torch_device)
    token_id, slot, mapped_res, mapped_at = _atom37_mapping(
        biotite_structure,
        valid_atom_mask,
        valid_res_inds,
        valid_atom_inds,
        atom37_coords.shape[1],
    )
    ref = torch.as_tensor(
        canonical_reference_coords(
            biotite_structure,
            len(biotite_residues),
            co.max_n_canonical_atoms,
            valid_atom_mask,
            valid_res_inds,
            valid_atom_inds,
        ),
        device=torch_device,
    )
    ref_poses, n_poses = ref.shape[0], atom37_coords.shape[0]
    if ref_poses not in (1, n_poses):
        raise ValueError(
            f"Biotite structure has {ref_poses} poses but atom37_coords has {n_poses}"
        )
    if ref_poses == 1 and n_poses != 1:
        ref = ref.expand(n_poses, -1, -1, -1).clone()
    tok_t = torch.as_tensor(token_id, device=torch_device)
    slot_t = torch.as_tensor(slot, device=torch_device)
    src = atom37_coords[:, tok_t, slot_t]
    _validate_mapped_atom37_triplets(src, tok_t, slot_t)
    ref[
        :,
        torch.as_tensor(mapped_res, device=torch_device),
        torch.as_tensor(mapped_at, device=torch_device),
    ] = src
    return ref, n_poses


def _with_input_hydrogens(biotite_structure, ph, co, chemdb, find_metal_coordination):
    return _structure_context._with_input_hydrogens(
        biotite_structure,
        ph,
        co,
        chemdb,
        find_metal_coordination,
        default_canonical_ordering=_canonical_ordering_for_biotite,
    )


def canonical_form_from_biotite(
    biotite_structure: biotite.structure.AtomArray | biotite.structure.AtomArrayStack,
    missing_density_distance_threshold: float = 2.4,
    atom37_coords: torch.Tensor | None = None,
    canonical_ordering: CanonicalOrdering | None = None,
    *,
    device: torch.device | None = None,
    _filter_missing_mainchain: bool = True,
    _cut_covalent_partners: frozenset[str] = frozenset(),
    _chemical_database: Any | None = None,
) -> CanonicalForm:
    """Convert a Biotite AtomArray or AtomArrayStack to a CanonicalForm."""
    device = _check_same_device(("device", device), ("atom37_coords", atom37_coords))
    if canonical_ordering is None:
        canonical_ordering = _canonical_ordering_for_biotite()
    if atom37_coords is not None:
        _validate_atom37_coords(atom37_coords, device)
    plan = prepare_canonical_atom_array(
        biotite_structure,
        canonical_ordering,
        missing_density_distance_threshold=missing_density_distance_threshold,
        filter_missing_mainchain=_filter_missing_mainchain,
        cut_partners=_cut_covalent_partners,
        atom37_n_poses=None if atom37_coords is None else atom37_coords.shape[0],
        chemical_database=_chemical_database,
    )
    coordinates = None
    if atom37_coords is not None:
        coordinates, _ = _populate_canonical_coords_from_atom37(
            atom37_coords,
            plan.structure,
            device,
            canonical_ordering,
            plan.residue_names,
            plan.valid_atom_mask,
            plan.valid_res_inds,
            plan.valid_atom_inds,
        )
        _validate_effective_mainchain_coords(
            coordinates, _required_mainchain_entries(plan.structure, canonical_ordering)
        )
    return _canonical_form_from_host_plan(plan, device, coordinates)


def _canonical_form_from_host_plan(plan, device, coordinates=None):
    fields = plan.fields.copy()
    fields["coords"] = (
        torch.as_tensor(fields["coords"], device=device)
        if coordinates is None
        else coordinates
    )
    for name in (
        "chain_id",
        "res_types",
        "res_not_connected",
        "disulfides",
        "covalent_bonds",
        "metal_coordination",
        "protonation_variants",
        "methyl_branch_is_equivalent",
    ):
        if fields[name] is not None:
            fields[name] = torch.as_tensor(fields[name], device=device)
    return CanonicalForm(**fields)


def _paramdb_for_biotite() -> ParameterDatabase:
    return ParameterDatabase.get_default()


def _restype_set_for_biotite() -> ResidueTypeSet:
    return ResidueTypeSet.get_default()


def _canonical_ordering_for_biotite() -> CanonicalOrdering:
    return _default_canonical_ordering()


def _packed_block_types_for_biotite(device: torch.device) -> PackedBlockTypes:
    return _default_packed_block_types(device)


@_validate_args
@toolz.functoolz.memoize
def _packed_block_types_for_biotite_with_metals(
    device: torch.device,
) -> PackedBlockTypes:
    rts = _restype_set_for_biotite()
    return PackedBlockTypes.from_restype_list(
        rts.chem_db, rts, rts.residue_types, device=device
    )


def _default_pose_build_context_for(
    structure, device: torch.device
) -> PoseBuildContext:
    return _default_pose_build_context(device, bool(_is_metal(structure).any()))


def _restype_set_sharing_default(chemical_db) -> ResidueTypeSet:
    try:
        return _restype_set_for_biotite().extended(chemical_db)
    except ValueError:
        return ResidueTypeSet.from_database(chemical_db)


@_validate_args
@toolz.functoolz.memoize
def _default_pose_build_context(
    device: torch.device, with_metals: bool
) -> PoseBuildContext:
    packed = (
        _packed_block_types_for_biotite_with_metals
        if with_metals
        else _packed_block_types_for_biotite
    )
    return PoseBuildContext(
        canonical_ordering=_canonical_ordering_for_biotite(),
        packed_block_types=packed(device),
        parameter_database=_paramdb_for_biotite(),
        restype_set=_restype_set_for_biotite(),
    )


def _derived_types_for_param_db(
    param_db: ParameterDatabase, device: torch.device
) -> tuple[CanonicalOrdering, ResidueTypeSet, PackedBlockTypes]:
    co = CanonicalOrdering.from_chemdb(param_db.chemical)
    rts = _restype_set_sharing_default(param_db.chemical)
    pbt = PackedBlockTypes.from_restype_list(
        rts.chem_db, rts, rts.residue_types, device=device
    )
    return co, rts, pbt


@_validate_args
def _biotite_from_canonical_form(
    cf: CanonicalForm,
    co: CanonicalOrdering | None = None,
    include_virtual_atoms: bool = False,
) -> biotite.structure.AtomArray | biotite.structure.AtomArrayStack:
    from types import SimpleNamespace

    names = (
        "coords",
        "res_types",
        "chain_id",
        "res_labels",
        "chain_labels",
        "residue_insertion_codes",
        "atom_occupancy",
        "atom_b_factor",
        "metal_origins",
        "residue_annotations",
    )
    host = SimpleNamespace(
        **{
            n: v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v
            for n in names
            for v in (getattr(cf, n),)
        }
    )
    return _biotite_from_canonical_form_impl(
        host,
        co if co is not None else _canonical_ordering_for_biotite(),
        include_virtual_atoms,
    )[0]


@_validate_args
def atom_array_from_pose_stack(
    pose_stack: PoseStack,
    canonical_ordering: CanonicalOrdering | None = None,
    *,
    merge_fragments: bool = True,
    include_virtual_atoms: bool = False,
) -> biotite.structure.AtomArray | biotite.structure.AtomArrayStack:
    """Convert a PoseStack to a Biotite AtomArray or AtomArrayStack."""
    return _core_atom_array_from_pose_stack(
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


# ---- Atom37 & AtomWorks tensor adapters ----


def atom37_slot_map_for_ordering(
    canonical_ordering: CanonicalOrdering,
    atom_names_by_slot: Mapping[str, Sequence[str]],
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Map each residue type's Atom37 slots to canonical atom indices."""
    return torch.as_tensor(
        _core_atom37_slot_map(canonical_ordering, atom_names_by_slot),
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
    if atom37_coords.ndim != 4 or atom37_coords.shape[-1] != 3:
        raise ValueError("atom37_coords must have shape [pose, token, slot, 3]")
    if tuple(res_types.shape) != tuple(atom37_coords.shape[:2]):
        raise ValueError("res_types must match the coordinate pose and token axes")
    routing = _prepare_atom37_routing(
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
    coords[pose, token, atom] = atom37_coords[pose, token, slot]
    return CanonicalForm(
        chain_id=chain_id.to(torch.int32),
        res_types=res_types.to(torch.int32),
        coords=coords,
        res_labels=None,
        residue_insertion_codes=None,
        chain_labels=None,
        atom_occupancy=None,
        atom_b_factor=None,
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
    _check_same_device(
        ("atom37_coords", atom37_coords),
        ("res_types", res_types),
        ("chain_id", chain_id),
        ("context", context.packed_block_types.device),
        ("slot_map", slot_map),
        ("disulfides", disulfides),
        ("cyclic_bonds", cyclic_bonds),
        ("covalent_bonds", covalent_bonds),
        ("res_not_connected", res_not_connected),
    )
    cf = _canonical_form_from_atom37(
        atom37_coords,
        res_types,
        chain_id,
        context.canonical_ordering,
        slot_map=slot_map,
        disulfides=disulfides,
        cyclic_bonds=cyclic_bonds,
        covalent_bonds=covalent_bonds,
        res_not_connected=res_not_connected,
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
    return atomworks_parameter_database(ParameterDatabase.get_default())


@toolz.functoolz.memoize
def _restype_set_for_atomworks() -> ResidueTypeSet:
    return ResidueTypeSet.from_database(_paramdb_for_atomworks().chemical)


@_validate_args
@toolz.functoolz.memoize
def _canonical_ordering_for_atomworks() -> CanonicalOrdering:
    return CanonicalOrdering.from_chemdb(_paramdb_for_atomworks().chemical)


@_validate_args
@toolz.functoolz.memoize
def _packed_block_types_for_atomworks(device: torch.device) -> PackedBlockTypes:
    rts = _restype_set_for_atomworks()
    return PackedBlockTypes.from_restype_list(
        rts.chem_db, rts, rts.residue_types, device=device
    )


@toolz.functoolz.memoize
def _build_context_for_atomworks(device: torch.device) -> PoseBuildContext:
    return PoseBuildContext(
        canonical_ordering=_canonical_ordering_for_atomworks(),
        packed_block_types=_packed_block_types_for_atomworks(device),
        parameter_database=_paramdb_for_atomworks(),
        restype_set=_restype_set_for_atomworks(),
    )


@toolz.functoolz.memoize
def _aw_2_tmol_restype_map(device: torch.device):
    return torch.as_tensor(
        atomworks_restype_map(_canonical_ordering_for_atomworks()), device=device
    )


@_validate_args
def _canonical_form_from_atomworks(
    coords: torch.Tensor, residue_type: torch.Tensor, chain_iid: torch.Tensor
) -> CanonicalForm:
    out_of_range = (residue_type != 0) & (
        (residue_type < _ATOMWORKS_MIN_PROTEIN_IDX)
        | (residue_type > _ATOMWORKS_MAX_PROTEIN_IDX)
    )
    if out_of_range.any():
        bad = residue_type[out_of_range]
        raise ValueError(
            f"residue_type must be in range [{_ATOMWORKS_MIN_PROTEIN_IDX}, "
            f"{_ATOMWORKS_MAX_PROTEIN_IDX}] (protein only) or 0 (padding). "
            f"Got out-of-range values: {bad.unique().tolist()}"
        )
    assert (
        len(coords.shape) == 4
        and len(residue_type.shape) == 2
        and len(chain_iid.shape) == 2
    )
    assert coords.device == residue_type.device == chain_iid.device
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
    """Build a PoseStack from AtomWorks UNIFIED_ATOM37_ENCODING tensors."""
    _check_same_device(
        ("coords", coords), ("residue_type", residue_type), ("chain_iid", chain_iid)
    )
    cf = _canonical_form_from_atomworks(coords, residue_type, chain_iid)
    return _pose_stack_from_canonical_form_and_context(
        cf,
        _build_context_for_atomworks(cf.coords.device),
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
    """Convert a PoseStack back to AtomWorks UNIFIED_ATOM37_ENCODING tensors."""
    return _core_atomworks_from_pose_stack(pose_stack)


# ---- Sequence construction ----


def _create_pose_stack_from_sequences(
    seqs,
    packed_block_types: Optional[PackedBlockTypes] = None,
    device: Optional[torch.device] = None,
    param_db=None,
    termini: bool = True,
    context: Optional[PoseBuildContext] = None,
    return_context: bool = False,
):
    return _extended.create_pose_stack_from_sequences(
        seqs,
        packed_block_types=packed_block_types,
        device=device,
        param_db=param_db,
        termini=termini,
        context=context,
        return_context=return_context,
        backend="torch",
    )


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
