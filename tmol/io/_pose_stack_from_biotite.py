"""Torch structure I/O: Biotite, Atom37, AtomWorks, file, and sequence pose builders."""

from collections.abc import Mapping, Sequence
import copy
from functools import cache
import logging
from pathlib import Path
from typing import Any, Literal, Optional, TYPE_CHECKING, Union

import attr
import biotite.structure
import numpy  # noqa: F401
import numpy as np
import toolz  # noqa: F401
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
from tmol.io.details import _canonical_details as _cd, _missing_atoms as _missing
from tmol.pose._packed_block_types import PackedBlockTypes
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
from tmol_core.pose.pose_stack import PoseStack

ATOMWORKS_ATOM37_NAMES = _aw.ATOMWORKS_ATOM37_NAMES
logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from tmol.ligand._fragmentation import FragmentedLigandPoseMapping

_MAX_PREPARED_BATCH_SIZES = 4
_LIGAND_OPTIONS = (
    "prepare_ligands ligand_ph strict_atom_types strict_ligands "
    "ligand_params_files ligand_params_output chem_comp_types "
    "ligand_seed ligand_hydrogens"
).split()
_DEVICE_PLAN_FIELDS = (
    "chain_id res_types res_not_connected disulfides covalent_bonds "
    "metal_coordination protonation_variants methyl_branch_is_equivalent"
).split()
_filter_supported_atoms_and_connectivity = (
    _structure_context._filter_supported_atoms_and_connectivity
)


def _ligand_options(args):
    return {k: args[k] for k in _LIGAND_OPTIONS}


def __getattr__(name):
    return getattr(_structure_io_shared, name)


def _pbt_from_rts(rts: ResidueTypeSet, device: torch.device) -> PackedBlockTypes:
    return PackedBlockTypes.from_restype_list(
        rts.chem_db, rts, rts.residue_types, device=device
    )


def _lazy_prepare_ligands(*args, **kwargs):
    from tmol.ligand import prepare_ligands

    return prepare_ligands(*args, **kwargs)


def _mapped_block_atoms(
    pose_stack: PoseStack, can_map: torch.Tensor, pose_map: torch.Tensor
):
    pi, pa = pose_map.unbind(dim=1)
    bi = can_map[:, 1]
    offs = pose_stack.block_coord_offset64[pi, bi]
    return pi, pa, bi, offs, pose_stack.block_type_ind64[pi, bi], pa - offs


def _clone_pose_topology(pose_stack: PoseStack) -> PoseStack:
    res = pose_stack.clone()
    res.pdb_info = copy.deepcopy(pose_stack.pdb_info)
    res.split_block_mapping = copy.deepcopy(pose_stack.split_block_mapping)
    return res


@attr.s(auto_attribs=True, frozen=True, slots=True)
class _PreparedAtom37PoseTopology:
    pose_stack: PoseStack
    canonical_atom_mapping: torch.Tensor
    pose_atom_mapping: torch.Tensor
    block_atom: torch.Tensor
    block_has_missing_atoms: torch.Tensor
    nonleaf_check: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    methyl: tuple[torch.Tensor, ...] | None
    pdb_meta: tuple[tuple[str, np.ndarray], ...]

    @classmethod
    def from_pose(
        cls,
        pose_stack: PoseStack,
        details: dict[str, torch.Tensor],
        cf: CanonicalForm,
    ) -> "_PreparedAtom37PoseTopology":
        ps, dev, pbt = pose_stack, pose_stack.device, pose_stack.packed_block_types
        can_rows = details["can_atom_mapping"].to(torch.int64).clone()
        ps_rows = details["ps_atom_mapping"].to(torch.int64)
        pi, pa, bi, offs, bt, ba = _mapped_block_atoms(ps, can_rows, ps_rows)
        can_map = pbt.canonical_ordering_annotation.bt_canonical_atom_ind_map
        can_rows[:, 2] = can_map[bt, ba]
        sib = pbt.terminal_chi_sibling[bt, ba]
        pose_map = torch.full(ps.coords.shape[:2], -1, dtype=torch.int64, device=dev)
        pose_map[pi, pa] = torch.arange(len(can_rows), device=dev)
        sib_map = pose_map[pi, (offs + sib).clamp_min(0)]

        defs, signs, swaps = _cd._methyl_type_tables(pbt)
        btypes = ps.block_type_ind64
        elig = (btypes >= 0) & (signs[btypes.clamp_min(0)] != 0)
        if cf.methyl_branch_is_equivalent is not None:
            elig = elig & cf.methyl_branch_is_equivalent
        epi, ebi = torch.nonzero(elig, as_tuple=True)
        def_offs = ps.block_coord_offset64[epi, ebi, None] + defs[btypes[epi, ebi]]
        def_map = pose_map[epi[:, None], def_offs]
        keep = (def_map >= 0).all(dim=-1)
        epi, ebi, def_map = epi[keep], ebi[keep], def_map[keep]
        methyl = None
        if len(epi):
            slot = torch.full_like(btypes, -1)
            slot[epi, ebi] = torch.arange(len(epi), device=dev)
            rslot, swap_ba = slot[pi, bi], swaps[bt, ba]
            srows = torch.nonzero((rslot >= 0) & (swap_ba != ba), as_tuple=True)[0]
            s_can = can_map[bt[srows], swap_ba[srows]]
            methyl = (def_map, signs[btypes[epi, ebi]], rslot[srows], srows, s_can)
        pdb_meta = tuple(
            (n, v)
            for n in ("atom_occupancy", "atom_b_factor")
            if (v := getattr(cf, n)) is not None
        )
        nonleaf = (
            ~pbt.is_leaf_atom[bt, ba],
            (sib >= 0) & (sib_map >= 0),
            sib_map.clamp_min(0),
        )
        return cls(
            _clone_pose_topology(ps),
            can_rows,
            ps_rows,
            ba,
            details["block_has_missing_atoms"],
            nonleaf,
            methyl,
            pdb_meta,
        )

    def pose_from_canonical(
        self, canonical_coords: torch.Tensor
    ) -> tuple[PoseStack, torch.Tensor]:
        ps = self.pose_stack
        mapping, ps_map = self.canonical_atom_mapping, self.pose_atom_mapping
        src = canonical_coords[mapping.unbind(1)]
        pi, pa = ps_map.unbind(1)
        bi = mapping[:, 1]
        if self.methyl is not None:
            def_map, signs, swap_blk, swap_rows, swap_can = self.methyl
            defining = src[def_map]
            present = torch.isfinite(defining).all(dim=(-1, -2))
            if bool(present.any()):
                swap_p = _cd._methyl_swap_mask(defining[present], signs[present])
                if bool(swap_p.any()):
                    swapped = torch.zeros_like(present)
                    swapped[present] = swap_p
                    active = swapped[swap_blk]
                    mapping = mapping.clone()
                    mapping[swap_rows[active], 2] = swap_can[active]
                    src = canonical_coords[mapping.unbind(1)]

        miss = ~torch.isfinite(src).all(dim=-1)
        blk_miss = miss.new_zeros((*ps.block_type_ind.shape, ps.max_n_block_atoms))
        blk_miss[pi, bi, self.block_atom] = miss
        pose_miss = miss.new_zeros(ps.coords.shape[:2])
        pose_miss[pi, pa] = miss
        coords = torch.zeros_like(ps.coords)
        coords[pi, pa] = src.masked_fill(miss[:, None], 0)

        pbt = ps.packed_block_types
        common = (
            ps.block_coord_offset,
            ps.block_type_ind,
            ps.inter_residue_connections,
        )
        coords = _missing._build_coords_from_icoors(
            pbt, coords, blk_miss, pose_miss, *common
        )
        coords = _missing._apply_h_geometric_completion(pbt, coords, blk_miss, *common)
        out = _clone_pose_topology(ps)
        out.coords = coords
        if self.pdb_meta:
            s_np, d_np = _numpy_from_tensors(mapping, ps_map)
            s_idx, d_idx = tuple(s_np.T), tuple(d_np.T)
            for name, vals in self.pdb_meta:
                getattr(out.pdb_info, name)[d_idx] = vals[s_idx]
        return out, mapping

    def has_missing_nonleaf(self, canonical_coords: torch.Tensor) -> bool:
        pts = canonical_coords[self.canonical_atom_mapping.unbind(1)]
        miss = ~torch.isfinite(pts).all(dim=-1)
        is_nl, has_sib, sib = self.nonleaf_check
        return bool((miss & is_nl & ~(has_sib & ~miss[sib])).any())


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
                [(r, a) for r, a, _ in self.required_mainchain_entries],
                dtype=torch.int64,
                device=self.canonical_template.coords.device,
            )
            object.__setattr__(self, "_mainchain_indices", idx.unbind(1))

    def __call__(
        self,
        atom37_coords: torch.Tensor,
        *,
        optimize_hydrogens: bool = True,
        opt_h_minimize: bool = False,
        backprop_compatible_rebuild: bool = True,
    ) -> PoseStack:
        can_coords = self._canonical_coords(atom37_coords)

        def _build(cf=None, *, prepare=False):
            return _pose_stack_from_canonical_form_and_context(
                self._canonical_form(can_coords) if cf is None else cf,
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
        n_poses, cache = atom37_coords.shape[0], self._pose_topologies
        topo = cache.pop(n_poses, None)
        cached = topo is not None
        if topo is None:
            cf = self._canonical_form(can_coords)
            ps, details = _build(cf, prepare=True)
            if bool(details["block_has_missing_atoms"].any()):
                return _build(cf) if optimize_hydrogens else ps
            topo = _PreparedAtom37PoseTopology.from_pose(ps, details, cf)
        elif topo.has_missing_nonleaf(can_coords):
            cache[n_poses] = topo
            return _build()

        ps, src_map = topo.pose_from_canonical(can_coords)
        if len(cache) >= _MAX_PREPARED_BATCH_SIZES:
            cache.pop(next(iter(cache)))
        cache[n_poses] = topo

        if optimize_hydrogens:
            ps = _pack_after_construction(
                ps,
                self.context,
                topo.block_has_missing_atoms,
                False,
                backprop=backprop_compatible_rebuild,
                optH_minimize=opt_h_minimize,
            )
            ps = _restore_canonical_input_coords(
                ps, can_coords, src_map, topo.pose_atom_mapping
            )
            if not cached:
                _assert_no_nan_coords(ps, topo.pose_stack.real_atoms)
        return ps

    def _canonical_coords(self, atom37_coords: torch.Tensor) -> torch.Tensor:
        _validate_atom37_coords(atom37_coords, self.context.packed_block_types.device)
        n_poses, n_tok = atom37_coords.shape[:2]
        if self.max_token_id >= n_tok:
            raise _atom37.Atom37MappingError(
                f"token_id {self.max_token_id} exceeds atom37_coords token count {n_tok}"
            )
        t_coords = self.canonical_template.coords
        if t_coords.shape[0] not in (1, n_poses):
            raise ValueError(
                f"Biotite structure has {t_coords.shape[0]} poses but "
                f"atom37_coords has {n_poses}"
            )
        coords = t_coords.expand(n_poses, *t_coords.shape[1:]).clone()
        src = atom37_coords[:, self.mapped_token_id, self.mapped_slot]
        has_inf = torch.isinf(src).any(dim=-1)
        nan_n = torch.isnan(src).sum(dim=-1)
        bad = has_inf | ((nan_n > 0) & (nan_n < 3))
        coords[:, self.mapped_residue, self.mapped_atom] = src
        if self._mainchain_indices is not None:
            absent = ~torch.isfinite(coords[:, *self._mainchain_indices]).all(dim=-1)
            any_bad, any_absent = torch.stack((bad.any(), absent.any())).cpu().tolist()
        else:
            absent, any_bad, any_absent = None, bool(bad.any()), False
        if any_bad:
            inds = (self.mapped_token_id, self.mapped_slot)
            _atom37.raise_malformed_atom37_triplets(bad, has_inf, inds)
        if any_absent:
            _atom37.raise_missing_mainchain_coords(
                absent, self.required_mainchain_entries
            )
        return coords

    def _canonical_form(self, coords: torch.Tensor) -> CanonicalForm:
        tpl, n_poses = self.canonical_template, coords.shape[0]
        fields = attr.asdict(tpl, recurse=False)
        if tpl.coords.shape[0] != n_poses:
            p_ids = torch.arange(n_poses, device=coords.device)
            for name, val in fields.items():
                if name == "coords" or val is None:
                    continue
                if name in _atom37._BOND_TEMPLATE_FIELDS:
                    bonds = val.repeat(n_poses, 1)
                    bonds[:, 0] = p_ids.repeat_interleave(len(val))
                    fields[name] = bonds
                elif isinstance(val, torch.Tensor):
                    fields[name] = val.expand(n_poses, *val.shape[1:]).clone()
                else:
                    fields[name] = np.repeat(val, n_poses, axis=0)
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
    dev = context.packed_block_types.device
    topo = _atom37.prepare_atom37_biotite_topology(
        biotite_structure, context, unknown_residues=unknown_residues
    )
    names = ("mapped_token_id", "mapped_slot", "mapped_residue", "mapped_atom")
    routing = dict(zip(names, topo.routing, strict=True))
    ambig = _atom37.has_ambiguous_his_template(topo.plan, context.canonical_ordering)
    return PreparedAtom37PoseBuilder(
        context=context,
        canonical_template=_canonical_form_from_host_plan(topo.plan, dev),
        **_cd._pack_numpy_to_device(routing, dev),
        max_token_id=int(routing["mapped_token_id"].max()),
        required_mainchain_entries=topo.required_mainchain_entries,
        fragment_mapping=topo.fragment_mapping,
        topology_cache_safe=not topo.has_metals and not ambig,
    )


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
    dev = resolve_device(device)
    prep = _structure_context.prepare_structure_context(
        biotite_structure,
        parameter_database=param_db,
        default_database=ParameterDatabase.get_default,
        ligand_preparer=_lazy_prepare_ligands,
        **_ligand_options(locals()),
    )
    if prep.use_default_context:
        has_m = bool(_atom_array.is_metal(prep.structure).any())
        return _default_pose_build_context(dev, has_m)
    db = prep.parameter_database
    co, rts, pbt = _derived_types_for_param_db(
        db, dev, canonical_ordering=prep.canonical_ordering
    )
    return PoseBuildContext(
        canonical_ordering=co,
        packed_block_types=pbt,
        parameter_database=db,
        restype_set=rts,
        fragment_definitions=prep.fragment_definitions,
        cut_covalent_partners=prep.cut_covalent_partners,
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
    dev = _check_same_device(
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
        device=dev,
        param_db=param_db,
        **_ligand_options(locals()),
    )
    frag_map = None
    if context.fragment_definitions:
        from tmol.ligand._fragmentation import _expand_fragmented_ligands

        biotite_structure, frag_map = _expand_fragmented_ligands(
            biotite_structure, context.fragment_definitions
        )
    chem_db = context.parameter_database.chemical if atom37_coords is not None else None
    plan, coords = _canonical_plan(
        biotite_structure,
        context.canonical_ordering,
        atom37_coords,
        dev,
        missing_density_distance_threshold=missing_density_distance_threshold,
        filter_missing_mainchain=True,
        cut_partners=context.cut_covalent_partners,
        chemical_database=chem_db,
        unknown_residues=unknown_residues,
    )
    host_fields = plan.fields.copy()
    if (disc := kwargs.pop("res_not_connected", None)) is not None:
        if (
            disc.shape != (*host_fields["chain_id"].shape, 2)
            or disc.dtype != torch.bool
            or disc.device != dev
        ):
            raise ValueError(
                "res_not_connected must be a boolean [pose, residue, 2] tensor on the pose device"
            )
        disc_np = disc.detach().cpu().numpy()
        host_fields["res_not_connected"] = disc_np
        host_fields["covalent_bonds"] = _polymer_gaps.filter_disconnected_bonds(
            context.canonical_ordering,
            host_fields["res_types"],
            host_fields["covalent_bonds"],
            disc_np,
        )

    return _pose_stack_from_canonical_form_and_context(
        None,
        context,
        optimize_hydrogens=optimize_hydrogens,
        optH_minimize=optH_minimize,
        backprop_compatible_rebuild=backprop_compatible_rebuild,
        atom37_coords=atom37_coords,
        fragment_mapping=frag_map,
        return_context=return_context,
        packer_seed=packer_seed,
        ligand_hydrogens=ligand_hydrogens,
        _host_fields=host_fields,
        _coords_tensor=coords,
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
    want_map = bool(kwargs.get("return_atom_mapping", False))
    if atom37_coords is not None:
        kwargs.setdefault("find_additional_disulfides", False)
        kwargs.setdefault("find_additional_cyclic_closures", False)
        kwargs["return_atom_mapping"] = True
    return_missing = bool(kwargs.pop("return_block_has_missing_atoms", False))

    co, pbt = context.canonical_ordering, context.packed_block_types
    common = dict(
        return_block_has_missing_atoms=True,
        packer_atoms=_opt_h.input_packer_atoms_for_context(context),
        **kwargs,
    )
    if _host_fields is None:
        assert cf is not None
        ps, opts = _pose_stack_from_canonical_form(
            co, pbt, *cf, _return_pose_at_is_real=True, **common
        )
    else:
        ps, opts = _pose_stack_from_host_canonical_form(
            co,
            pbt,
            _host_fields,
            coords_tensor=_coords_tensor,
            return_pose_at_is_real=True,
            **common,
        )
    real_atoms = opts.pop("_pose_at_is_real", None)
    if fragment_mapping is not None:
        from tmol.ligand._fragmentation import _apply_fragment_connections

        ps = _apply_fragment_connections(ps, fragment_mapping)
        fragment_mapping = ps.split_block_mapping

    blk_miss = opts["block_has_missing_atoms"]
    nan_mask = has_nan = None
    if not optimize_hydrogens and atom37_coords is None and blk_miss is not None:
        real = ps.real_atoms if real_atoms is None else real_atoms
        nan_mask = torch.isnan(ps.coords).any(dim=-1) & real
        pair = torch.stack((torch.any(blk_miss), torch.any(nan_mask)))
        has_miss, has_nan = pair.cpu().tolist()
    else:
        has_miss = blk_miss is not None and bool(torch.any(blk_miss))
    if has_miss and (msg := _opt_h.format_missing_ligand_atoms_error(ps, blk_miss)):
        raise RuntimeError(msg)
    if backprop_compatible_rebuild is None:
        backprop_compatible_rebuild = atom37_coords is not None
    if backprop_compatible_rebuild and has_miss:
        raise ValueError(_opt_h.format_missing_heavy_atoms_for_pose(ps, blk_miss))

    if (has_miss or optimize_hydrogens) and (
        backprop_compatible_rebuild or blk_miss is not None
    ):
        ps = _pack_after_construction(
            ps,
            context,
            blk_miss,
            has_miss,
            optimize_hydrogens=optimize_hydrogens,
            optH_minimize=optH_minimize,
            packer_seed=packer_seed,
            flip_NHQ=atom37_coords is None,
            backprop=backprop_compatible_rebuild,
            details=opts,
        )

    if atom37_coords is not None:
        from tmol.pack import FixedAAChiSampler

        if _host_fields is not None:
            can_coords, can_types = _coords_tensor, _host_fields["res_types"]
        else:
            can_coords, can_types = cf.coords, cf.res_types
        samplers = (
            context._dunbrack_sampler,
            FixedAAChiSampler(),
            context._na_sampler if has_miss else None,
        )
        ps = _restore_canonical_input_coords(
            ps,
            can_coords,
            opts["can_atom_mapping"],
            opts["ps_atom_mapping"],
            canonical_res_types=can_types,
            repacked_blocks=blk_miss if has_miss else None,
            samplers=samplers,
        )
        if not want_map:
            opts.pop("can_atom_mapping", None)
            opts.pop("ps_atom_mapping", None)

    if fragment_mapping is not None:
        ps.split_block_mapping = fragment_mapping
    _assert_no_nan_coords(
        ps,
        real_atoms if not optimize_hydrogens and not has_miss else None,
        nan_mask=nan_mask if not has_miss else None,
        has_nan=has_nan if not has_miss else None,
    )
    ctx = context if return_context else None
    return _structure_context.pose_build_result(
        ps, opts, context=ctx, return_missing=return_missing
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
        ps, new_for_old = _missing._optimize_hydrogens(
            pose_stack,
            context._opth_score_function,
            packer_seed,
            minimize=optH_minimize,
            flip_NHQ=flip_NHQ,
        )
        if details is not None:
            _opt_h.remap_atom_mapping(details, new_for_old)
        return ps

    from tmol.pack._pack_rotamers import _build_missing_sidechains

    if has_missing_atoms:
        sfxn = context._packing_score_function
        n_miss = torch.count_nonzero(block_has_missing_atoms)
        logger.info("%i blocks with missing heavy atoms", n_miss)
    else:
        sfxn = context._opth_score_function
    ps = _build_missing_sidechains(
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
        ps = _missing._minimize_proton_chis(ps, context._opth_score_function)
    return ps


def _restore_canonical_input_coords(
    pose_stack: PoseStack,
    canonical_coords: torch.Tensor,
    canonical_atom_mapping: torch.Tensor,
    pose_atom_mapping: torch.Tensor,
    repacked_blocks: torch.Tensor | None = None,
    samplers: tuple = (),
    *,
    canonical_res_types: torch.Tensor | np.ndarray | None = None,
) -> PoseStack:
    if canonical_res_types is not None and canonical_res_types.shape[1] != 1:
        pad = canonical_res_types == -1
        if bool(pad.any()):
            if isinstance(pad, np.ndarray):
                ord_np = np.argsort(pad, axis=1, kind="stable")
                order = torch.as_tensor(
                    ord_np, dtype=torch.int64, device=canonical_coords.device
                )
            else:
                order = torch.argsort(pad.to(torch.int8), dim=1, stable=True)
            idx = order[..., None, None].expand_as(canonical_coords)
            canonical_coords = torch.gather(canonical_coords, 1, idx)
    can_map = canonical_atom_mapping.to(torch.int64)
    ps_map = pose_atom_mapping.to(torch.int64)
    src = canonical_coords[can_map.unbind(1)]
    finite = torch.isfinite(src).all(dim=-1)
    if repacked_blocks is not None and bool(torch.any(repacked_blocks)):
        from tmol.pack._pack_rotamers import _atoms_placed_by_samplers
        from tmol_core.pack.input_completion import packer_atom_table

        pbt = pose_stack.packed_block_types
        pi, _, bi, _, bt, ba = _mapped_block_atoms(pose_stack, can_map, ps_map)
        repacked = repacked_blocks[pi, bi]
        bts = torch.unique(bt[repacked]).tolist()
        table = packer_atom_table(
            pbt, bts, lambda t: _atoms_placed_by_samplers(t, samplers)
        )
        rebuilt = repacked & torch.from_numpy(table).to(pbt.device)[bt.clamp_min(0), ba]
        finite = finite & ~rebuilt
    coords = pose_stack.coords.clone()
    coords[ps_map[finite].unbind(1)] = src[finite]
    res = copy.copy(pose_stack)
    res.coords = coords
    return res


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
    dev = _check_same_device(("device", device), ("atom37_coords", atom37_coords))
    co = (
        _default_canonical_ordering()
        if canonical_ordering is None
        else canonical_ordering
    )
    plan, coords = _canonical_plan(
        biotite_structure,
        co,
        atom37_coords,
        dev,
        missing_density_distance_threshold=missing_density_distance_threshold,
        filter_missing_mainchain=_filter_missing_mainchain,
        cut_partners=_cut_covalent_partners,
        chemical_database=_chemical_database,
        unknown_residues=unknown_residues,
    )
    return _canonical_form_from_host_plan(plan, dev, coords)


def _canonical_plan(structure, ordering, coords, device, **options):
    if coords is not None:
        _validate_atom37_coords(coords, device)
    n_poses = None if coords is None else coords.shape[0]
    plan = _canonical_atom_array.prepare_canonical_atom_array(
        structure, ordering, atom37_n_poses=n_poses, **options
    )
    if coords is None:
        return plan, None
    return plan, _atom37.canonical_atom37_coords(plan, ordering, coords)


def _canonical_form_from_host_plan(plan, device, coordinates=None):
    fields = plan.fields.copy()
    upload = {k: fields[k] for k in _DEVICE_PLAN_FIELDS if fields[k] is not None}
    if coordinates is None:
        upload["coords"] = fields["coords"]
    else:
        fields["coords"] = coordinates
    fields.update(_cd._pack_numpy_to_device(upload, device))
    return CanonicalForm(**fields)


@_validate_args
@cache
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

    co, rts, tpl_pbt = _DERIVED_TYPES_CACHE.get_or_create(param_db, (device,), _build)
    # Shallow-copy the pristine template so per-pose annotations never leak.
    return co, rts, copy.copy(tpl_pbt)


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
    arr = _atom37.atom37_slot_map_for_ordering(canonical_ordering, atom_names_by_slot)
    return torch.as_tensor(arr, device=resolve_device(device))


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
    dev = atom37_coords.device
    if not atom37_coords.is_floating_point():
        raise TypeError(
            f"atom37_coords must be a floating-point tensor, got {atom37_coords.dtype}"
        )
    if atom37_coords.ndim != 4 or atom37_coords.shape[-1] != 3:
        raise ValueError("atom37_coords must have shape [pose, token, slot, 3]")
    if tuple(res_types.shape) != tuple(atom37_coords.shape[:2]):
        raise ValueError("res_types must match the coordinate pose and token axes")
    sm_np = None if slot_map is None else slot_map.detach().cpu().numpy()
    routing = _atom37.prepare_atom37_routing(
        res_types.detach().cpu().numpy(),
        sm_np,
        atom37_coords.shape[2],
        canonical_ordering,
    )
    inds = np.stack((*routing.source_indices, routing.target_indices[2]))
    p, tok, slot, atom = torch.as_tensor(inds, device=dev).unbind(0)
    coords = torch.full(
        (*routing.canonical_shape, 3), float("nan"), dtype=torch.float32, device=dev
    )
    coords[p, tok, atom] = atom37_coords[p, tok, slot].to(dtype=torch.float32)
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
    topo = dict(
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
        *topo.items(),
    )
    cf = _canonical_form_from_atom37(
        atom37_coords, res_types, chain_id, context.canonical_ordering, **topo
    )
    return _pose_stack_from_canonical_form_and_context(
        cf,
        context,
        optimize_hydrogens=optimize_hydrogens,
        backprop_compatible_rebuild=backprop_compatible_rebuild,
        atom37_coords=atom37_coords,
        **kwargs,
    )


@cache
def _paramdb_for_atomworks() -> ParameterDatabase:
    return _aw.atomworks_parameter_database(ParameterDatabase.get_default())


@_validate_args
@cache
def _canonical_ordering_for_atomworks() -> CanonicalOrdering:
    return CanonicalOrdering.from_chemdb(_paramdb_for_atomworks().chemical)


@_validate_args
@cache
def _packed_block_types_for_atomworks(device: torch.device) -> PackedBlockTypes:
    rts = ResidueTypeSet.from_database(_paramdb_for_atomworks().chemical)
    return _pbt_from_rts(rts, device)


@cache
def _aw_2_tmol_restype_map(device: torch.device):
    arr = _aw.atomworks_restype_map(_canonical_ordering_for_atomworks())
    return torch.as_tensor(arr, device=device)


@_validate_args
def _canonical_form_from_atomworks(
    coords: torch.Tensor, residue_type: torch.Tensor, chain_iid: torch.Tensor
) -> CanonicalForm:
    lo, hi = _aw._ATOMWORKS_MIN_PROTEIN_IDX, _aw._ATOMWORKS_MAX_PROTEIN_IDX
    bad = (residue_type != 0) & ((residue_type < lo) | (residue_type > hi))
    if bad.any():
        vals = residue_type[bad].unique().tolist()
        raise ValueError(
            f"residue_type must be in range [{lo}, {hi}] (protein only) or 0 (padding). "
            f"Got out-of-range values: {vals}"
        )
    assert (
        coords.ndim == 4
        and residue_type.ndim == 2
        and chain_iid.ndim == 2
        and coords.device == residue_type.device == chain_iid.device
    )
    rt = _aw_2_tmol_restype_map(coords.device)[residue_type]
    return _canonical_form_from_atom37(
        coords, rt, chain_iid, _canonical_ordering_for_atomworks()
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
