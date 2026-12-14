"""Torch canonical form, ordering, PDB record I/O, chain deduction, and deconstruction."""

from os import path
from typing import List, Optional, Union

import attr
import numpy
import pandas
import toolz.functoolz
import torch

from tmol.chemical import ResidueTypeSet
from tmol.database import ParameterDatabase
from tmol_core.chemical import GEOMETRY_NAMES, _site_connections
from tmol_core.io.alternates import _records_with_one_alternate
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.io.pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY
from tmol_core.pose.pose_stack import PoseStack
from tmol.types._array import NDArray
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol_core.io.canonical_ordering import (  # noqa: F401
    CanonicalOrdering as CoreCanonicalOrdering,
    CysSpecialCaseIndices,
    HisSpecialCaseIndices,
    PolymerConnectionIndices,
    only_coordinates_a_metal as _only_coordinates_a_metal,
    ordered_set,
)
from tmol_core.io.chain_deduction import chain_indices, connection_masks
from tmol_core.io.pdb_writing import (
    ATOM_RECORD_DTYPE as atom_record_dtype,
    format_atom_name as _format_atomn,
    structured_atom_records,
)


@attr.s(auto_attribs=True, frozen=False, slots=True)
class CanonicalForm:
    """Structure batch in canonical residue and atom ordering."""

    chain_id: Tensor[torch.int64][:, :]
    res_types: Tensor[torch.int64][:, :]
    coords: Tensor[torch.float32][:, :, :, 3]
    res_labels: NDArray[int][:, :]
    residue_insertion_codes: NDArray[object][:, :]
    chain_labels: NDArray[object][:, :]
    atom_occupancy: Optional[NDArray[numpy.float32][:, :, :]]
    atom_b_factor: Optional[NDArray[numpy.float32][:, :, :]]
    disulfides: Optional[Tensor[torch.int64][:, 3]]
    res_not_connected: Optional[Tensor[torch.bool][:, :, 2]]
    cyclic_bonds: Optional[Tensor[torch.int64][:, 3]] = None
    covalent_bonds: Optional[Tensor[torch.int64][:, 5]] = None
    metal_sites: Optional[Tensor[torch.int64][:, 3]] = None
    metal_coordination: Optional[Tensor[torch.int64][:, 5]] = None
    metal_origins: Optional[NDArray[object][:, :]] = None
    residue_annotations: Optional[numpy.ndarray] = None
    protonation_variants: Optional[Tensor[torch.int64][:, :]] = None
    methyl_branch_is_equivalent: Optional[Tensor[torch.bool][:, :]] = None

    def __iter__(self):
        return iter(attr.astuple(self, recurse=False))

    def as_dict(self):
        values = attr.asdict(self, recurse=False)
        values["res_ins_codes"] = values.pop("residue_insertion_codes")
        return values


class CanonicalOrdering(CoreCanonicalOrdering):
    """Shared chemical ordering with Torch device-array conversion."""

    def create_src_2_tmol_mappings(
        self,
        src_aa_name3s: list[str],
        src_atom_names_for_name3s: list[list[str]],
        *,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = resolve_device(device)
        arrays = super().create_src_2_tmol_mappings(
            src_aa_name3s, src_atom_names_for_name3s
        )
        return tuple(torch.as_tensor(array, device=device) for array in arrays)


@_validate_args
@toolz.functoolz.memoize
def _default_canonical_ordering() -> CanonicalOrdering:
    return CanonicalOrdering.from_chemdb(ParameterDatabase.get_default().chemical)


@_validate_args
def _default_packed_block_types(device: torch.device) -> PackedBlockTypes:
    return _memoized_packed_block_types(resolve_device(device))


@toolz.functoolz.memoize
def _memoized_packed_block_types(device: torch.device) -> PackedBlockTypes:
    restype_set = ResidueTypeSet.get_default()
    active = [
        rt for rt in restype_set.residue_types if not _only_coordinates_a_metal(rt)
    ]
    return PackedBlockTypes.from_restype_list(
        chem_db=restype_set.chem_db,
        restype_set=restype_set,
        active_block_types=active,
        device=device,
    )


# ---- Legacy PDB parsing & writing ----

_atom_record_format = (
    "ATOM  {atomi:5d} {atomn:^4}{location:^1}{resn:3s} {chain:1}{resi:4d}{insert:1s}   "
    "{x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{b:6.2f}\n"
)


def _parse_pdb(pdb_lines) -> pandas.DataFrame:
    if isinstance(pdb_lines, str):
        pdb_lines = (
            open(pdb_lines).readlines()
            if path.exists(pdb_lines)
            else pdb_lines.split("\n")
        )
    model_name = ""
    atom_lines, chain_breaks, model_breaks, model_names = [], [], [], []
    for line in pdb_lines:
        if line.startswith("MODEL"):
            if model_breaks:
                model_breaks[-1] = True
            if chain_breaks:
                chain_breaks[-1] = True
            model_name = line[6:].strip()
        elif line.startswith("TER"):
            if chain_breaks:
                chain_breaks[-1] = True
        elif line.startswith("ATOM  "):
            atom_lines.append(line)
            chain_breaks.append(False)
            model_names.append(model_name)
            model_breaks.append(False)
    entries = _parse_atom_lines(atom_lines)
    chain_breaks = numpy.array(chain_breaks, dtype=bool)
    chain_breaks[:-1][entries["chain"][:-1] != entries["chain"][1:]] = True
    model_breaks = numpy.array(model_breaks, dtype=bool)

    def _seg_idx(flags):
        starts = numpy.zeros_like(flags, dtype=bool)
        starts[1:] = flags[:-1]
        return numpy.cumsum(starts)

    entries["model"] = model_names
    entries["modeli"] = _seg_idx(model_breaks)
    entries["chaini"] = _seg_idx(chain_breaks)
    return pandas.DataFrame(entries)


def _parse_atom_lines(lines):
    results = numpy.empty(len(lines), dtype=atom_record_dtype)
    specs = (
        ("record_name", lambda s: s[0:6], str),
        ("atomi", lambda s: int(s[6:11]), int),
        ("atomn", lambda s: str.strip(s[12:16]), str),
        ("location", lambda s: str.strip(s[16:17]), str),
        ("resn", lambda s: str.strip(s[17:20]), str),
        ("chain", lambda s: str.strip(s[21:22]), str),
        ("resi", lambda s: int(s[22:26]), int),
        ("insert", lambda s: str.strip(s[26:27]), str),
        ("x", lambda s: float(s[30:38]), float),
        ("y", lambda s: float(s[38:46]), float),
        ("z", lambda s: float(s[46:54]), float),
        ("occupancy", lambda s: float(s[54:60]), float),
        ("b", lambda s: float(s[60:66]), float),
    )
    for field, fn, otype in specs:
        results[field] = numpy.vectorize(fn, otypes=[otype])(lines)
    return results


def _to_atom_lines(atom_records):
    for r in atom_records:
        yield _atom_record_format.format(
            atomi=r["atomi"],
            atomn=_format_atomn(r["atomn"]),
            location=r["location"],
            resn=r["resn"],
            chain=r["chain"],
            resi=r["resi"],
            insert=r["insert"],
            x=r["x"],
            y=r["y"],
            z=r["z"],
            occupancy=r["occupancy"],
            b=r["b"],
        )


def _to_pdb_lines(atom_records):
    if not isinstance(atom_records, pandas.DataFrame):
        atom_records = pandas.DataFrame(atom_records)
    for model_name, records in atom_records.groupby("model"):
        yield f"MODEL {model_name}\n"
        yield from _to_atom_lines(r for _, r in records.iterrows())
        yield "TER\n"
        yield "ENDMDL\n"


def _to_pdb(atom_records):
    return "".join(_to_pdb_lines(atom_records))


@_validate_args
def _canonical_form_from_pdb(
    canonical_ordering: CanonicalOrdering,
    pdb_lines_or_fname: Union[str, List],
    device: torch.device,
    *,
    residue_start: Optional[int] = None,
    residue_end: Optional[int] = None,
    res_not_connected: Optional[Tensor[torch.bool][:, :, 2]] = None,
) -> CanonicalForm:
    atom_records = _records_with_one_alternate(_parse_pdb(pdb_lines_or_fname))
    if residue_start is not None or residue_end is not None:
        atom_records = _select_atom_records_res_subset(
            atom_records, residue_start, residue_end
        )
    return _canonical_form_from_atom_records(
        canonical_ordering, atom_records, device, res_not_connected
    )


def _select_atom_records_res_subset(
    atom_records: pandas.DataFrame,
    residue_start: Optional[int],
    residue_end: Optional[int],
):
    starts, last_res = [], None
    for i, row in atom_records.iterrows():
        cur = (row["modeli"], row["chaini"], row["resi"])
        if cur != last_res:
            starts.append(i)
            last_res = cur
    starts.append(i + 1)
    begin = starts[0 if residue_start is None else residue_start]
    end = starts[len(starts) - 1 if residue_end is None else residue_end]
    return atom_records.iloc[begin:end]


def _canonical_form_from_atom_records(  # noqa: C901
    canonical_ordering: CanonicalOrdering,
    atom_records: pandas.DataFrame,
    device: torch.device,
    res_not_connected: Optional[Tensor] = None,
) -> CanonicalForm:
    device = resolve_device(device)
    max_n_atoms = canonical_ordering.max_n_canonical_atoms
    models = {key: i for i, key in enumerate(atom_records.modeli.unique())}
    residues = [{} for _ in models]
    chains = [{} for _ in models]
    for row in atom_records.itertuples(index=False):
        m = models[row.modeli]
        residues[m].setdefault((row.chain, row.resi, row.insert), len(residues[m]))
        chains[m].setdefault(row.chaini, len(chains[m]))
    n_models = len(models)
    n_res = max(map(len, residues), default=0)
    shape = (n_models, n_res)
    atom_shape = (*shape, max_n_atoms)
    chain_id = numpy.full(shape, -1, dtype=numpy.int32)
    res_types = numpy.full(shape, -1, dtype=numpy.int32)
    coords = numpy.full((*atom_shape, 3), numpy.nan, dtype=numpy.float32)
    res_labels = numpy.zeros(shape, dtype=int)
    res_ins_codes = numpy.full(shape, "", dtype=object)
    chain_labels = numpy.full(shape, "", dtype=object)
    atom_occupancy = numpy.ones(atom_shape, dtype=numpy.float32)
    atom_b_factor = numpy.zeros(atom_shape, dtype=numpy.float32)
    types = {
        name: i for i, name in enumerate(canonical_ordering.restype_io_equiv_classes)
    }
    for row in atom_records.itertuples(index=False):
        m = models[row.modeli]
        r = residues[m][row.chain, row.resi, row.insert]
        pos = (m, r)
        name = canonical_ordering.resolve_name3(row.resn)
        res_types[pos] = types.get(name, -1)
        chain_id[pos] = chains[m][row.chaini]
        chain_labels[pos] = row.chain
        res_labels[pos] = row.resi
        res_ins_codes[pos] = row.insert
        if res_types[pos] < 0:
            continue
        index = canonical_ordering.restypes_atom_index_mapping[name].get(
            row.atomn.strip()
        )
        if index is not None:
            coords[m, r, index] = (row.x, row.y, row.z)
            atom_occupancy[m, r, index] = row.occupancy
            atom_b_factor[m, r, index] = row.b
    if res_not_connected is not None:
        assert res_not_connected.shape == (n_models, n_res, 2)
    return CanonicalForm(
        chain_id=torch.tensor(chain_id, dtype=torch.int32, device=device),
        res_types=torch.tensor(res_types, dtype=torch.int32, device=device),
        coords=torch.tensor(coords, dtype=torch.float32, device=device),
        res_labels=res_labels,
        residue_insertion_codes=res_ins_codes,
        chain_labels=chain_labels,
        atom_occupancy=atom_occupancy,
        atom_b_factor=atom_b_factor,
        res_not_connected=res_not_connected,
        disulfides=None,
    )


@_validate_args
def _write_pose_stack_pdb(
    pose_stack: PoseStack, fname_out: str, merge_fragments: bool = True, **kwargs
):
    atom_records = _atom_records_from_pose_stack(
        pose_stack, merge_fragments=merge_fragments, **kwargs
    )
    with open(fname_out, "w") as fid:
        fid.write(_to_pdb(atom_records))


@_validate_args
def _atom_records_from_pose_stack(
    pose_stack: PoseStack, merge_fragments: bool = True
) -> NDArray[atom_record_dtype][:]:
    return _atom_records_from_coords(
        pose_stack.packed_block_types,
        pose_stack.chain_id64,
        pose_stack.block_type_ind64,
        pose_stack.coords,
        pose_stack.block_coord_offset,
        pose_stack.pdb_info.residue_labels,
        pose_stack.pdb_info.residue_insertion_codes,
        pose_stack.pdb_info.chain_labels,
        pose_stack.pdb_info.atom_occupancy,
        pose_stack.pdb_info.atom_b_factor,
        split_block_mapping=getattr(pose_stack, "split_block_mapping", None),
        merge_fragments=merge_fragments,
    )


@_validate_args
def _atom_records_from_coords(
    pbt: "PackedBlockTypes",
    chain_ind_for_block: Tensor[torch.int64][:, :],
    block_types64: Tensor[torch.int64][:, :],
    pose_like_coords: Tensor[torch.float32][:, :, 3],
    block_coord_offset: Tensor[torch.int32][:, :],
    residue_labels: Optional[NDArray[int][:, :]],
    residue_insertion_codes: Optional[NDArray[object][:, :]],
    chain_labels: Optional[NDArray[object][:, :]],
    atom_occupancy: NDArray[numpy.float32][:, :],
    atom_b_factor: NDArray[numpy.float32][:, :],
    split_block_mapping=None,
    merge_fragments: bool = True,
) -> NDArray[atom_record_dtype][:]:
    return structured_atom_records(
        pbt.active_block_types,
        pbt.n_atoms.detach().cpu().numpy(),
        pbt.max_n_atoms,
        chain_ind_for_block.detach().cpu().numpy(),
        block_types64.detach().cpu().numpy(),
        pose_like_coords.detach().cpu().numpy(),
        block_coord_offset.detach().cpu().numpy(),
        residue_labels,
        residue_insertion_codes,
        chain_labels,
        atom_occupancy,
        atom_b_factor,
        split_block_mapping=split_block_mapping,
        merge_fragments=merge_fragments,
    )


# ---- Chain deduction & PoseStack deconstruction ----


def _annotate_pbt_w_valid_connection_masks(pbt):
    if not hasattr(pbt, "connection_mask_for_chain_detection"):
        pbt.connection_mask_for_chain_detection = torch.as_tensor(
            connection_masks(pbt.active_block_types, pbt.max_n_conn), device=pbt.device
        )


def _chain_inds_for_pose_stack(pose_stack):
    pbt = pose_stack.packed_block_types
    _annotate_pbt_w_valid_connection_masks(pbt)
    return chain_indices(
        pose_stack.block_type_ind.cpu().numpy(),
        pose_stack.inter_residue_connections.cpu().numpy(),
        pbt.connection_mask_for_chain_detection.cpu().numpy(),
    )


def _annotate_packed_block_types_w_termini_types(
    co: CanonicalOrdering, pbt: PackedBlockTypes
):
    if hasattr(pbt, "is_term_bt"):
        return
    is_term_bt = torch.zeros((pbt.n_types, 2), dtype=torch.bool)
    for i, bt in enumerate(pbt.active_block_types):
        for patch in bt.name.partition(":"):
            if patch in co.down_termini_patches:
                is_term_bt[i, 0] = True
            if patch in co.up_termini_patches:
                is_term_bt[i, 1] = True
    pbt.is_term_bt = is_term_bt.to(pbt.device)


def _declared_connections(co: CanonicalOrdering, pose_stack: PoseStack):
    pbt = pose_stack.packed_block_types
    bt_inds = pose_stack.block_type_ind64.cpu().numpy()
    irc = pose_stack.inter_residue_connections64.cpu().numpy()

    def can_atom(bt, conn):
        return co.restypes_atom_index_mapping[bt.io_equiv_class][
            bt.connections[conn].atom
        ]

    per_type = {
        idx: (
            {
                bt.up_connection_ind,
                bt.down_connection_ind,
                bt.connection_to_cidx.get("dslf", -1),
            },
            tuple(_site_connections(bt)) if bt.metal_sites else (),
            GEOMETRY_NAMES.index(bt.metal_sites[0].geometry) if bt.metal_sites else -1,
        )
        for idx, bt in enumerate(pbt.active_block_types)
    }
    sites, coordination, bonds = [], [], []
    for pose, res in zip(*numpy.nonzero(bt_inds >= 0)):
        pose, res = int(pose), int(res)
        bt = pbt.active_block_types[bt_inds[pose, res]]
        structural, site_names, geom_idx = per_type[int(bt_inds[pose, res])]
        if bt.metal_sites:
            sites.append((pose, res, geom_idx))
            for k, name in enumerate(site_names):
                partner, conn = irc[pose, res, bt.connection_to_cidx[name]]
                if partner >= 0:
                    other = pbt.active_block_types[bt_inds[pose, partner]]
                    coordination.append(
                        (pose, res, k, int(partner), can_atom(other, conn))
                    )
            continue
        if bt.is_ligand_fragment:
            continue
        for conn in range(len(bt.connections)):
            partner, p_conn = irc[pose, res, conn]
            if conn in structural or partner <= res:
                continue
            other = pbt.active_block_types[bt_inds[pose, partner]]
            if other.metal_sites or other.is_ligand_fragment:
                continue
            bonds.append(
                (pose, res, can_atom(bt, conn), int(partner), can_atom(other, p_conn))
            )

    def _rows(values, width):
        if not values:
            return None
        return torch.tensor(values, dtype=torch.int64, device=pose_stack.device).view(
            -1, width
        )

    return _rows(sites, 3), _rows(coordination, 5), _rows(bonds, 5)


def _determine_res_not_connected_from_pose_stack(
    co, pose_stack, chain_id, is_real_block, real_bt_inds64
):
    pbt = pose_stack.packed_block_types
    _annotate_packed_block_types_w_termini_types(co, pbt)
    n_poses, max_n_res = pose_stack.n_poses, pose_stack.max_n_blocks
    device = pbt.device
    shape = (n_poses, max_n_res)
    is_first = torch.zeros(shape, dtype=torch.bool, device=device)
    is_last = torch.zeros(shape, dtype=torch.bool, device=device)
    step = chain_id[:, :-1] != chain_id[:, 1:]
    is_first[:, 1:], is_first[:, 0] = step, chain_id[:, 0] != -1
    is_last[:, :-1], is_last[:, -1] = step, chain_id[:, -1] != -1
    res_arange = torch.arange(max_n_res, dtype=torch.int32, device=device).expand(
        n_poses, -1
    )
    res_not_connected = torch.zeros(
        (n_poses, max_n_res, 2), dtype=torch.bool, device=device
    )
    for axis, (conn_table, is_edge, neighbor_ind) in enumerate(
        (
            (pbt.down_conn_inds, is_first, res_arange - 1),
            (pbt.up_conn_inds, is_last, res_arange + 1),
        )
    ):
        conn = torch.zeros(shape, dtype=torch.int64, device=device)
        conn[is_real_block] = conn_table[real_bt_inds64].to(torch.int64)
        has_conn = torch.zeros(shape, dtype=torch.bool, device=device)
        has_conn[is_real_block] = conn[is_real_block] != -1
        disconnected = torch.zeros(shape, dtype=torch.bool, device=device)
        nz_p, nz_r = torch.nonzero(has_conn, as_tuple=True)
        disconnected[nz_p, nz_r] = (
            pose_stack.inter_residue_connections[nz_p, nz_r, conn[has_conn], 0]
            != neighbor_ind[nz_p, nz_r]
        )
        res_not_connected[:, :, axis] = (~is_edge & disconnected) | (is_edge & has_conn)
    return res_not_connected


def _canonical_form_from_pose_stack(
    canonical_ordering: CanonicalOrdering, pose_stack: PoseStack, chain_id=None
):
    from tmol.io.details._canonical_details import (
        _annotate_packed_block_types_w_canonical_res_order,
    )

    pbt, co = pose_stack.packed_block_types, canonical_ordering
    _annotate_packed_block_types_w_canonical_res_order(co, pbt)
    can_ann = pbt.canonical_ordering_annotation
    device = pose_stack.device
    n_poses, max_n_res = pose_stack.n_poses, pose_stack.max_n_blocks
    max_can = co.max_n_canonical_atoms

    cf_res_types = torch.full(
        (n_poses, max_n_res), -1, dtype=torch.int64, device=device
    )
    is_real_block = pose_stack.block_type_ind != -1
    real_bt64 = pose_stack.block_type_ind[is_real_block].to(torch.int64)
    cf_res_types[is_real_block] = can_ann.bt_ind_to_canonical_io_equiv_class_ind[
        real_bt64
    ]

    block_atom_is_real = torch.zeros(
        (n_poses, max_n_res, pbt.max_n_atoms), dtype=torch.bool, device=device
    )
    block_atom_is_real[is_real_block] = pbt.atom_is_real[real_bt64]
    nz_p, nz_r, _ = torch.nonzero(block_atom_is_real, as_tuple=True)
    can_inds_bt = can_ann.bt_canonical_atom_ind_map[real_bt64]
    real_can_inds = can_inds_bt[can_inds_bt != -1]

    expanded_coords, _ = pose_stack.expand_coords()
    real_atoms = pose_stack.real_atoms.cpu().numpy()
    nz_p_np, nz_r_np, can_np = (
        nz_p.cpu().numpy(),
        nz_r.cpu().numpy(),
        real_can_inds.cpu().numpy(),
    )
    expanded_b = numpy.full(
        (n_poses, max_n_res, max_can), DEFAULT_ATOM_B_FACTOR, dtype=numpy.float32
    )
    expanded_b[nz_p_np, nz_r_np, can_np] = pose_stack.pdb_info.atom_b_factor[real_atoms]
    expanded_occ = numpy.full(
        (n_poses, max_n_res, max_can), DEFAULT_ATOM_OCCUPANCY, dtype=numpy.float32
    )
    expanded_occ[nz_p_np, nz_r_np, can_np] = pose_stack.pdb_info.atom_occupancy[
        real_atoms
    ]

    cf_coords = torch.full(
        (n_poses, max_n_res, max_can, 3), torch.nan, dtype=torch.float32, device=device
    )
    cf_coords[nz_p, nz_r, real_can_inds] = expanded_coords[block_atom_is_real]

    dslf_conn = torch.full((n_poses, max_n_res), -1, dtype=torch.int64, device=device)
    dslf_conn[is_real_block] = pbt.canonical_dslf_conn_ind[real_bt64]
    has_dslf = dslf_conn != -1
    dp, dr = torch.nonzero(has_dslf, as_tuple=True)
    dpartner = pose_stack.inter_residue_connections[dp, dr, dslf_conn[has_dslf], 0]
    drows = torch.stack((dp, dr, dpartner.to(torch.int64)), dim=1)
    disulfides = drows[drows[:, 1] < drows[:, 2]]

    up_conn = torch.full((n_poses, max_n_res), -1, dtype=torch.int64, device=device)
    up_conn[is_real_block] = pbt.up_conn_inds[real_bt64].to(torch.int64)
    has_up = up_conn != -1
    up_p, up_r = torch.nonzero(has_up, as_tuple=True)
    up_partner = pose_stack.inter_residue_connections[
        up_p, up_r, up_conn[has_up], 0
    ].to(torch.int64)
    is_closure = (up_partner != -1) & (up_partner != up_r + 1)
    cyclic_bonds = torch.stack(
        (up_p[is_closure], up_r[is_closure], up_partner[is_closure]), dim=1
    )

    if chain_id is None:
        chain_id = torch.tensor(
            _chain_inds_for_pose_stack(pose_stack), dtype=torch.int32, device=device
        )
    else:
        assert chain_id.shape == (n_poses, max_n_res)

    res_not_connected = _determine_res_not_connected_from_pose_stack(
        co, pose_stack, chain_id, is_real_block, real_bt64
    )
    metal_sites, metal_coordination, covalent_bonds = _declared_connections(
        co, pose_stack
    )
    return CanonicalForm(
        chain_id=chain_id,
        res_types=cf_res_types.to(torch.int32),
        coords=cf_coords,
        res_labels=pose_stack.pdb_info.residue_labels,
        residue_insertion_codes=pose_stack.pdb_info.residue_insertion_codes,
        chain_labels=pose_stack.pdb_info.chain_labels,
        atom_occupancy=expanded_occ,
        atom_b_factor=expanded_b,
        res_not_connected=res_not_connected,
        disulfides=disulfides,
        cyclic_bonds=cyclic_bonds,
        covalent_bonds=covalent_bonds,
        metal_sites=metal_sites,
        metal_coordination=metal_coordination,
        metal_origins=pose_stack.pdb_info.metal_origins,
        residue_annotations=pose_stack.pdb_info.residue_annotations,
    )
