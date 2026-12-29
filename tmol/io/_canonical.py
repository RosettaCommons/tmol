"""Torch canonical form, ordering, PDB record I/O, chain deduction, and deconstruction."""

from collections.abc import Sequence
from os import path
from typing import List, Mapping, Optional, Union

import attr
import numpy
import pandas
import toolz.functoolz
import torch

from tmol.chemical import ResidueTypeSet
from tmol.database import ParameterDatabase
from tmol_core.chemical import GEOMETRY_NAMES
from tmol.pose._packed_block_types import PackedBlockTypes
from tmol_core.io.pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY
from tmol_core.pose.pose_stack import PoseStack
from tmol.types._array import NDArray
from tmol.types._functional import _validate_args
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol.utility._device import _numpy_from_tensors
from tmol_core.io.canonical import declared_metal_connections
from tmol_core.io.canonical_ordering import (  # noqa: F401
    CanonicalOrdering as CoreCanonicalOrdering,
    HisSpecialCaseIndices,
    only_coordinates_a_metal as _only_coordinates_a_metal,
)
from tmol_core.io.chain_deduction import (
    chain_indices_for_pose as _chain_inds_for_pose_stack,
)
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
    res_labels: Optional[NDArray[int][:, :]] = None
    residue_insertion_codes: Optional[NDArray[object][:, :]] = None
    chain_labels: Optional[NDArray[object][:, :]] = None
    atom_occupancy: Optional[NDArray[numpy.float32][:, :, :]] = None
    atom_b_factor: Optional[NDArray[numpy.float32][:, :, :]] = None
    disulfides: Optional[Tensor[torch.int64][:, 3]] = None
    res_not_connected: Optional[Tensor[torch.bool][:, :, 2]] = None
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
    """Map residue and atom names to canonical indices for structure I/O."""

    _tmol_host_only = True

    def create_src_2_tmol_mappings(
        self,
        src_aa_name3s: Sequence[str],
        src_atom_names_for_name3s: Mapping[str, Sequence[str]],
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


@toolz.functoolz.memoize
def _memoized_packed_block_types(device: torch.device) -> PackedBlockTypes:
    rts = ResidueTypeSet.get_default()
    active = [rt for rt in rts.residue_types if not _only_coordinates_a_metal(rt)]
    return PackedBlockTypes.from_restype_list(rts.chem_db, rts, active, device=device)


@_validate_args
def _default_packed_block_types(device: torch.device) -> PackedBlockTypes:
    return _memoized_packed_block_types(resolve_device(device))


_PDB_FIELD_SLICES = (
    ("record_name", slice(0, 6), None),
    ("atomi", slice(6, 11), int),
    ("atomn", slice(12, 16), str.strip),
    ("location", slice(16, 17), str.strip),
    ("resn", slice(17, 20), str.strip),
    ("chain", slice(21, 22), str.strip),
    ("resi", slice(22, 26), int),
    ("insert", slice(26, 27), str.strip),
    ("x", slice(30, 38), float),
    ("y", slice(38, 46), float),
    ("z", slice(46, 54), float),
    ("occupancy", slice(54, 60), float),
    ("b", slice(60, 66), float),
)


def _parse_pdb(pdb_lines) -> pandas.DataFrame:
    if isinstance(pdb_lines, str):
        if path.exists(pdb_lines):
            with open(pdb_lines) as fid:
                pdb_lines = fid.readlines()
        else:
            pdb_lines = pdb_lines.split("\n")
    model_name = ""
    atom_lines, chain_breaks, model_breaks, model_names = [], [], [], []
    for line in pdb_lines:
        if line.startswith("MODEL"):
            if model_breaks:
                model_breaks[-1] = chain_breaks[-1] = True
            model_name = line[6:].strip()
        elif line.startswith("TER") and chain_breaks:
            chain_breaks[-1] = True
        elif line.startswith("ATOM  "):
            atom_lines.append(line)
            chain_breaks.append(False)
            model_breaks.append(False)
            model_names.append(model_name)
    entries = numpy.empty(len(atom_lines), dtype=atom_record_dtype)
    if atom_lines:
        for field, sl, conv in _PDB_FIELD_SLICES:
            entries[field] = [
                s[sl] if conv is None else conv(s[sl]) for s in atom_lines
            ]
    c_brk = numpy.array(chain_breaks, dtype=bool)
    c_brk[:-1][entries["chain"][:-1] != entries["chain"][1:]] = True
    m_brk = numpy.array(model_breaks, dtype=bool)
    entries["model"] = model_names
    entries["modeli"] = numpy.cumsum(numpy.r_[False, m_brk[:-1]]) if len(m_brk) else 0
    entries["chaini"] = numpy.cumsum(numpy.r_[False, c_brk[:-1]]) if len(c_brk) else 0
    return pandas.DataFrame(entries)


def _to_pdb(atom_records):
    if not isinstance(atom_records, pandas.DataFrame):
        atom_records = pandas.DataFrame(atom_records)
    out = []
    for model_name, records in atom_records.groupby("model"):
        out.append(f"MODEL {model_name}\n")
        for r in records.itertuples(index=False):
            chain = str(r.chain)
            if len(chain) > 1:
                raise ValueError(
                    f"PDB format supports single-character chain IDs only, got {chain!r}"
                )
            out.append(
                f"ATOM  {r.atomi:5d} {_format_atomn(r.atomn):^4}{r.location:^1}"
                f"{r.resn:3s} {chain:1}{r.resi:4d}{r.insert:1s}   "
                f"{r.x:8.3f}{r.y:8.3f}{r.z:8.3f}{r.occupancy:6.2f}{r.b:6.2f}\n"
            )
        out.append("TER\nENDMDL\n")
    return "".join(out)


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
    from tmol_core.io.alternates import _records_with_one_alternate

    records = _records_with_one_alternate(_parse_pdb(pdb_lines_or_fname))
    if residue_start is not None or residue_end is not None:
        records = _select_atom_records_res_subset(records, residue_start, residue_end)
    return _canonical_form_from_atom_records(
        canonical_ordering, records, device, res_not_connected
    )


def _select_atom_records_res_subset(
    atom_records: pandas.DataFrame,
    residue_start: Optional[int],
    residue_end: Optional[int],
):
    keys = list(
        zip(atom_records["modeli"], atom_records["chaini"], atom_records["resi"])
    )
    starts = [i for i, k in enumerate(keys) if i == 0 or k != keys[i - 1]]
    starts.append(len(keys))
    begin = starts[0 if residue_start is None else residue_start]
    end = starts[-1 if residue_end is None else residue_end]
    return atom_records.iloc[begin:end]


def _canonical_form_from_atom_records(
    canonical_ordering: CanonicalOrdering,
    atom_records: pandas.DataFrame,
    device: torch.device,
    res_not_connected: Optional[Tensor] = None,
) -> CanonicalForm:
    device = resolve_device(device)
    models = {key: i for i, key in enumerate(atom_records.modeli.unique())}
    residues, chains = [{} for _ in models], [{} for _ in models]
    rows = list(atom_records.itertuples(index=False))
    for row in rows:
        m = models[row.modeli]
        residues[m].setdefault((row.chain, row.resi, row.insert), len(residues[m]))
        chains[m].setdefault(row.chaini, len(chains[m]))
    shape = (len(models), max(map(len, residues), default=0))
    atom_shape = (*shape, canonical_ordering.max_n_canonical_atoms)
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
    atom_maps = canonical_ordering.restypes_atom_index_mapping
    for row in rows:
        m = models[row.modeli]
        r = residues[m][row.chain, row.resi, row.insert]
        name = canonical_ordering.resolve_name3(row.resn)
        rt = types.get(name, -1)
        res_types[m, r], chain_id[m, r] = rt, chains[m][row.chaini]
        chain_labels[m, r], res_labels[m, r], res_ins_codes[m, r] = (
            row.chain,
            row.resi,
            row.insert,
        )
        if rt >= 0 and (idx := atom_maps[name].get(row.atomn.strip())) is not None:
            coords[m, r, idx] = (row.x, row.y, row.z)
            atom_occupancy[m, r, idx], atom_b_factor[m, r, idx] = row.occupancy, row.b
    assert res_not_connected is None or res_not_connected.shape == (*shape, 2)
    chain_id_t = torch.tensor(chain_id, dtype=torch.int32, device=device)
    del chain_id
    res_types_t = torch.tensor(res_types, dtype=torch.int32, device=device)
    del res_types
    coords_t = torch.tensor(coords, dtype=torch.float32, device=device)
    del coords
    return CanonicalForm(
        chain_id=chain_id_t,
        res_types=res_types_t,
        coords=coords_t,
        res_labels=res_labels,
        residue_insertion_codes=res_ins_codes,
        chain_labels=chain_labels,
        atom_occupancy=atom_occupancy,
        atom_b_factor=atom_b_factor,
        res_not_connected=res_not_connected,
    )


@_validate_args
def _write_pose_stack_pdb(
    pose_stack: PoseStack, fname_out: str, merge_fragments: bool = True, **kwargs
):
    with open(fname_out, "w") as fid:
        fid.write(
            _to_pdb(
                _atom_records_from_pose_stack(
                    pose_stack, merge_fragments=merge_fragments, **kwargs
                )
            )
        )


@_validate_args
def _atom_records_from_pose_stack(
    pose_stack: PoseStack, merge_fragments: bool = True
) -> numpy.ndarray:
    pbt, info = pose_stack.packed_block_types, pose_stack.pdb_info
    n_atoms, chain_id64, block_type_ind64, coords, offsets = _numpy_from_tensors(
        pbt.n_atoms,
        pose_stack.chain_id64,
        pose_stack.block_type_ind64,
        pose_stack.coords,
        pose_stack.block_coord_offset,
    )
    return structured_atom_records(
        pbt.active_block_types,
        n_atoms,
        pbt.max_n_atoms,
        chain_id64,
        block_type_ind64,
        coords,
        offsets,
        info.residue_labels,
        info.residue_insertion_codes,
        info.chain_labels,
        info.atom_occupancy,
        info.atom_b_factor,
        split_block_mapping=getattr(pose_stack, "split_block_mapping", None),
        merge_fragments=merge_fragments,
    )


def _declared_connections(co: CanonicalOrdering, pose_stack: PoseStack):
    block_types = pose_stack.packed_block_types.active_block_types
    bt_inds, irc = _numpy_from_tensors(
        pose_stack.block_type_ind64, pose_stack.inter_residue_connections64
    )

    def atom_slot(bt, conn):
        return co.restypes_atom_index_mapping[bt.io_equiv_class][
            bt.connections[conn].atom
        ]

    sites, coordination, bonds = [], [], []
    for pose, res in zip(*numpy.nonzero(bt_inds >= 0)):
        pose, res = int(pose), int(res)
        bt = block_types[bt_inds[pose, res]]
        if bt.metal_sites:
            sites.append((pose, res, GEOMETRY_NAMES.index(bt.metal_sites[0].geometry)))
            coordination.extend(
                declared_metal_connections(co, block_types, bt_inds, irc, pose, res)
            )
        elif not bt.is_ligand_fragment:
            structural = (
                bt.up_connection_ind,
                bt.down_connection_ind,
                bt.connection_to_cidx.get("dslf", -1),
            )
            for conn in range(len(bt.connections)):
                partner, p_conn = irc[pose, res, conn]
                if partner <= res or conn in structural:
                    continue
                other = block_types[bt_inds[pose, partner]]
                if other.metal_sites or other.is_ligand_fragment:
                    continue
                endpoints = atom_slot(bt, conn), atom_slot(other, p_conn)
                bonds.append((pose, res, endpoints[0], int(partner), endpoints[1]))

    return tuple(
        (
            torch.tensor(rows, dtype=torch.int64, device=pose_stack.device)
            if rows
            else None
        )
        for rows in (sites, coordination, bonds)
    )


def _conn_partners(pose_stack, types, conn_table):
    conn = conn_table[types]
    p, r = torch.nonzero((types != -1) & (conn != -1), as_tuple=True)
    return p, r, pose_stack.inter_residue_connections[p, r, conn[p, r].long(), 0].long()


def _canonical_form_from_pose_stack(
    canonical_ordering: CanonicalOrdering, pose_stack: PoseStack, chain_id=None
):
    from tmol.io.details._canonical_details import (
        _annotate_packed_block_types_w_canonical_res_order,
    )

    pbt, co = pose_stack.packed_block_types, canonical_ordering
    _annotate_packed_block_types_w_canonical_res_order(co, pbt)
    can_ann, device = pbt.canonical_ordering_annotation, pose_stack.device
    n_poses, max_n_res = pose_stack.n_poses, pose_stack.max_n_blocks
    shape = (n_poses, max_n_res, co.max_n_canonical_atoms)

    types = pose_stack.block_type_ind.long()
    real = types != -1
    cf_res_types = torch.where(
        real, can_ann.bt_ind_to_canonical_io_equiv_class_ind[types], -1
    )
    p, r, a = torch.nonzero(real[..., None] & pbt.atom_is_real[types], as_tuple=True)
    idx = (p, r, can_ann.bt_canonical_atom_ind_map[types[p, r], a])
    cf_coords = torch.full((*shape, 3), torch.nan, dtype=torch.float32, device=device)
    cf_coords[idx] = pose_stack.coords[p, pose_stack.block_coord_offset[p, r] + a]
    real_atoms, *host_idx = _numpy_from_tensors(pose_stack.real_atoms, *idx)

    def expand(values, fill):
        out = numpy.full(shape, fill, dtype=numpy.float32)
        out[tuple(host_idx)] = values[real_atoms]
        return out

    drows = torch.stack(
        _conn_partners(pose_stack, types, pbt.canonical_dslf_conn_ind), dim=1
    )
    disulfides = drows[drows[:, 1] < drows[:, 2]]
    up_p, up_r, up_partner = _conn_partners(pose_stack, types, pbt.up_conn_inds)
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

    step = chain_id[:, :-1] != chain_id[:, 1:]
    is_first = torch.cat((chain_id[:, :1] != -1, step), dim=1)
    is_last = torch.cat((step, chain_id[:, -1:] != -1), dim=1)
    res_not_connected = torch.zeros(
        (n_poses, max_n_res, 2), dtype=torch.bool, device=device
    )
    dn_p, dn_r, dn_partner = _conn_partners(pose_stack, types, pbt.down_conn_inds)
    res_not_connected[dn_p, dn_r, 0] = is_first[dn_p, dn_r] | (dn_partner != dn_r - 1)
    res_not_connected[up_p, up_r, 1] = is_last[up_p, up_r] | (up_partner != up_r + 1)

    metal_sites, metal_coordination, covalent_bonds = _declared_connections(
        co, pose_stack
    )
    info = pose_stack.pdb_info
    return CanonicalForm(
        chain_id=chain_id,
        res_types=cf_res_types.to(torch.int32),
        coords=cf_coords,
        res_labels=info.residue_labels,
        residue_insertion_codes=info.residue_insertion_codes,
        chain_labels=info.chain_labels,
        atom_occupancy=expand(info.atom_occupancy, DEFAULT_ATOM_OCCUPANCY),
        atom_b_factor=expand(info.atom_b_factor, DEFAULT_ATOM_B_FACTOR),
        res_not_connected=res_not_connected,
        disulfides=disulfides,
        cyclic_bonds=cyclic_bonds,
        covalent_bonds=covalent_bonds,
        metal_sites=metal_sites,
        metal_coordination=metal_coordination,
        metal_origins=info.metal_origins,
        residue_annotations=info.residue_annotations,
    )
