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
    """Map residue and atom names to indices for structure input and output.

    ``restype_io_equiv_classes`` lists the residue names in index order.
    Each entry groups variants, such as internal and terminal forms, that
    share a name. ``restypes_ordered_atom_names[name]`` lists the atom slots
    across those variants. ``restypes_atom_index_mapping[name]`` also accepts
    atom name aliases. Use the same ordering for input coordinates and the
    context that builds the pose.
    """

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


# ---- Legacy PDB parsing & writing ----

_atom_record_format = (
    "ATOM  {atomi:5d} {atomn:^4}{location:^1}{resn:3s} {chain:1}{resi:4d}{insert:1s}   "
    "{x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{b:6.2f}\n"
)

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
                _atom_record_format.format(
                    atomi=r.atomi,
                    atomn=_format_atomn(r.atomn),
                    location=r.location,
                    resn=r.resn,
                    chain=chain,
                    resi=r.resi,
                    insert=r.insert,
                    x=r.x,
                    y=r.y,
                    z=r.z,
                    occupancy=r.occupancy,
                    b=r.b,
                )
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
    end = starts[len(starts) - 1 if residue_end is None else residue_end]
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
    if res_not_connected is not None:
        assert res_not_connected.shape == (*shape, 2)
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
    return structured_atom_records(
        pbt.active_block_types,
        pbt.n_atoms.detach().cpu().numpy(),
        pbt.max_n_atoms,
        pose_stack.chain_id64.detach().cpu().numpy(),
        pose_stack.block_type_ind64.detach().cpu().numpy(),
        pose_stack.coords.detach().cpu().numpy(),
        pose_stack.block_coord_offset.detach().cpu().numpy(),
        info.residue_labels,
        info.residue_insertion_codes,
        info.chain_labels,
        info.atom_occupancy,
        info.atom_b_factor,
        split_block_mapping=getattr(pose_stack, "split_block_mapping", None),
        merge_fragments=merge_fragments,
    )


# ---- Chain deduction & PoseStack deconstruction ----


def _declared_connections(co: CanonicalOrdering, pose_stack: PoseStack):
    pbt = pose_stack.packed_block_types
    bt_inds = pose_stack.block_type_ind64.cpu().numpy()
    irc = pose_stack.inter_residue_connections64.cpu().numpy()
    block_types = pbt.active_block_types
    structural = [
        {
            bt.up_connection_ind,
            bt.down_connection_ind,
            bt.connection_to_cidx.get("dslf", -1),
        }
        for bt in block_types
    ]
    sites, coordination, bonds = [], [], []
    for pose, res in zip(*numpy.nonzero(bt_inds >= 0)):
        pose, res = int(pose), int(res)
        type_index = bt_inds[pose, res]
        bt = block_types[type_index]
        if bt.metal_sites:
            sites.append((pose, res, GEOMETRY_NAMES.index(bt.metal_sites[0].geometry)))
            coordination.extend(
                declared_metal_connections(co, block_types, bt_inds, irc, pose, res)
            )
        elif not bt.is_ligand_fragment:
            for conn in range(len(bt.connections)):
                partner, p_conn = irc[pose, res, conn]
                if conn in structural[type_index] or partner <= res:
                    continue
                other = block_types[bt_inds[pose, partner]]
                if other.metal_sites or other.is_ligand_fragment:
                    continue
                bonds.append(
                    (
                        pose,
                        res,
                        co.restypes_atom_index_mapping[bt.io_equiv_class][
                            bt.connections[conn].atom
                        ],
                        int(partner),
                        co.restypes_atom_index_mapping[other.io_equiv_class][
                            other.connections[p_conn].atom
                        ],
                    )
                )

    def _rows(values, width):
        return (
            torch.tensor(values, dtype=torch.int64, device=pose_stack.device).view(
                -1, width
            )
            if values
            else None
        )

    return _rows(sites, 3), _rows(coordination, 5), _rows(bonds, 5)


def _conn_partners(pose_stack, is_real_block, real_bt64, conn_table):
    shape = pose_stack.block_type_ind.shape
    conn = torch.full(shape, -1, dtype=torch.int64, device=pose_stack.device)
    conn[is_real_block] = conn_table[real_bt64].to(torch.int64)
    has_conn = conn != -1
    p, r = torch.nonzero(has_conn, as_tuple=True)
    partner = pose_stack.inter_residue_connections[p, r, conn[has_conn], 0].to(
        torch.int64
    )
    return has_conn, p, r, partner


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
    idx_np = (nz_p.cpu().numpy(), nz_r.cpu().numpy(), real_can_inds.cpu().numpy())
    expanded_b = numpy.full(
        (n_poses, max_n_res, max_can), DEFAULT_ATOM_B_FACTOR, dtype=numpy.float32
    )
    expanded_b[idx_np] = pose_stack.pdb_info.atom_b_factor[real_atoms]
    expanded_occ = numpy.full(
        (n_poses, max_n_res, max_can), DEFAULT_ATOM_OCCUPANCY, dtype=numpy.float32
    )
    expanded_occ[idx_np] = pose_stack.pdb_info.atom_occupancy[real_atoms]

    cf_coords = torch.full(
        (n_poses, max_n_res, max_can, 3), torch.nan, dtype=torch.float32, device=device
    )
    cf_coords[nz_p, nz_r, real_can_inds] = expanded_coords[block_atom_is_real]

    _, dp, dr, dpartner = _conn_partners(
        pose_stack, is_real_block, real_bt64, pbt.canonical_dslf_conn_ind
    )
    drows = torch.stack((dp, dr, dpartner), dim=1)
    disulfides = drows[drows[:, 1] < drows[:, 2]]

    has_up, up_p, up_r, up_partner = _conn_partners(
        pose_stack, is_real_block, real_bt64, pbt.up_conn_inds
    )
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
    is_first = torch.zeros((n_poses, max_n_res), dtype=torch.bool, device=device)
    is_last = torch.zeros((n_poses, max_n_res), dtype=torch.bool, device=device)
    is_first[:, 1:], is_first[:, 0] = step, chain_id[:, 0] != -1
    is_last[:, :-1], is_last[:, -1] = step, chain_id[:, -1] != -1
    res_not_connected = torch.zeros(
        (n_poses, max_n_res, 2), dtype=torch.bool, device=device
    )
    has_down, dn_p, dn_r, dn_partner = _conn_partners(
        pose_stack, is_real_block, real_bt64, pbt.down_conn_inds
    )
    for axis, (has_c, cp, cr, partner, is_edge, delta) in enumerate(
        (
            (has_down, dn_p, dn_r, dn_partner, is_first, -1),
            (has_up, up_p, up_r, up_partner, is_last, 1),
        )
    ):
        disc = torch.zeros((n_poses, max_n_res), dtype=torch.bool, device=device)
        disc[cp, cr] = partner != cr + delta
        res_not_connected[:, :, axis] = (~is_edge & disc) | (is_edge & has_c)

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
