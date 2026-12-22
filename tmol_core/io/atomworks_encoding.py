"""AtomWorks encoding metadata shared by framework input/output adapters."""

import numpy

# Protein token/slot data from AtomWorks 3.0.4 UNIFIED_ATOM37_ENCODING:
# atomworks/ml/encoding_definitions.py (BSD-3-Clause).
# Kept as data because importing AtomWorks' ML encoding module registers optional
# Torch annotators. The compatibility test compares every token and slot.
# BSD 3-Clause License
#
# Copyright (c) 2025, Institute for Protein Design, University of Washington
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its
#   contributors may be used to endorse or promote products derived from
#   this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

_PROTEIN_SLOTS = {
    "<M>": "",
    "ALA": "0:N 1:CA 2:C 3:CB 4:O 36:OXT",
    "ARG": "0:N 1:CA 2:C 3:CB 4:O 5:CG 11:CD 23:NE 29:NH1 30:NH2 32:CZ 36:OXT",
    "ASN": "0:N 1:CA 2:C 3:CB 4:O 5:CG 15:ND2 16:OD1 36:OXT",
    "ASP": "0:N 1:CA 2:C 3:CB 4:O 5:CG 16:OD1 17:OD2 36:OXT",
    "CYS": "0:N 1:CA 2:C 3:CB 4:O 10:SG 36:OXT",
    "GLN": "0:N 1:CA 2:C 3:CB 4:O 5:CG 11:CD 25:NE2 26:OE1 36:OXT",
    "GLU": "0:N 1:CA 2:C 3:CB 4:O 5:CG 11:CD 26:OE1 27:OE2 36:OXT",
    "GLY": "0:N 1:CA 2:C 4:O 36:OXT",
    "HIS": "0:N 1:CA 2:C 3:CB 4:O 5:CG 13:CD2 14:ND1 20:CE1 25:NE2 36:OXT",
    "ILE": "0:N 1:CA 2:C 3:CB 4:O 6:CG1 7:CG2 12:CD1 36:OXT",
    "LEU": "0:N 1:CA 2:C 3:CB 4:O 5:CG 12:CD1 13:CD2 36:OXT",
    "LYS": "0:N 1:CA 2:C 3:CB 4:O 5:CG 11:CD 19:CE 35:NZ 36:OXT",
    "MET": "0:N 1:CA 2:C 3:CB 4:O 5:CG 18:SD 19:CE 36:OXT",
    "PHE": "0:N 1:CA 2:C 3:CB 4:O 5:CG 12:CD1 13:CD2 20:CE1 21:CE2 32:CZ 36:OXT",
    "PRO": "0:N 1:CA 2:C 3:CB 4:O 5:CG 11:CD 36:OXT",
    "SER": "0:N 1:CA 2:C 3:CB 4:O 8:OG 36:OXT",
    "THR": "0:N 1:CA 2:C 3:CB 4:O 7:CG2 9:OG1 36:OXT",
    "TRP": "0:N 1:CA 2:C 3:CB 4:O 5:CG 12:CD1 13:CD2 21:CE2 22:CE3 24:NE1 28:CH2 33:CZ2 34:CZ3 36:OXT",
    "TYR": "0:N 1:CA 2:C 3:CB 4:O 5:CG 12:CD1 13:CD2 20:CE1 21:CE2 31:OH 32:CZ 36:OXT",
    "VAL": "0:N 1:CA 2:C 3:CB 4:O 6:CG1 7:CG2 36:OXT",
    "UNK": "",
}
ATOMWORKS_NAME3S = list(_PROTEIN_SLOTS)
ATOMWORKS_ATOM37_NAMES = {name: [""] * 37 for name in ATOMWORKS_NAME3S}
for _name, _slots in _PROTEIN_SLOTS.items():
    for _entry in _slots.split():
        _slot, _atom = _entry.split(":")
        ATOMWORKS_ATOM37_NAMES[_name][int(_slot)] = _atom
_ATOMWORKS_MIN_PROTEIN_IDX = ATOMWORKS_NAME3S.index("ALA")
_ATOMWORKS_MAX_PROTEIN_IDX = ATOMWORKS_NAME3S.index("VAL")


def atomworks_restype_map(canonical_ordering):
    classes = canonical_ordering.restype_io_equiv_classes
    return numpy.asarray(
        [classes.index(n) if n in classes else -1 for n in ATOMWORKS_NAME3S],
        dtype=numpy.int64,
    )


def canonical_to_atomworks_mappings(co):
    """Canonical residue/atom identity to AtomWorks tokens and slots."""
    shape = (len(co.restype_io_equiv_classes), co.max_n_canonical_atoms)
    restype = numpy.zeros(shape[0], dtype=numpy.int64)
    atom = numpy.full(shape, -1, dtype=numpy.int64)
    real = numpy.zeros(shape, dtype=numpy.bool_)
    for aw_index, name3 in enumerate(ATOMWORKS_NAME3S):
        if name3 not in co.restype_io_equiv_classes:
            continue
        index = co.restype_io_equiv_classes.index(name3)
        restype[index] = aw_index
        mapping = co.restypes_atom_index_mapping[name3]
        for slot, name in enumerate(ATOMWORKS_ATOM37_NAMES[name3]):
            if name and name in mapping:
                atom[index, mapping[name]] = slot
                real[index, mapping[name]] = True
    return restype, atom, real


def atomworks_parameter_database(base):
    """Preserve every encoded protein variant and canonical terminal patch.

    The returned subset keeps the caller's parameter context and database class;
    residue selection follows shared IO classes rather than a handpicked list.
    """
    covered_equiv_classes = {n for n in ATOMWORKS_NAME3S if n not in ("<M>", "UNK")}
    chemdb = base.chemical
    # The encoding names residues by IO equivalence class, so ask the database
    # which unpatched types fall into each rather than listing them here; a
    # list would silently omit a form the rest of the pipeline can produce.
    desired_rt_names = sorted(
        rt.name
        for rt in chemdb.residues
        if rt.name == rt.base_name and rt.io_equiv_class in covered_equiv_classes
    )
    desired_variants_display_names = ["nterm", "cterm"]

    return base.create_stable_subset(desired_rt_names, desired_variants_display_names)


def plan_atomworks_export(
    pbt,
    block_type_ind,
    block_coord_offset,
    inter_residue_connections,
    n_atoms_per_type,
):
    """Plan direct PoseStack -> AtomWorks atom37 scatter indices on the host.

    Returns ``(tokens, chains, pose_ind, source_atom, block_ind, target_slot)``.
    Raises ``ValueError`` if any real block is not a standard protein amino acid.
    """
    from tmol_core.io.canonical import _create_bt_to_canonical_atom_mapping
    from tmol_core.io.canonical_ordering import CanonicalOrdering
    from tmol_core.io.chain_deduction import chain_indices, connection_masks
    from tmol_core.runtime import to_numpy

    co = CanonicalOrdering.from_chemdb(pbt.chem_db)
    classes, atoms = _create_bt_to_canonical_atom_mapping(co, pbt)
    restypes, slots, valid = canonical_to_atomworks_mappings(co)
    types = to_numpy(block_type_ind)
    safe = numpy.maximum(types, 0)
    tokens = numpy.where(types >= 0, restypes[classes[safe]], 0)
    if numpy.any((types >= 0) & (tokens == 0)):
        raise ValueError(
            "AtomWorks protein encoding cannot represent nonprotein residues"
        )
    local = numpy.arange(pbt.max_n_atoms)
    present = (types[..., None] >= 0) & (local < to_numpy(n_atoms_per_type)[safe, None])
    p, b, a = numpy.nonzero(present)
    canonical = atoms[types[p, b], a]
    selected = valid[classes[types[p, b]], canonical]
    p, b, a, canonical = (x[selected] for x in (p, b, a, canonical))
    target = slots[classes[types[p, b]], canonical]
    source = to_numpy(block_coord_offset)[p, b] + a
    chains = chain_indices(
        types,
        to_numpy(inter_residue_connections),
        connection_masks(pbt.active_block_types, pbt.max_n_conn),
    )
    return tokens, chains, p, source, b, target


def atomworks_from_pose_stack(pose_stack) -> tuple:
    """Convert a Torch or JAX PoseStack back to AtomWorks UNIFIED_ATOM37 tensors.

    Unused slots and atoms marked missing by a NaN x coordinate export as zeros.
    """
    from tmol_core.runtime import backend_for_pose

    be = backend_for_pose(pose_stack)
    pbt = pose_stack.packed_block_types
    device = be.device_of(pose_stack.coords)
    tokens, chains, p, source, b, target = plan_atomworks_export(
        pbt,
        be.to_numpy(pose_stack.block_type_ind),
        be.to_numpy(pose_stack.block_coord_offset),
        be.to_numpy(pose_stack.inter_residue_connections),
        be.to_numpy(pbt.n_atoms),
    )
    idx_dtype = be.idx_dtype
    f32 = be.dtype("float32")
    p_d = be.from_numpy(p, device=device, dtype=idx_dtype)
    b_d = be.from_numpy(b, device=device, dtype=idx_dtype)
    src_d = be.from_numpy(source, device=device, dtype=idx_dtype)
    tgt_d = be.from_numpy(target, device=device, dtype=idx_dtype)
    selected = be.cast(pose_stack.coords[p_d, src_d], f32)
    # Mask values so the scatter has a fixed shape under JAX tracing.
    selected = be.where(be.isnan(selected[:, :1]), 0.0, selected)
    aw_coords = be.zeros((*tokens.shape, 37, 3), dtype=f32, device=device)
    aw_coords = be.scatter_set(aw_coords, (p_d, b_d, tgt_d), selected)
    return (
        aw_coords,
        be.from_numpy(tokens, device=device, dtype=idx_dtype),
        be.from_numpy(chains, device=device, dtype=idx_dtype),
    )
