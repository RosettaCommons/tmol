"""Shared residue and connected-group rotamer kinematics preparation.

Chemistry, reference frames, scan planning, coordinate order and padding are
common. ``inverse_kinematics`` executes the canonical native inverse on CPU;
it accepts float32 coordinates (including the zero virtual root), followed by
int32 parent/frame_x/frame_y/frame_z/doftype arrays, and returns float32 DOFs.
"""

from typing import Generic, TypeVar

import attr
import numpy
from tmol_core.kinematics import NodeType
from tmol_core.kinematics.chemical import (
    _annotate_block_type_with_residue_kinforest_data,
    _block_group_kinforest_data,
)
from tmol_core.kinematics.scan_ordering import prepare_scan_ordering
from tmol_core.pack.conformer_layout import KINFOREST_FIELDS

IdealArray = TypeVar("IdealArray")
_KINTREE_ATOM_FIELDS = ("kinforest_idx", *KINFOREST_FIELDS)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class RotamerKintree:
    """Residue-local kinematic tree and scan ordering in NumPy form."""

    _tmol_host_only = True

    kinforest_idx: numpy.ndarray  # restype order -> kinforest order
    id: numpy.ndarray  # kinforest order -> restype order
    doftype: numpy.ndarray
    parent: numpy.ndarray
    frame_x: numpy.ndarray
    frame_y: numpy.ndarray
    frame_z: numpy.ndarray
    nodes: numpy.ndarray
    scans: numpy.ndarray
    gens: numpy.ndarray
    n_scans_per_gen: numpy.ndarray
    dofs_ideal: numpy.ndarray


@attr.s(auto_attribs=True, frozen=True, slots=True)
class PackedRotamerKintree(Generic[IdealArray]):
    """Padded batch of residue-local kinematic trees."""

    kinforest_idx: numpy.ndarray
    id: numpy.ndarray
    doftype: numpy.ndarray
    parent: numpy.ndarray
    frame_x: numpy.ndarray
    frame_y: numpy.ndarray
    frame_z: numpy.ndarray
    n_nodes: numpy.ndarray
    nodes: numpy.ndarray
    scans: numpy.ndarray
    gens: numpy.ndarray
    n_scans_per_gen: numpy.ndarray
    dofs_ideal: IdealArray


def prepare_rotamer_kinematics(
    rkd, n_atoms, atom_names, mainchain_atoms, ideal, inverse_kinematics
):
    """Build a RotamerKintree from a spanning tree over a flat atom array.

    Shared by the single-residue and block-group paths. ``mainchain_atoms`` is
    preferred for reference frames because they stay fixed across rotamers.
    """
    kfo_2_to = rkd.bfto_2_orig.tolist()
    preds = rkd.preds.tolist()
    dof_type_to = rkd.dof_type.tolist()

    to_2_kfo = [-1] * n_atoms
    for kfo_i, to_i in enumerate(kfo_2_to):
        to_2_kfo[to_i] = kfo_i

    kfo_parents = [0, *(to_2_kfo[preds[kfo_2_to[i]]] for i in range(1, n_atoms))]
    dof_type_kfo = [dof_type_to[to_i] for to_i in kfo_2_to]
    frame_x = list(range(n_atoms))
    frame_y = kfo_parents[:]
    frame_z = [kfo_parents[p] for p in kfo_parents]

    # Pick jump-root frame atoms c1, c2 (preferring mainchain atoms on polymers).
    def ordered_children(parent):
        children = [i for i in range(1, n_atoms) if kfo_parents[i] == parent]
        if children and mainchain_atoms:
            mc = set(mainchain_atoms)
            children.sort(key=lambda i: atom_names[kfo_2_to[i]] not in mc)
        return children

    root_children = ordered_children(0)
    c1, c2 = (root_children + [0, 0])[:2]
    if len(root_children) == 1:
        c2 = next(iter(ordered_children(c1)), 0)

    frame_x[0], frame_y[0], frame_z[0] = c1, 0, c2
    frame_z[c1] = c2
    for child in root_children:
        if child != c1:
            frame_z[child] = c1

    # Jump root uses -1 so +1 shift yields 0 (global root) instead of self-loop 1.
    kfo_parents_kf = [-1, *kfo_parents[1:]]
    kf_doftype = numpy.array([int(NodeType.root), *dof_type_kfo], dtype=numpy.int32)

    def with_root(indices):
        return numpy.array([0, *(v + 1 for v in indices)], dtype=numpy.int32)

    parent, x, y, z = map(with_root, (kfo_parents_kf, frame_x, frame_y, frame_z))
    fwd = prepare_scan_ordering(parent).forward
    kfo_2_to_arr = numpy.array(kfo_2_to, dtype=numpy.int32)
    ideal_coords = numpy.zeros((n_atoms + 1, 3), dtype=numpy.float32)
    ideal_coords[1:] = ideal[kfo_2_to_arr]

    dofs_ideal = numpy.asarray(
        inverse_kinematics(ideal_coords, parent, x, y, z, kf_doftype)
    )
    if dofs_ideal.dtype != numpy.float32 or dofs_ideal.shape != (n_atoms + 1, 9):
        raise ValueError(
            "inverse_kinematics must return float32 DOFs shaped [n_atoms+1, 9]"
        )

    return RotamerKintree(
        kinforest_idx=numpy.array(to_2_kfo, dtype=numpy.int32),
        id=kfo_2_to_arr,
        doftype=numpy.array(dof_type_kfo, dtype=numpy.int32),
        parent=numpy.array(kfo_parents_kf, dtype=numpy.int32),
        frame_x=numpy.array(frame_x, dtype=numpy.int32),
        frame_y=numpy.array(frame_y, dtype=numpy.int32),
        frame_z=numpy.array(frame_z, dtype=numpy.int32),
        nodes=fwd.nodes,
        scans=fwd.scans,
        gens=fwd.gens,
        n_scans_per_gen=fwd.gens[1:, 1] - fwd.gens[:-1, 1],
        dofs_ideal=dofs_ideal[1:],
    )


def pack_rotamer_kinematics(block_types):
    """Coalesce prepared residue/group forests with native padding conventions."""
    n_types = len(block_types)
    kfs = [rt.rotamer_kinforest for rt in block_types]

    def width(field):
        return max((len(getattr(kf, field)) for kf in kfs), default=0)

    def padded(size):
        return numpy.full((n_types, size), -1, dtype=numpy.int32)

    rt_n_nodes = numpy.zeros(n_types, dtype=numpy.int32)
    rt_nodes, rt_scans = padded(width("nodes")), padded(width("scans"))
    max_gens, max_atoms = width("gens"), width("id")
    rt_gens = numpy.zeros((n_types, max_gens, 2), dtype=numpy.int32)
    rt_n_scans_per_gen = padded(max(max_gens - 1, 0))
    atom_fields = {name: padded(max_atoms) for name in _KINTREE_ATOM_FIELDS}
    rt_dofs_ideal = numpy.zeros((n_types, max_atoms, 9), dtype=numpy.float32)

    for i, (rt, kf) in enumerate(zip(block_types, kfs)):
        rt_n_nodes[i] = kf.nodes.shape[0]
        rt_nodes[i, : kf.nodes.shape[0]] = kf.nodes
        rt_scans[i, : kf.scans.shape[0]] = kf.scans
        rt_gens[i, : kf.gens.shape[0], :] = kf.gens
        rt_gens[i, kf.gens.shape[0] :, :] = kf.gens[-1, :]
        rt_n_scans_per_gen[i, : kf.n_scans_per_gen.shape[0]] = kf.n_scans_per_gen
        n_atoms = rt.n_atoms
        for name, arr in atom_fields.items():
            arr[i, :n_atoms] = getattr(kf, name)
        rt_dofs_ideal[i, :n_atoms] = kf.dofs_ideal

    return PackedRotamerKintree(
        **atom_fields,
        n_nodes=rt_n_nodes,
        nodes=rt_nodes,
        scans=rt_scans,
        gens=rt_gens,
        n_scans_per_gen=rt_n_scans_per_gen,
        dofs_ideal=rt_dofs_ideal,
    )


def annotate_residue_rotamer_kinematics(restype, inverse_kinematics):
    """Create a kinforest for a single residue and its scan ordering data."""
    if hasattr(restype, "rotamer_kinforest"):
        return
    _annotate_block_type_with_residue_kinforest_data(restype)
    polymer = getattr(getattr(restype, "properties", None), "polymer", None)
    restype.rotamer_kinforest = prepare_rotamer_kinematics(
        restype.residue_kinforest_data,
        restype.n_atoms,
        [a.name for a in restype.atoms],
        getattr(polymer, "mainchain_atoms", None),
        restype.ideal_coords[restype.at_to_icoor_ind],
        inverse_kinematics,
    )


def prepare_block_group_rotamer_kinematics(
    block_types, links, *, inverse_kinematics, anchor: int = 0, kinforest_data=None
):
    """Create a kinforest spanning a group of blocks joined by their bonds."""
    rkd, offsets = kinforest_data or _block_group_kinforest_data(
        block_types, links, anchor
    )
    names = [a.name for bt in block_types for a in bt.atoms]
    ideal = numpy.concatenate(
        [bt.ideal_coords[bt.at_to_icoor_ind] for bt in block_types]
    )
    polymer = getattr(getattr(block_types[anchor], "properties", None), "polymer", None)
    return (
        prepare_rotamer_kinematics(
            rkd,
            int(offsets[-1]),
            names,
            getattr(polymer, "mainchain_atoms", None),
            ideal,
            inverse_kinematics,
        ),
        offsets,
    )


def prepare_pbt_rotamer_kinematics(pbt, inverse_kinematics=None):
    """Ensure ``pbt.rotamer_kinforest`` is populated with device-resident ideal DOFs."""
    if hasattr(pbt, "rotamer_kinforest"):
        return pbt.rotamer_kinforest
    from tmol_core.runtime import backend_for_array

    b = backend_for_array(pbt.n_atoms)
    inv = inverse_kinematics or b.inverse_kinematics_cpu
    for bt in pbt.active_block_types:
        annotate_residue_rotamer_kinematics(bt, inv)
    packed = pack_rotamer_kinematics(pbt.active_block_types)
    dofs = b.from_numpy(packed.dofs_ideal, device=pbt.device, dtype=b.dtype("float32"))
    pbt.rotamer_kinforest = attr.evolve(packed, dofs_ideal=dofs)
    return pbt.rotamer_kinforest
