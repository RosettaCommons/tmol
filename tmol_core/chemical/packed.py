"""Framework-neutral packed topology for any ordered refined residue palette.

Arrays retain physical atom order and mature torsion/connection conventions.
Backends choose device transfer and connection capacity. Additional atom typing,
ideal geometry and path distances are lazy host data, so consumers pay only for
metadata they need. No parameter-dependent score annotations are cached here.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy

from .constants import MAX_PATHS_FROM_CONNECTION


@dataclass
class PackedBlockTypesData:
    chem_db: object
    active_block_types: object
    max_n_atoms: int
    n_atoms: numpy.ndarray
    atom_is_real: numpy.ndarray
    atom_is_hydrogen: numpy.ndarray
    atom_downstream_of_conn: numpy.ndarray
    atom_paths_from_conn: numpy.ndarray
    max_n_torsions: int
    n_torsions: numpy.ndarray
    torsion_is_real: numpy.ndarray
    torsion_uaids: numpy.ndarray
    is_torsion_mc: numpy.ndarray
    n_mc_torsions: numpy.ndarray
    mc_torsion_is_real: numpy.ndarray
    mc_torsions: numpy.ndarray
    n_sc_torsions: numpy.ndarray
    sc_torsion_is_real: numpy.ndarray
    sc_torsions: numpy.ndarray
    which_mcsc_torsions: numpy.ndarray
    max_n_bonds: int
    n_bonds: numpy.ndarray
    bond_is_real: numpy.ndarray
    bond_indices: numpy.ndarray
    max_n_conn: int
    n_conn: numpy.ndarray
    conn_is_real: numpy.ndarray
    conn_atom: numpy.ndarray
    down_conn_inds: numpy.ndarray
    up_conn_inds: numpy.ndarray
    polymeric_conn_inds: numpy.ndarray
    default_jump_connection_atom_inds: numpy.ndarray

    @property
    def n_types(self):
        return len(self.active_block_types)

    @cached_property
    def kinematic_conn(self):
        return self.join_kinematic_connections(self.active_block_types, self.max_n_conn)

    @classmethod
    def join_kinematic_connections(cls, active_block_types, max_n_conn=None):
        """Pack chemical connection motion flags without residue-name assumptions."""
        active_block_types = tuple(active_block_types)
        if max_n_conn is None:
            max_n_conn = max(
                (len(bt.connections) for bt in active_block_types), default=0
            )
        result = numpy.zeros((len(active_block_types), max_n_conn), dtype=bool)
        for i, bt in enumerate(active_block_types):
            for ind, conn in enumerate(bt.connections):
                result[i, ind] = conn.kinematic
        return result

    @classmethod
    def from_restypes(cls, chem_db, active_types, *, min_n_conn=0):
        bts = tuple(active_types)
        n = len(bts)
        i32 = numpy.int32
        n_atoms_l = [len(bt.atoms) for bt in bts]
        n_conn_l = [len(bt.ordered_connection_atoms) for bt in bts]
        n_bonds_l = [len(bt.bond_indices) for bt in bts]
        n_tors_l = [len(bt.ordered_torsions) for bt in bts]
        n_mc_l = [len(bt.mc_torsions) for bt in bts]
        n_sc_l = [len(bt.sc_torsions) for bt in bts]

        max_a = max(n_atoms_l, default=0)
        max_c = max(max(n_conn_l, default=0), min_n_conn)
        max_b = max(n_bonds_l, default=0)
        max_t = max(n_tors_l, default=0)
        max_mc = max(n_mc_l, default=0)
        max_sc = max(n_sc_l, default=0)

        def _dt(name):
            return numpy.asarray(getattr(bts[0], name)).dtype if n else i32

        def _mask(width, counts):
            return numpy.arange(width)[None, :] < counts[:, None]

        n_atoms = numpy.array(n_atoms_l, dtype=i32)
        n_conn = numpy.array(n_conn_l, dtype=i32)
        n_bonds = numpy.array(n_bonds_l, dtype=i32)
        n_torsions = numpy.array(n_tors_l, dtype=i32)
        n_mc_torsions = numpy.array(n_mc_l, dtype=i32)
        n_sc_torsions = numpy.array(n_sc_l, dtype=i32)

        adoc = numpy.full((n, max_c, max_a), -1, dtype=i32)
        apaths = numpy.full((n, max_c, MAX_PATHS_FROM_CONNECTION, 3), -1, dtype=i32)
        tuaids = numpy.full((n, max_t, 4, 3), -1, dtype=_dt("ordered_torsions"))
        is_mc = numpy.zeros((n, max_t), dtype=bool)
        mc_tors = numpy.full((n, max_mc), -1, dtype=_dt("mc_torsions"))
        sc_tors = numpy.full((n, max_sc), -1, dtype=_dt("sc_torsions"))
        which_mcsc = numpy.full((n, max_t), -1, dtype=_dt("which_mcsc_torsion"))
        bond_inds = numpy.full((n, max_b, 2), -1, dtype=i32)
        conn_atom = numpy.full((n, max_c), -1, dtype=i32)
        down_inds = numpy.empty(n, dtype=i32)
        up_inds = numpy.empty(n, dtype=i32)
        jump_inds = numpy.empty(n, dtype=i32)

        for i, bt in enumerate(bts):
            if nc := n_conn_l[i]:
                d = bt.atom_downstream_of_conn
                adoc[i, : d.shape[0], : d.shape[1]] = d
                apaths[i, :nc] = bt.atom_paths_from_conn
                conn_atom[i, :nc] = bt.ordered_connection_atoms
            if nt := n_tors_l[i]:
                tuaids[i, :nt] = bt.ordered_torsions
                is_mc[i, :nt] = bt.is_torsion_mc
                which_mcsc[i, :nt] = bt.which_mcsc_torsion
            if n_mc_l[i]:
                mc_tors[i, : n_mc_l[i]] = bt.mc_torsions
            if n_sc_l[i]:
                sc_tors[i, : n_sc_l[i]] = bt.sc_torsions
            if n_bonds_l[i]:
                bond_inds[i, : n_bonds_l[i]] = bt.bond_indices
            down_inds[i] = bt.down_connection_ind
            up_inds[i] = bt.up_connection_ind
            jump_inds[i] = bt.default_jump_connection_atom_index

        return cls(
            chem_db=chem_db,
            active_block_types=bts,
            max_n_atoms=max_a,
            n_atoms=n_atoms,
            atom_is_real=_mask(max_a, n_atoms),
            atom_is_hydrogen=cls.determine_h_atoms(chem_db, max_a, n_atoms, bts),
            atom_downstream_of_conn=adoc,
            atom_paths_from_conn=apaths,
            max_n_torsions=max_t,
            n_torsions=n_torsions,
            torsion_is_real=_mask(max_t, n_torsions),
            torsion_uaids=tuaids,
            is_torsion_mc=is_mc,
            n_mc_torsions=n_mc_torsions,
            mc_torsion_is_real=_mask(max_mc, n_mc_torsions),
            mc_torsions=mc_tors,
            n_sc_torsions=n_sc_torsions,
            sc_torsion_is_real=_mask(max_sc, n_sc_torsions),
            sc_torsions=sc_tors,
            which_mcsc_torsions=which_mcsc,
            max_n_bonds=max_b,
            n_bonds=n_bonds,
            bond_is_real=_mask(max_b, n_bonds),
            bond_indices=bond_inds,
            max_n_conn=max_c,
            n_conn=n_conn,
            conn_is_real=_mask(max_c, n_conn),
            conn_atom=conn_atom,
            down_conn_inds=down_inds,
            up_conn_inds=up_inds,
            polymeric_conn_inds=numpy.stack([down_inds, up_inds], axis=1),
            default_jump_connection_atom_inds=jump_inds,
        )

    @classmethod
    def count_max_n_atoms(cls, active_block_types):
        return max((len(restype.atoms) for restype in active_block_types), default=0)

    @classmethod
    def count_n_atoms(cls, active_block_types):
        return numpy.array(
            [len(restype.atoms) for restype in active_block_types],
            dtype=numpy.int32,
        )

    @classmethod
    def determine_real_atoms(cls, max_n_atoms, n_atoms):
        return numpy.arange(max_n_atoms)[None, :] < n_atoms[:, None]

    @classmethod
    def determine_h_atoms(
        cls,
        chem_db,
        max_n_atoms,
        n_atoms,
        active_block_types,
    ):
        n_types = len(active_block_types)
        if not n_types or not max_n_atoms:
            return numpy.zeros((n_types, max_n_atoms), dtype=numpy.int32)
        h_bytes = {
            at.name: (b"\x01" if at.element == "H" else b"\x00")
            for at in chem_db.atom_types
        }
        rows = [
            b"".join(h_bytes[a.atom_type] for a in bt.atoms).ljust(max_n_atoms, b"\x00")
            for bt in active_block_types
        ]
        return (
            numpy.frombuffer(b"".join(rows), dtype=numpy.uint8)
            .reshape(n_types, max_n_atoms)
            .astype(numpy.int32)
        )

    @classmethod
    def join_atom_downstream_of_conn(cls, active_block_types):
        n_restypes = len(active_block_types)
        max_n_conn = max((len(rt.connections) for rt in active_block_types), default=0)
        max_n_atoms = max((len(rt.atoms) for rt in active_block_types), default=0)
        atom_downstream_of_conn = numpy.full(
            (n_restypes, max_n_conn, max_n_atoms), -1, dtype=numpy.int32
        )
        for i, rt in enumerate(active_block_types):
            rt_adoc = rt.atom_downstream_of_conn
            atom_downstream_of_conn[i, : rt_adoc.shape[0], : rt_adoc.shape[1]] = rt_adoc
        return atom_downstream_of_conn

    @classmethod
    def join_atom_paths_from_conn(clas, active_block_types):
        n_restypes = len(active_block_types)
        max_n_conn = max((len(bt.connections) for bt in active_block_types), default=0)

        atom_paths_from_conn = numpy.full(
            (
                n_restypes,
                max_n_conn,
                MAX_PATHS_FROM_CONNECTION,
                3,
            ),
            -1,
            dtype=numpy.int32,
        )

        for i, bt in enumerate(active_block_types):
            paths = bt.atom_paths_from_conn
            atom_paths_from_conn[i, : len(bt.connections)] = paths

        return atom_paths_from_conn

    @classmethod
    def _join_block_type_attribute(
        cls,
        active_block_types,
        attribute_name,
        dtype=None,
        sentinel=-1,
    ):
        arrays = [
            numpy.asarray(getattr(bt, attribute_name), dtype=dtype)
            for bt in active_block_types
        ]
        if not arrays:
            tails = {"ordered_torsions": (4, 3), "bond_indices": (2,)}
            return (
                numpy.zeros(0, dtype=numpy.int32),
                numpy.zeros((0, 0), dtype=bool),
                numpy.empty(
                    (0, 0, *tails.get(attribute_name, ())), dtype=dtype or numpy.int32
                ),
            )
        n_elements = numpy.asarray(
            [array.shape[0] for array in arrays], dtype=numpy.int32
        )
        joined = numpy.full(
            (len(arrays), int(n_elements.max()), *arrays[0].shape[1:]),
            sentinel,
            dtype=arrays[0].dtype,
        )
        for i, array in enumerate(arrays):
            joined[i, : array.shape[0]] = array

        real = numpy.arange(joined.shape[1])[None, :] < n_elements[:, None]
        return n_elements, real, joined

    @classmethod
    def join_torsion_uaids(cls, active_block_types):
        # unresolved atom ids are three integers:
        #  1st integer: an atom index, -1 if the atom is unresolved
        #  2nd integer: the connection index for this block that the unresolved atom
        #               is on ther other side of, -1 if
        #  3rd integer: the number of chemical bonds into the other block that the
        #               unresolved atom is found.
        return cls._join_block_type_attribute(active_block_types, "ordered_torsions")

    @classmethod
    def join_is_torsion_mcs(cls, active_block_types):
        return cls._join_block_type_attribute(
            active_block_types,
            "is_torsion_mc",
            dtype=bool,
            sentinel=False,
        )[2]

    @classmethod
    def join_mc_torsion_inds(cls, active_block_types):
        return cls._join_block_type_attribute(active_block_types, "mc_torsions")

    @classmethod
    def join_sc_torsion_inds(cls, active_block_types):
        return cls._join_block_type_attribute(active_block_types, "sc_torsions")

    @classmethod
    def join_mcsc_torsion_inds(cls, active_block_types):
        # only return the joined tensor of mcsc indices, index 2 of the tuple
        # returned by join_tensors_and_report_real_entries
        return cls._join_block_type_attribute(active_block_types, "which_mcsc_torsion")[
            2
        ]

    @classmethod
    def join_bond_indices(cls, active_block_types):
        return cls._join_block_type_attribute(
            active_block_types, "bond_indices", dtype=numpy.int32
        )

    @classmethod
    def join_conn_indices(cls, active_block_types):
        return cls._join_block_type_attribute(
            active_block_types,
            "ordered_connection_atoms",
            dtype=numpy.int32,
        )

    @classmethod
    def join_polymeric_connections(cls, active_block_types):
        down_conn_inds = numpy.array(
            [bt.down_connection_ind for bt in active_block_types],
            dtype=numpy.int32,
        )
        up_conn_inds = numpy.array(
            [bt.up_connection_ind for bt in active_block_types],
            dtype=numpy.int32,
        )
        return down_conn_inds, up_conn_inds

    @classmethod
    def join_default_jump_connection_atom_inds(cls, active_block_types):
        return numpy.array(
            [bt.default_jump_connection_atom_index for bt in active_block_types],
            dtype=numpy.int32,
        )

    @cached_property
    def atom_names(self):
        return tuple(
            tuple(a.name for a in bt.atoms) + ("",) * (self.max_n_atoms - bt.n_atoms)
            for bt in self.active_block_types
        )

    @cached_property
    def atom_types(self):
        indices = {at.name: i for i, at in enumerate(self.chem_db.atom_types)}
        result = numpy.zeros((self.n_types, self.max_n_atoms), dtype=numpy.int32)
        for i, bt in enumerate(self.active_block_types):
            result[i, : bt.n_atoms] = [indices[a.atom_type] for a in bt.atoms]
        return result

    @cached_property
    def atom_elements(self):
        elements = {el.name: i for i, el in enumerate(self.chem_db.element_types)}
        types = {at.name: at.element for at in self.chem_db.atom_types}
        result = numpy.zeros((self.n_types, self.max_n_atoms), dtype=numpy.int32)
        for i, bt in enumerate(self.active_block_types):
            result[i, : bt.n_atoms] = [
                elements.get(types[a.atom_type], -1) for a in bt.atoms
            ]
        return result

    @cached_property
    def atom_is_backbone(self):
        result = numpy.zeros((self.n_types, self.max_n_atoms), dtype=bool)
        for i, bt in enumerate(self.active_block_types):
            mainchain = set(bt.properties.polymer.mainchain_atoms or ())
            result[i, : bt.n_atoms] = [a.name in mainchain for a in bt.atoms]
        return result

    @cached_property
    def ideal_coords(self):
        result = numpy.zeros((self.n_types, self.max_n_atoms, 3), dtype=numpy.float32)
        for i, bt in enumerate(self.active_block_types):
            result[i, : bt.n_atoms] = bt.ideal_coords[bt.at_to_icoor_ind]
        return result

    @cached_property
    def intrares_path_distance(self):
        from .bonds import pack_bond_separations

        return pack_bond_separations(
            self.active_block_types, self.max_n_atoms, padding=0
        )

    @cached_property
    def bond_topology(self):
        from .bonds import pack_bond_topology

        return pack_bond_topology(self.active_block_types, self.max_n_atoms)


def _on_device(host_method):
    """Expose a packed host calculation with the frontend's device conversion."""

    def calculate(cls, active_block_types: Any, *, device: Any | None = None) -> Any:
        return cls._to_device(host_method(active_block_types), device)

    calculate.__name__ = host_method.__name__
    calculate.__doc__ = host_method.__doc__
    return classmethod(calculate)


class PackedBlockTypesDeviceMixin:
    """Shared device-forwarding classmethods over ``PackedBlockTypesData``."""

    @classmethod
    def _to_device(cls, value, device):
        raise NotImplementedError

    @classmethod
    def _to_numpy(cls, value):
        return numpy.asarray(value)

    @staticmethod
    def count_max_n_atoms(active_block_types: Any) -> int:
        return PackedBlockTypesData.count_max_n_atoms(active_block_types)

    @classmethod
    def determine_real_atoms(
        cls, max_n_atoms: int, n_atoms: Any, *, device: Any | None = None
    ) -> Any:
        return cls._to_device(
            PackedBlockTypesData.determine_real_atoms(
                max_n_atoms, cls._to_numpy(n_atoms)
            ),
            device,
        )

    @classmethod
    def determine_h_atoms(
        cls,
        chem_db: Any,
        max_n_atoms: int,
        n_atoms: Any,
        active_block_types: Any,
        *,
        device: Any | None = None,
    ) -> Any:
        return cls._to_device(
            PackedBlockTypesData.determine_h_atoms(
                chem_db, max_n_atoms, cls._to_numpy(n_atoms), active_block_types
            ),
            device,
        )

    @classmethod
    def _join_block_type_attribute(
        cls, active_block_types, attribute_name, device, dtype=None, sentinel=-1
    ):
        return cls._to_device(
            PackedBlockTypesData._join_block_type_attribute(
                active_block_types, attribute_name, dtype, sentinel
            ),
            device,
        )

    count_n_atoms = _on_device(PackedBlockTypesData.count_n_atoms)
    join_atom_downstream_of_conn = _on_device(
        PackedBlockTypesData.join_atom_downstream_of_conn
    )
    join_atom_paths_from_conn = _on_device(
        PackedBlockTypesData.join_atom_paths_from_conn
    )
    join_torsion_uaids = _on_device(PackedBlockTypesData.join_torsion_uaids)
    join_is_torsion_mcs = _on_device(PackedBlockTypesData.join_is_torsion_mcs)
    join_mc_torsion_inds = _on_device(PackedBlockTypesData.join_mc_torsion_inds)
    join_sc_torsion_inds = _on_device(PackedBlockTypesData.join_sc_torsion_inds)
    join_mcsc_torsion_inds = _on_device(PackedBlockTypesData.join_mcsc_torsion_inds)
    join_bond_indices = _on_device(PackedBlockTypesData.join_bond_indices)
    join_conn_indices = _on_device(PackedBlockTypesData.join_conn_indices)
    join_polymeric_connections = _on_device(
        PackedBlockTypesData.join_polymeric_connections
    )
    join_default_jump_connection_atom_inds = _on_device(
        PackedBlockTypesData.join_default_jump_connection_atom_inds
    )
