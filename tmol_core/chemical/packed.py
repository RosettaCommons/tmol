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


def _joiner(attribute_name, *, dtype=None, sentinel=-1, values_only=False):
    def method(cls, active_block_types):
        res = cls._join_block_type_attribute(
            active_block_types, attribute_name, dtype=dtype, sentinel=sentinel
        )
        return res[2] if values_only else res

    return classmethod(method)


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

    @property
    def host_data(self):
        return self

    @property
    def scoring_sources(self):
        return self.active_block_types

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
        n, i32 = len(bts), numpy.int32
        specs = (
            ("atoms", 0),
            ("ordered_connection_atoms", min_n_conn),
            ("bond_indices", 0),
            ("ordered_torsions", 0),
            ("mc_torsions", 0),
            ("sc_torsions", 0),
        )
        counts_l = [[len(getattr(bt, attr)) for bt in bts] for attr, _ in specs]
        max_a, max_c, max_b, max_t, max_mc, max_sc = (
            max(max(c, default=0), floor) for c, (_, floor) in zip(counts_l, specs)
        )
        (
            n_atoms,
            n_conn,
            n_bonds,
            n_torsions,
            n_mc_torsions,
            n_sc_torsions,
        ) = (numpy.array(c, dtype=i32) for c in counts_l)
        _, n_conn_l, n_bonds_l, n_tors_l, n_mc_l, n_sc_l = counts_l

        def _dt(name):
            return numpy.asarray(getattr(bts[0], name)).dtype if n else i32

        def _mask(width, counts):
            return numpy.arange(width)[None, :] < counts[:, None]

        adoc = numpy.full((n, max_c, max_a), -1, dtype=i32)
        apaths = numpy.full((n, max_c, MAX_PATHS_FROM_CONNECTION, 3), -1, dtype=i32)
        tuaids = numpy.full((n, max_t, 4, 3), -1, dtype=_dt("ordered_torsions"))
        is_mc = numpy.zeros((n, max_t), dtype=bool)
        mc_tors = numpy.full((n, max_mc), -1, dtype=_dt("mc_torsions"))
        sc_tors = numpy.full((n, max_sc), -1, dtype=_dt("sc_torsions"))
        which_mcsc = numpy.full((n, max_t), -1, dtype=_dt("which_mcsc_torsion"))
        bond_inds = numpy.full((n, max_b, 2), -1, dtype=i32)
        conn_atom = numpy.full((n, max_c), -1, dtype=i32)
        down_inds, up_inds, jump_inds = (numpy.empty(n, dtype=i32) for _ in range(3))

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
        return max((len(bt.atoms) for bt in active_block_types), default=0)

    @classmethod
    def count_n_atoms(cls, active_block_types):
        return numpy.array([len(bt.atoms) for bt in active_block_types], numpy.int32)

    @classmethod
    def determine_real_atoms(cls, max_n_atoms, n_atoms):
        return numpy.arange(max_n_atoms)[None, :] < n_atoms[:, None]

    @classmethod
    def determine_h_atoms(cls, chem_db, max_n_atoms, n_atoms, active_block_types):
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
        max_c = max((len(rt.connections) for rt in active_block_types), default=0)
        max_a = max((len(rt.atoms) for rt in active_block_types), default=0)
        out = numpy.full((len(active_block_types), max_c, max_a), -1, dtype=numpy.int32)
        for i, rt in enumerate(active_block_types):
            d = rt.atom_downstream_of_conn
            out[i, : d.shape[0], : d.shape[1]] = d
        return out

    @classmethod
    def join_atom_paths_from_conn(cls, active_block_types):
        max_c = max((len(bt.connections) for bt in active_block_types), default=0)
        out = numpy.full(
            (len(active_block_types), max_c, MAX_PATHS_FROM_CONNECTION, 3),
            -1,
            dtype=numpy.int32,
        )
        for i, bt in enumerate(active_block_types):
            out[i, : len(bt.connections)] = bt.atom_paths_from_conn
        return out

    @classmethod
    def _join_block_type_attribute(
        cls, active_block_types, attribute_name, dtype=None, sentinel=-1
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
        n_el = numpy.asarray([a.shape[0] for a in arrays], dtype=numpy.int32)
        joined = numpy.full(
            (len(arrays), int(n_el.max()), *arrays[0].shape[1:]),
            sentinel,
            dtype=arrays[0].dtype,
        )
        for i, arr in enumerate(arrays):
            joined[i, : arr.shape[0]] = arr
        return n_el, numpy.arange(joined.shape[1])[None, :] < n_el[:, None], joined

    join_torsion_uaids = _joiner("ordered_torsions")
    join_is_torsion_mcs = _joiner(
        "is_torsion_mc", dtype=bool, sentinel=False, values_only=True
    )
    join_mc_torsion_inds = _joiner("mc_torsions")
    join_sc_torsion_inds = _joiner("sc_torsions")
    join_mcsc_torsion_inds = _joiner("which_mcsc_torsion", values_only=True)
    join_bond_indices = _joiner("bond_indices", dtype=numpy.int32)
    join_conn_indices = _joiner("ordered_connection_atoms", dtype=numpy.int32)

    @classmethod
    def join_polymeric_connections(cls, active_block_types):
        return (
            numpy.array(
                [bt.down_connection_ind for bt in active_block_types], numpy.int32
            ),
            numpy.array(
                [bt.up_connection_ind for bt in active_block_types], numpy.int32
            ),
        )

    @classmethod
    def join_default_jump_connection_atom_inds(cls, active_block_types):
        return numpy.array(
            [bt.default_jump_connection_atom_index for bt in active_block_types],
            dtype=numpy.int32,
        )

    def _pack_atoms(self, row_fn, dtype, *tail):
        result = numpy.zeros((self.n_types, self.max_n_atoms, *tail), dtype=dtype)
        for i, bt in enumerate(self.active_block_types):
            result[i, : bt.n_atoms] = row_fn(bt)
        return result

    @cached_property
    def atom_names(self):
        return tuple(
            tuple(a.name for a in bt.atoms) + ("",) * (self.max_n_atoms - bt.n_atoms)
            for bt in self.active_block_types
        )

    @cached_property
    def atom_types(self):
        indices = {at.name: i for i, at in enumerate(self.chem_db.atom_types)}
        return self._pack_atoms(
            lambda bt: [indices[a.atom_type] for a in bt.atoms], numpy.int32
        )

    @cached_property
    def atom_elements(self):
        elements = {el.name: i for i, el in enumerate(self.chem_db.element_types)}
        types = {at.name: at.element for at in self.chem_db.atom_types}
        return self._pack_atoms(
            lambda bt: [elements.get(types[a.atom_type], -1) for a in bt.atoms],
            numpy.int32,
        )

    @cached_property
    def atom_is_backbone(self):
        def _row(bt):
            mc = set(bt.properties.polymer.mainchain_atoms or ())
            return [a.name in mc for a in bt.atoms]

        return self._pack_atoms(_row, bool)

    @cached_property
    def ideal_coords(self):
        return self._pack_atoms(
            lambda bt: bt.ideal_coords[bt.at_to_icoor_ind], numpy.float32, 3
        )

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


_DEVICE_METHODS = (
    "count_n_atoms",
    "join_atom_downstream_of_conn",
    "join_atom_paths_from_conn",
    "join_torsion_uaids",
    "join_is_torsion_mcs",
    "join_mc_torsion_inds",
    "join_sc_torsion_inds",
    "join_mcsc_torsion_inds",
    "join_bond_indices",
    "join_conn_indices",
    "join_polymeric_connections",
    "join_default_jump_connection_atom_inds",
)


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


for _name in _DEVICE_METHODS:
    setattr(
        PackedBlockTypesDeviceMixin,
        _name,
        _on_device(getattr(PackedBlockTypesData, _name)),
    )
