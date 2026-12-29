"""Canonical residue/atom identities for arbitrary chemical databases."""

from collections.abc import Sequence
from typing import FrozenSet, Mapping, Optional, Tuple

import attr
import numpy

from tmol_core.chemical import _l_base_name
from tmol_core.chemical.patching import PatchedChemicalDatabase
from tmol_core.weak_identity_cache import WeakIdentityLRU

_CANONICAL_ORDERING_CACHE = WeakIdentityLRU(capacity=32)


def only_coordinates_a_metal(restype) -> bool:
    """Whether this type is an ion or cluster: a non-polymer whose connections are all
    non-kinematic (a capped cystine's disulfide is too, so polymers are kept)."""
    if restype.properties.polymer.is_polymer:
        return False
    connections = restype.connections
    return bool(connections) and not any(
        connection.kinematic for connection in connections
    )


class ordered_set:
    def __init__(self, input_values=None):
        self.ordered_vals, self.unordered_vals = [], set()
        for val in () if input_values is None else input_values:
            self.add(val)

    def add(self, val):
        if val not in self.unordered_vals:
            self.unordered_vals.add(val)
            self.ordered_vals.append(val)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class PolymerConnectionIndices:
    """Canonical atom index of each equivalence class's down and up connection (-1 if absent)."""

    down_atom_for_co_restype: Tuple[int, ...]
    up_atom_for_co_restype: Tuple[int, ...]


@attr.s(auto_attribs=True, frozen=True, slots=True)
class CysSpecialCaseIndices:
    cys_co_aa_inds: Tuple[int, ...]
    sg_atom_for_co_cys: int
    sg_atoms_for_co_cys: Tuple[int, ...] = ()

    @property
    def sg_by_class(self):
        """Class-specific sulfur identity, including legacy uniformly indexed objects."""
        slots = self.sg_atoms_for_co_cys or (self.sg_atom_for_co_cys,) * len(
            self.cys_co_aa_inds
        )
        return dict(zip(self.cys_co_aa_inds, slots))


@attr.s(auto_attribs=True, slots=True, frozen=True)
class HisSpecialCaseIndices:
    his_co_aa_inds: Tuple[int, ...]
    his_ND1_in_co: int
    his_NE2_in_co: int
    his_HD1_in_co: int
    his_HE2_in_co: int
    his_HN_in_co: int
    his_NH_in_co: int
    his_NN_in_co: int
    his_CG_in_co: int
    atom_inds_by_class: Tuple[Tuple[int, ...], ...] = ()


HIS_ATOMS = ("ND1", "NE2", "HD1", "HE2", "HN", "NH", "NN", "CG")


def histidine_atom_indices(indices):
    """Native slot table: one shared row, or rows indexed by canonical class.

    Scalar legacy fields describe the first histidine class; consumers of mixed
    custom classes should use this table. Non-histidine rows contain -1.
    """
    rows = indices.atom_inds_by_class or (
        tuple(getattr(indices, f"his_{atom}_in_co") for atom in HIS_ATOMS),
    )
    if all(row == rows[0] for row in rows):
        return numpy.asarray(rows[:1], dtype=numpy.int32)
    table = numpy.full((max(indices.his_co_aa_inds) + 1, 8), -1, numpy.int32)
    table[list(indices.his_co_aa_inds)] = rows
    return table


@attr.s(auto_attribs=True, frozen=True)
class CanonicalOrdering:
    """Integer ordering of residue equivalence classes and canonical atom names.

    Describes residue and atom index mappings across all variants of a
    ``PatchedChemicalDatabase`` so molecular inputs can be converted to
    canonical form and matched to concrete block types.

    Key attributes:
        max_n_canonical_atoms: Largest canonical atom count across equivalence classes.
        restype_io_equiv_classes: Ordered residue equivalence class names (3-letter codes).
        restypes_ordered_atom_names: Ordered canonical atom names per equivalence class.
        restypes_atom_index_mapping: Atom name (and alias) to canonical index per class.
    """

    _tmol_host_only = True

    max_n_canonical_atoms: int
    restype_io_equiv_classes: Tuple[str, ...]
    restypes_ordered_atom_names: Mapping[str, Tuple[str, ...]]
    restypes_atom_elements: Mapping[str, Mapping[str, str]]
    restypes_atom_index_mapping: Mapping[str, Mapping[str, int]]
    restypes_mainchain_atoms: Mapping[str, Optional[Tuple[str, ...]]]
    restypes_required_mainchain_atoms: Mapping[str, Optional[Tuple[str, ...]]]
    restypes_default_termini_mapping: Mapping[str, Tuple[Optional[str], Optional[str]]]

    NTERM_VARIANTS = ("nterm", "na5prime")
    CTERM_VARIANTS = ("cterm", "na3prime")
    down_termini_patches: Tuple[str, ...]
    up_termini_patches: Tuple[str, ...]
    termini_patch_added_atoms: Mapping[Tuple[str, str], Tuple[str, ...]]
    termini_only_atoms: Mapping[Tuple[str, str], Tuple[str, ...]]
    termini_only_atoms_by_class: Mapping[str, Tuple[str, ...]]
    cys_inds: CysSpecialCaseIndices
    his_inds: HisSpecialCaseIndices
    polymer_conn_inds: PolymerConnectionIndices

    name3_aliases: Mapping[str, str] = attr.ib(factory=dict, kw_only=True)
    restypes_virtual_atoms: Mapping[str, FrozenSet[str]] = attr.ib(
        factory=dict, kw_only=True
    )

    @property
    def n_restype_io_equiv_classes(self) -> int:
        return len(self.restype_io_equiv_classes)

    def resolve_name3(self, name3: str) -> str:
        """The residue name to read this input name as."""
        return self.name3_aliases.get(name3, name3)

    HIS_TAUTOMER_ATOMS = ["NN", "NH", "HN"]

    def restype_index(self, name3: str) -> int:
        lookup = getattr(self, "_restype_to_index", None)
        if lookup is None:
            lookup = {name: i for i, name in enumerate(self.restype_io_equiv_classes)}
            object.__setattr__(self, "_restype_to_index", lookup)
        return lookup.get(name3, -1)

    def atom_index(self, name3: str, atom_name: str) -> int:
        return self.restypes_atom_index_mapping.get(name3, {}).get(atom_name, -1)

    @classmethod
    def extra_atoms(
        cls, chemdb: PatchedChemicalDatabase = None
    ) -> dict[str, list[str]]:
        if chemdb is None:
            return {"HIS": list(cls.HIS_TAUTOMER_ATOMS)}
        return {
            equiv: list(cls.HIS_TAUTOMER_ATOMS)
            for equiv in cls._histidine_classes(chemdb)
        }

    @classmethod
    def _histidine_classes(cls, chemdb: PatchedChemicalDatabase):
        """Equivalence classes whose residues are histidines, l and d alike."""
        return list(
            dict.fromkeys(
                rt.io_equiv_class
                for rt in chemdb.residues
                if _l_base_name(rt) in ("HIS", "HIS_D", "HIS_POS")
            )
        )

    @classmethod
    def from_chemdb(  # noqa: C901
        cls, chemdb: PatchedChemicalDatabase
    ) -> "CanonicalOrdering":
        return _CANONICAL_ORDERING_CACHE.get_or_create(
            chemdb, (cls,), lambda: cls._build_from_chemdb(chemdb)
        )

    @classmethod
    def _build_from_chemdb(  # noqa: C901
        cls, chemdb: PatchedChemicalDatabase
    ) -> "CanonicalOrdering":
        ordered_restypes = list(
            dict.fromkeys(rt.io_equiv_class for rt in chemdb.residues)
        )
        elements = {at.name: at.element for at in chemdb.atom_types}
        all_names: dict[str, dict[str, None]] = {}
        atom_elements: dict[str, dict[str, str]] = {}
        alt_names: dict[str, dict[str, str]] = {}
        mainchain, unpatched, last_by_base, virtual_atoms = {}, {}, {}, {}

        for rt in chemdb.residues:
            equiv = rt.io_equiv_class
            unpatched.setdefault(rt.base_name, rt)
            last_by_base[rt.base_name] = rt
            if equiv not in mainchain:
                mc = rt.properties.polymer.mainchain_atoms
                mainchain[equiv] = tuple(mc) if mc else None
            if rt.properties.virtual:
                virtual_atoms.setdefault(equiv, set()).update(rt.properties.virtual)
            names_d = all_names.setdefault(rt.name3, {})
            elem_d = atom_elements.setdefault(rt.name3, {})
            for at in rt.atoms:
                names_d[at.name] = None
                el = elements[at.atom_type]
                if elem_d.setdefault(at.name, el) != el:
                    raise ValueError(
                        f"Conflicting elements for {rt.name3} atom {at.name}"
                    )
            alts_d = alt_names.setdefault(rt.name3, {})
            for at in rt.atom_aliases:
                if at.alt_name in alts_d:
                    assert alts_d[at.alt_name] == at.name
                else:
                    alts_d[at.alt_name] = at.name

        for rt_name3, atoms in cls.extra_atoms(chemdb).items():
            names_d = all_names.setdefault(rt_name3, {})
            elem_d = atom_elements.setdefault(rt_name3, {})
            for at in atoms:
                names_d[at] = None
                elem_d[at] = "H" if at == "HN" else "N"

        ordered_atom_names = {k: list(v) for k, v in all_names.items()}
        atom_index_mapping = {
            name3: {at: i for i, at in enumerate(atoms)}
            for name3, atoms in ordered_atom_names.items()
        }
        for name3, mapping in alt_names.items():
            idx_map = atom_index_mapping[name3]
            for alt_name, name in mapping.items():
                idx_map[alt_name] = idx_map[name]

        terminal_patches, down_patches, up_patches = {}, set(), set()
        for patch in chemdb.variants:
            has_down, has_up = (
                "<{down}>" in patch.remove_atoms,
                "<{up}>" in patch.remove_atoms,
            )
            if has_down:
                down_patches.add(patch.display_name)
            if has_up:
                up_patches.add(patch.display_name)
            if has_down or has_up:
                terminal_patches.setdefault(patch.display_name, []).append(patch)

        added_atoms = {
            (base, display): tuple(
                sorted(
                    {
                        atom.name
                        for p in patches
                        if p.applies_to.matches(rt)
                        for atom in p.add_atoms
                    }
                )
            )
            for base, rt in last_by_base.items()
            for display, patches in terminal_patches.items()
        }
        base_atom_names = {
            base: {a.name for a in rt.atoms} for base, rt in unpatched.items()
        }
        termini_only = {
            key: tuple(sorted(set(added) - base_atom_names[key[0]]))
            for key, added in added_atoms.items()
        }
        by_class: dict[str, set[str]] = {}
        for (base, _), atoms in termini_only.items():
            if base in unpatched:
                by_class.setdefault(unpatched[base].io_equiv_class, set()).update(atoms)

        return cls(
            max_n_canonical_atoms=max(len(a) for a in ordered_atom_names.values()),
            restype_io_equiv_classes=ordered_restypes,
            restypes_ordered_atom_names=ordered_atom_names,
            restypes_atom_elements=atom_elements,
            restypes_atom_index_mapping=atom_index_mapping,
            restypes_mainchain_atoms=mainchain,
            restypes_required_mainchain_atoms=cls._required_mainchain_atoms(chemdb),
            restypes_default_termini_mapping=cls._default_termini_mapping(chemdb),
            down_termini_patches=down_patches,
            up_termini_patches=up_patches,
            termini_patch_added_atoms=added_atoms,
            termini_only_atoms=termini_only,
            termini_only_atoms_by_class={
                k: tuple(sorted(v)) for k, v in by_class.items()
            },
            restypes_virtual_atoms={k: frozenset(v) for k, v in virtual_atoms.items()},
            name3_aliases={
                a.name3: a.read_as
                for a in chemdb.name3_aliases
                if a.read_as in ordered_restypes
            },
            cys_inds=cls._init_cys_special_case_indices(
                chemdb, ordered_restypes, ordered_atom_names
            ),
            his_inds=cls._init_his_special_case_indices(
                chemdb, ordered_restypes, ordered_atom_names
            ),
            polymer_conn_inds=cls._init_polymer_connection_indices(
                chemdb, ordered_restypes, atom_index_mapping
            ),
        )

    @classmethod
    def _init_polymer_connection_indices(
        cls,
        chemdb: PatchedChemicalDatabase,
        restype_name3s,
        restypes_atom_index_mapping,
    ):
        down = [-1] * len(restype_name3s)
        up = [-1] * len(restype_name3s)
        equiv_to_ind = {name: i for i, name in enumerate(restype_name3s)}
        for restype in chemdb.residues:
            equiv = restype.io_equiv_class
            equiv_ind = equiv_to_ind.get(equiv)
            if equiv_ind is None:
                continue
            atom_inds = restypes_atom_index_mapping[equiv]
            for conn in restype.connections:
                target = (
                    down if conn.name == "down" else up if conn.name == "up" else None
                )
                if target is None or conn.atom not in atom_inds:
                    continue
                atom_ind = atom_inds[conn.atom]
                if target[equiv_ind] not in (-1, atom_ind):
                    raise ValueError(
                        f"equivalence class {equiv} disagrees on where its "
                        f"{conn.name} connection attaches"
                    )
                target[equiv_ind] = atom_ind
        return PolymerConnectionIndices(
            down_atom_for_co_restype=tuple(down),
            up_atom_for_co_restype=tuple(up),
        )

    @classmethod
    def _required_mainchain_atoms(cls, chemdb: PatchedChemicalDatabase):
        required = {}
        for restype in chemdb.residues:
            equiv = restype.io_equiv_class
            mc = restype.properties.polymer.mainchain_atoms
            mc = tuple(mc) if mc else None
            if equiv not in required:
                required[equiv] = mc
            elif mc is None or required[equiv] is None:
                required[equiv] = None
            else:
                required[equiv] = tuple(at for at in required[equiv] if at in mc)
        return required

    @classmethod
    def _default_termini_mapping(cls, chemdb: PatchedChemicalDatabase):
        suffixes = {}
        for restype in chemdb.residues:
            _, _, tail = restype.name.partition(":")
            if tail:
                suffixes.setdefault(restype.io_equiv_class, set()).update(
                    tail.split(":")
                )
        mapping = {}
        for equiv, present in suffixes.items():
            nterm = next((v for v in cls.NTERM_VARIANTS if v in present), None)
            cterm = next((v for v in cls.CTERM_VARIANTS if v in present), None)
            if nterm is not None or cterm is not None:
                mapping[equiv] = (nterm, cterm)
        return mapping

    @classmethod
    def _init_cys_special_case_indices(
        cls,
        chemdb: PatchedChemicalDatabase,
        restype_name3s,
        restypes_ordered_atom_names,
    ):
        cys_classes = [
            name
            for name in restype_name3s
            if any(
                _l_base_name(restype) in ("CYS", "CYD")
                for restype in chemdb.residues
                if restype.io_equiv_class == name
            )
        ]
        if not cys_classes:
            return CysSpecialCaseIndices(cys_co_aa_inds=(), sg_atom_for_co_cys=-1)
        sg_inds = tuple(
            restypes_ordered_atom_names[name].index("SG") for name in cys_classes
        )
        return CysSpecialCaseIndices(
            cys_co_aa_inds=tuple(restype_name3s.index(n) for n in cys_classes),
            sg_atom_for_co_cys=sg_inds[0] if len(set(sg_inds)) == 1 else -1,
            sg_atoms_for_co_cys=sg_inds,
        )

    @classmethod
    def _init_his_special_case_indices(
        cls, chemdb, restype_name3s, restypes_ordered_atom_names
    ):
        his_classes = [
            name for name in cls._histidine_classes(chemdb) if name in restype_name3s
        ]
        if not his_classes:
            return HisSpecialCaseIndices(
                his_co_aa_inds=(), **{f"his_{atom}_in_co": -1 for atom in HIS_ATOMS}
            )
        rows = tuple(
            tuple(restypes_ordered_atom_names[name].index(atom) for atom in HIS_ATOMS)
            for name in his_classes
        )
        return HisSpecialCaseIndices(
            his_co_aa_inds=tuple(restype_name3s.index(n) for n in his_classes),
            **dict(zip((f"his_{atom}_in_co" for atom in HIS_ATOMS), rows[0])),
            atom_inds_by_class=rows,
        )

    def create_src_2_tmol_mappings(
        self,
        src_aa_name3s: Sequence[str],
        src_atom_names_for_name3s: Mapping[str, Sequence[str]],
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        n_src = len(src_aa_name3s)
        src_max_n_ats = len(src_atom_names_for_name3s[src_aa_name3s[0]]) if n_src else 0
        src_2_tmol_restype_mapping = numpy.full((n_src,), -1, dtype=numpy.int64)
        src_2_tmol_atom_mapping = numpy.full(
            (n_src, src_max_n_ats), -1, dtype=numpy.int64
        )
        src_at_is_real = numpy.zeros((n_src, src_max_n_ats), dtype=numpy.bool_)
        for i, i_3lc in enumerate(src_aa_name3s):
            if i_3lc not in self.restype_io_equiv_classes:
                continue
            src_2_tmol_restype_mapping[i] = self.restype_io_equiv_classes.index(i_3lc)
            tmol_res_atom_inds = self.restypes_atom_index_mapping[i_3lc]
            for j, at in enumerate(src_atom_names_for_name3s[i_3lc]):
                if at == "":
                    continue
                if at not in tmol_res_atom_inds:
                    raise ValueError(f"error: {i_3lc} atom {at} not in tmol atom set")
                src_2_tmol_atom_mapping[i, j] = tmol_res_atom_inds[at]
                src_at_is_real[i, j] = True
        return src_2_tmol_restype_mapping, src_2_tmol_atom_mapping, src_at_is_real
