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
        his_classes = dict.fromkeys(
            rt.io_equiv_class
            for rt in chemdb.residues
            if _l_base_name(rt) in ("HIS", "HIS_D", "HIS_POS")
        )
        return {equiv: list(cls.HIS_TAUTOMER_ATOMS) for equiv in his_classes}

    @classmethod
    def from_chemdb(  # noqa: C901
        cls, chemdb: PatchedChemicalDatabase
    ) -> "CanonicalOrdering":
        return cls._cached_for_chemdb(chemdb)

    @classmethod
    def _cached_for_chemdb(cls, chemdb, *, prepared=None):
        def build():
            return prepared if prepared is not None else cls._build_from_chemdb(chemdb)

        return _CANONICAL_ORDERING_CACHE.get_or_create(chemdb, (cls,), build)

    @classmethod
    def _build_from_chemdb(  # noqa: C901
        cls, chemdb: PatchedChemicalDatabase
    ) -> "CanonicalOrdering":
        elements = {at.name: at.element for at in chemdb.atom_types}
        equiv_to_ind, all_names, atom_elements, alt_names = {}, {}, {}, {}
        mainchain, required_mc, unpatched, last_by_base = {}, {}, {}, {}
        virtual_atoms, suffixes, cys_set, his_seen, conn_records = (
            {},
            {},
            set(),
            {},
            {},
        )

        for rt in chemdb.residues:
            equiv = rt.io_equiv_class
            if equiv not in equiv_to_ind:
                equiv_to_ind[equiv] = len(equiv_to_ind)
            if rt.base_name not in unpatched:
                unpatched[rt.base_name] = rt
            last_by_base[rt.base_name] = rt
            raw_mc = rt.properties.polymer.mainchain_atoms
            mc = tuple(raw_mc) if raw_mc else None
            if equiv not in mainchain:
                mainchain[equiv] = required_mc[equiv] = mc
            elif mc is None or required_mc[equiv] is None:
                required_mc[equiv] = None
            else:
                required_mc[equiv] = tuple(at for at in required_mc[equiv] if at in mc)
            if rt.properties.virtual:
                virtual_atoms.setdefault(equiv, set()).update(rt.properties.virtual)
            _, _, tail = rt.name.partition(":")
            if tail:
                suffixes.setdefault(equiv, set()).update(tail.split(":"))
            l_base = _l_base_name(rt)
            if l_base in ("CYS", "CYD"):
                cys_set.add(equiv)
            elif l_base in ("HIS", "HIS_D", "HIS_POS"):
                his_seen[equiv] = None
            for conn in rt.connections:
                if conn.name in ("down", "up"):
                    conn_records.setdefault(equiv, {})[(conn.name, conn.atom)] = None
            names_d = all_names.setdefault(rt.name3, {})
            elem_d = atom_elements.setdefault(rt.name3, {})
            for at in rt.atoms:
                names_d[at.name] = None
                el = elements[at.atom_type]
                if at.name in elem_d:
                    if elem_d[at.name] != el:
                        raise ValueError(
                            f"Conflicting elements for {rt.name3} atom {at.name}"
                        )
                else:
                    elem_d[at.name] = el
            alts_d = alt_names.setdefault(rt.name3, {})
            for at in rt.atom_aliases:
                if at.alt_name in alts_d:
                    assert alts_d[at.alt_name] == at.name
                else:
                    alts_d[at.alt_name] = at.name

        ordered_restypes = list(equiv_to_ind)
        for rt_name3, atoms in cls.extra_atoms(chemdb).items():
            names_d = all_names.setdefault(rt_name3, {})
            elem_d = atom_elements.setdefault(rt_name3, {})
            for at in atoms:
                names_d[at] = None
                elem_d[at] = "H" if at == "HN" else "N"

        ordered_atom_names = {k: list(v) for k, v in all_names.items()}
        atom_index_mapping = {}
        for name3, atoms in ordered_atom_names.items():
            idx_map = {at: i for i, at in enumerate(atoms)}
            for alt_name, name in alt_names.get(name3, {}).items():
                idx_map[alt_name] = idx_map[name]
            atom_index_mapping[name3] = idx_map
        del all_names, alt_names, elements

        terminal_patches, down_patches, up_patches = {}, set(), set()
        for patch in chemdb.variants:
            has_down = "<{down}>" in patch.remove_atoms
            has_up = "<{up}>" in patch.remove_atoms
            if has_down:
                down_patches.add(patch.display_name)
            if has_up:
                up_patches.add(patch.display_name)
            if has_down or has_up:
                terminal_patches.setdefault(patch.display_name, []).append(patch)

        added_atoms, termini_only, by_class = {}, {}, {}
        for base, rt in last_by_base.items():
            base_atoms = {a.name for a in unpatched[base].atoms}
            equiv = unpatched[base].io_equiv_class
            for display, patches in terminal_patches.items():
                added = tuple(
                    sorted(
                        {
                            atom.name
                            for p in patches
                            if p.applies_to.matches(rt)
                            for atom in p.add_atoms
                        }
                    )
                )
                added_atoms[(base, display)] = added
                only = tuple(a for a in added if a not in base_atoms)
                termini_only[(base, display)] = only
                by_class.setdefault(equiv, set()).update(only)
        del last_by_base, unpatched, terminal_patches

        default_termini = {}
        for equiv, present in suffixes.items():
            pair = (
                next((v for v in cls.NTERM_VARIANTS if v in present), None),
                next((v for v in cls.CTERM_VARIANTS if v in present), None),
            )
            if pair != (None, None):
                default_termini[equiv] = pair
        del suffixes

        down, up = [-1] * len(ordered_restypes), [-1] * len(ordered_restypes)
        for equiv_ind, equiv in enumerate(ordered_restypes):
            atom_inds = atom_index_mapping[equiv]
            for cname, catom in conn_records.get(equiv, ()):
                if (atom_ind := atom_inds.get(catom)) is None:
                    continue
                target = down if cname == "down" else up
                if target[equiv_ind] not in (-1, atom_ind):
                    raise ValueError(
                        f"equivalence class {equiv} disagrees on where its "
                        f"{cname} connection attaches"
                    )
                target[equiv_ind] = atom_ind
        del conn_records

        cys_classes = [n for n in ordered_restypes if n in cys_set]
        sg_inds = tuple(ordered_atom_names[n].index("SG") for n in cys_classes)
        cys_inds = CysSpecialCaseIndices(
            cys_co_aa_inds=tuple(equiv_to_ind[n] for n in cys_classes),
            sg_atom_for_co_cys=sg_inds[0] if len(set(sg_inds)) == 1 else -1,
            sg_atoms_for_co_cys=sg_inds,
        )

        his_classes = list(his_seen)
        his_rows = tuple(
            tuple(ordered_atom_names[n].index(atom) for atom in HIS_ATOMS)
            for n in his_classes
        )
        his_first = his_rows[0] if his_rows else (-1,) * len(HIS_ATOMS)
        his_inds = HisSpecialCaseIndices(
            his_co_aa_inds=tuple(equiv_to_ind[n] for n in his_classes),
            **dict(zip((f"his_{atom}_in_co" for atom in HIS_ATOMS), his_first)),
            atom_inds_by_class=his_rows,
        )

        return cls(
            max_n_canonical_atoms=max(len(a) for a in ordered_atom_names.values()),
            restype_io_equiv_classes=ordered_restypes,
            restypes_ordered_atom_names=ordered_atom_names,
            restypes_atom_elements=atom_elements,
            restypes_atom_index_mapping=atom_index_mapping,
            restypes_mainchain_atoms=mainchain,
            restypes_required_mainchain_atoms=required_mc,
            restypes_default_termini_mapping=default_termini,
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
                if a.read_as in equiv_to_ind
            },
            cys_inds=cys_inds,
            his_inds=his_inds,
            polymer_conn_inds=PolymerConnectionIndices(
                down_atom_for_co_restype=tuple(down),
                up_atom_for_co_restype=tuple(up),
            ),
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
