"""Immutable chemistry/parameter context and shared extension semantics.

Coordinate frameworks supply only the scoring table loader and library storage
adapter. Chemistry patching, subset identity and parameter invalidation live here.
"""

from __future__ import annotations

import os
from threading import Lock
import attr
from typing import Mapping, Optional

from tmol_core.chemical import AtomType, ChemicalDatabase, RawResidueType, _l_base_name
from tmol_core.chemical.patching import PatchedChemicalDatabase
from .elec import PartialCharges
from .cartbonded import CartRes, ConnectionCartRes


@attr.s(frozen=True)
class ParameterDatabase:
    """Immutable chemical and scoring parameter container used by tmol.

    The process-global accessor ``get_default()`` returns a shared read-only
    instance.  To add ligand or custom residue data, use
    :func:`_inject_residue_params` which returns a **new** database.
    """

    _dunbrack_attribute = "dun"
    _default_lock = Lock()

    @classmethod
    def get_default(cls) -> "ParameterDatabase":
        """Load one read-only database per frontend, even on concurrent first use."""
        if cls.__dict__.get("_default") is None:
            with cls._default_lock:
                if cls.__dict__.get("_default") is None:
                    cls._default = cls._load_default()
        return cls._default

    scoring: object = attr.ib()
    chemical: PatchedChemicalDatabase = attr.ib()

    def __getstate__(self):
        state = object.__getstate__(self)
        if isinstance(state, tuple):
            dict_state, slot_state = state
            if dict_state is not None:
                dict_state = {
                    key: value
                    for key, value in dict_state.items()
                    if key != "_default_plan_scorers"
                }
            return (dict_state, slot_state)
        if isinstance(state, dict):
            return {
                key: value
                for key, value in state.items()
                if key != "_default_plan_scorers"
            }
        return state

    def __setstate__(self, state):
        if isinstance(state, tuple):
            dict_state, slot_state = state
            if dict_state is not None:
                self.__dict__.update(dict_state)
            if slot_state is not None:
                for key, value in slot_state.items():
                    object.__setattr__(self, key, value)
        elif isinstance(state, dict):
            self.__dict__.update(state)

    def __copy__(self):
        copied = type(self).__new__(type(self))
        copied.__setstate__(self.__getstate__())
        return copied

    @staticmethod
    def _load_scoring(path):
        raise NotImplementedError(
            "a scoring database loader must be supplied by the adapter"
        )

    @staticmethod
    def _with_mirrored_libraries(libraries, d_names):
        raise NotImplementedError(
            "D-residue rotamer library materialization is not configured"
        )

    @classmethod
    def from_file(cls, path: str) -> "ParameterDatabase":
        """Load chemical and scoring parameters rooted at ``path``."""
        chemdb = ChemicalDatabase.from_file(os.path.join(path, "chemical"))
        patched_chemdb = PatchedChemicalDatabase.from_chem_db(chemdb)
        return cls._from_file_with_chemical(path, patched_chemdb)

    @classmethod
    def _from_file_with_chemical(cls, path, patched_chemdb):
        """Load scoring tables for an explicitly supplied immutable chemistry."""
        scoring = cls._load_scoring(os.path.join(path, "scoring"))
        return cls._from_scoring_and_chemical(scoring, patched_chemdb)

    @classmethod
    def _from_scoring_and_chemical(cls, scoring, patched_chemdb):
        """Combine scoring tables with immutable chemistry and D-residue mirrors."""
        # a d-amino acid's rotamer statistics are its l form's at negated
        #    torsions; the mirrored libraries are built here rather than stored,
        #    since which residues need them is a property of the chemical database
        d_names = {
            _l_base_name(residue): residue.name
            for residue in patched_chemdb.residues
            if residue.name == residue.base_name
            and residue.properties.polymer.sidechain_chirality == "d"
        }
        if d_names:
            scoring = attr.evolve(
                scoring,
                **{
                    cls._dunbrack_attribute: cls._with_mirrored_libraries(
                        getattr(scoring, cls._dunbrack_attribute), d_names
                    )
                },
            )
        return cls(scoring=scoring, chemical=patched_chemdb)

    def with_symmetric_gly(self) -> "ParameterDatabase":
        """A copy with symmetric glycine backbone tables and C-alpha hydrogens.

        Glycine is achiral, but the tables derived from PDB statistics are not,
        so by default a structure and its mirror image score differently. This
        points glycine at the symmetrized tables instead. Its two C-alpha
        hydrogen ideal lengths and bonded targets are averaged, so rebuilding
        glycine also preserves reflection when the equivalent H names exchange.
        Other residues are untouched.

        This optional model uses uniformly trans glycine bbdep-omega tables.
        Uniformity is a modeling choice, not a consequence of achirality.
        """
        rama = self.scoring.rama
        omega = self.scoring.omega_bbdep

        def retarget(rows, mapping):
            return tuple(
                (
                    attr.evolve(row, table_id=mapping[row.table_id])
                    if row.res_middle == "GLY" and row.table_id in mapping
                    else row
                )
                for row in rows
            )

        rama = attr.evolve(
            rama,
            rama_lookup=retarget(
                rama.rama_lookup,
                {"GLY": "GLY_symm", "GLY_prepro": "GLY_prepro_symm"},
            ),
        )
        omega = attr.evolve(
            omega,
            bbdep_omega_lookup=retarget(
                omega.bbdep_omega_lookup,
                {"gly": "gly_symm", "prepro": "prepro_gly_symm"},
            ),
        )
        from .symmetric_gly import _symmetric_gly_geometry

        chemical, cartbonded = _symmetric_gly_geometry(
            self.chemical, self.scoring.cartbonded
        )
        return attr.evolve(
            self,
            chemical=chemical,
            scoring=attr.evolve(
                self.scoring,
                cartbonded=cartbonded,
                rama=attr.evolve(rama, uniq_id=rama.content_id()),
                omega_bbdep=attr.evolve(omega, uniq_id=omega.content_id()),
            ),
        )

    def create_stable_subset(
        self, desired_names: list[str], desired_variants: list[str]
    ) -> "ParameterDatabase":
        """Create a ParameterDatabase representing a subset of the
        RefinedResidueTypes in this PD's PatchedChemicalDatabase from a list
        of RRT names and patched with the given variants (identified by their
        display names) where the order in which RRTs will appear in the subset
        will be stable over time (as long as this source PCD is only accumulating
        new RRTs over time and not losing the RRTs that it starts with).

        """
        chem_db = self.chemical
        base_rts = {x.name: x for x in chem_db.residues if x.name == x.base_name}
        try:
            unpatched_residue_subset = [base_rts[name] for name in desired_names]
        except KeyError as error:
            raise ValueError(
                f"Unknown residue {error.args[0]!r} in chemical database subset"
            ) from None

        desired_variants = sorted(
            [x for x in chem_db.variants if x.display_name in desired_variants],
            key=lambda x: x.name,
        )

        chemical_db_subset = ChemicalDatabase(
            element_types=chem_db.element_types,
            atom_types=chem_db.atom_types,
            residues=unpatched_residue_subset,
            variants=desired_variants,
            # An alias whose target the subset kept still reads: dropping them
            # left the atomworks reader unable to resolve MSE to MET while the
            # default database resolved it, so the two disagreed on the same
            # file with neither raising. CanonicalOrdering filters again on the
            # residue types it ends up with.
            name3_aliases=tuple(
                alias
                for alias in chem_db.name3_aliases
                if alias.read_as in desired_names
            ),
        )
        patched_chemical_db_subset = PatchedChemicalDatabase.from_chem_db(
            chemical_db_subset
        )

        return type(self)(scoring=self.scoring, chemical=patched_chemical_db_subset)


def _inject_residue_params(
    param_db: ParameterDatabase,
    residue_types: list[RawResidueType],
    atom_types: Optional[list[AtomType]] = None,
    partial_charges: Optional[Mapping[str, dict[str, float]]] = None,
    cartbonded_params: Optional[Mapping[str, CartRes]] = None,
    variants: Optional[list] = None,
    connection_params: Optional[tuple[ConnectionCartRes, ...]] = None,
) -> ParameterDatabase:
    """Return a new ParameterDatabase with additional residue type data.

    This is the primary API for extending a database with ligand or custom
    residue types.  The input ``param_db`` is not modified.

    Args:
        param_db: Base database to extend.
        residue_types: New RawResidueType entries to add.
        atom_types: Optional new AtomType entries (deduplicated by name).
        partial_charges: Per-residue charge dicts ``{res_name: {atom: charge}}``.
        cartbonded_params: Per-residue CartRes ``{res_name: CartRes}``.
        connection_params: Complete length/angle records for named connection pairs.
        variants: Optional patches the new residues bring with them, applied
            alongside the database's own.

    Returns:
        A new frozen ParameterDatabase with the additional data.
    """
    new_atom_types = param_db.chemical.atom_types
    if atom_types:
        existing_names = {at.name for at in new_atom_types}
        deduped = [at for at in atom_types if at.name not in existing_names]
        if deduped:
            new_atom_types = (*new_atom_types, *deduped)

    # patching runs at db load
    # injected residues get all db variants applied here
    chemical = param_db.chemical
    if variants:
        # Attachments also patch partners already present in the database.
        chemical = attr.evolve(chemical, atom_types=new_atom_types)
        chemical = chemical.with_variants_applied(variants)
    new_patched = chemical.with_added_residues(residue_types, atom_types=new_atom_types)

    new_elec = param_db.scoring.elec
    if partial_charges:
        new_entries = tuple(
            PartialCharges(res=res, atom=atom, charge=charge)
            for res, charges in partial_charges.items()
            for atom, charge in charges.items()
        )
        new_elec = attr.evolve(
            new_elec,
            atom_charge_parameters=(*new_elec.atom_charge_parameters, *new_entries),
        )

    new_cart = param_db.scoring.cartbonded
    if cartbonded_params or connection_params:
        new_res_params = {**new_cart.residue_params, **(cartbonded_params or {})}
        new_connections = tuple(
            dict.fromkeys((*new_cart.connection_params, *(connection_params or ())))
        )
        # Scoring annotations are keyed by this content hash. Carrying the
        # old hash into an extended database can reuse another database's
        # bonded parameters on an already annotated block type or pose.
        new_cart = type(new_cart).from_cartres_dict(new_res_params, new_connections)

    new_scoring = attr.evolve(
        param_db.scoring,
        elec=new_elec,
        cartbonded=new_cart,
    )

    return attr.evolve(param_db, scoring=new_scoring, chemical=new_patched)


__all__ = []
