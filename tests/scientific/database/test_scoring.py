"""Validate lookup names and coverage in the frontend scoring databases."""

import itertools
import time
from concurrent.futures import ThreadPoolExecutor

import attr

from tmol_core.scoring.cartbonded import CROSS_RES_PREFIX
from tmol_core.scoring.elec import count_pair_table, representative_mapping_for_block


def test_concurrent_first_load_is_shared_per_database_class(api, default_database):
    class FreshDatabase(api.ParameterDatabase):
        @classmethod
        def _from_file_with_chemical(cls, path, patched_chemdb):
            time.sleep(0.01)  # Release the GIL as a real file read would.
            return object()

    with ThreadPoolExecutor(max_workers=4) as pool:
        instances = list(pool.map(lambda _: FreshDatabase.get_default(), range(4)))
    assert instances[0] is not default_database
    assert all(db is instances[0] for db in instances)


def test_hbond_mapper_arguments_and_lazy_defaults(api, default_database):
    db = default_database.scoring.hbond
    donors, acceptors = db.donor_type_mapper, db.acceptor_type_mapper
    copy = api.database.scoring.HBondDatabase(
        db.global_parameters,
        db.donor_atom_types,
        db.donor_type_params,
        donors,
        db.acceptor_atom_types,
        db.acceptor_type_params,
        acceptors,
        db.pair_parameters,
        db.polynomial_parameters,
    )
    assert copy.donor_type_mapper is donors is db.donor_type_mapper
    assert copy.acceptor_type_mapper is acceptors is db.acceptor_type_mapper
    assert copy.pair_parameters is db.pair_parameters
    # A changed table must not inherit the automatically derived lookup.
    changed = attr.evolve(db, donor_atom_types=(), acceptor_atom_types=())
    assert changed.donor_type_mapper.empty and changed.acceptor_type_mapper.empty
    assert not donors.empty and not acceptors.empty


def test_hbond_defs(default_database):
    db = default_database.scoring.hbond

    atom_types = {t.name: t for t in default_database.chemical.atom_types}

    # All donor types have unique names, every defined atom has a valid donor
    # type, an atom type defined in the chemical database, and that atom
    # type is flagged as a donor.
    donor_types = {t.name: t for t in db.donor_type_params}
    assert len(donor_types) == len(db.donor_type_params), "donor types not unique."

    for dt in db.donor_type_params:
        assert dt.weight

    for da in db.donor_atom_types:
        assert da.donor_type in donor_types
        assert da.d in atom_types
        assert atom_types[da.d].is_donor

    # All acceptor types have unique names, every defined atom has a valid
    # acceptor type, non-none hybridization, an atom type defined in the
    # chemical database, and the atom is flagged as is_acceptor with a
    # hybridization state.
    acceptor_types = {t.name: t for t in db.acceptor_type_params}
    assert len(acceptor_types) == len(
        db.acceptor_type_params
    ), "acceptor types not unique."
    for at in db.acceptor_type_params:
        assert at.weight

    for da in db.acceptor_atom_types:
        assert da.acceptor_type in acceptor_types
        assert da.a in atom_types
        assert atom_types[da.a].is_acceptor
        assert atom_types[da.a].acceptor_hybridization is not None

    # All polynomial parameters have unique names.
    poly_params = {p.name: p for p in db.polynomial_parameters}
    assert len(poly_params) == len(db.polynomial_parameters)

    # Every set of pair parameters defines references defined donor/acceptor
    # types and polynomal params
    for pair in db.pair_parameters:
        assert pair.donor_type in donor_types
        assert pair.acceptor_type in acceptor_types

        assert pair.AHdist in poly_params
        assert pair.cosAHD in poly_params
        assert pair.cosBAH in poly_params

    # Pair params are defined for every donor/acceptor pair.
    pair_params = {(p.donor_type, p.acceptor_type): p for p in db.pair_parameters}
    assert len(pair_params) == len(db.pair_parameters)
    for d, a in itertools.product(donor_types, acceptor_types):
        assert (d, a) in pair_params


def test_ljlk_defs(default_database):
    names = [row.name for row in default_database.scoring.ljlk.atom_type_parameters]
    assert len(set(names)) == len(names), "Duplicate LJ/LK atom type"
    assert set(names) <= {atom.name for atom in default_database.chemical.atom_types}


def test_rama(default_database):
    rama = default_database.scoring.rama
    tables = {row.table_id for row in rama.rama_tables}
    rules = {row.table_id for row in rama.rama_lookup}
    assert rules <= tables
    symmetric = default_database.with_symmetric_gly().scoring.rama
    assert tables <= rules | {row.table_id for row in symmetric.rama_lookup}


_CART_GROUPS = [
    ("length_parameters", 2),
    ("angle_parameters", 3),
    ("torsion_parameters", 4),
    ("improper_parameters", 4),
    ("hxltorsion_parameters", 4),
]

# Centroid, virtual and connection placeholders.
INERT_ATOMS = {"CEN", "NV", "Vrt", "CN"}


def _cart_rows(cartbonded):
    for res, params in cartbonded.residue_params.items():
        for group, natoms in _CART_GROUPS:
            for row in getattr(params, group):
                if getattr(row, "K", None) == 0:  # Disulfide placeholders
                    continue
                atoms = [
                    getattr(row, f"atm{i}")
                    for i in range(1, natoms + 1)
                    if getattr(row, f"atm{i}", None) is not None
                ]
                yield res, group, atoms


# groups the kernel resolves by joining one residue's path to the partner's
PATH_JOIN_GROUPS = {"length_parameters", "angle_parameters", "torsion_parameters"}


def test_cross_marked_atoms_form_a_trailing_run(default_database):
    """A path-join row's atoms across a connection are contiguous at one end.

    Impropers are exempt: their four atoms are not a bonded path, so the atom
    across the connection sits wherever the geometry puts it.
    """
    cartbonded = default_database.scoring.cartbonded
    for res, group, atoms in _cart_rows(cartbonded):
        if group not in PATH_JOIN_GROUPS:
            continue
        marked = [a.startswith(CROSS_RES_PREFIX) for a in atoms]
        if not any(marked):
            continue
        first = marked.index(True)
        assert all(marked[first:]), f"{res} {group} {atoms}: cross atoms not trailing"


def test_cross_marked_impropers_name_their_centre_locally(default_database):
    """A cross-marked improper is centred on one residue's connection atom.

    The enumeration takes that atom and two local neighbours and reaches across
    for the third, so the centre -- atm3, by the improper convention -- must be
    the unmarked side and exactly one atom may carry the marker. Marking the
    centre instead leaves the row unreachable, which scores zero in silence.
    """
    cartbonded = default_database.scoring.cartbonded
    for res, params in cartbonded.residue_params.items():
        for row in params.improper_parameters:
            atoms = [row.atm1, row.atm2, row.atm3, row.atm4]
            marked = [a.startswith(CROSS_RES_PREFIX) for a in atoms]
            if not any(marked):
                continue
            assert sum(marked) == 1, f"{res} improper {atoms}: expected one cross atom"
            assert not marked[2], f"{res} improper {atoms}: centre must be local"


def _bond_paths(database):
    # The same covalent path is reachable in both directions.
    return {
        residue.name: {
            (u, v) for a, b, *_ in residue.bonds for u, v in ((a, b), (b, a))
        }
        for residue in database.chemical.residues
    }


def test_residue_parameters_match_a_bonded_variant(default_database):
    # Terminal patches can supply atoms. Distinct His tautomers and disulfide
    # variants cannot borrow each other's hydrogens.
    bonds = _bond_paths(default_database)
    variants = {}
    for residue in default_database.chemical.residues:
        variants.setdefault(residue.base_name, []).append(bonds[residue.name])
    for res, group, atoms in _cart_rows(default_database.scoring.cartbonded):
        if res == "wildcard" or INERT_ATOMS.intersection(atoms):
            continue
        if group == "improper_parameters":
            path = {(atoms[2], atoms[i]) for i in (0, 1, 3)}
        else:
            path = set(itertools.pairwise(atoms))
        assert any(path <= bs for bs in variants[res]), (res, group, atoms)


def test_wildcard_intra_rows_are_realizable(default_database):
    bonds = _bond_paths(default_database)
    for res, group, atoms in _cart_rows(default_database.scoring.cartbonded):
        if res != "wildcard" or group not in ("length_parameters", "angle_parameters"):
            continue
        if any(
            a.startswith(CROSS_RES_PREFIX) for a in atoms
        ) or INERT_ATOMS.intersection(atoms):
            continue
        path = set(itertools.pairwise(atoms))
        assert any(path <= bs for bs in bonds.values()), (group, atoms)


def test_cross_rows_are_not_realizable_intra(default_database):
    bonds = _bond_paths(default_database)
    for res, group, atoms in _cart_rows(default_database.scoring.cartbonded):
        if any(a.startswith(CROSS_RES_PREFIX) for a in atoms):
            path = set(itertools.pairwise(a.lstrip(CROSS_RES_PREFIX) for a in atoms))
            for name, bs in bonds.items():
                assert (
                    not path <= bs
                ), f"{res} {group} {atoms} also match an intra path in {name}"


def test_default_count_pair_rows_have_unique_charged_atoms(default_database):
    elec = default_database.scoring.elec
    charges = {(r.res, r.atom) for r in elec.atom_charge_parameters}
    outer = {(r.res, r.atm_outer) for r in elec.atom_cp_reps_parameters}
    assert len(charges) == len(elec.atom_charge_parameters)
    assert len(outer) == len(elec.atom_cp_reps_parameters)
    # A tautomer or terminal proton must exist in the same charge table.
    assert outer <= charges


def test_protonated_histidine_count_pair_representatives(default_database):
    db = default_database
    reps = count_pair_table(db.scoring.elec)
    for rt in db.chemical.residues:
        if rt.base_name not in ("HIS_POS", "DHIS_POS"):
            continue
        atoms = [a.name for a in rt.atoms]
        mapping = representative_mapping_for_block(rt, reps)
        # Both ring protons are present. Terminal patches change the available
        # backbone representatives, with ties resolved in atom order.
        for inner, candidates in (
            ("ND1", {"HD1"}),
            ("NE2", {"HE2"}),
            ("N", {"H", "H1", "H2", "H3"}),
            ("C", {"O", "OXT"}),
        ):
            expected = max(i for i, name in enumerate(atoms) if name in candidates)
            assert mapping[atoms.index(inner)] == expected, (rt.name, inner)
