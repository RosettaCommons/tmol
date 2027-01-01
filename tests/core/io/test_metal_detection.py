import types

import biotite.structure as struc
import numpy
import pytest

from tests.core.io.metal import IONS, VERTICES, place
from tests.data import data_path
from tmol_core.chemical import (
    _ideal_distances,
    _is_metal_cluster,
    _metal_geometry_variant_index,
    _metal_table,
    _special_case_variant_index,
)
from tmol_core.chemical.default import (
    default_canonical_ordering,
    default_patched_chemical_database,
)
from tmol_core.io import atom_array_from_file
from tmol_core.io.metal_detection import (
    MetalSiteAssignment,
    _assign_one,
    _build_canonical_metal_tables,
    _gather_candidates,
    find_metal_geometries,
)
from tmol_core.io.protonation import select_protonation_variants_host


@pytest.fixture(scope="module")
def tables():
    return _build_canonical_metal_tables(
        default_canonical_ordering(),
        default_patched_chemical_database(),
        _metal_table(),
    )


def find(residues, **kwargs):
    co = default_canonical_ordering()
    index_of = co.restype_io_equiv_classes.index
    res_types = numpy.array([[index_of(n) for n, _ in residues]], dtype=numpy.int32)
    coords = numpy.full(
        (1, len(residues), co.max_n_canonical_atoms, 3), numpy.nan, dtype=numpy.float32
    )
    for i, (name, atoms) in enumerate(residues):
        for atom, xyz in atoms.items():
            coords[0, i, co.restypes_atom_index_mapping[name][atom]] = xyz
    return find_metal_geometries(
        co, default_patched_chemical_database(), res_types, coords, **kwargs
    )


def _seven_zinc_contacts():
    donors = place(VERTICES["octahedral"] + [[1.0, 1.0, 1.0]], 2.03)
    donors[6] *= 1.2
    return donors


def _present(co, residues):
    chemistry = default_patched_chemical_database()
    elements = {at.name: at.element for at in chemistry.atom_types}
    present = numpy.zeros((1, len(residues), co.max_n_canonical_atoms), dtype=bool)
    for i, (name, hydrogens) in enumerate(residues):
        index = co.restypes_atom_index_mapping[name]
        for res in chemistry.residues:
            if res.io_equiv_class == name:
                for a in res.atoms:
                    if a.name in index and elements.get(a.atom_type) != "H":
                        present[0, i, index[a.name]] = True
        for h in hydrogens:
            present[0, i, index[h]] = True
    return present


def test_missing_donor_element_falls_back_rather_than_raising():
    radii = _metal_table()["donor_radii"]
    zn_dists = _ideal_distances(IONS["Zn", 2], radii)
    keep, _ = _gather_candidates(
        numpy.zeros(3), place([[1, 0, 0]], 2.0), ["Se"], zn_dists, 0.55
    )
    assert len(keep) == 1


def test_derived_distances_fill_only_what_was_not_measured():
    radii = _metal_table()["donor_radii"]
    ca_ion = IONS["Ca", 2]
    ca_dists = _ideal_distances(ca_ion, radii)
    assert ca_dists["O"] == ca_ion["distances"]["O"] and "S" not in ca_ion["distances"]
    assert ca_dists["S"] == pytest.approx(ca_ion["ionic_radius"] + 1.549, abs=1e-3)


def test_candidates_are_gathered_without_reference_to_geometry():
    radii = _metal_table()["donor_radii"]
    zn_dists = _ideal_distances(IONS["Zn", 2], radii)
    xyz = numpy.array([[2.03, 0, 0], [2.45, 0, 0], [2.70, 0, 0], [4.0, 0, 0]])
    keep, excess = _gather_candidates(numpy.zeros(3), xyz, ["O"] * 4, zn_dists, 0.55)
    assert list(keep) == [0, 1] and excess[0] < excess[1]


@pytest.mark.parametrize(
    "ion, donors, element, geometry, expected",
    [
        pytest.param(
            ("Zn", 2),
            place(VERTICES["tetrahedral"], 2.03),
            "N",
            None,
            dict(geometry="tetrahedral", n_donors=4, n_open_sites=0),
            id="clean_tetrahedral_zinc",
        ),
        pytest.param(
            ("Mg", 2),
            place([[0, 0, 1]], 2.07),
            "O",
            None,
            dict(geometry="octahedral", n_donors=1, n_open_sites=5),
            id="magnesium_with_one_donor",
        ),
        pytest.param(
            ("Ca", 2),
            place([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1]], 2.34),
            "O",
            None,
            dict(
                geometry=None, how_chosen="untemplated", n_donors=5, n_open_sites=None
            ),
            id="untemplated_calcium",
        ),
        pytest.param(
            ("Zn", 2),
            place(VERTICES["trigonal_bipyramidal"], 2.03),
            "N",
            None,
            dict(geometry="trigonal_bipyramidal", n_donors=5, rejected=()),
            id="fifth_donor_promotes_zinc",
        ),
        pytest.param(
            ("Zn", 2),
            _seven_zinc_contacts(),
            "N",
            None,
            dict(geometry="octahedral", n_donors=6, rejected=(6,)),
            id="seventh_donor_drops_the_weakest",
        ),
        pytest.param(
            ("Zn", 2),
            place(VERTICES["tetrahedral"], 2.03),
            "N",
            "octahedral",
            dict(geometry="octahedral", how_chosen="declared", n_open_sites=2),
            id="declared_geometry_overrides_inference",
        ),
        pytest.param(
            ("Cu", 2),
            place(VERTICES["square_planar"], 1.99),
            "N",
            None,
            dict(geometry="square_planar"),
            id="square_planar_copper_is_not_tetrahedral",
        ),
        pytest.param(
            ("Zn", 2),
            numpy.zeros((0, 3)),
            "N",
            None,
            dict(geometry=None, n_donors=0),
            id="isolated_metal",
        ),
    ],
)
def test_assign_one(ion, donors, element, geometry, expected):
    got = _assign_one(
        numpy.zeros(3),
        IONS[ion],
        donors,
        [element] * len(donors),
        _metal_table(),
        geometry=geometry,
    )
    assert isinstance(got, MetalSiteAssignment)
    assert {name: getattr(got, name) for name in expected} == expected
    if got.geometry is not None:
        sites = got.vertex_for_donor
        assert len(set(sites)) == len(sites) == got.n_donors
        assert set(sites) <= set(range(len(VERTICES[got.geometry])))


def test_every_supported_ion_is_found_in_the_canonical_ordering(tables):
    co = default_canonical_ordering()
    assert {co.restype_io_equiv_classes[i] for i in tables.ion_for_class} == {
        ion["name3"] for ion in _metal_table()["ions"]
    }


def test_the_metal_atom_index_points_at_the_metal(tables):
    co = default_canonical_ordering()
    chemistry = default_patched_chemical_database()
    metal_atom = {
        res.io_equiv_class: res.metal_sites[0].metal_atom
        for res in chemistry.residues
        if res.metal_sites
    }
    for cls, index in tables.metal_atom_index.items():
        name3 = co.restype_io_equiv_classes[cls]
        assert co.restypes_ordered_atom_names[name3][index] == metal_atom[name3]


def test_deprotonated_forms_are_never_the_default_variant():
    chemistry = default_patched_chemical_database()
    for res in chemistry.residues:
        if res.base_name in ("CYS_DEP", "TYR_DEP", "DCYS_DEP", "DTYR_DEP"):
            assert _special_case_variant_index(res) != 0, res.name


def test_the_metal_atom_is_named_by_element_not_component():
    chemistry = default_patched_chemical_database()
    element_of = {t.name: t.element for t in chemistry.atom_types}
    for res in chemistry.residues:
        if not _is_metal_cluster(res):
            type_of = {a.name: a.atom_type for a in res.atoms}
            for site in res.metal_sites:
                assert site.metal_atom == element_of[type_of[site.metal_atom]].upper()


@pytest.mark.parametrize(
    "res, atom, element",
    [
        ("ASP", "OD1", "O"),
        ("HIS", "ND1", "N"),
        ("HIS", "NE2", "N"),
        ("CYS", "SG", "S"),
        ("TYR", "OH", "O"),
        ("ALA", "O", "O"),
        ("ALA", "CB", ""),
        ("G", "OP1", "O"),
        ("HOH", "O", "Owat"),
    ],
)
def test_donor_elements_are_tabulated(tables, res, atom, element):
    co = default_canonical_ordering()
    row = co.restype_io_equiv_classes.index(res)
    col = co.restypes_atom_index_mapping[res][atom]
    assert tables.donor_element[row, col] == element


@pytest.mark.parametrize(
    "res, atom, hydrogens",
    [
        ("CYS", "SG", {"HG"}),
        ("TYR", "OH", {"HH"}),
        ("HIS", "NE2", {"HE2"}),
    ],
)
def test_a_donor_holding_its_hydrogen_is_known_by_that_hydrogen(
    tables, res, atom, hydrogens
):
    co = default_canonical_ordering()
    idx = co.restypes_atom_index_mapping[res]
    names = co.restypes_ordered_atom_names[res]
    row = tables.donor_hydrogens[co.restype_io_equiv_classes.index(res), idx[atom]]
    assert {names[h] for h in row.tolist() if h >= 0} == hydrogens


@pytest.mark.parametrize(
    "res, atom, hydrogen, donates",
    [
        ("SER", "OG", "HG", True),
        ("THR", "OG1", "HG1", True),
        ("CYS", "SG", "HG", False),
        ("TYR", "OH", "HH", False),
    ],
)
def test_a_hydroxyl_donates_with_its_hydrogen_and_a_thiol_or_phenol_does_not(
    res, atom, hydrogen, donates
):
    co = default_canonical_ordering()
    donor = (1, co.restypes_atom_index_mapping[res][atom])
    heavy = {atom: [2.2, 0.0, 0.0]}
    for atoms in (heavy, {**heavy, hydrogen: [2.6, 0.9, 0.0]}):
        _, ((_, got),) = find([("ZN", {"ZN": [0.0, 0.0, 0.0]}), (res, atoms)])
        assert (donor in got.donor_atoms) == (donates or hydrogen not in atoms)


@pytest.mark.parametrize(
    "hydrogens, donates",
    [
        ((), True),
        (("HZ1",), True),
        (("HZ1", "HZ2"), True),
        (("HZ3",), False),
        (("HZ1", "HZ2", "HZ3"), False),
    ],
)
@pytest.mark.parametrize("allow_deprotonation", [False, True])
def test_neutral_lysine_hydrogens_preserve_metal_donation(
    hydrogens, donates, allow_deprotonation
):
    co = default_canonical_ordering()
    donor = (1, co.restypes_atom_index_mapping["LYS"]["NZ"])
    atoms = {"NZ": [2.2, 0.0, 0.0]}
    atoms.update({name: [2.6, 0.9, 0.1 * i] for i, name in enumerate(hydrogens)})
    _, ((_, got),) = find(
        [("ZN", {"ZN": [0.0, 0.0, 0.0]}), ("LYS", atoms)],
        protonated_donors=numpy.array([[False, allow_deprotonation]]),
    )
    assert (donor in got.donor_atoms) == (donates or allow_deprotonation)


def test_geometry_is_carried_as_a_res_type_variant():
    asp = {"OD1": [2.03, 0.0, 0.0], "OD2": [0.0, 2.03, 0.0]}
    variants, ((_, got),) = find([("ZN", {"ZN": [0.0, 0.0, 0.0]}), ("ASP", asp)])
    assert variants[0, 1] == 0 and got.n_donors == 2
    assert int(variants[0, 0]) == _metal_geometry_variant_index(got.geometry)
    assert got.geometry in IONS["Zn", 2]["geometries"]


@pytest.mark.parametrize(
    "metal, geometries, expected",
    [
        pytest.param(
            "ZN", {(0, 0): "octahedral"}, "octahedral", id="declared_geometry"
        ),
        pytest.param("MG", None, "octahedral", id="nothing_nearby"),
    ],
)
def test_a_lone_metal_takes_its_declared_or_default_geometry(
    metal, geometries, expected
):
    v, _ = find([(metal, {metal: [0.0, 0.0, 0.0]})], geometries=geometries)
    assert int(v[0, 0]) == _metal_geometry_variant_index(expected)


def test_a_disulfide_cysteine_is_not_a_donor_candidate():
    co = default_canonical_ordering()
    cys_site = [("ZN", {"ZN": [0.0, 0.0, 0.0]}), ("CYS", {"SG": [2.3, 0.0, 0.0]})]
    _, free = find(cys_site)
    ((_, got),) = free
    assert got.donor_atoms == ((1, co.restypes_atom_index_mapping["CYS"]["SG"]),)
    _, bonded = find(cys_site, excluded_donor_residues=numpy.array([[False, True]]))
    ((_, got),) = bonded
    assert got.donor_atoms == ()


def test_declared_connections_preserve_site_order_and_gaps():
    from tmol_core.io.canonical import declared_metal_connections

    rec = types.SimpleNamespace
    metal_rt = rec(
        metal_sites=[
            rec(site_connections=("site2", "site1")),
            rec(site_connections=("site0",)),
        ],
        connection_to_cidx={"site0": 0, "site1": 1, "site2": 2},
    )
    partner = rec(io_equiv_class="X", connections=[rec(atom="A"), rec(atom="B")])
    ordering = rec(restypes_atom_index_mapping={"X": {"A": 7, "B": 3}})
    conns = numpy.full((1, 2, 3, 2), -1, dtype=numpy.int32)
    conns[0, 0, 0], conns[0, 0, 2] = (1, 0), (1, 1)
    assert list(
        declared_metal_connections(
            ordering, [metal_rt, partner], numpy.array([[0, 1]]), conns, 0, 0
        )
    ) == [(0, 0, 0, 1, 3), (0, 0, 2, 1, 7)]


@pytest.mark.parametrize(
    "metal, element, ox, res, hydrogens, coordinating, preset, expected_base",
    [
        ("ZN", "Zn", 2, "HIS", (), "NE2", False, "HIS_D"),
        ("ZN", "Zn", 2, "HIS", (), "ND1", False, "HIS"),
        ("ZN", "Zn", 2, "CYS", (), "SG", False, "CYS_DEP"),
        ("ZN", "Zn", 2, "TYR", (), "OH", False, "TYR_DEP"),
        ("ZN", "Zn", 2, "SER", (), "OG", False, "SER"),
        ("ZN", "Zn", 2, "ASP", (), "OD1", False, "ASP"),
        ("ZN", "Zn", 2, "CYS", ("H", "HA", "HB2", "HB3"), None, False, "CYS_DEP"),
        ("ZN", "Zn", 2, "CYS", ("H", "HA", "HB2", "HB3", "HG"), "SG", False, "CYS"),
        (
            "ZN",
            "Zn",
            2,
            "TYR",
            ("H", "HA", "HB2", "HB3", "HD1", "HD2", "HE1", "HE2"),
            None,
            False,
            "TYR_DEP",
        ),
        (
            "ZN",
            "Zn",
            2,
            "HIS",
            ("H", "HA", "HB2", "HB3", "HD1", "HD2", "HE1"),
            "NE2",
            True,
            "HIS_D",
        ),
        (
            "ZN",
            "Zn",
            2,
            "HIS",
            ("H", "HA", "HB2", "HB3", "HD2", "HE1", "HE2"),
            None,
            True,
            "HIS",
        ),
        ("NA", "Na", 1, "TYR", (), "OH", False, "TYR"),
        ("NA", "Na", 1, "CYS", (), "SG", False, "CYS"),
        ("MG", "Mg", 2, "CYS", (), "SG", False, "CYS"),
        ("MG", "Mg", 2, "HIS", (), "NE2", False, "HIS_D"),
        ("NA", "Na", 1, "SER", (), "OG", False, "SER"),
    ],
)
def test_protonation_variant_follows_coordination_metal_and_hydrogens(
    metal, element, ox, res, hydrogens, coordinating, preset, expected_base
):
    co = default_canonical_ordering()
    index_of = co.restype_io_equiv_classes.index
    res_types = numpy.array([[index_of(metal), index_of(res)]], dtype=numpy.int32)
    chemistry = default_patched_chemical_database()
    expected = next(r for r in chemistry.residues if r.name == expected_base)
    variants = numpy.zeros_like(res_types)
    if preset:
        variants[0, 1] = _special_case_variant_index(expected)
    given = variants.copy()
    assignments = []
    if coordinating is not None:
        j = co.restypes_atom_index_mapping[res][coordinating]
        assignments = [
            (
                (0, 0),
                MetalSiteAssignment(
                    metal=0,
                    element=element,
                    oxidation_state=ox,
                    geometry="tetrahedral",
                    how_chosen="declared",
                    donors=(0,),
                    vertex_for_donor=(0,),
                    n_open_sites=3,
                    donor_atoms=((1, j),),
                ),
            )
        ]
    got = select_protonation_variants_host(
        co,
        chemistry,
        res_types,
        variants,
        _present(co, [(metal, ()), (res, hydrogens)]),
        assignments,
    )
    assert int(got[0, 1]) == _special_case_variant_index(expected)
    assert numpy.array_equal(variants, given)


@pytest.mark.parametrize(
    "path, metal, read, not_read",
    [
        ("metal_fixtures/cu_zn_sod_3f7l", (201, "CU"), {44, 46, 118}, set()),
        ("metal_fixtures/clf_nitrogenase_7adr", (501, "FE6"), {115}, set()),
        ("sweep_regressions/metalc_alternate_3p1o", (237, "MG"), {89}, {86}),
    ],
)
def test_metalc_rows_bind_the_conformer_they_name(path, metal, read, not_read):
    structure = atom_array_from_file(data_path(f"{path}.cif.zst"))
    bonds = structure.bonds.as_array()
    bonds = bonds[bonds[:, 2] == struc.BondType.COORDINATION, :2]
    at = numpy.flatnonzero(
        (structure.res_id == metal[0]) & (structure.atom_name == metal[1])
    )
    partners = bonds[numpy.isin(bonds, at).any(axis=1)].ravel()
    donors = {int(structure.res_id[p]) for p in partners[~numpy.isin(partners, at)]}
    assert read <= donors and not not_read & donors
