import math

import numpy
import pytest
from yaml import safe_load

from tmol_core.chemical import _is_metal_cluster, _metal_table
from tmol_core.data import chemical_directory

# The supported set, chosen against PDB entry counts. Asserted exactly so that
# adding or dropping an ion is a deliberate edit and not a drift.
EXPECTED_METALS = {
    ("Mg", 2),
    ("Ca", 2),
    ("Na", 1),
    ("K", 1),
    ("Mn", 2),
    ("Fe", 2),
    ("Fe", 3),
    ("Co", 2),
    ("Co", 3),
    ("Ni", 2),
    ("Cu", 1),
    ("Cu", 2),
    ("Zn", 2),
    ("Cd", 2),
    ("Hg", 2),
}

_ATOMIC_NUMBERS = {
    "Na": 11,
    "Mg": 12,
    "K": 19,
    "Ca": 20,
    "Mn": 25,
    "Fe": 26,
    "Co": 27,
    "Ni": 28,
    "Cu": 29,
    "Zn": 30,
    "Cd": 48,
    "Hg": 80,
}


def _metal_types(db):
    return [at for at in db.chemical.atom_types if at.is_metal]


def _donor_names(db):
    return {at.name for at in db.chemical.atom_types if at.is_metal_donor}


def _generated_ion_names():
    return {
        f"{i['name3']}_{g}" for i in _metal_table()["ions"] for g in i["geometries"]
    }


def _generated_cluster_names():
    with open(chemical_directory() / "metal_clusters.yaml") as infile:
        return {r["name"] for r in safe_load(infile)["residues"]}


def _pairwise_angles(vectors):
    return sorted(
        math.degrees(
            math.acos(
                max(
                    -1.0,
                    min(
                        1.0,
                        numpy.dot(vectors[i], vectors[j])
                        / (
                            numpy.linalg.norm(vectors[i])
                            * numpy.linalg.norm(vectors[j])
                        ),
                    ),
                )
            )
        )
        for i in range(len(vectors))
        for j in range(i + 1, len(vectors))
    )


def test_metal_atom_types_present(default_database):
    found = {(at.element, at.oxidation_state) for at in _metal_types(default_database)}
    assert found == EXPECTED_METALS


def test_metal_atom_types_are_fully_specified(default_database):
    elements = {el.name for el in default_database.chemical.element_types}
    for at in _metal_types(default_database):
        assert at.oxidation_state is not None, f"{at.name} has no oxidation state"
        assert at.oxidation_state > 0, f"{at.name} has a non-positive oxidation state"
        assert at.element in elements, f"{at.name} has an unknown element"


def test_only_metals_carry_an_oxidation_state(default_database):
    for at in default_database.chemical.atom_types:
        if not at.is_metal:
            assert (
                at.oxidation_state is None
            ), f"{at.name} is not a metal but declares an oxidation state"


def test_metal_elements_have_correct_atomic_numbers(default_database):
    elements = {
        el.name: el.atomic_number for el in default_database.chemical.element_types
    }
    for name, number in _ATOMIC_NUMBERS.items():
        assert elements[name] == number


def test_sulfur_donates_to_metals_without_accepting_hydrogen_bonds(default_database):
    # why is_metal_donor is not is_acceptor: thiolate and thioether sulfur donate
    #    to metals but are not hbond acceptors in Rosetta's typing
    by_name = {at.name: at for at in default_database.chemical.atom_types}
    for name in ("Sthio", "S"):
        assert by_name[name].is_metal_donor, f"{name} should donate to metals"
        assert not by_name[name].is_acceptor, (
            f"{name} is not an hbond acceptor; if that changed, revisit whether "
            "is_metal_donor still needs to be a separate flag"
        )


@pytest.mark.parametrize(
    "atom_type, donates",
    [
        # a protonated ring nitrogen has no lone pair to give
        ("NhisDDepro", True),
        ("NhisEDepro", True),
        ("NhisD", False),
        ("NhisE", False),
        # the thiolate and phenolate coordinate, the thiol and phenol do not
        ("Sthio", True),
        ("OOC", True),
        ("SH1", False),
        ("OHphenol", False),
        # nucleic acid phosphate, guanine O6 and base ring nitrogens; metals bind
        #    the non-bridging OOP, not the ester O5'/O3'
        ("OOP", True),
        ("Oet2", False),
        ("ObaccG", True),
        ("Obacc", True),
        ("Nbacc", True),
        ("OCbb", True),
        # fluoride in a metal cluster coordinates; carbon-bound fluorine does not
        ("Fion", True),
        ("F", False),
        # structure input drops HOH; the flag is for paths that keep waters
        ("Owat", True),
    ],
)
def test_metal_donor_atom_types(default_database, atom_type, donates):
    assert (atom_type in _donor_names(default_database)) == donates


def test_metal_donors_are_plausible_elements(default_database):
    for at in default_database.chemical.atom_types:
        if at.is_metal_donor:
            assert at.element in (
                "O",
                "N",
                "S",
                "F",
            ), f"{at.name} is an implausible donor"


def test_metals_are_not_donors(default_database):
    for at in default_database.chemical.atom_types:
        if at.is_metal:
            assert not at.is_metal_donor, f"{at.name} cannot coordinate itself"


def test_metal_ion_ideal_coords_rebuild_their_polyhedra(default_restype_set):
    """Each templated metal type's icoors rebuild its geometry's vertices (theta is the
    supplement of the bond angle), compared as pairwise angles since the fan may rotate.
    """
    vertices = {g["name"]: g["vertices"] for g in _metal_table()["geometries"]}
    checked = 0
    for restype in default_restype_set.residue_types:
        if not restype.metal_sites or not restype.metal_sites[0].site_virts:
            continue
        if _is_metal_cluster(restype):
            continue
        site = restype.metal_sites[0]
        target = vertices[site.geometry]
        if len(target) < 2:
            continue
        xyz = restype.ideal_coords
        metal = xyz[restype.atom_to_idx[site.metal_atom]]
        built = [xyz[restype.atom_to_idx[v]] - metal for v in site.site_virts]
        lengths = [numpy.linalg.norm(v) for v in built]

        assert all(
            length == pytest.approx(lengths[0], abs=1e-3) for length in lengths
        ), f"{restype.name}: sites sit at different distances"
        assert _pairwise_angles(built) == pytest.approx(
            _pairwise_angles(target), abs=1e-2
        ), f"{restype.name}: rebuilt geometry does not match its vertices"
        checked += 1
    assert checked, "no templated metal types were checked"


def test_metal_ion_block_types_are_loaded(default_database):
    metal_names = {at.name for at in _metal_types(default_database)}
    by_name = {r.name: r for r in default_database.chemical.residues}
    ions = _generated_ion_names()
    generated = [r for r in default_database.chemical.residues if r.name in ions]
    assert generated, "no generated metal ion residue types were loaded"

    for res in generated:
        assert len(res.metal_sites) == 1
        site = res.metal_sites[0]
        assert res.atoms[0].name == site.metal_atom, "the metal must be atom 0"
        assert res.atoms[0].atom_type in metal_names
        assert site.internal_satisfiers == (), "a free ion satisfies nothing itself"
        # every templated site is marked, so detection can fill all of them
        if site.n_free_sites is not None:
            assert len(site.site_virts) == site.n_free_sites
            assert len(site.site_connections) == site.n_free_sites
        else:
            assert site.site_virts == (), "untemplated ions get no site waters"
            assert site.site_connections, "untemplated ions still take donors"
        connections = {c.name: c for c in res.connections}
        for name in site.site_connections:
            assert connections[name].atom == site.metal_atom
            assert not connections[name].kinematic
    assert "ZN_tetrahedral" in by_name
    assert "CA_irregular" in by_name


def test_metal_cluster_block_types_are_loaded(default_database):
    # each metal's own atoms and its free sites together fill its geometry
    metal_names = {at.name for at in _metal_types(default_database)}
    names = _generated_cluster_names()
    clusters = [r for r in default_database.chemical.residues if r.name in names]
    assert {"SF4", "FES", "F3S"} <= {r.name for r in clusters}
    for res in clusters:
        types = {a.name: a.atom_type for a in res.atoms}
        connections = {c.name: c for c in res.connections}
        for site in res.metal_sites:
            assert types[site.metal_atom] in metal_names
            assert len(site.site_virts) == site.n_free_sites
            assert len(site.site_connections) == site.n_free_sites
            for name in site.site_connections:
                assert connections[name].atom == site.metal_atom


def test_every_metal_atom_has_its_nominal_elec_charge(default_database):
    # a missing charge raises at block-type setup; a free ion's metal carries
    # its oxidation state, and cluster atoms and site virtuals carry none
    charges = default_database.scoring.elec.atom_charge_parameters
    types = {at.name: at for at in default_database.chemical.atom_types}
    residues = [r for r in default_database.chemical.residues if r.metal_sites]
    generated = {r.name: {a.name: a.atom_type for a in r.atoms} for r in residues}
    free_ion = {r.name: not _is_metal_cluster(r) for r in residues}
    seen = {c.res for c in charges if c.res in generated}
    assert seen == set(generated), "some metal ion types have no charge entries"
    for c in charges:
        if c.res not in generated:
            continue
        at = types[generated[c.res][c.atom]]
        nominal = free_ion[c.res] and at.is_metal
        expected = float(at.oxidation_state) if nominal else 0.0
        assert c.charge == expected, (c.res, c.atom, c.charge)


def test_existing_residues_declare_no_metal_sites(default_database):
    # only the generated ion and cluster types may declare sites
    generated = _generated_ion_names() | _generated_cluster_names()
    for res in default_database.chemical.residues:
        if res.name in generated:
            continue
        assert res.metal_sites == (), f"{res.name} unexpectedly declares metal sites"
