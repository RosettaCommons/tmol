"""Symmetry of generated D-amino-acid types and optional glycine tables.

A D residue is the mirror image of its L form. Reflection preserves bond
lengths and bond angles and negates every dihedral, so the two forms must agree
on everything unsigned and disagree in sign on everything chiral.
"""

import attr
import cattr
import numpy
import pytest

from tmol_core.chemical import _l_base_name
from tmol_core.chemical.restypes import RefinedResidueType


def residues(param_db):
    return {r.name: r for r in param_db.chemical.residues}


def base_pairs(param_db):
    """(L, D) base residue type pairs, matched by the production L-name helper."""
    by_name = residues(param_db)
    return [
        (by_name[_l_base_name(rt)], rt)
        for _, rt in sorted(by_name.items())
        if rt.name == rt.base_name and rt.properties.polymer.sidechain_chirality == "d"
    ]


def ideal_coords(residue_type):
    refined = cattr.structure(cattr.unstructure(residue_type), RefinedResidueType)
    xyz = refined.compute_ideal_coords()
    return {ic.name: numpy.asarray(xyz[i]) for i, ic in enumerate(refined.icoors)}


def chiral_volume(coords):
    """Signed volume at CA; its sign is the residue's handedness."""
    n, ca, c, cb = (coords[a] for a in ("N", "CA", "C", "CB"))
    return float(numpy.dot(numpy.cross(n - ca, c - ca), cb - ca))


def test_every_chiral_l_residue_has_a_mirror(default_database) -> None:
    by_name = residues(default_database)
    mirrored = {l_rt.name for l_rt, _ in base_pairs(default_database)}
    unmirrored = [
        rt.name
        for rt in by_name.values()
        if rt.name == rt.base_name
        and rt.properties.polymer.sidechain_chirality == "l"
        and rt.name not in mirrored
    ]
    assert unmirrored == []
    # glycine is achiral, so it has no D form
    assert "DGLY" not in by_name


def test_d_residues_reference_their_l_form(default_database) -> None:
    for l_rt, d_rt in base_pairs(default_database):
        # backbone tables follow the l form's own reference, mirrored
        assert d_rt.rama_reference == (l_rt.rama_reference or l_rt.name)
        # the rotamer reference names the l form, or the mirror of the library
        #    it borrows
        borrowed = l_rt.dunbrack_reference not in (None, l_rt.base_name)
        assert d_rt.dunbrack_reference == (
            "D" + l_rt.dunbrack_reference if borrowed else l_rt.base_name
        )
        assert d_rt.reference_mirrored is True
        assert d_rt.properties.polymer.sidechain_chirality == "d"
        # the letter addresses the L base type; a D residue is written X[DALA]
        assert d_rt.one_letter_code is None


def test_d_residues_have_inverted_chirality(default_database) -> None:
    for l_rt, d_rt in base_pairs(default_database):
        left = chiral_volume(ideal_coords(l_rt))
        right = chiral_volume(ideal_coords(d_rt))
        assert left == pytest.approx(-right, abs=1e-9), l_rt.name


def test_d_residues_keep_the_l_bond_lengths(default_database) -> None:
    """Reflection is an isometry, so unsigned geometry must be untouched."""
    for l_rt, d_rt in base_pairs(default_database):
        left, right = ideal_coords(l_rt), ideal_coords(d_rt)
        for a, b, *_ in l_rt.bonds:
            assert numpy.linalg.norm(left[a] - left[b]) == pytest.approx(
                numpy.linalg.norm(right[a] - right[b]), abs=1e-6
            ), f"{l_rt.name} {a}-{b}"


def test_d_residues_share_the_l_partial_charges(default_database) -> None:

    def charges(res_name):
        return {
            p.atom: p.charge
            for p in default_database.scoring.elec.atom_charge_parameters
            if p.res == res_name
        }

    for l_rt, d_rt in base_pairs(default_database):
        assert charges(d_rt.name) == charges(l_rt.name), l_rt.name
        assert charges(l_rt.name), f"{l_rt.name} has no charges to compare"


def test_d_cartbonded_negates_only_the_impropers(default_database) -> None:
    """Impropers hold chirality; lengths, angles and torsions do not."""
    cart = default_database.scoring.cartbonded.residue_params
    compared = 0
    for l_rt, d_rt in base_pairs(default_database):
        if l_rt.name not in cart:
            continue
        compared += 1
        left, right = cart[l_rt.name], cart[d_rt.name]
        assert left.length_parameters == right.length_parameters
        assert left.angle_parameters == right.angle_parameters
        assert left.torsion_parameters == right.torsion_parameters
        assert len(left.improper_parameters) == len(right.improper_parameters)
        for li, ri in zip(left.improper_parameters, right.improper_parameters):
            assert (li.atm1, li.atm2, li.atm3, li.atm4) == (
                ri.atm1,
                ri.atm2,
                ri.atm3,
                ri.atm4,
            )
            assert ri.phi1 == pytest.approx(-li.phi1)
            assert (ri.k1, ri.k2, ri.k3) == (li.k1, li.k2, li.k3)
    assert compared > 15


def test_d_residues_take_termini_variants(default_database) -> None:
    by_base = {}
    for rt in default_database.chemical.residues:
        by_base.setdefault(rt.base_name, set()).add(rt.name)
    for name in ("DALA", "DPRO", "DHIS_POS"):
        assert {name, f"{name}:nterm", f"{name}:cterm"} <= by_base[name]


def test_l_base_name_resolves_d_forms_without_touching_dna(default_database) -> None:
    """The helper keys on chirality, not on a leading D in the name."""
    by_name = residues(default_database)

    def refined(name):
        return cattr.structure(cattr.unstructure(by_name[name]), RefinedResidueType)

    for l_name, d_name_ in (("ALA", "DALA"), ("CYD", "DCYD"), ("HIS_POS", "DHIS_POS")):
        assert _l_base_name(refined(d_name_)) == l_name
        assert _l_base_name(refined(l_name)) == l_name
    # a variant reports its base type's L name
    assert _l_base_name(refined("DALA:nterm")) == "ALA"
    # DNA residue types start with D but are not d-amino acids
    for name in ("DA", "DC", "DG", "DT"):
        assert _l_base_name(refined(name)) == name


def test_every_polymer_class_has_default_termini(default_database) -> None:
    """The mapping is derived, so a new residue type is covered without an edit."""
    from tmol_core.chemical.default import default_canonical_ordering

    co = default_canonical_ordering()
    mapping = co.restypes_default_termini_mapping
    polymer_classes = {
        rt.io_equiv_class
        for rt in default_database.chemical.residues
        if rt.properties.polymer.is_polymer
    }
    uncovered = [
        equiv
        for equiv in co.restype_io_equiv_classes
        if equiv not in mapping and equiv in polymer_classes
    ]
    assert uncovered == []
    assert mapping["DAL"] == ("nterm", "cterm")
    assert mapping["DA"] == ("na5prime", "na3prime")


def test_symmetric_gly_geometry_is_private_and_idempotent(default_database):
    source = default_database
    symmetric = source.with_symmetric_gly()
    repeated = symmetric.with_symmetric_gly()
    checked = 0
    for original, modified, twice in zip(
        source.chemical.residues,
        symmetric.chemical.residues,
        repeated.chemical.residues,
    ):
        if original.base_name != "GLY":
            assert original is modified is twice
            continue
        checked += 1
        old = {ic.name: ic for ic in original.icoors}
        new = {ic.name: ic for ic in modified.icoors}
        assert old["HA2"].d != old["HA3"].d
        mean = (old["HA2"].d + old["HA3"].d) / 2
        assert new["HA2"].d == new["HA3"].d == mean
        assert modified == twice
        xyz = ideal_coords(modified)
        normal = numpy.cross(xyz["N"] - xyz["CA"], xyz["C"] - xyz["CA"])
        normal /= numpy.linalg.norm(normal)
        first, second = (xyz[name] - xyz["CA"] for name in ("HA2", "HA3"))
        reflected = first - 2 * numpy.dot(first, normal) * normal
        numpy.testing.assert_allclose(reflected, second, atol=2e-6, rtol=0)
    assert checked >= 4  # base, N/C termini, and combined termini
    before = source.scoring.cartbonded
    after = symmetric.scoring.cartbonded
    assert before.hash != after.hash == repeated.scoring.cartbonded.hash
    assert before.connection_params is after.connection_params
    for name, record in before.residue_params.items():
        if name != "GLY":
            assert after.residue_params[name] is record
    old_pair = [
        p for p in before.residue_params["GLY"].length_parameters if "HA" in p.atm2
    ]
    pair = [p for p in after.residue_params["GLY"].length_parameters if "HA" in p.atm2]
    assert old_pair[0].x0 != old_pair[1].x0
    assert pair[0].x0 == pair[1].x0 == pytest.approx(sum(p.x0 for p in old_pair) / 2)


def test_symmetric_gly_averages_private_unequal_force_constants(default_database):
    from tmol_core.database.cartbonded import CartBondedDatabase

    original = default_database.scoring.cartbonded
    params = dict(original.residue_params)
    gly = params["GLY"]
    params["GLY"] = attr.evolve(
        gly,
        length_parameters=tuple(
            attr.evolve(p, K=2 * p.K) if p.atm2 == "HA2" else p
            for p in gly.length_parameters
        ),
    )
    private = attr.evolve(
        default_database,
        scoring=attr.evolve(
            default_database.scoring,
            cartbonded=CartBondedDatabase.from_cartres_dict(params),
        ),
    ).with_symmetric_gly()
    pair = [
        p
        for p in private.scoring.cartbonded.residue_params["GLY"].length_parameters
        if p.atm2 in ("HA2", "HA3")
    ]
    assert pair[0].K == pair[1].K == 495

    def energy(a, b):
        return sum(p.K * (length - p.x0) ** 2 for p, length in zip(pair, (a, b)))

    for first, second in ((1.08, 1.11), (1.1, 1.0)):
        assert energy(first, second) == pytest.approx(energy(second, first))
