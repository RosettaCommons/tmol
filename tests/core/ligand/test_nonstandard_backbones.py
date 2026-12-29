from __future__ import annotations

import logging

import attr
import biotite.structure as struc
import biotite.structure.info as info
import numpy
import pytest

from tmol_core.chemical.default import default_patched_chemical_database
from tmol_core.chemical.restypes import _bond_type
from tmol_core.io import cif as _cif
from tmol_core.ligand import _polymer_profile
from tmol_core.ligand._detect import _with_resolved_coordinates
from tmol_core.ligand._polymer_builder import _adjacency, _turnable_bonds
from tmol_core.ligand._polymer_profile import (
    _completed_connection_atoms,
    _profile_for_atom_array,
    _warn_terminal_ambiguity,
)
from tmol_core.ligand._rotamer_reference import _graph_from_residue_type

from ._components import (
    BACKBONE_CLASSES,
    TRUNCATED,
    adjacency,
    internal_residue,
    ncaa_structure,
    terminal_residue,
)


def _heavy_only(atom_array):
    return atom_array[~numpy.isin(atom_array.element, ("H", "D"))]


def test_numeric_bond_orders_preserve_rotatable_and_rigid_bonds():
    chem = default_patched_chemical_database()
    types = {a.name: a for a in chem.atom_types}

    def mobility(residue):
        graph = _graph_from_residue_type(residue, types)
        hydrogens = {n for n, el in graph.element.items() if el == "H"}
        return graph.rigid, _turnable_bonds(
            residue.bonds, _adjacency(residue.bonds), hydrogens
        )

    for residue in chem.residues:
        if not residue.properties.polymer.mainchain_atoms:
            continue
        numeric = tuple(
            (a, b, int(_bond_type(order)), *flags)
            for a, b, order, *flags in residue.bonds
        )
        assert mobility(attr.evolve(residue, bonds=numeric)) == mobility(
            residue
        ), residue.name


def test_every_class_is_reachable():
    for code in BACKBONE_CLASSES:
        res = internal_residue(code)
        assert (
            res.array_length() > 0
            and res.bonds is not None
            and res.bonds.get_bond_count() > 0
        ), code


def test_the_amide_nitrogen_rule_separates_proline_from_n_methyl() -> None:
    def exocyclic_n_substituents(code):
        arr = internal_residue(code)
        adj = adjacency(arr)
        element = {str(n): str(e) for n, e in zip(arr.atom_name, arr.element)}
        out = []
        for sub in adj.get("N", ()):
            if element.get(sub) == "H" or sub == "CA":
                continue
            seen, stack, reaches = {"N"}, [sub], False
            while stack:
                cur = stack.pop()
                if cur == "CA":
                    reaches = True
                    break
                if cur not in seen:
                    seen.add(cur)
                    stack.extend(adj.get(cur, ()))
            if not reaches:
                out.append(sub)
        return out

    assert exocyclic_n_substituents("HYP") == []
    assert exocyclic_n_substituents("AC5") == []
    assert exocyclic_n_substituents("MLE") == ["CN"]
    assert exocyclic_n_substituents("SAR") == ["CN"]


@pytest.mark.parametrize(
    "code, conn, expected",
    [
        ("SAR", "C", ("N", "CA", "C")),
        ("FGA", "N", ("N", "CA", "C")),
        ("ACB", "N", ("N", "CA", "C")),
    ],
)
def test_a_terminal_residue_finds_its_other_end(code, conn, expected) -> None:
    profile = _profile_for_atom_array(terminal_residue(code, conn), frozenset({conn}))
    assert profile is not None and profile.mainchain_atoms == expected


def test_an_ambiguous_terminal_residue_is_reported_once(caplog) -> None:
    asn = terminal_residue("ASN", "C")
    _warn_terminal_ambiguity.cache_clear()
    with caplog.at_level(logging.WARNING, logger="tmol_core.ligand._polymer_profile"):
        for _ in range(3):
            assert _completed_connection_atoms(asn, frozenset({"C"})) == frozenset(
                {"C", "N"}
            )
    assert (
        sum("seen only at a chain terminus" in r.message for r in caplog.records) == 1
    )


def test_a_terminal_residue_is_completed_under_an_unknown_name() -> None:
    unknown = terminal_residue("SAR", "C")
    unknown.res_name[:] = "X_"
    assert _completed_connection_atoms(unknown, frozenset({"C"})) == frozenset(
        {"N", "C"}
    )


def test_heavy_only_terminal_sar_is_a_polymer_but_b3k_stays_ambiguous() -> None:
    sar = _heavy_only(terminal_residue("SAR", "C"))
    profile = _profile_for_atom_array(sar, frozenset({"C"}))
    assert profile is not None and profile.mainchain_atoms == ("N", "CA", "C")
    assert (
        _profile_for_atom_array(
            _heavy_only(terminal_residue("B3K", "C")), frozenset({"C"})
        )
        is None
    )


def test_unsupported_heavy_only_nitrogen_is_not_a_cap() -> None:
    sar = _heavy_only(terminal_residue("SAR", "C"))
    idx = {str(name): i for i, name in enumerate(sar.atom_name)}
    bonds = sar.bonds.as_array()
    edge = numpy.all(
        numpy.sort(bonds[:, :2], axis=1) == sorted((idx["N"], idx["CN"])), axis=1
    )
    bonds[edge, 2] = int(struc.BondType.DOUBLE)
    sar.bonds = struc.BondList(len(sar), bonds)
    assert _profile_for_atom_array(sar, frozenset({"C"})) is None


@pytest.mark.parametrize(
    "code, conn, leaving, is_cap",
    [
        ("PLP", "C4A", ("O4A", "H4A"), False),
        ("PLP", "C4A", ("H4A",), True),
        ("ACE", "C", ("H",), True),
    ],
)
def test_a_carbon_caps_a_chain_only_as_an_acyl_carbon(
    code, conn, leaving, is_cap
) -> None:
    residue = info.residue(code)
    residue.res_name[:] = code
    residue = _heavy_only(residue[~numpy.isin(residue.atom_name, leaving)])
    profile = _profile_for_atom_array(residue, frozenset({conn}))
    assert (profile is not None) == is_cap
    if is_cap:
        assert profile.up == ("up", conn)


@pytest.mark.parametrize(
    "code, connections, expected",
    [
        ("B3K", frozenset({"N", "C"}), ("N", "CA", "CB", "C")),
        ("FGA", frozenset({"N", "CD"}), ("N", "CA", "CB", "CG", "CD")),
    ],
)
def test_heavy_only_internal_beta_and_gamma_use_observed_endpoints(
    code, connections, expected
) -> None:
    profile = _profile_for_atom_array(_heavy_only(internal_residue(code)), connections)
    assert profile is not None and profile.mainchain_atoms == expected


@pytest.mark.parametrize("code", ["GLU", "ASP", "ASN", "GLN"])
def test_a_free_sidechain_acid_does_not_outrank_the_backbone(code: str) -> None:
    residue = info.residue(code)
    residue.res_name[:] = code
    residue = residue[~numpy.isin(residue.atom_name, ["OXT", "HXT"])]
    profile = _profile_for_atom_array(residue, frozenset({"N"}))
    assert profile is not None and profile.mainchain_atoms == ("N", "CA", "C")


def test_b3k_endpoint_inference_uses_complete_template_before_restoration(
    monkeypatch,
) -> None:
    template = info.residue("B3K")
    template.res_name[:] = "B3K"
    residue = _heavy_only(terminal_residue("B3K", "C"))
    residue = residue[residue.atom_name != "NZ"]
    partner = struc.AtomArray(1)
    partner.atom_name[:], partner.element[:], partner.res_name[:] = "X", "C", "LNK"
    partner.chain_id[:] = residue.chain_id[0]
    partner.res_id[:] = int(residue.res_id[0]) + 1
    partner.coord[:] = residue.coord[0]
    structure = struc.concatenate([residue, partner])
    structure.bonds.add_bond(
        int(numpy.flatnonzero(structure.atom_name == "C")[0]),
        len(residue),
        struc.BondType.SINGLE,
    )

    inferred_from = []
    orig = _polymer_profile._completed_connection_atoms

    def record(atom_array, connection_atoms):
        inferred_from.append(frozenset(atom_array.atom_name))
        return orig(atom_array, connection_atoms)

    monkeypatch.setattr(_polymer_profile, "_completed_connection_atoms", record)
    restored = _cif._with_unresolved_atoms(structure, {"B3K": template})
    assert inferred_from and "NZ" in inferred_from[0]
    b3k = restored[restored.res_name == "B3K"]
    assert "NZ" in set(b3k.atom_name)
    assert orig(b3k, frozenset({"C"})) == frozenset({"C"})


def test_declared_geometry_requires_observed_placement_anchors() -> None:
    code = TRUNCATED[0]
    template = ncaa_structure("beta_peptide_3c3g")._custom_ccd_registry[code].copy()

    partial = template.copy()
    partial._custom_ccd_registry = {code: template}
    partial.coord[-1] = numpy.nan
    resolved = _with_resolved_coordinates(partial, code)
    assert resolved is not None and numpy.isfinite(resolved.coord).all()
    numpy.testing.assert_array_equal(resolved.coord[:-1], partial.coord[:-1])

    unresolved = template.copy()
    unresolved._custom_ccd_registry = {code: template}
    unresolved.coord[:] = numpy.nan
    assert _with_resolved_coordinates(unresolved, code) is None


def test_missing_atom_needs_its_attachment_in_the_template() -> None:
    lys_tpl = _heavy_only(info.residue("LYS"))
    lys_partial = lys_tpl.copy()
    lys_partial._custom_ccd_registry = {"XQZ": lys_tpl}
    lys_partial.res_name[:] = "XQZ"
    lys_partial.coord[lys_partial.atom_name == "NZ"] = numpy.nan
    lys_tpl.coord[lys_tpl.atom_name == "CE"] = numpy.nan
    assert _with_resolved_coordinates(lys_partial, "XQZ") is None


def test_a_dictionary_entry_for_a_different_molecule_is_not_used(caplog) -> None:
    code = TRUNCATED[0]
    structure = ncaa_structure("beta_peptide_3c3g")
    structure.res_name[structure.res_name == code] = "X3K"
    with caplog.at_level(logging.WARNING, logger="tmol_core.io.cif"):
        taken_as_is = _cif._with_unresolved_atoms(structure, {})
    assert taken_as_is.array_length() == structure.array_length()
    assert any("does not account for" in r.message for r in caplog.records)


@pytest.mark.parametrize("code, missing", [("LYS", ["NZ"]), ("ARG", ["NH1", "NH2"])])
def test_missing_sidechain_atoms_follow_the_local_conformer(code, missing):
    template = _heavy_only(info.residue(code))
    partial = template[::-1].copy()
    partial._custom_ccd_registry = {"XQZ": template}
    partial.res_name[:] = "XQZ"

    xyz = dict(zip(partial.atom_name, partial.coord))
    axis = xyz["CB"] - xyz["CA"]
    axis /= numpy.linalg.norm(axis)
    side = ~numpy.isin(partial.atom_name, ["N", "CA", "C", "O", "OXT"])
    delta = partial.coord[side] - xyz["CA"]
    partial.coord[side] = xyz["CA"] + 2 * numpy.outer(delta @ axis, axis) - delta
    expected = partial.coord.copy()
    mask = numpy.isin(partial.atom_name, missing)
    partial.coord[mask] = numpy.nan

    result = _with_resolved_coordinates(partial, "XQZ")
    numpy.testing.assert_allclose(result.coord, expected, atol=1e-5)
    assert numpy.isnan(partial.coord[mask]).all()
