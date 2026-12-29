"""Preparation and scoring of canonical, modified, and nonstandard nucleotides."""

from __future__ import annotations

import cattr
import numpy as np
import pytest

from tests.core.ligand._components import ncaa_structure, nucleotide
from tests.data import data_path
from tmol_core.backend import get_backend
from tmol_core.chemical.restypes import RefinedResidueType
from tmol_core.io import atom_array_from_file
from tmol_core.ligand._polymer_profile import (
    _glycosidic_torsion_atoms,
    _na_backbone_kind,
    _na_base_reference,
    _na_profile,
)

_UNDEFINED_CODE = "X_"
_NA_BACKBONE_TYPES = frozenset({"Pdna", "OOP", "Oet2", "Oet3", "CH1", "CH2", "Hapo"})

_FIXTURES: dict[str, dict[str, tuple[str, str | None]]] = {
    "na_dna_5mc_1d17": {"5CM": ("dna", "DC")},
    "na_rna_psu_1bzt": {"PSU": ("rna", "U")},
    "na_rna_2ome_310d": {"OMC": ("rna", "C"), "OMG": ("rna", "G")},
    "na_dna_8og_183d": {"8OG": ("dna", "DG")},
    "na_dna_ttd_1ttd": {"TTD": ("nonstandard_na", None)},
}

_CHI = {
    "DA": ("O4'", "C1'", "N9", "C4"),
    "DC": ("O4'", "C1'", "N1", "C2"),
    "PSU": ("O4'", "C1'", "C5", "C4"),
    "8OG": ("O4'", "C1'", "N9", "C4"),
}


def _prepared(structure):
    param_db = get_backend().ParameterDatabase.get_default()
    known = {r.name for r in param_db.chemical.residues}
    prepared, canonical_ordering = get_backend().ligand.prepare_ligands(
        structure, param_db=param_db
    )
    return prepared, known, canonical_ordering


def _heavy_adjacency(atom_array):
    element = {str(n): str(e) for n, e in zip(atom_array.atom_name, atom_array.element)}
    adjacency: dict = {}
    for i, j, _order in atom_array.bonds.as_array():
        a, b = str(atom_array.atom_name[i]), str(atom_array.atom_name[j])
        if element[a] != "H" and element[b] != "H":
            adjacency.setdefault(a, set()).add(b)
            adjacency.setdefault(b, set()).add(a)
    return adjacency, element


@pytest.mark.parametrize("code", sorted(_CHI))
def test_chi_is_measured_the_way_the_tables_were_built(
    default_database, code: str
) -> None:
    component = nucleotide(code)
    adjacency, element = _heavy_adjacency(component)
    kind = _na_backbone_kind(component, frozenset({"P", "O3'"}))
    profile = _na_profile(default_database.chemical, kind)
    assert _glycosidic_torsion_atoms(profile, adjacency, element) == _CHI[code]


@pytest.mark.parametrize("stem", sorted(_FIXTURES))
def test_a_nucleotide_prepares_from_a_structure(stem: str) -> None:
    prepared, known, canonical_ordering = _prepared(ncaa_structure(stem))
    added = {
        r.name: r
        for r in prepared.chemical.residues
        if r.name not in known and ":" not in r.name
    }
    expected = _FIXTURES[stem]
    assert set(added) == set(expected), stem
    for code, (backbone, base_reference) in expected.items():
        restype = added[code]
        assert restype.properties.polymer.polymer_type == "nucleic_acid"
        assert restype.properties.polymer.backbone_type == backbone, code
        assert restype.na_base_reference == base_reference, code
        assert {c.name for c in restype.connections} == {"down", "up"}, code
        assert code in canonical_ordering.restype_io_equiv_classes


@pytest.mark.parametrize(
    "stem",
    [
        s
        for s, v in _FIXTURES.items()
        if all(c[0] != "nonstandard_na" for c in v.values())
    ],
)
def test_a_standard_nucleotide_keeps_the_backbone_and_its_torsions(stem: str) -> None:
    prepared, _, _ = _prepared(ncaa_structure(stem))
    for code in _FIXTURES[stem]:
        restype = next(r for r in prepared.chemical.residues if r.name == code)
        types = {a.name: a.atom_type for a in restype.atoms}
        mainchain = restype.properties.polymer.mainchain_atoms
        assert mainchain == ("P", "O5'", "C5'", "C4'", "C3'", "O3'"), code
        for atom in (*mainchain, "O4'", "C1'", "C2'", "OP1", "OP2"):
            assert types[atom] in _NA_BACKBONE_TYPES, (code, atom, types[atom])
        declared = {t.name for t in restype.torsions}
        assert {"alpha", "beta", "gamma", "delta", "epsilon", "zeta"} <= declared
        assert {"nu0", "nu1", "nu4", "chi1"} <= declared


def test_a_fused_dinucleotide_is_prepared_as_a_ligand() -> None:
    prepared, _, _ = _prepared(ncaa_structure("na_dna_ttd_1ttd"))
    restype = next(r for r in prepared.chemical.residues if r.name == "TTD")
    assert restype.properties.polymer.backbone_type == "nonstandard_na"
    assert restype.na_base_reference is None
    assert {"P", "PB"} <= set(restype.properties.polymer.mainchain_atoms)
    assert not {a.atom_type for a in restype.atoms} & _NA_BACKBONE_TYPES
    variants = {
        r.name.partition(":")[2]
        for r in prepared.chemical.residues
        if r.name.startswith("TTD:")
    }
    assert {"na5prime", "na3prime"} <= variants


def test_every_canonical_base_identifies_as_itself(default_database) -> None:
    chemdb = default_database.chemical
    canonicals = [
        r
        for r in chemdb.residues
        if r.name == r.base_name and r.properties.polymer.polymer_type == "nucleic_acid"
    ]
    assert canonicals
    for residue in canonicals:
        kind = residue.properties.polymer.backbone_type
        assert (
            _na_base_reference(residue, _na_profile(chemdb, kind), chemdb)
            == residue.io_equiv_class
        ), residue.name


@pytest.mark.parametrize(
    "stem,code,base",
    [
        ("na_dna_5mc_1d17", "5CM", "DC"),
        ("na_dna_8og_183d", "8OG", "DG"),
        ("na_rna_psu_1bzt", "PSU", "U"),
        ("na_rna_2ome_310d", "OMC", "C"),
        ("na_rna_2ome_310d", "OMG", "G"),
    ],
)
def test_a_modified_base_is_scored_on_the_base_it_modifies(
    stem: str, code: str, base: str
) -> None:
    prepared, _, _ = _prepared(ncaa_structure(stem))
    restype = next(r for r in prepared.chemical.residues if r.name == code)
    assert restype.na_base_reference == base


def test_a_nucleotide_seen_only_at_a_terminus_gets_its_phosphate_back() -> None:
    structure = ncaa_structure("na_dna_8og_183d")
    structure.res_name[structure.res_name == "8OG"] = _UNDEFINED_CODE
    stripped = np.isin(structure.atom_name, ["P", "OP1", "OP2"])
    prepared, _, _ = _prepared(
        structure[~((structure.res_name == _UNDEFINED_CODE) & stripped)]
    )
    restype = next(r for r in prepared.chemical.residues if r.name == _UNDEFINED_CODE)
    assert restype.properties.polymer.backbone_type == "dna"
    assert {"P", "OP1", "OP2"} <= {a.name for a in restype.atoms}
    assert {c.name for c in restype.connections} == {"down", "up"}
    assert restype.na_base_reference == "DG"
    variants = {
        r.name.partition(":")[2]
        for r in prepared.chemical.residues
        if r.name.startswith(f"{_UNDEFINED_CODE}:")
    }
    assert "na5prime" in variants


@pytest.mark.parametrize("stem", sorted(_FIXTURES))
def test_a_nucleotide_scores(api, stem: str, device) -> None:
    structure = ncaa_structure(stem)
    prepared, _, _ = _prepared(structure)
    pose_stack = api.pose_stack_from_atom_array(
        structure, device=device, param_db=prepared, optimize_hydrogens=False
    )
    sfxn = api.beta2016_score_function(device=device, param_db=prepared)
    total = float(
        sfxn.render_whole_pose_scoring_module(pose_stack)(pose_stack.coords).sum()
    )
    assert np.isfinite(total), stem
    assert total != 0.0, stem


@pytest.mark.parametrize("stem", sorted(_FIXTURES))
def test_every_variant_carries_charges_for_all_of_its_atoms(stem: str) -> None:
    prepared, known, _ = _prepared(ncaa_structure(stem))
    charges: dict = {}
    for entry in prepared.scoring.elec.atom_charge_parameters:
        res, _, variant = str(entry.res).partition(":")
        charges.setdefault(res, {}).setdefault(str(entry.atom), {})[
            variant
        ] = entry.charge

    missing = []
    for restype in prepared.chemical.residues:
        if restype.name in known:
            continue
        base_name, *variants = restype.name.split(":")
        variants.append("")
        for atom in restype.atoms:
            by_variant = charges.get(base_name, {}).get(atom.name)
            if not any(v in (by_variant or {}) for v in variants):
                missing.append(f"{restype.name}/{atom.name}")
    assert missing == []


@pytest.mark.parametrize("stem", sorted(_FIXTURES))
def test_every_variant_builds_finite_ideal_coordinates(stem: str) -> None:
    prepared, known, _ = _prepared(ncaa_structure(stem))
    bad = []
    for restype in prepared.chemical.residues:
        if restype.name in known:
            continue
        refined = cattr.structure(cattr.unstructure(restype), RefinedResidueType)
        if not np.isfinite(refined.compute_ideal_coords()).all():
            bad.append(restype.name)
    assert bad == []


def _sweep_structure(stem: str):
    return atom_array_from_file(data_path("sweep_regressions", f"{stem}.cif.zst"))


def _block_type_names(structure, device):
    pose = get_backend().pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        ligand_seed=0,
        optimize_hydrogens=False,
    )
    types = pose.packed_block_types.active_block_types
    return [types[i].name for i in pose.block_type_ind64[0].tolist() if i >= 0]


def test_a_substituted_five_prime_oxygen_leaves_no_five_prime_port() -> None:
    prepared, _, _ = _prepared(_sweep_structure("mmt_5prime_ether_1cx5"))
    types = {r.name: r for r in prepared.chemical.residues if r.base_name == "MMT"}
    assert "P" not in {a.name for a in types["MMT"].atoms}
    assert {c.name for c in types["MMT"].connections} == {"up"}
    assert "MMT:conj_C3X" in types


def test_a_substituted_three_prime_oxygen_leaves_no_three_prime_port(device) -> None:
    assert _block_type_names(
        _sweep_structure("cyclic_phosphate_3prime_1hq1"), device
    ) == ["RC:na5primephos", "CCC"]


def test_the_component_definition_breaks_a_leaving_oxygen_tie(device) -> None:
    structure = _sweep_structure("lcc_leaving_atoms_6c8d")
    template = structure._custom_ccd_registry["LCC"]
    flags = dict(zip(template.atom_name, template.is_leaving_atom))
    assert flags["OXT"] and not flags["O1P"]
    original = structure.copy()
    assert _block_type_names(structure, device) == [
        "LCC:na5prime",
        "LCC",
        "LCC",
        "LCG",
        "RA:na3prime",
    ]
    np.testing.assert_equal(structure.coord, original.coord)
    np.testing.assert_equal(structure.bonds.as_array(), original.bonds.as_array())
    for category in original.get_annotation_categories():
        np.testing.assert_equal(
            structure.get_annotation(category), original.get_annotation(category)
        )
