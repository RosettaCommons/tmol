"""Classification and preparation of polymer residues with nonstandard backbones."""

from __future__ import annotations

import biotite.structure.info as info
import biotite.structure.io.pdbx as pdbx
import numpy as np
import pytest

from tests.core.ligand._components import (
    BACKBONE_CLASSES,
    TRUNCATED,
    connection_atoms,
    first_residue,
    internal_residue,
    ncaa_structure,
    terminal_residue,
)
from tests.data import data_path
from tmol_core.backend import get_backend
from tmol_core.io import atom_array_from_file
from tmol_core.io.cif import _component_chemistry_from_cif, _with_unresolved_atoms
from tmol_core.ligand import (
    LigandPreparationError,
    load_params_file,
    write_params_file,
)
from tmol_core.ligand._polymer_profile import _alpha_profile, _profile_for_atom_array
from tmol_core.ligand._preparation import (
    _ideal_coords_by_name,
    _prepare_polymer_residue,
)
from tmol_core.ligand._registry import (
    _inject_ligand_preparations,
    _rebuild_canonical_ordering,
)
from tmol_core.ligand._terminus_patches import _terminus_patches

pytestmark = pytest.mark.usefixtures("conformer_execution")

_PEPTIDE_BACKBONE_TYPES = frozenset({"Nbb", "Npro", "CAbb", "CObb", "OCbb", "HNbb"})
_PEPTIDE_TERMINUS_TYPES = _PEPTIDE_BACKBONE_TYPES | {"OOC", "Hpol", "Nlys"}
_RESERVED_BACKBONE_NAMES = ("N", "CA", "C", "O")
_ALPHA_CONNECTIONS = frozenset({"N", "C"})
_CONFORMER_SEED = 20250828

_PIPELINE_FIXTURES: dict[str, dict[str, int]] = {
    "nmethyl_peptide_6mvz": {"MLE": 3},
    "gamma_peptide_1gac": {"FGA": 5},
    "beta_peptide_3c3g": {
        "B3D": 4,
        "B3E": 4,
        "B3K": 4,
        "B3L": 4,
        "B3Q": 4,
        "BAL": 4,
        "BIL": 4,
        "HMR": 4,
    },
}


def _prepare(code: str):
    param_db = get_backend().ParameterDatabase.get_default()
    return _prepare_polymer_residue(
        internal_residue(code),
        _rebuild_canonical_ordering(param_db),
        param_db,
        connection_atoms=connection_atoms(code),
    )


def _alpha_residue_spelled(renames: dict, res_name: str = "ALX"):
    atom_array = info.residue("ALA")
    atom_array = atom_array[~np.isin(atom_array.atom_name, ["OXT", "HXT", "H2"])]
    atom_array.res_name[:] = res_name
    for i, name in enumerate(atom_array.atom_name):
        if str(name) in renames:
            atom_array.atom_name[i] = renames[str(name)]
    return atom_array


def _prepare_alpha(atom_array, renames: dict | None = None):
    param_db = get_backend().ParameterDatabase.get_default()
    connections = frozenset((renames or {}).get(a, a) for a in _ALPHA_CONNECTIONS)
    return _prepare_polymer_residue(
        atom_array,
        _rebuild_canonical_ordering(param_db),
        param_db,
        connection_atoms=connections,
    )


def _hyp_structure(renames: dict):
    atom_array = atom_array_from_file(
        data_path("ncaa_fixtures") / "collagen_hyp_1bkv.cif"
    )
    for i, name in enumerate(atom_array.atom_name):
        if str(atom_array.res_name[i]) == "HYP" and str(name) in renames:
            atom_array.atom_name[i] = renames[str(name)]
    return atom_array


def _hyp_residue(renames: dict):
    atom_array = _hyp_structure(renames)
    first = np.nonzero(atom_array.res_name == "HYP")[0][0]
    mask = (atom_array.res_name == "HYP") & (
        atom_array.res_id == atom_array.res_id[first]
    )
    return atom_array[mask]


def _cross_residue_angles(prep):
    return {
        (str(p.atm1), str(p.atm2), str(p.atm3)): (p.x0, p.K)
        for p in prep.cartbonded_params.angle_parameters
        if str(p.atm3).startswith("+") or str(p.atm1).startswith("+")
    }


def _prepared(stem: str):
    param_db = get_backend().ParameterDatabase.get_default()
    known = {r.name for r in param_db.chemical.residues}
    prepared, _ = get_backend().ligand.prepare_ligands(
        ncaa_structure(stem), param_db=param_db
    )
    return prepared, known


def _prepared_beta_peptide(structure):
    param_db = get_backend().ParameterDatabase.get_default()
    known = {r.name for r in param_db.chemical.residues}
    prepared, _ = get_backend().ligand.prepare_ligands(
        structure, param_db=param_db, seed=1234
    )
    restypes = get_backend().chemical.ResidueTypeSet.from_database(prepared.chemical)
    return {
        rt.name: (
            len(rt.atoms),
            len([t for t in rt.torsion_to_uaids if t.startswith("chi")]),
        )
        for rt in restypes.residue_types
        if rt.name not in known and ":" not in rt.name
    }


def _assert_bonded_mainchain(restype, code: str) -> None:
    bonded = {frozenset((b[0], b[1])) for b in restype.bonds}
    mainchain = restype.properties.polymer.mainchain_atoms
    assert mainchain
    for first, second in zip(mainchain, mainchain[1:]):
        assert frozenset((first, second)) in bonded, f"{code}: {first}-{second}"


@pytest.mark.parametrize("code", sorted(BACKBONE_CLASSES))
def test_only_an_unmodified_alpha_backbone_matches_the_alpha_profile(
    default_database, code: str
) -> None:
    expected_alpha = BACKBONE_CLASSES[code][1]
    matched = _profile_for_atom_array(
        internal_residue(code), connection_atoms(code), default_database.chemical
    )
    assert (matched is _alpha_profile(default_database.chemical)) == expected_alpha


@pytest.mark.parametrize("code", sorted(BACKBONE_CLASSES))
def test_typing_matches_the_backbone_class(code: str) -> None:
    types = {a.name: a.atom_type for a in _prepare(code).residue_type.atoms}
    peptide_typed = {
        name: atom_type
        for name, atom_type in types.items()
        if atom_type in _PEPTIDE_BACKBONE_TYPES
    }
    if BACKBONE_CLASSES[code][1]:
        assert set(peptide_typed) >= {"N", "CA", "C", "O"}, peptide_typed
    else:
        assert peptide_typed == {}, f"{code} typed as protein backbone: {peptide_typed}"


@pytest.mark.parametrize("code", sorted(BACKBONE_CLASSES))
def test_a_declared_mainchain_is_a_bonded_path(code: str) -> None:
    _assert_bonded_mainchain(_prepare(code).residue_type, code)


@pytest.mark.parametrize("code", sorted(c for c, v in BACKBONE_CLASSES.items() if v[1]))
def test_an_alpha_backbone_prepares_to_something_usable(code: str) -> None:
    prep = _prepare(code)
    restype = prep.residue_type
    assert {c.name for c in restype.connections} == {"down", "up"}
    types = {a.name: a.atom_type for a in restype.atoms}
    assert types["CA"] == "CAbb"
    assert types["C"] == "CObb"
    assert types["O"] == "OCbb"
    assert types["N"] in ("Nbb", "Npro")
    assert {"phi", "psi", "omega"} <= {t.name for t in restype.torsions}
    assert np.isfinite(sum(prep.partial_charges.values()))


def test_a_backbone_named_otherwise_is_still_recognized(default_database) -> None:
    residue = _alpha_residue_spelled({"CA": "CX"})
    assert "CA" not in set(residue.atom_name)
    chemdb = default_database.chemical
    assert _profile_for_atom_array(
        residue, _ALPHA_CONNECTIONS, chemdb
    ) is _alpha_profile(chemdb)


@pytest.mark.parametrize(
    "renames",
    [{"CA": "CX"}, {"O": "OQ"}, {"CA": "CX", "O": "OQ"}, {"N": "N1", "C": "C9"}],
)
def test_backbone_takes_canonical_names_and_keeps_the_input_as_an_alias(
    renames: dict,
) -> None:
    restype = _prepare_alpha(_alpha_residue_spelled(renames), renames).residue_type
    names = {str(a.name) for a in restype.atoms}
    assert set(_RESERVED_BACKBONE_NAMES) <= names
    assert not names & set(renames.values())
    aliases = {str(a.alt_name): str(a.name) for a in restype.atom_aliases}
    assert aliases == {spelled: canonical for canonical, spelled in renames.items()}


def test_a_canonically_named_backbone_is_not_renamed() -> None:
    restype = _prepare_alpha(_alpha_residue_spelled({})).residue_type
    assert restype.atom_aliases == ()


def test_the_input_spelling_resolves_to_the_canonical_atom(default_database) -> None:
    prep = _prepare_alpha(_alpha_residue_spelled({"CA": "CX"}))
    canonical_ordering = _rebuild_canonical_ordering(
        _inject_ligand_preparations(default_database, [prep])
    )
    mapping = canonical_ordering.restypes_atom_index_mapping["ALX"]
    assert mapping["CX"] == mapping["CA"]
    ordered = [str(n) for n in canonical_ordering.restypes_ordered_atom_names["ALX"]]
    assert "CA" in ordered and "CX" not in ordered


def test_a_reserved_name_used_for_another_atom_is_refused() -> None:
    residue = _alpha_residue_spelled({"CA": "CX", "CB": "CA"})
    with pytest.raises(ValueError, match="reserved backbone name"):
        _prepare_alpha(residue)


@pytest.mark.parametrize(
    "renames,expected",
    [({}, {}), ({"CD": "CX"}, {("CX", "N", "+C"): (1.9548, 125.184)})],
)
def test_ring_atom_cross_residue_angle_injection(renames: dict, expected: dict) -> None:
    prep = _prepare_alpha(_hyp_residue(renames))
    assert _cross_residue_angles(prep) == expected


def test_a_ring_atom_named_otherwise_scores_the_same(
    default_database, api, device
) -> None:
    def total(renames):
        prep = _prepare_polymer_residue(
            _hyp_residue(renames),
            _rebuild_canonical_ordering(default_database),
            default_database,
            connection_atoms=_ALPHA_CONNECTIONS,
            seed=_CONFORMER_SEED,
        )
        injected = _inject_ligand_preparations(default_database, [prep])
        pose_stack = api.pose_stack_from_atom_array(
            _hyp_structure(renames),
            device=device,
            param_db=injected,
            optimize_hydrogens=False,
        )
        sfxn = api.beta2016_score_function(device=device, param_db=injected)
        return float(
            sfxn.render_whole_pose_scoring_module(pose_stack)(pose_stack.coords).sum()
        )

    assert total({"CD": "CX"}) == pytest.approx(total({}), abs=1e-3)


def test_an_injected_residue_gets_charges_for_its_termini(default_database) -> None:
    def charges_for(residue):
        prep = _prepare_alpha(residue)
        injected = _inject_ligand_preparations(default_database, [prep])
        by_res: dict = {}
        for entry in injected.scoring.elec.atom_charge_parameters:
            by_res.setdefault(str(entry.res), {})[str(entry.atom)] = entry.charge
        return prep.residue_type.name, by_res

    name, by_res = charges_for(_hyp_residue({}))
    assert set(by_res[f"{name}:nterm"]) >= {"N", "H2", "H3"}
    assert "H1" not in by_res[f"{name}:nterm"]
    assert by_res[f"{name}:cterm"] == pytest.approx(
        {"C": 0.35448, "O": -0.67724, "OXT": -0.67724}
    )

    name, by_res = charges_for(
        first_residue(ncaa_structure("phosphopeptide_5ema"), "SEP")
    )
    assert set(by_res[f"{name}:nterm"]) >= {"N", "H1", "H2", "H3"}
    assert not {"CB", "CG"} & set(by_res[f"{name}:nterm"])


def test_an_undeterminable_terminal_residue_is_refused(default_database) -> None:
    residue = terminal_residue("B3K", "C")
    residue.res_name[:] = "X_"
    ordering = _rebuild_canonical_ordering(default_database)
    assert _profile_for_atom_array(residue, frozenset({"C"})) is None
    with pytest.raises(LigandPreparationError, match="where the backbone's other"):
        _prepare_polymer_residue(
            residue, ordering, default_database, connection_atoms=frozenset({"C"})
        )


def test_declaring_both_ends_prepares_what_could_not_be_inferred(
    default_database,
) -> None:
    residue = terminal_residue("B3K", "C")
    residue.res_name[:] = "X_"
    prep = _prepare_polymer_residue(
        residue,
        _rebuild_canonical_ordering(default_database),
        default_database,
        connection_atoms=frozenset({"N", "C"}),
    )
    assert prep.residue_type.properties.polymer.mainchain_atoms == (
        "N",
        "CA",
        "CB",
        "C",
    )


def test_declared_chemistry_completes_an_unresolved_sidechain() -> None:
    code, n_atoms, n_chi = TRUNCATED
    path = data_path("ncaa_fixtures") / "beta_peptide_3c3g.cif"
    assert code in _component_chemistry_from_cif(path)

    structure = ncaa_structure("beta_peptide_3c3g")
    assert _prepared_beta_peptide(structure)[code] == (n_atoms, n_chi)

    renamed = structure.copy()
    renamed.res_name[renamed.res_name == code] = "X3K"
    template = renamed._custom_ccd_registry[code].copy()
    template.res_name[:] = "X3K"
    renamed._custom_ccd_registry = {**renamed._custom_ccd_registry, "X3K": template}
    missing = np.isnan(renamed.coord).copy()
    assert _prepared_beta_peptide(renamed)["X3K"] == (n_atoms, n_chi)
    np.testing.assert_array_equal(np.isnan(renamed.coord), missing)


def test_the_component_dictionary_completes_what_the_file_does_not_declare(
    tmp_path,
) -> None:
    code, n_atoms, n_chi = TRUNCATED
    path = data_path("ncaa_fixtures") / "beta_peptide_3c3g.cif"
    cif = pdbx.CIFFile.read(str(path))
    block = cif[next(iter(cif.keys()))]
    for category in ("chem_comp", "chem_comp_atom", "chem_comp_bond"):
        del block[category]
    stripped = tmp_path / "undeclared.cif"
    cif.write(str(stripped))
    assert _prepared_beta_peptide(atom_array_from_file(stripped))[code] == (
        n_atoms,
        n_chi,
    )


def test_a_residue_nothing_describes_is_assumed_complete(default_database, api) -> None:
    structure = ncaa_structure("nmethyl_peptide_6mvz")
    structure.res_name[structure.res_name == "MLE"] = "QXJ"

    supplied = structure.copy()
    structure = _with_unresolved_atoms(structure, {})
    np.testing.assert_array_equal(structure.atom_name, supplied.atom_name)
    np.testing.assert_array_equal(structure.coord, supplied.coord)
    np.testing.assert_array_equal(structure.bonds.as_array(), supplied.bonds.as_array())

    known = {r.name for r in default_database.chemical.residues}
    prepared, _ = api.ligand.prepare_ligands(
        structure, param_db=default_database, seed=1234
    )
    assert "QXJ" in {r.name for r in prepared.chemical.residues} - known


@pytest.mark.parametrize("stem", sorted(_PIPELINE_FIXTURES))
def test_a_nonstandard_backbone_is_found_and_prepared_from_a_structure(
    default_database, api, stem: str
) -> None:
    known = {r.name for r in default_database.chemical.residues}
    structure = ncaa_structure(stem)
    prepared, canonical_ordering = api.ligand.prepare_ligands(
        structure, param_db=default_database
    )

    expected = _PIPELINE_FIXTURES[stem]
    added = {
        r.name: r
        for r in prepared.chemical.residues
        if r.name not in known and ":" not in r.name
    }
    assert set(added) == set(expected), stem

    for code, mainchain_length in expected.items():
        restype = added[code]
        assert code in canonical_ordering.restype_io_equiv_classes
        connections = {c.name: c.atom for c in restype.connections}
        assert set(connections) == {"down", "up"}, code
        peptide_typed = {
            a.name for a in restype.atoms if a.atom_type in _PEPTIDE_BACKBONE_TYPES
        }
        assert peptide_typed == set(), f"{code} typed as protein backbone"
        mainchain = restype.properties.polymer.mainchain_atoms
        assert len(mainchain) == mainchain_length, f"{code}: {mainchain}"
        assert (mainchain[0], mainchain[-1]) == (connections["down"], connections["up"])
        _assert_bonded_mainchain(restype, code)


@pytest.mark.parametrize("stem", sorted(_PIPELINE_FIXTURES))
def test_a_nonstandard_backbone_scores(
    default_database, api, stem: str, device
) -> None:
    structure = ncaa_structure(stem)
    prepared, _ = api.ligand.prepare_ligands(structure, param_db=default_database)
    pose_stack = api.pose_stack_from_atom_array(
        structure, device=device, param_db=prepared, optimize_hydrogens=False
    )
    sfxn = api.beta2016_score_function(device=device, param_db=prepared)
    total = float(
        sfxn.render_whole_pose_scoring_module(pose_stack)(pose_stack.coords).sum()
    )
    assert np.isfinite(total), stem
    assert total != 0.0, stem


@pytest.mark.parametrize(
    "code,backbone_type,expected_patches",
    [("MLE", "nonstandard_aa", {"nterm", "cterm"}), ("HYP", "alpha_aa", None)],
)
def test_backbone_termini_patch_ownership(
    code: str, backbone_type: str, expected_patches: set[str] | None
) -> None:
    prep = _prepare(code)
    assert prep.residue_type.properties.polymer.backbone_type == backbone_type
    if expected_patches is None:
        assert prep.adds_patches == ()
    else:
        assert {p.display_name for p in prep.adds_patches} == expected_patches
        for patch in prep.adds_patches:
            assert patch.applies_to.base_names == (code,)
            assert patch.applies_to.backbone_types is None


def test_a_generated_patch_avoids_names_the_residue_already_uses() -> None:
    prepared, _ = _prepared("gamma_peptide_1gac")
    cterm = next(r for r in prepared.chemical.residues if r.name == "FGA:cterm")
    names = [a.name for a in cterm.atoms]
    assert len(names) == len(set(names)), "duplicate atom name"
    assert "O" in names


def test_a_cap_has_no_termini_variants() -> None:
    prepared, known = _prepared("capped_peptide_ace_nme")
    assert {r.name for r in prepared.chemical.residues if r.name not in known} == {
        "ACE",
        "NME",
    }


@pytest.mark.parametrize(
    "stem", ["nmethyl_peptide_6mvz", "gamma_peptide_1gac", "collagen_hyp_1bkv"]
)
def test_every_variant_carries_charges_for_all_of_its_atoms(stem: str) -> None:
    prepared, known = _prepared(stem)
    charges: dict = {}
    for entry in prepared.scoring.elec.atom_charge_parameters:
        res, _, variant = str(entry.res).partition(":")
        charges.setdefault(res, {}).setdefault(str(entry.atom), {})[
            variant
        ] = entry.charge

    missing, nets = [], {}
    for restype in prepared.chemical.residues:
        if restype.name in known:
            continue
        base_name, *variants = restype.name.split(":")
        variants.append("")
        total = 0.0
        for atom in restype.atoms:
            by_variant = charges.get(base_name, {}).get(atom.name)
            hit = next((v for v in variants if by_variant and v in by_variant), None)
            if hit is None:
                missing.append(f"{restype.name}/{atom.name}")
            else:
                total += by_variant[hit]
        nets[restype.name] = total

    assert missing == []
    assert nets


def test_a_params_file_carries_the_patches_it_needs(default_database, tmp_path) -> None:
    prep = _prepare("MLE")
    path = tmp_path / "mle.tmol"
    write_params_file([prep], str(path))
    assert "adds_patches" in path.read_text()

    loaded = load_params_file(path)
    assert len(loaded) == 1
    assert {p.display_name for p in loaded[0].adds_patches} == {"nterm", "cterm"}
    assert all(p.applies_to.base_names == ("MLE",) for p in loaded[0].adds_patches)

    injected = _inject_ligand_preparations(default_database, loaded)
    assert {"MLE", "MLE:nterm", "MLE:cterm"} <= {
        r.name for r in injected.chemical.residues
    }


@pytest.mark.parametrize("code", ["MLE", "B3K", "HAO"])
def test_a_generated_patch_types_its_atoms_as_a_ligand(code: str) -> None:
    prep = _prepare(code)
    assert prep.adds_patches
    for patch in prep.adds_patches:
        typed = [a.atom_type for a in (*patch.add_atoms, *patch.modify_atoms)]
        assert typed
        assert not set(typed) & _PEPTIDE_TERMINUS_TYPES, (code, patch.name, typed)


def test_a_terminus_is_protonated_by_its_own_chemistry() -> None:
    aliphatic = next(
        p for p in _prepare("B3K").adds_patches if p.display_name == "nterm"
    )
    aromatic = next(
        p for p in _prepare("HAO").adds_patches if p.display_name == "nterm"
    )

    assert len(aliphatic.add_atoms) == 3
    assert len(aromatic.add_atoms) < len(aliphatic.add_atoms)
    assert next(a.atom_type for a in aromatic.modify_atoms) != next(
        a.atom_type for a in aliphatic.modify_atoms
    )


def test_a_terminal_group_is_built_at_the_angle_its_geometry_calls_for() -> None:
    prepared, _ = _prepared("nmethyl_peptide_6mvz")
    restype = next(r for r in prepared.chemical.residues if r.name == "MLE:cterm")
    coords = _ideal_coords_by_name(restype)

    assert next(c.atom for c in restype.connections if c.name == "down")
    base = next(r for r in prepared.chemical.residues if r.name == "MLE")
    carbon = next(c.atom for c in base.connections if c.name == "up")
    elements = {a.name: a.element for a in prepared.chemical.atom_types}
    atom_elements = {a.name: elements[a.atom_type] for a in restype.atoms}
    oxygens = [
        other
        for bond in restype.bonds
        for atom, other in (bond[:2], bond[1::-1])
        if atom == carbon and atom_elements[other] == "O"
    ]
    assert len(oxygens) == 2, oxygens
    first, second = (coords[o] - coords[carbon] for o in oxygens)
    cosine = np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    assert angle == pytest.approx(120.0, abs=8.0), angle


def test_a_terminus_that_cannot_be_built_falls_back_to_the_residue(
    default_database,
) -> None:
    prep = _prepare("MLE")
    profile = _profile_for_atom_array(
        internal_residue("MLE"), connection_atoms("MLE"), default_database.chemical
    )
    generated = _terminus_patches(
        default_database.chemical,
        prep.residue_type,
        profile,
        base_charges=prep.partial_charges,
    )
    patches = {patch.display_name: patch for patch, _t, _c in generated}
    assert set(patches) == {"nterm", "cterm"}

    own = {a.atom_type for a in prep.residue_type.atoms}
    for patch in patches.values():
        typed = {a.atom_type for a in (*patch.add_atoms, *patch.modify_atoms)}
        assert typed
        assert not typed & _PEPTIDE_TERMINUS_TYPES, (patch.name, typed)
        assert typed <= own, (patch.name, typed - own)
    assert all(chemistry["measured"] is False for _p, _t, chemistry in generated)
