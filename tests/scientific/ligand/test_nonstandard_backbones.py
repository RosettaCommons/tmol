"""Classification of polymer residues whose backbone is not an alpha amino acid.

A residue reaches the polymer path because the file places it in a chain,
which says only that it links into one -- not what its backbone is. These
fixtures cover the backbone classes that arrive there: the alpha backbone
modified at its amide nitrogen, backbones a carbon or two longer, and one that
is a peptide only by courtesy.

Only an unmodified alpha backbone may be typed and scored as protein. Two
conditions define it, both structural:

* the mainchain is a bonded ``N-CA-C(=O)`` path, and
* every heavy substituent on the amide nitrogen closes a ring back onto that
  mainchain.

Proline and hydroxyproline pass on the second clause, which is why they keep
peptide typing; an N-methyl or a peptoid sidechain does not. Everything that
fails either clause is prepared as a ligand: ligand atom types throughout, and
a mainchain read from the bonds between its polymer connections.

The assertions are sanity checks rather than goldens: what is pinned is which
class a residue lands in, and that the class decides the typing.
"""

from __future__ import annotations

import numpy
import pytest
import biotite.structure.info as info
from tmol_core.backend import get_backend
from tmol_core.ligand import LigandPreparationError
from tmol_core.ligand._preparation import (
    _prepare_polymer_residue,
    _ideal_coords_by_name,
)
from tmol_core.ligand._polymer_profile import _alpha_profile, _profile_for_atom_array
from tmol_core.ligand._registry import _rebuild_canonical_ordering

from tests.core.ligand._components import (
    first_residue,
    BACKBONE_CLASSES,
    connection_atoms,
    TRUNCATED,
    internal_residue,
    terminal_residue,
    ncaa_structure,
)

pytestmark = pytest.mark.usefixtures("conformer_execution")


def _prepare(code: str):
    param_db = get_backend().ParameterDatabase.get_default()
    return _prepare_polymer_residue(
        internal_residue(code),
        _rebuild_canonical_ordering(param_db),
        param_db,
        connection_atoms=connection_atoms(code),
    )


@pytest.mark.parametrize("code", sorted(BACKBONE_CLASSES))
def test_only_an_unmodified_alpha_backbone_matches_the_alpha_profile(
    default_database, code: str
) -> None:
    """A backbone is classified by its bonds, not by the names it happens to use.

    Every one of these carries atoms called N, CA and C, so a name-based test
    cannot separate a beta amino acid, or an aromatic hydrazide, from alanine.
    """
    expected_alpha = BACKBONE_CLASSES[code][1]
    matched = _profile_for_atom_array(
        internal_residue(code), connection_atoms(code), default_database.chemical
    )
    alpha = _alpha_profile(default_database.chemical)
    assert (matched is alpha) == expected_alpha


# types that describe a protein backbone; every other atom of every residue,
# and every atom of a residue that is not an unmodified alpha amino acid,
# carries a ligand type instead
_PEPTIDE_BACKBONE_TYPES = frozenset({"Nbb", "Npro", "CAbb", "CObb", "OCbb", "HNbb"})


@pytest.mark.parametrize("code", sorted(BACKBONE_CLASSES))
def test_typing_matches_the_backbone_class(code: str) -> None:
    """Peptide types belong to an unmodified alpha backbone and nowhere else.

    A modified backbone typed as protein reads as a peptide bond it is not:
    Nbb donates as hbdon_PBA and OCbb accepts as hbacc_PBA, so a peptoid or a
    beta amino acid would hydrogen bond with a canonical backbone's parameters.
    """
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
    """Consecutive mainchain atoms must be bonded to each other.

    A beta amino acid declares ('N', 'CA', 'C') while its backbone runs
    N-CA-CB-C, so phi, psi and omega are measured across a bond that is not
    there and the real backbone is picked up as sidechain chi.
    """
    restype = _prepare(code).residue_type
    bonded = {frozenset((b[0], b[1])) for b in restype.bonds}
    mainchain = restype.properties.polymer.mainchain_atoms
    assert mainchain
    for first, second in zip(mainchain, mainchain[1:]):
        assert frozenset((first, second)) in bonded, f"{code}: {first}-{second}"


@pytest.mark.parametrize("code", sorted(c for c, v in BACKBONE_CLASSES.items() if v[1]))
def test_an_alpha_backbone_prepares_to_something_usable(code: str) -> None:
    """Smoke test on the two that should keep peptide typing."""
    prep = _prepare(code)
    restype = prep.residue_type

    assert {c.name for c in restype.connections} == {"down", "up"}
    types = {a.name: a.atom_type for a in restype.atoms}
    assert types["CA"] == "CAbb"
    assert types["C"] == "CObb"
    assert types["O"] == "OCbb"
    assert types["N"] in ("Nbb", "Npro")

    assert {"phi", "psi", "omega"} <= {t.name for t in restype.torsions}
    assert numpy.isfinite(sum(prep.partial_charges.values()))


# the backbone atoms cartbonded's wildcard rows name; those rows carry the terms
# that span the peptide bond and are looked up by name
_RESERVED_BACKBONE_NAMES = ("N", "CA", "C", "O")

_ALPHA_CONNECTIONS = frozenset({"N", "C"})


def _alpha_residue_spelled(renames: dict, res_name: str = "ALX"):
    """Alanine with some of its atoms renamed, as a residue mid-chain."""
    atom_array = info.residue("ALA")
    atom_array = atom_array[~numpy.isin(atom_array.atom_name, ["OXT", "HXT", "H2"])]
    atom_array.res_name[:] = res_name
    for i, name in enumerate(atom_array.atom_name):
        if str(name) in renames:
            atom_array.atom_name[i] = renames[str(name)]
    return atom_array


def _prepare_alpha(atom_array, renames: dict | None = None):
    """Prepare it, with the connections named the way the input spells them."""
    param_db = get_backend().ParameterDatabase.get_default()
    renames = renames or {}
    connections = frozenset(renames.get(a, a) for a in _ALPHA_CONNECTIONS)
    return _prepare_polymer_residue(
        atom_array,
        _rebuild_canonical_ordering(param_db),
        param_db,
        connection_atoms=connections,
    )


def test_a_backbone_named_otherwise_is_still_recognized(default_database) -> None:
    """The backbone is found by its bonds, so its names need not be canonical."""
    residue = _alpha_residue_spelled({"CA": "CX"})
    assert "CA" not in set(residue.atom_name)
    chemdb = default_database.chemical
    matched = _profile_for_atom_array(residue, _ALPHA_CONNECTIONS, chemdb)
    assert matched is _alpha_profile(chemdb)


@pytest.mark.parametrize(
    "renames",
    [{"CA": "CX"}, {"O": "OQ"}, {"CA": "CX", "O": "OQ"}, {"N": "N1", "C": "C9"}],
)
def test_backbone_takes_canonical_names_and_keeps_the_input_as_an_alias(
    renames: dict,
) -> None:
    """Renamed onto the reserved names, with the input spelling recorded."""
    restype = _prepare_alpha(_alpha_residue_spelled(renames), renames).residue_type

    names = {str(a.name) for a in restype.atoms}
    assert set(_RESERVED_BACKBONE_NAMES) <= names
    assert not names & set(renames.values())

    aliases = {str(a.alt_name): str(a.name) for a in restype.atom_aliases}
    assert aliases == {spelled: canonical for canonical, spelled in renames.items()}


def test_a_canonically_named_backbone_is_not_renamed() -> None:
    """Nothing is renamed when nothing needs to be, so no alias is invented."""
    restype = _prepare_alpha(_alpha_residue_spelled({})).residue_type
    assert restype.atom_aliases == ()


def test_the_input_spelling_resolves_to_the_canonical_atom(default_database) -> None:
    """The point of the alias: coordinates land on the renamed atom.

    Resolution maps an input atom name to a canonical-ordering index, so a
    structure that spells the backbone its own way would otherwise drop those
    atoms and leave the residue with holes it cannot rebuild.
    """
    from tmol_core.ligand._registry import _inject_ligand_preparations

    prep = _prepare_alpha(_alpha_residue_spelled({"CA": "CX"}))
    canonical_ordering = _rebuild_canonical_ordering(
        _inject_ligand_preparations(default_database, [prep])
    )

    mapping = canonical_ordering.restypes_atom_index_mapping["ALX"]
    assert mapping["CX"] == mapping["CA"]
    # only the real name is a slot; the alias is a second way to reach it
    ordered = [str(n) for n in canonical_ordering.restypes_ordered_atom_names["ALX"]]
    assert "CA" in ordered and "CX" not in ordered


def test_a_reserved_name_used_for_another_atom_is_refused() -> None:
    """A residue cannot keep CA for something that is not the backbone CA."""
    # the alpha carbon is spelled CX, and the sidechain has taken the name CA
    residue = _alpha_residue_spelled({"CA": "CX", "CB": "CA"})
    with pytest.raises(ValueError, match="reserved backbone name"):
        _prepare_alpha(residue)


def _hyp_structure(renames: dict):
    """The collagen fixture, with hydroxyproline's atoms optionally renamed."""

    from tests.data import data_path

    from tmol_core.io import atom_array_from_file

    atom_array = atom_array_from_file(
        data_path("ncaa_fixtures") / "collagen_hyp_1bkv.cif"
    )
    for i, name in enumerate(atom_array.atom_name):
        if str(atom_array.res_name[i]) == "HYP" and str(name) in renames:
            atom_array.atom_name[i] = renames[str(name)]
    return atom_array


def _hyp_residue(renames: dict):
    atom_array = _hyp_structure(renames)
    first = numpy.nonzero(atom_array.res_name == "HYP")[0][0]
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


def test_a_ring_atom_called_cd_needs_no_injected_angle() -> None:
    """The wildcard row already matches, so a second copy would be redundant."""
    prep = _prepare_alpha(_hyp_residue({}))
    assert _cross_residue_angles(prep) == {}


def test_a_ring_atom_called_otherwise_carries_its_own_angle() -> None:
    """Cartbonded finds the row by name, so the residue supplies one that matches.

    The value is proline's rather than measured: the ideal-coordinate placement
    of the down connection puts this angle at 91 degrees even for proline
    itself, because the icoor that places it is shared with every alpha residue.
    """
    prep = _prepare_alpha(_hyp_residue({"CD": "CX"}))
    assert _cross_residue_angles(prep) == {("CX", "N", "+C"): (1.9548, 125.184)}


# conformer generation is stochastic and the bonded parameters are measured off
# the geometry it produces, so two preparations of one input do not agree. A
# fixed seed is what makes two preparations comparable at all
_CONFORMER_SEED = 20250828


def test_a_ring_atom_named_otherwise_scores_the_same(
    default_database, api, device
) -> None:
    """Hydroxyproline scores alike whether its ring atom is called CD or not.

    Called CD, the angle at the ring nitrogen comes from cartbonded's wildcard
    row; called anything else, from the copy the residue carries. The two paths
    have to arrive at the same number.
    """
    from tmol_core.ligand._registry import _inject_ligand_preparations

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
        module = sfxn.render_whole_pose_scoring_module(pose_stack)
        return float(module(pose_stack.coords).sum())

    assert total({"CD": "CX"}) == pytest.approx(total({}), abs=1e-3)


def test_an_injected_residue_gets_charges_for_its_termini(default_database) -> None:
    """A terminus patch adds atoms the base residue has no charge for.

    Elec looks charges up as ``[residue][atom][variant]`` and falls back to the
    unpatched value, but OXT exists only in the cterm variant, so without an
    entry the lookup has nothing to fall back to and scoring fails outright.
    The values are backbone chemistry, borrowed from proline where the nitrogen
    is already substituted and from alanine where it is not.
    """
    from tmol_core.ligand._registry import _inject_ligand_preparations

    def charges_for(residue):
        prep = _prepare_alpha(residue)
        injected = _inject_ligand_preparations(default_database, [prep])
        by_res: dict = {}
        for entry in injected.scoring.elec.atom_charge_parameters:
            by_res.setdefault(str(entry.res), {})[str(entry.atom)] = entry.charge
        return prep.residue_type.name, by_res

    name, by_res = charges_for(_hyp_residue({}))
    # hydroxyproline's nitrogen is already in a ring: two ammonium hydrogens
    assert set(by_res[f"{name}:nterm"]) >= {"N", "H2", "H3"}
    assert "H1" not in by_res[f"{name}:nterm"]
    assert by_res[f"{name}:cterm"] == pytest.approx(
        {"C": 0.35448, "O": -0.67724, "OXT": -0.67724}
    )

    name, by_res = charges_for(
        first_residue(ncaa_structure("phosphopeptide_5ema"), "SEP")
    )
    # phosphoserine's nitrogen carries a hydrogen: three
    assert set(by_res[f"{name}:nterm"]) >= {"N", "H1", "H2", "H3"}

    # the reference's own sidechain is not copied onto the borrowing residue
    assert not {"CB", "CG"} & set(by_res[f"{name}:nterm"])


def test_an_undeterminable_terminal_residue_is_refused(default_database) -> None:
    """Candidate ends with no conventional backbone among them are refused."""
    # beta-lysine carries a sidechain amine as well as its backbone one, and
    #    neither completes an alpha backbone, so nothing breaks the tie
    residue = terminal_residue("B3K", "C")
    residue.res_name[:] = "X_"

    assert _profile_for_atom_array(residue, frozenset({"C"})) is None
    with pytest.raises(LigandPreparationError, match="where the backbone's other"):
        _prepare_polymer_residue(
            residue,
            _rebuild_canonical_ordering(default_database),
            default_database,
            connection_atoms=frozenset({"C"}),
        )


def test_declaring_both_ends_prepares_what_could_not_be_inferred(
    default_database,
) -> None:
    """The way out of the refusal above: say where the backbone ends.

    Naming both connections skips inference entirely, which is what the error
    message tells the caller to do before saving the result as a params file.
    """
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


# The tests above hand preparation the connection atoms, so they say what a
# residue becomes given the right answer. These start from a deposited entry
# and say nothing: detection reads the connections off the bonds, routing sends
# the residue down the polymer path, and the result has to reach a score.
#
# stem -> the nonstandard codes it carries, and how many atoms of each residue
#         its backbone runs through
_PIPELINE_FIXTURES: dict[str, dict[str, int]] = {
    # cyclic-peptide analogue, N-methylleucine at two positions
    "nmethyl_peptide_6mvz": {"MLE": 3},
    # peptidoglycan stem peptide; the chain leaves gamma-glutamate through CD,
    #    four bonds from the alpha carbon it would leave from as an alpha residue
    "gamma_peptide_1gac": {"FGA": 5},
    # a beta-peptide foldamer: eight distinct beta backbones in one chain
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


def _prepared_beta_peptide(structure):
    """``{name: (n_atoms, n_chi)}`` for the residue types 3C3G adds."""

    param_db = get_backend().ParameterDatabase.get_default()
    known = {r.name for r in param_db.chemical.residues}
    prepared, _ordering = get_backend().ligand.prepare_ligands(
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


def test_declared_chemistry_completes_an_unresolved_sidechain() -> None:
    """The file declares the whole component, whatever the density resolved."""
    import numpy as np

    from tmol_core.io.cif import _component_chemistry_from_cif
    from tests.data import data_path

    code, n_atoms, n_chi = TRUNCATED
    path = data_path("ncaa_fixtures") / "beta_peptide_3c3g.cif"
    declared = _component_chemistry_from_cif(path)
    assert code in declared, "the fixture must carry its chem_comp_atom block"

    structure = ncaa_structure("beta_peptide_3c3g")
    assert _prepared_beta_peptide(structure)[code] == (n_atoms, n_chi)
    # A source-defined alias must use its own geometry, even when the bundled
    # CCD assigns that same code to another molecule.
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
    """A file with no chem_comp_atom reaches the same residue via the dictionary."""
    import biotite.structure.io.pdbx as pdbx

    from tmol_core.io import atom_array_from_file
    from tests.data import data_path

    code, n_atoms, n_chi = TRUNCATED
    cif = pdbx.CIFFile.read(str(data_path("ncaa_fixtures") / "beta_peptide_3c3g.cif"))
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
    """Preserve supplied chemistry for preparation when CCD has no definition."""
    from tmol_core.io.cif import _with_unresolved_atoms

    structure = ncaa_structure("nmethyl_peptide_6mvz")
    # a code the component dictionary does not define
    structure.res_name[structure.res_name == "MLE"] = "QXJ"

    supplied = structure.copy()
    structure = _with_unresolved_atoms(structure, {})
    numpy.testing.assert_array_equal(structure.atom_name, supplied.atom_name)
    numpy.testing.assert_array_equal(structure.coord, supplied.coord)
    numpy.testing.assert_array_equal(
        structure.bonds.as_array(), supplied.bonds.as_array()
    )

    known = {r.name for r in default_database.chemical.residues}
    prepared, _ordering = api.ligand.prepare_ligands(
        structure, param_db=default_database, seed=1234
    )
    assert "QXJ" in {r.name for r in prepared.chemical.residues} - known


@pytest.mark.parametrize("stem", sorted(_PIPELINE_FIXTURES))
def test_a_nonstandard_backbone_is_found_and_prepared_from_a_structure(
    default_database,
    api,
    stem: str,
) -> None:
    """Nothing tells the pipeline where the chain runs; it works it out."""

    known = {r.name for r in default_database.chemical.residues}
    prepared, canonical_ordering = api.ligand.prepare_ligands(
        ncaa_structure(stem), param_db=default_database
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

        # a chain runs through it, so it has both connections
        connections = {c.name: c.atom for c in restype.connections}
        assert set(connections) == {"down", "up"}, code

        # none of these is an unmodified alpha backbone, so none is typed as one
        peptide_typed = {
            a.name for a in restype.atoms if a.atom_type in _PEPTIDE_BACKBONE_TYPES
        }
        assert peptide_typed == set(), f"{code} typed as protein backbone"

        # the backbone found is the one the connections are on, and it is bonded
        mainchain = restype.properties.polymer.mainchain_atoms
        assert len(mainchain) == mainchain_length, f"{code}: {mainchain}"
        assert (mainchain[0], mainchain[-1]) == (connections["down"], connections["up"])
        bonded = {frozenset((b[0], b[1])) for b in restype.bonds}
        for first, second in zip(mainchain, mainchain[1:]):
            assert frozenset((first, second)) in bonded, f"{code}: {first}-{second}"


# 3C3G leaves B3K, B3Q and HMR with unresolved sidechains, and their residue
# types are completed against the chemistry the file declares. Pose
# construction rebuilds a missing sidechain with DunbrackChiSampler, which
# reaches them through the canonical library each one's sidechain borrows.
@pytest.mark.parametrize("stem", sorted(_PIPELINE_FIXTURES))
def test_a_nonstandard_backbone_scores(
    default_database, api, stem: str, device
) -> None:
    """Smoke test: preparation has to survive into a pose and a number."""

    structure = ncaa_structure(stem)
    prepared, _canonical_ordering = api.ligand.prepare_ligands(
        structure, param_db=default_database
    )
    pose_stack = api.pose_stack_from_atom_array(
        structure, device=device, param_db=prepared, optimize_hydrogens=False
    )
    sfxn = api.beta2016_score_function(device=device, param_db=prepared)
    module = sfxn.render_whole_pose_scoring_module(pose_stack)
    total = float(module(pose_stack.coords).sum())

    assert numpy.isfinite(total), stem
    assert total != 0.0, stem


def _prepared(stem: str):
    param_db = get_backend().ParameterDatabase.get_default()
    known = {r.name for r in param_db.chemical.residues}
    prepared, _co = get_backend().ligand.prepare_ligands(
        ncaa_structure(stem), param_db=param_db
    )
    return prepared, known


def test_a_nonstandard_backbone_brings_its_own_termini_patches() -> None:
    """It cannot use the database's, so preparation generates a pair."""
    prep = _prepare("MLE")
    assert prep.residue_type.properties.polymer.backbone_type == "nonstandard_aa"

    patches = prep.adds_patches
    assert {p.display_name for p in patches} == {"nterm", "cterm"}
    # scoped to this residue alone, so they can never reach another
    for patch in patches:
        assert patch.applies_to.base_names == ("MLE",)
        assert patch.applies_to.backbone_types is None


def test_an_alpha_backbone_keeps_using_the_database_patches() -> None:
    """An unmodified alpha backbone's terminus is the canonical amide."""
    prep = _prepare("HYP")
    assert prep.residue_type.properties.polymer.backbone_type == "alpha_aa"
    assert prep.adds_patches == ()


def test_a_generated_patch_avoids_names_the_residue_already_uses() -> None:
    """Gamma-glutamate keeps an alpha carbonyl O the patch would collide with.

    The database's C-terminus patch adds atoms called O and OXT. FGA links
    through CD, so the O it would replace is on the sidechain and the alpha
    backbone's own O survives -- two atoms of one name, which no residue type
    can hold.
    """
    prepared, known = _prepared("gamma_peptide_1gac")
    cterm = next(r for r in prepared.chemical.residues if r.name == "FGA:cterm")
    names = [a.name for a in cterm.atoms]
    assert len(names) == len(set(names)), "duplicate atom name"
    assert "O" in names


def test_a_cap_has_no_termini_variants() -> None:
    """A cap's one connection is the chain's, so it has no other end.

    Patching it would make the cap a free molecule, which is the ligand path's
    business rather than a variant of this residue.
    """
    prepared, known = _prepared("capped_peptide_ace_nme")
    added = {r.name for r in prepared.chemical.residues if r.name not in known}
    assert added == {"ACE", "NME"}


@pytest.mark.parametrize(
    "stem", ["nmethyl_peptide_6mvz", "gamma_peptide_1gac", "collagen_hyp_1bkv"]
)
def test_every_variant_carries_charges_for_all_of_its_atoms(stem: str) -> None:
    """A missing charge fails the whole structure, used variant or not.

    PackedBlockTypes packs every variant of every residue it is given, so a
    terminal form nothing sits in still has to resolve.
    """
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
        variants.append("")  # unpatched last, as the elec resolver does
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
    # charges are not renormalized: a terminal form is charged as the molecule
    #    it is, and what its stub carries is not the residue's to redistribute
    assert nets


def test_a_params_file_carries_the_patches_it_needs(default_database, tmp_path) -> None:
    """A saved residue that loses its patches cannot sit at a chain end."""
    from tmol_core.ligand import load_params_file
    from tmol_core.ligand import write_params_file
    from tmol_core.ligand._registry import _inject_ligand_preparations

    prep = _prepare("MLE")
    path = tmp_path / "mle.tmol"
    write_params_file([prep], str(path))
    assert "adds_patches" in path.read_text()

    loaded = load_params_file(path)
    assert len(loaded) == 1
    assert {p.display_name for p in loaded[0].adds_patches} == {"nterm", "cterm"}
    assert all(p.applies_to.base_names == ("MLE",) for p in loaded[0].adds_patches)

    # and the round-tripped residue still takes both termini
    injected = _inject_ligand_preparations(default_database, loaded)
    names = {r.name for r in injected.chemical.residues}
    assert {"MLE", "MLE:nterm", "MLE:cterm"} <= names


# atom types that describe a peptide backbone or its termini; a residue
# prepared as a ligand carries ligand types throughout, its chain ends included
_PEPTIDE_TERMINUS_TYPES = _PEPTIDE_BACKBONE_TYPES | {"OOC", "Hpol", "Nlys"}


@pytest.mark.parametrize("code", ["MLE", "B3K", "HAO"])
def test_a_generated_patch_types_its_atoms_as_a_ligand(code: str) -> None:
    """A terminus typed as a peptide's is a different type system from the rest.

    The residue's own atoms come from the ligand typer, so its chain ends have
    to as well -- an OOC oxygen and a ligand carboxylate oxygen are different
    hbond acceptors.
    """
    prep = _prepare(code)
    assert prep.adds_patches
    for patch in prep.adds_patches:
        typed = [a.atom_type for a in (*patch.add_atoms, *patch.modify_atoms)]
        assert typed
        assert not set(typed) & _PEPTIDE_TERMINUS_TYPES, (code, patch.name, typed)


def _nterm_patch(code: str):
    return next(p for p in _prepare(code).adds_patches if p.display_name == "nterm")


def test_a_terminus_is_protonated_by_its_own_chemistry() -> None:
    """The protonation state comes from Dimorphite, per residue.

    The database's patch adds as many protons as an alpha backbone's amide
    nitrogen takes once charged, which is the only state it can express. A
    chain end that is not an amine of that kind takes a different one, and
    what it takes is Dimorphite's call rather than this pipeline's.
    """
    aliphatic = _nterm_patch("B3K")
    aromatic = _nterm_patch("HAO")

    assert len(aliphatic.add_atoms) == 3
    assert len(aromatic.add_atoms) < len(aliphatic.add_atoms)

    # and the nitrogen itself is typed differently for it
    def site_type(patch):
        return next(a.atom_type for a in patch.modify_atoms)

    assert site_type(aromatic) != site_type(aliphatic)


def test_a_terminal_group_is_built_at_the_angle_its_geometry_calls_for() -> None:
    """What the icoors produce, rather than what they say.

    A carboxylate carbon is trigonal, so its two oxygens sit 120 degrees apart.
    An icoor stores the supplement of the angle it builds, so a value carried
    over from a tetrahedral site would show up here as roughly 109.
    """
    prepared, _known = _prepared("nmethyl_peptide_6mvz")
    restype = next(r for r in prepared.chemical.residues if r.name == "MLE:cterm")
    coords = _ideal_coords_by_name(restype)

    connection = next(c.atom for c in restype.connections if c.name == "down")
    assert connection  # the acid end is patched, so the amine end remains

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
    cosine = numpy.dot(first, second) / (
        numpy.linalg.norm(first) * numpy.linalg.norm(second)
    )
    angle = numpy.degrees(numpy.arccos(numpy.clip(cosine, -1.0, 1.0)))
    assert angle == pytest.approx(120.0, abs=8.0), angle


def test_a_terminus_that_cannot_be_built_falls_back_to_the_residue(
    default_database,
) -> None:
    """Best effort rather than refusal, and never in another type system.

    Where the terminal form cannot be built, its atoms are typed and charged
    like the residue's own atoms of the same kind. Only the proton count is
    the database patch's, since nothing else can supply it. Asking for patches
    without a structure to build the terminal form from takes the same path.
    """
    from tmol_core.ligand._terminus_patches import _terminus_patches

    prep = _prepare("MLE")
    residue = internal_residue("MLE")
    profile = _profile_for_atom_array(
        residue, connection_atoms("MLE"), default_database.chemical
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
        # the residue's own types, never the database patch's peptide ones
        assert not typed & _PEPTIDE_TERMINUS_TYPES, (patch.name, typed)
        assert typed <= own, (patch.name, typed - own)

    # and it says so, rather than quietly standing in for a measured one
    assert all(chemistry["measured"] is False for _p, _t, chemistry in generated)
