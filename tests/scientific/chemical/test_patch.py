"""Patched chemistry in the active frontend's parameter database and poses."""

from attrs import evolve

from tests.data import DATA
from tmol_core.chemical import ChemicalDatabase
from tmol_core.chemical.metal_donors import _metal_donor_patch
from tmol_core.chemical.patching import PatchedChemicalDatabase, _validate_raw_residue
from tmol_core.ligand._conjugation_patches import _conjugation_patch
from tmol_core.ligand._params_file import _load_params_files
from tmol_core.ligand._registry import _inject_ligand_preparations


def test_neutral_terminal_retyping_composes_with_metal_connections(default_database):
    database = default_database.chemical
    neutral = next(v for v in database.variants if v.display_name == "nterm_neutral")
    neutral = evolve(
        neutral,
        name="NeutralGlyTest",
        applies_to=evolve(neutral.applies_to, base_names=("GLY",)),
    )
    patches = (neutral, _metal_donor_patch("GLY", "N"), _metal_donor_patch("GLY", "O"))
    patched = database.with_variants_applied(patches)
    matching = [
        r
        for r in patched.residues
        if r.base_name == "GLY"
        and set(r.name.split(":")[1:]) == {"nterm_neutral", "metal_N", "metal_O"}
    ]
    assert len(matching) == 1
    residue = matching[0]
    assert next(a.atom_type for a in residue.atoms if a.name == "N") == "NlysDepro"
    assert {c.name: c.atom for c in residue.connections} == {
        "up": "C",
        "metal_N": "N",
        "metal_O": "O",
    }
    assert len(residue.connections) == 3
    assert patched.with_variants_applied(patches) is patched


def test_patched_pdb(api, device):
    pose = api.pose_stack_from_file(
        DATA / "pdb/1ubq.pdb",
        device=device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    assert pose.block_type(0, 0).name == "MET:nterm"
    assert pose.block_type(0, pose.max_n_blocks - 1).name == "GLY:cterm"


def test_terminal_and_conjugation_patches_preserve_torsion_support_in_either_order(
    default_database,
):
    path = DATA / "ligand_params/5cm_patch_composition.tmol"
    (prep,) = _load_params_files([str(path)])
    db = _inject_ligand_preparations(default_database, [prep])
    base = next(r for r in db.chemical.residues if r.name == "5CM")
    conjugation = _conjugation_patch(base, "C5'", db.chemical, chi_name="chi20")
    assert conjugation.add_torsions[0].a.atom == "P"
    termini = tuple(v for v in db.chemical.variants if v.applies_to.matches(base))
    inventories = []
    for variants in ((conjugation, *termini), (*termini, conjugation)):
        unpatched = ChemicalDatabase(
            element_types=db.chemical.element_types,
            atom_types=db.chemical.atom_types,
            residues=(base,),
            variants=variants,
        )
        patched = PatchedChemicalDatabase.from_chem_db(unpatched)
        forms = {frozenset(r.name.split(":")) for r in patched.residues}
        assert frozenset(("5CM", "conj_C5'")) in forms
        assert frozenset(("5CM", "na5prime")) in forms
        assert not any({"na5prime", "conj_C5'"} <= names for names in forms)
        for residue in patched.residues:
            _validate_raw_residue(residue)
            if "conj_C5'" in residue.name:
                assert "chi20" in {t.name for t in residue.torsions}
                assert "chi20" in {c.chi_dihedral for c in residue.chi_samples}
        inventories.append(forms)
    assert inventories[0] == inventories[1]
