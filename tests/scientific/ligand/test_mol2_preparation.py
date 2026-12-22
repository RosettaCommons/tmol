"""MOL2 atom names, protonation, charge recovery and serialization."""

import numpy as np
import pytest
from rdkit import Chem

from tests.data import COMT_MOL2, DATA
from tmol_core.ligand._detect import _nonstandard_residue_info_from_mol2_block
from tmol_core.ligand._rdkit_mol import _ligand_atom_array_to_rdkit_mol
from tmol_core.runtime import to_numpy


@pytest.mark.parametrize("code", ["3djf", "1tou", "4yt6"])
def test_prepared_charge_recovers_source_resonance_and_scores(
    api, backend, code, device
):
    path = DATA / "sweep_regressions" / f"aromatic_charge_{code}.mol2"
    text = path.read_text()
    info = _nonstandard_residue_info_from_mol2_block(text, res_name="LIG")
    actual = _ligand_atom_array_to_rdkit_mol(info, keep_hydrogens=True)
    reference = next(
        iter(Chem.SDMolSupplier(str(path.with_suffix(".sdf")), removeHs=False))
    )

    def resonance(molecule):
        return {
            Chem.MolToSmiles(form, isomericSmiles=False)
            for form in Chem.ResonanceMolSupplier(Chem.RemoveHs(molecule))
        }

    assert resonance(actual) & resonance(reference)
    assert Chem.GetFormalCharge(actual) == Chem.GetFormalCharge(reference)
    atoms = [
        line.split()
        for line in text.split("@<TRIPOS>ATOM\n")[1].split("@<TRIPOS>")[0].splitlines()
        if line.strip()
    ]
    bonds = [
        line.split()
        for line in text.split("@<TRIPOS>BOND\n")[1].split("@<TRIPOS>")[0].splitlines()
        if line.strip()
    ]
    assert info.atom_names == tuple(row[1] for row in atoms)
    np.testing.assert_allclose(
        info.coords, [[float(v) for v in row[2:5]] for row in atoms], atol=1e-5
    )
    assert {
        frozenset((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
        for bond in actual.GetBonds()
    } == {frozenset((int(row[1]) - 1, int(row[2]) - 1)) for row in bonds}
    assert actual.GetNumAtoms() == len(atoms)  # Includes every supplied hydrogen.
    assert not any(atom.GetNumRadicalElectrons() for atom in actual.GetAtoms())
    database, _ = api.ligand.prepare_ligand_from_mol2(path, res_name="LIG", mode="keep")
    pose = api.pose_stack_from_atom_array(
        info.atom_array,
        device=device,
        param_db=database,
        optimize_hydrogens=False,
        ligand_hydrogens="input",
    )
    block = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
    np.testing.assert_allclose(
        backend.numpy(pose.coords)[
            0, [block.atom_to_idx[name] for name in info.atom_names]
        ],
        info.coords,
        atol=1e-5,
    )
    backend.assert_ligand_minimizes(pose, database)


@pytest.mark.parametrize(
    "fixture",
    ["er_agonist", "fgfr1", "trypsin", "na", "ammonia", "carbonate", "phosphate"],
)
def test_prepare_ligand_from_mol2_registers_residue(
    api, backend, fixture, device, tmp_path
):
    path = DATA / "protein_ligand_test" / f"{fixture}.lig.mol2"
    if fixture == "ammonia":
        path = tmp_path / "incomplete_hydrogens.mol2"
        path.write_text(
            "@<TRIPOS>MOLECULE\nammonia\n1 0 0 0 0\nSMALL\nUSER_CHARGES\n"
            "@<TRIPOS>ATOM\n1 N 1.0 2.0 3.0 N.3 1 LIG 0.0\n"
            "@<TRIPOS>UNITY_ATOM_ATTR\n1 1\ncharge 0\n"
        )
    if fixture == "carbonate":
        path = tmp_path / "delocalized_carbonate.mol2"
        path.write_text(
            "@<TRIPOS>MOLECULE\ncarbonate\n4 3 0 0 0\nSMALL\nNO_CHARGES\n"
            "@<TRIPOS>ATOM\n1 C 0 0 0 C.2 1 CO3\n2 O1 1.25 0 0 O.co2 1 CO3\n"
            "3 O2 -0.625 1.083 0 O.co2 1 CO3\n4 O3 -0.625 -1.083 0 O.co2 1 CO3\n"
            "@<TRIPOS>UNITY_ATOM_ATTR\n3 1\ncharge -1\n4 1\ncharge -1\n"
            "@<TRIPOS>BOND\n1 1 2 ar\n2 1 3 ar\n3 1 4 ar\n"
        )
    if fixture == "phosphate":
        path = tmp_path / "delocalized_phosphate.mol2"
        path.write_text(
            "@<TRIPOS>MOLECULE\nethylphosphate\n7 6 0 0 0\nSMALL\nNO_CHARGES\n"
            "@<TRIPOS>ATOM\n1 C1 -3 0 0 C.3 1 LIG\n2 C2 -1.5 0 0 C.3 1 LIG\n"
            "3 O -0.5 1 0 O.3 1 LIG\n4 P 1 1 0 P.3 1 LIG\n"
            "5 O1 1.5 2.4 0 O.co2 1 LIG\n6 O2 1.5 0 1 O.co2 1 LIG\n"
            "7 O3 1.5 0 -1 O.co2 1 LIG\n"
            "@<TRIPOS>UNITY_ATOM_ATTR\n6 1\ncharge -1\n7 1\ncharge -1\n"
            "@<TRIPOS>BOND\n1 1 2 1\n2 2 3 1\n3 3 4 1\n"
            "4 4 5 ar\n5 4 6 ar\n6 4 7 ar\n"
        )
    if fixture == "er_agonist":
        lines = path.read_text().splitlines()
        renamed = iter(("long_carbon_label", "long_carbon_label", "long_carbon_label2"))
        section = ""
        for i, line in enumerate(lines):
            fields = line.split()
            if line.startswith("@<TRIPOS>"):
                section = line
            elif (
                section == "@<TRIPOS>ATOM"
                and len(fields) >= 6
                and fields[5].startswith("C.")
            ):
                replacement = next(renamed, None)
                if replacement is not None:
                    fields[1] = replacement
                    lines[i] = " ".join(fields)
        path = tmp_path / "colliding_names.mol2"
        path.write_text("\n".join(lines) + "\n")
    info = api.ligand.nonstandard_residue_info_from_mol2(path, res_name="LG1")
    if fixture == "phosphate":
        assert info.atom_array.charge.sum() == -2
        phosphorus = int((info.atom_array.element == "P").nonzero()[0][0])
        _, orders = info.atom_array.bonds.get_bonds(phosphorus)
        assert sorted(orders) == [1, 1, 1, 2]
    if fixture == "carbonate":
        assert info.atom_array.charge.tolist() == [0, 0, -1, -1]
        assert sorted(info.atom_array.bonds.as_array()[:, 2]) == [1, 1, 2]
    if fixture == "na":
        assert info.atom_array.charge[info.atom_array.atom_name == "NH2"] == 1
        assert info.atom_array.charge.sum() == 0
    param_db, ordering = api.ligand.prepare_ligand_from_mol2(
        path, res_name="LG1", seed=17
    )
    assert len(set(info.atom_names)) == len(info.atom_names)
    names = set(ordering.restypes_ordered_atom_names["LG1"])
    assert set(info.atom_array.atom_name[info.atom_array.element != "H"]) <= names
    if not info.protonate:
        charges = {
            p.atom: p.charge
            for p in param_db.scoring.elec.atom_charge_parameters
            if p.res == "LG1"
        }
        for atom in info.atom_array[info.atom_array.element != "H"]:
            assert charges[atom.atom_name] == info.partial_charges[atom.atom_name]
    pose = api.pose_stack_from_atom_array(
        info.atom_array,
        device=device,
        param_db=param_db,
        optimize_hydrogens=False,
    )
    if fixture == "ammonia":
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
        nitrogen = pose.coords[0, bt.atom_to_idx["N"]]
        np.testing.assert_array_equal(backend.numpy(nitrogen), [1, 2, 3])
        hydrogen = pose.coords[
            0, [i for i, atom in enumerate(bt.atoms) if atom.name != "N"]
        ]
        # Ammonia (pKa 9.25) is ammonium at pH 7.4.
        assert hydrogen.shape == (4, 3)
        lengths = np.linalg.norm(backend.numpy(hydrogen - nitrogen), axis=-1)
        assert np.all((lengths > 0.9) & (lengths < 1.2))
    backend.assert_ligand_minimizes(pose, param_db)
    output = tmp_path / "ligand.tmol"
    api.ligand.write_params_from_mol2(path, output, res_name="LG1", seed=17)
    assert output.is_file()
    if fixture == "na":
        # Inferred guanidinium charge may repair this old Tripos file, but a
        # contradictory explicitly declared charge must not be overwritten.
        contradictory = tmp_path / "declared_neutral_guanidinium.mol2"
        contradictory.write_text(
            path.read_text() + "\n@<TRIPOS>UNITY_ATOM_ATTR\n23 1\ncharge 0\n"
        )
        with pytest.raises(ValueError, match="sanitizable chemical graph"):
            api.ligand.prepare_ligand_from_mol2(contradictory)


def test_partially_protonated_atom_array_builds_complete_ligand(
    default_database, api, device
):
    source = api.ligand.nonstandard_residue_info_from_mol2(
        DATA / "protein_ligand_test" / "ace.lig.mol2", res_name="LG1"
    ).atom_array
    hydrogen_indices = np.flatnonzero(source.element == "H")
    assert len(hydrogen_indices) > 1
    partial = source[np.arange(len(source)) != hydrogen_indices[0]]
    partial_hydrogens = int(np.count_nonzero(partial.element == "H"))

    pose, context = api.pose_stack_from_atom_array(
        partial,
        device=device,
        prepare_ligands=True,
        param_db=default_database,
        return_context=True,
        ligand_seed=17,
        optimize_hydrogens=False,
    )
    residue = next(
        residue
        for residue in context.parameter_database.chemical.residues
        if residue.name == "LG1"
    )
    elements = {
        atom_type.name: atom_type.element
        for atom_type in context.parameter_database.chemical.atom_types
    }
    prepared_hydrogens = sum(elements[atom.atom_type] == "H" for atom in residue.atoms)
    assert prepared_hydrogens > partial_hydrogens
    assert np.isfinite(to_numpy(pose.coords)[to_numpy(pose.real_atoms)]).all()
    block_type = pose.packed_block_types.active_block_types[
        int(pose.block_type_ind[0, 0])
    ]
    assert block_type.n_atoms == len(residue.atoms)


@pytest.mark.parametrize(
    "smiles, expected_charge",
    [("CCOP(=O)(O)O", -2), ("O=P(O)(O)CC(=O)NCCNC(=O)CP(=O)(O)O", -4)],
    ids=["phosphate", "2fzc_eop_phosphonate"],
)
@pytest.mark.usefixtures("conformer_execution")
def test_neutralized_mol2_protonation_workflow(
    api, backend, smiles, expected_charge, device, tmp_path
):
    from atomworks.io.files import CIFWriteConfig, atom_array_to_file
    from tmol_core.ligand import load_params_file
    from tmol_core.ligand._rdkit_backend import smiles_to_charged_mol2

    # Reproduce neutralized phosphate inputs, including the EOP chemistry in
    # 2FZC; this is not the unavailable original PDBbind addH MOL2 file.
    path = tmp_path / "neutralized_addH.mol2"
    path.write_text(smiles_to_charged_mol2(smiles, seed=17).mol2)
    source = api.ligand.nonstandard_residue_info_from_mol2(path, res_name="L_1")
    assert not source.protonate  # Auto preserves complete, prepared input.
    assert source.atom_array.charge.sum() == 0
    assert sum(source.partial_charges.values()) == pytest.approx(0, abs=2e-4)
    heavy = source.atom_array[source.atom_array.element != "H"]
    cif_path = tmp_path / "neutralized.cif"
    atom_array_to_file(
        source.atom_array,
        cif_path,
        config=CIFWriteConfig(ccd_entries={"L_1": source.atom_array}),
    )
    cif_database, _ = api.ligand.prepare_ligand_from_cif(
        cif_path, res_name="L_1", seed=17
    )

    damaged = tmp_path / "untrusted_addH.mol2"
    lines = path.read_text().splitlines()
    lines[4] = "MULLIKEN_CHARGES"
    damaged.write_text("\n".join(lines) + "\n")
    with pytest.raises(
        ValueError, match='mode="keep".*authoritative partial charges.*mode="auto"'
    ):
        api.ligand.prepare_ligand_from_mol2(damaged, mode="keep")
    for input_path, options, charge in (
        (path, {"mode": "auto"}, 0),
        (path, {"mode": "keep"}, 0),
        (path, {"mode": "regenerate"}, expected_charge),
        (damaged, {}, expected_charge),
    ):
        database, _ = api.ligand.prepare_ligand_from_mol2(
            input_path, res_name="L_1", seed=17, **options
        )
        charges = {
            row.atom: row.charge
            for row in database.scoring.elec.atom_charge_parameters
            if row.res == "L_1"
        }
        assert sum(charges.values()) == pytest.approx(charge, abs=2e-4)
        if options.get("mode") == "regenerate":
            assert charges == {
                row.atom: row.charge
                for row in cif_database.scoring.elec.atom_charge_parameters
                if row.res == "L_1"
            }
            assert next(
                r for r in database.chemical.residues if r.name == "L_1"
            ) == next(r for r in cif_database.chemical.residues if r.name == "L_1")
        if charge == 0:
            assert sorted(charges.values()) == sorted(source.partial_charges.values())
            for name in heavy.atom_name:
                assert charges[name] == source.partial_charges[name]
        # Generated ligand types rebuild source H by default, including names
        # that now belong to a different hydrogen after protonation.
        pose = api.pose_stack_from_atom_array(
            source.atom_array,
            device=device,
            param_db=database,
            optimize_hydrogens=False,
        )
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
        assert bt.n_atoms == len(source.atom_names) + charge
        phosphate_oxygens = set()
        for index in (source.atom_array.element == "P").nonzero()[0]:
            neighbors, _ = source.atom_array.bonds.get_bonds(index)
            phosphate_oxygens.update(
                source.atom_array.atom_name[i]
                for i in neighbors
                if source.atom_array.element[i] == "O"
            )
        heavy_names = set(heavy.atom_name)
        phosphate_h = sum(
            (a in phosphate_oxygens and b not in heavy_names)
            or (b in phosphate_oxygens and a not in heavy_names)
            for a, b, *_ in bt.bonds
        )
        assert phosphate_h == (0 if charge else -expected_charge)
        observed = pose.coords[0, [bt.atom_to_idx[name] for name in heavy.atom_name]]
        np.testing.assert_allclose(
            backend.numpy(observed), heavy.coord, atol=0, rtol=0, equal_nan=False
        )
        backend.assert_ligand_minimizes(pose, database)
        output = tmp_path / "ligand.tmol"
        api.ligand.write_params_from_mol2(
            input_path, output, res_name="L_1", seed=17, **options
        )
        loaded = load_params_file(output)[0]
        assert loaded.partial_charges == charges
        assert set(loaded.partial_charges) == {atom.name for atom in bt.atoms}


def _amide_mol2(tmp_path, *, cn=5.02, oxygen="-0.61 1.06"):
    """Translate the terminal NH2 as a group to keep both N-H lengths intact."""
    path = tmp_path / "amide.mol2"
    path.write_text(
        "@<TRIPOS>MOLECULE\nformamide\n6 5 0 0 0\nSMALL\nUSER_CHARGES\n"
        "@<TRIPOS>ATOM\n"
        f"1 C 0 0 0 C.2 1 LIG 0.4\n2 O {oxygen} 0 O.2 1 LIG -0.4\n"
        f"3 H -0.55 -0.95 0 H 1 LIG 0\n4 N {cn} 0 0 N.am 1 LIG -0.6\n"
        f"5 H1 {cn + 0.5} 0.87 0 H 1 LIG 0.3\n6 H2 {cn + 0.5} -0.87 0 H 1 LIG 0.3\n"
        "@<TRIPOS>BOND\n1 1 2 2\n2 1 3 1\n3 1 4 am\n4 4 5 1\n5 4 6 1\n"
    )
    return path


@pytest.mark.parametrize("charge", ["0.77", "1.4"])
def test_mol2_incompatible_charge_total(api, tmp_path, charge):
    path = _amide_mol2(tmp_path, cn=1.35)
    path.write_text(path.read_text().replace("LIG 0.4", f"LIG {charge}"))
    source = api.ligand.nonstandard_residue_info_from_mol2(path)
    assert source.protonate and source.partial_charges is None
    with pytest.raises(ValueError, match="formal charge"):
        api.ligand.prepare_ligand_from_mol2(path, mode="keep")
    database, _ = api.ligand.prepare_ligand_from_mol2(path, res_name="LIG", seed=17)
    charges = [
        row.charge
        for row in database.scoring.elec.atom_charge_parameters
        if row.res == "LIG"
    ]
    assert charges and sum(charges) == pytest.approx(0, abs=1e-3)


@pytest.mark.parametrize(
    "mode, distortion, error",
    [
        ("auto", {}, r"bond C-N.*5\.02"),
        ("keep", {}, r"bond C-N.*5\.02"),
        ("keep", {"cn": 0.2}, r"bond C-N.*0\.2"),
        ("auto", {"cn": 1.35, "oxygen": "1.06 0.61"}, r"angle O-C-N.*29\.9"),
    ],
)
def test_invalid_reference_cannot_be_registered_or_saved(
    api, tmp_path, mode, distortion, error
):
    path = _amide_mol2(tmp_path, **distortion)
    output = path.with_suffix(".tmol")
    options = dict(res_name="LIG", mode=mode, geometry="keep")
    message = rf'amide\.mol2.*LIG.*{error}.*geometry="optimize"'
    with pytest.raises(ValueError, match=message):
        api.ligand.prepare_ligand_from_mol2(path, **options)
    with pytest.raises(ValueError, match=message):
        api.ligand.write_params_from_mol2(path, output, **options)
    assert not output.exists()


@pytest.mark.parametrize("mode", ["keep", "auto", "regenerate"])
def test_geometry_is_independent_of_charge_selection(api, tmp_path, mode):
    from tmol_core.ligand import load_params_file

    path = _amide_mol2(tmp_path, cn=1.65)
    source = api.ligand.nonstandard_residue_info_from_mol2(path, res_name="LIG")
    output = path.with_suffix(".tmol")
    options = dict(res_name="LIG", mode=mode, seed=17)
    charges = []
    for geometry, expected in (("keep", 1.65), ("optimize", 1.36)):
        api.ligand.write_params_from_mol2(path, output, geometry=geometry, **options)
        prep = load_params_file(output)[0]
        (length,) = (
            p.x0
            for p in prep.cartbonded_params.length_parameters
            if {p.atm1, p.atm2} == {"C", "N"}
        )
        assert length == pytest.approx(expected, abs=0.01)
        charges.append(prep.partial_charges)
    assert charges[0] == charges[1]
    assert (charges[0] == source.partial_charges) == (mode != "regenerate")


@pytest.mark.parametrize(
    "fixture, a, b",
    [("comt_2", "C6", "O3"), ("ampc_1", "C4", "S2"), ("cdk2_2", "C3", "C4")],
)
def test_default_geometry_relaxes_stretched_bonds(fixture, a, b):
    from rdkit.Chem import rdMolTransforms
    from tmol_core.ligand._preparation import prepare_single_ligand

    path = COMT_MOL2.with_name(f"{fixture}.mol2")
    source = _nonstandard_residue_info_from_mol2_block(path.read_text(), res_name="LIG")

    def lengths():
        prep = prepare_single_ligand(source, name_source=source)
        assert prep.partial_charges == source.partial_charges
        return {
            frozenset((p.atm1, p.atm2)): p.x0
            for p in prep.cartbonded_params.length_parameters
        }

    reference = lengths()
    mol = _ligand_atom_array_to_rdkit_mol(source, keep_hydrogens=True)
    conf = mol.GetConformer()
    i, j = source.atom_names.index(a), source.atom_names.index(b)
    length = rdMolTransforms.GetBondLength(conf, i, j)
    rdMolTransforms.SetBondLength(conf, i, j, length + 3.5)
    source.atom_array.coord[:] = conf.GetPositions()
    initial = source.atom_array.coord.copy()
    assert lengths() == pytest.approx(reference, abs=0.1)
    np.testing.assert_array_equal(source.atom_array.coord, initial)


def test_prepare_single_ligand_rejects_none_geometry(api, tmp_path):
    source = api.ligand.nonstandard_residue_info_from_mol2(
        _amide_mol2(tmp_path, cn=1.35), res_name="LIG"
    )
    with pytest.raises(ValueError, match='geometry.*"optimize" or "keep".*None'):
        api.ligand.prepare_single_ligand(source, geometry=None)


@pytest.mark.parametrize("option", ["mode", "geometry"])
def test_invalid_mol2_options_fail_before_io(api, tmp_path, option):
    path = tmp_path / "missing.mol2"
    output = path.with_suffix(".tmol")
    invalid = {option: "unknown"}
    message = f"MOL2 {option}.*unknown"
    with pytest.raises(ValueError, match=message):
        api.ligand.prepare_ligand_from_mol2(path, **invalid)
    with pytest.raises(ValueError, match=message):
        api.ligand.write_params_from_mol2(path, output, **invalid)
    assert not output.exists()


def test_keep_geometry_with_missing_hydrogens(api, tmp_path):
    path = tmp_path / "amine.mol2"
    path.write_text(
        "@<TRIPOS>MOLECULE\namine\n2 1 0 0 0\nSMALL\nNO_CHARGES\n"
        "@<TRIPOS>ATOM\n1 N 1.7 0 0 N.3 1 LIG\n2 C 0 0 0 C.3 1 LIG\n"
        "@<TRIPOS>BOND\n1 1 2 1\n"
    )
    database, _ = api.ligand.prepare_ligand_from_mol2(
        path, res_name="LIG", geometry="keep", seed=17
    )
    params = database.scoring.cartbonded.residue_params["LIG"]
    assert len(params.length_parameters) == 7
    for bond in params.length_parameters:
        if {bond.atm1, bond.atm2} == {"C", "N"}:
            assert bond.x0 == pytest.approx(1.7)
        else:
            assert 0.9 < bond.x0 < 1.2


def test_nonfinite_reference_rejected_before_coordinate_math(api, tmp_path):
    source = api.ligand.nonstandard_residue_info_from_mol2(
        _amide_mol2(tmp_path, cn=1.35), res_name="LIG"
    )
    source.atom_array.coord[:2, 0] = [np.nan, np.inf]
    with (
        np.errstate(invalid="raise"),
        pytest.raises(
            ValueError, match="LIG.*nonfinite reference coordinates for C, O"
        ),
    ):
        api.ligand.prepare_single_ligand(source)


def test_prepared_reference_is_separate_from_starting_pose(
    api, backend, device, tmp_path
):
    from tmol_core.ligand import load_params_file

    path = _amide_mol2(tmp_path)
    source = api.ligand.nonstandard_residue_info_from_mol2(path, res_name="LIG")
    options = dict(res_name="LIG")
    database, _ = api.ligand.prepare_ligand_from_mol2(path, **options)
    params = database.scoring.cartbonded.residue_params["LIG"]
    output = path.with_suffix(".tmol")
    api.ligand.write_params_from_mol2(path, output, **options)
    loaded = load_params_file(output)[0]
    assert loaded.cartbonded_params == params
    assert loaded.partial_charges == source.partial_charges
    (length,) = (
        p.x0 for p in params.length_parameters if {p.atm1, p.atm2} == {"C", "N"}
    )
    assert 1.2 < length < 1.5

    pose = api.pose_stack_from_atom_array(
        source.atom_array,
        device=device,
        param_db=database,
        optimize_hydrogens=False,
        ligand_hydrogens="input",
    )
    block = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
    c, n = (block.atom_to_idx[name] for name in ("C", "N"))
    xyz = backend.numpy(pose.coords[0])
    assert np.linalg.norm(xyz[c] - xyz[n]) == pytest.approx(5.02)
    sfxn = api.beta2016_score_function(database, device=device)
    relaxed = api.run_cart_min(pose, sfxn, optimizer_kwargs={"max_iter": 50})
    xyz = backend.numpy(relaxed.coords[0])
    assert np.linalg.norm(xyz[c] - xyz[n]) == pytest.approx(length, abs=0.1)


def test_mol2_rejects_undefined_bonds_and_unparameterized_chemistry(api, tmp_path):
    methane = tmp_path / "methane.mol2"
    methane.write_text(
        "@<TRIPOS>MOLECULE\nmethane\n1 0 0 0 0\nSMALL\nUSER_CHARGES\n"
        "@<TRIPOS>ATOM\n1 C 0.0 0.0 0.0 C.3 1 LIG 0.0\n"
    )
    for operation in (
        lambda: api.ligand.prepare_ligand_from_mol2(methane),
        lambda: api.ligand.write_params_from_mol2(methane, tmp_path / "methane.tmol"),
    ):
        with pytest.raises(ValueError, match="no CS4 atom type"):
            operation()
    for fixture, message in (
        ("fxa", "Undefined MOL2 bond order 'un'"),
        ("parp", "do not define a sanitizable chemical graph"),
    ):
        path = DATA / "protein_ligand_test" / f"{fixture}.lig.mol2"
        with pytest.raises(ValueError, match=message):
            api.ligand.prepare_ligand_from_mol2(path)
        with pytest.raises(ValueError, match=message):
            api.ligand.write_params_from_mol2(path, tmp_path / "ligand.tmol")


def test_write_params_from_mol2_both_formats(api, tmp_path) -> None:

    rosetta = tmp_path / "lig.params"
    api.ligand.write_params_from_mol2(str(COMT_MOL2), str(rosetta), res_name="LG1")
    assert rosetta.exists() and rosetta.stat().st_size > 0

    tmol_out = tmp_path / "lig.tmol"
    api.ligand.write_params_from_mol2(str(COMT_MOL2), str(tmol_out), res_name="LG1")
    assert tmol_out.exists() and tmol_out.stat().st_size > 0


def test_localized_mol2_oxyanions_survive_fallback_reader(api, backend, device):
    """PDBbind 1AKW's FMN needs both the correct ring and its stated O.co2 charges."""

    path = DATA / "sweep_regressions" / "localized_oxyacid_1akw.mol2"
    source = api.ligand.nonstandard_residue_info_from_mol2(
        path, res_name="FMN"
    ).atom_array
    assert source.charge.sum() == -2
    assert source.charge[source.atom_name == "O1P"].tolist() == [0]
    assert source.charge[source.atom_name == "O2P"].tolist() == [-1]
    assert source.charge[source.atom_name == "O3P"].tolist() == [-1]
    pose, context = api.pose_stack_from_atom_array(
        source,
        device=device,
        prepare_ligands=True,
        return_context=True,
        optimize_hydrogens=False,
    )
    block = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
    heavy = source[source.element != "H"]
    coords = pose.coords[0, [block.atom_to_idx[name] for name in heavy.atom_name]]
    np.testing.assert_allclose(backend.numpy(coords), heavy.coord, atol=1e-5)
    backend.assert_ligand_minimizes(pose, context.parameter_database)
