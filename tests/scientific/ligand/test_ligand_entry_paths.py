"""Ligand preparation from SMILES, CIF and atom arrays, including parameter replay."""

from dataclasses import replace

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
import pytest
import yaml

from tests.data import COMT_MOL2, DATA
from tmol_core.io import atom_array_from_file
from tmol_core.ligand import (
    LigandPreparationError,
    _preparation,
    inject_params_file,
    inject_params_files,
    load_params_file,
    write_params_file,
)
from tmol_core.runtime import to_numpy


@pytest.mark.parametrize(
    "smiles", ["[NH3+][C@H](C)C(=O)[O-]", "[NH3+][C@@H](C)C(=O)[O-]"]
)
@pytest.mark.usefixtures("conformer_execution")
def test_seeded_preparation_owns_its_molecule(api, backend, smiles, device):
    from rdkit import Chem
    from rdkit.Geometry import Point3D
    from tmol_core.ligand._rdkit_backend import _conformer
    from tmol_core.ligand import nonstandard_residue_info_from_smiles_via_mol2

    first = _conformer(smiles, seed=47)
    expected = Chem.MolToMolBlock(first)
    first.GetConformer().SetAtomPosition(0, Point3D(100, 200, 300))
    first.GetAtomWithIdx(0).SetFormalCharge(0)
    assert Chem.MolToMolBlock(_conformer(smiles, seed=47)) == expected
    info = nonstandard_residue_info_from_smiles_via_mol2(
        smiles, res_name="LG1", protonate=False, seed=47
    )
    database, _ = api.ligand.prepare_ligand_from_smiles(
        smiles, res_name="LG1", protonate=False, seed=47
    )
    pose = api.pose_stack_from_atom_array(
        info.atom_array,
        device=device,
        param_db=database,
        optimize_hydrogens=False,
    )
    bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
    heavy = info.atom_array[info.atom_array.element != "H"]
    observed = pose.coords[0, [bt.atom_to_idx[name] for name in heavy.atom_name]]
    np.testing.assert_allclose(backend.numpy(observed), heavy.coord, atol=1e-5)
    backend.assert_ligand_minimizes(pose, database)


def test_prepare_ligand_from_cif_preserves_selected_model(
    api, backend, device, tmp_path
):
    import gzip
    from tmol_core.ligand._preparation import _ligand_info_from_cif

    cif = pdbx.CIFFile.read(DATA / "ligand_cif_fixtures" / "vww.bonds_present.cif")
    original = pdbx.get_structure(cif, model=1, include_bonds=True)
    shifted = original.copy()
    shifted.coord += 100
    pdbx.set_structure(cif, struc.stack([original, shifted]))
    path = tmp_path / "two_models.cif.gz"
    with gzip.open(path, "wt") as stream:
        cif.write(stream)
    info = _ligand_info_from_cif(
        path, "LONG_LIGAND", atom_array_reader=api.atom_array_from_file
    )
    assert info.atom_names == tuple(original.atom_name)
    assert np.all(info.atom_array.res_name == "LONG_LIGAND")
    np.testing.assert_array_equal(info.coords, original.coord)
    database, ordering = api.ligand.prepare_ligand_from_cif(
        path, res_name="LONG_LIGAND"
    )
    assert set(info.atom_names) <= set(
        ordering.restypes_ordered_atom_names["LONG_LIGAND"]
    )
    pose = api.pose_stack_from_atom_array(
        info.atom_array,
        device=device,
        param_db=database,
        optimize_hydrogens=False,
    )
    bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
    observed = pose.coords[0, [bt.atom_to_idx[name] for name in info.atom_names]]
    np.testing.assert_allclose(
        backend.numpy(observed), original.coord, atol=0, rtol=0, equal_nan=False
    )
    backend.assert_ligand_minimizes(pose, database)
    shifted.res_id += 1
    pdbx.set_structure(cif, struc.concatenate([original, shifted]))
    multiple = tmp_path / "two_residues.cif"
    cif.write(multiple)
    with pytest.raises(ValueError, match="exactly one residue"):
        api.ligand.prepare_ligand_from_cif(multiple)


def test_tmol_params_roundtrip_and_inject(default_database, prep, tmp_path) -> None:

    tmol_file = tmp_path / "lig.tmol"
    write_params_file([prep], str(tmol_file))

    loaded = load_params_file(tmol_file)
    assert len(loaded) == 1
    assert loaded[0].residue_type.name == prep.residue_type.name
    loaded[0].partial_charges.clear()
    assert load_params_file(tmol_file)[0].partial_charges

    injected = inject_params_file(default_database, tmol_file)
    assert any(r.name == prep.residue_type.name for r in injected.chemical.residues)

    injected_multi = inject_params_files(default_database, [tmol_file])
    assert any(
        r.name == prep.residue_type.name for r in injected_multi.chemical.residues
    )


def test_tmol_loader_accepts_minor_version_difference(prep, tmp_path) -> None:

    prep = replace(prep, atom_type_elements=None)
    tmol_file = tmp_path / "lig.tmol"
    write_params_file([prep], str(tmol_file))
    load_params_file(tmol_file)

    payload = yaml.safe_load(tmol_file.read_text())
    payload["version"] = "1.9"
    tmol_file.write_text(yaml.safe_dump(payload))
    loaded = load_params_file(tmol_file)
    assert loaded and loaded[0].residue_type.name == prep.residue_type.name


def test_tmol_loader_warns_when_no_charges(prep, tmp_path) -> None:

    tmol_file = tmp_path / "lig.tmol"
    write_params_file([prep], str(tmol_file))

    doc = yaml.safe_load(tmol_file.read_text())
    doc["elec"] = {"atom_charge_parameters": []}
    tmol_file.write_text(yaml.safe_dump(doc))

    loaded = load_params_file(tmol_file)
    assert loaded
    assert all(c == 0.0 for c in loaded[0].partial_charges.values()) or (
        loaded[0].partial_charges == {}
    )


_DIVERSE_SMILES = {
    "benzene": "c1ccccc1",
    "pyridine": "c1ccncc1",
    "pyrrole": "c1cc[nH]c1",
    "furan": "c1ccoc1",
    "thiophene": "c1ccsc1",
    "imidazole": "c1c[nH]cn1",
    "benzoic_acid": "O=C(O)c1ccccc1",
    "benzamide": "O=C(N)c1ccccc1",
    "methanesulfonamide": "CS(=O)(=O)N",
    "nitrobenzene": "O=[N+]([O-])c1ccccc1",
    "aminopyridine": "Nc1ccccn1",
    "trifluoromethylbenzene": "FC(F)(F)c1ccccc1",
    "chlorobromobenzene": "Clc1ccc(Br)cc1",
    "acetanilide": "CC(=O)Nc1ccccc1",
    "cyclopropanecarboxamide": "NC(=O)C1CC1",
    "ethanolamine": "NCCO",
}


@pytest.mark.parametrize("name", sorted(_DIVERSE_SMILES))
def test_prepare_ligand_from_smiles_registers(default_database, api, name: str) -> None:
    """Each diverse ligand prepares and registers via the SMILES path."""

    smiles = _DIVERSE_SMILES[name]
    param_db, _ = api.ligand.prepare_ligand_from_smiles(
        smiles,
        param_db=default_database,
        res_name="LG1",
    )
    residue = next((r for r in param_db.chemical.residues if r.name == "LG1"), None)
    assert residue is not None, f"{name} ({smiles}) did not register"
    assert len(residue.atoms) > 0


CIF_INPUTS = DATA / "protein_ligand_test" / "cif_inputs"

# A diverse subset of the DUD-derived ligand CIFs: varied ring systems,
# heteroatoms, halogens and charged groups, to exercise the typing/rename
# branches of the full CIF -> params path.
_CIF_LIGANDS = ["ada", "cdk2", "cox2", "hivrt", "src", "egfr"]


@pytest.mark.parametrize("name", _CIF_LIGANDS)
def test_prepare_ligand_from_cif_inputs(default_database, api, name: str) -> None:
    """Diverse real ligand CIFs prepare end-to-end via the unified path."""

    cif = CIF_INPUTS / f"{name}.ligand.cif"
    param_db, _ = api.ligand.prepare_ligand_from_cif(
        str(cif), param_db=default_database
    )
    # At least one new (non-canonical) residue should have been registered.
    default_names = {r.name for r in default_database.chemical.residues}
    new_names = [
        r.name for r in param_db.chemical.residues if r.name not in default_names
    ]
    assert new_names, f"{name}: no new ligand residue registered"


def test_prepare_ligands_writes_params_output(default_database, api, tmp_path) -> None:
    """prepare_ligands over a ligand AtomArray writes a reusable .tmol file."""

    arr = atom_array_from_file(CIF_INPUTS / "ada.ligand.cif")
    out = tmp_path / "out.tmol"
    param_db, ordering = api.ligand.prepare_ligands(
        arr,
        param_db=default_database,
        params_output=str(out),
    )
    assert out.exists() and out.stat().st_size > 0
    assert ordering is not None


@pytest.mark.parametrize("entrypoint", ["context", "pose"])
def test_public_atom_array_entrypoints_write_reusable_params(
    api, tmp_path, entrypoint, device
):
    """Context-normalized preparation is the same path for saved parameters."""

    array = atom_array_from_file(CIF_INPUTS / "ada.ligand.cif")
    original = array.copy()
    output = tmp_path / "prepared.tmol"
    options = dict(
        prepare_ligands=True,
        ligand_seed=42,
        ligand_params_output=str(output),
    )
    if entrypoint == "context":
        context = api.io.build_context_from_atom_array(array, device=device, **options)
        pose = api.pose_stack_from_atom_array(
            array, device=device, context=context, optimize_hydrogens=False
        )
    else:
        pose = api.pose_stack_from_atom_array(
            array, device=device, optimize_hydrogens=False, **options
        )
    assert output.is_file() and output.stat().st_size > 0
    reloaded = api.pose_stack_from_atom_array(
        array,
        device=device,
        prepare_ligands=True,
        ligand_seed=42,
        ligand_params_files=[str(output)],
        optimize_hydrogens=False,
    )
    np.testing.assert_allclose(
        to_numpy(pose.coords),
        to_numpy(reloaded.coords),
        rtol=0,
        atol=0,
        equal_nan=False,
    )
    assert [bt.name for bt in pose.packed_block_types.active_block_types] == [
        bt.name for bt in reloaded.packed_block_types.active_block_types
    ]
    np.testing.assert_array_equal(array.coord, original.coord)
    np.testing.assert_array_equal(array.bonds.as_array(), original.bonds.as_array())
    for category in original.get_annotation_categories():
        np.testing.assert_array_equal(
            array.get_annotation(category), original.get_annotation(category)
        )


def test_prepare_ligands_accepts_single_model_stack(api) -> None:
    """An AtomArrayStack with one model is accepted (and default db resolved)."""

    cif = pdbx.CIFFile.read(str(CIF_INPUTS / "ada.ligand.cif"))
    stack = pdbx.get_structure(cif, include_bonds=True, extra_fields=["charge"])
    if not isinstance(stack, struc.AtomArrayStack):
        stack = struc.stack([stack])
    assert len(stack) == 1
    # No param_db passed -> default resolved internally.
    param_db, _ = api.ligand.prepare_ligands(stack)
    assert param_db is not None


def test_prepare_ligands_rejects_multi_model_stack(default_database, api) -> None:
    """An AtomArrayStack with multiple models is rejected with a clear error."""

    arr = atom_array_from_file(CIF_INPUTS / "ada.ligand.cif")
    stack = struc.stack([arr, arr])
    with pytest.raises(TypeError, match="single AtomArray"):
        api.ligand.prepare_ligands(stack, param_db=default_database)


def test_prepare_ligands_strict_raises_on_unpreparable_ligand(
    default_database, api
) -> None:
    """A ligand that cannot yield a SMILES raises under strict_ligands=True."""

    # The parp ligand CIF has bond orders the unified SMILES path can't use, so
    # on-the-fly preparation fails -- strict mode must surface that loudly.
    arr = atom_array_from_file(CIF_INPUTS / "parp.ligand.cif")
    with pytest.raises(LigandPreparationError):
        api.ligand.prepare_ligands(arr, param_db=default_database, strict_ligands=True)


def test_prepare_ligands_lenient_skips_unpreparable_ligand(
    default_database, api
) -> None:
    """The same ligand is skipped with a warning under strict_ligands=False."""

    arr = atom_array_from_file(CIF_INPUTS / "parp.ligand.cif")
    param_db, ordering = api.ligand.prepare_ligands(
        arr, param_db=default_database, strict_ligands=False
    )
    # Lenient mode returns a (possibly unchanged) database rather than raising.
    assert param_db is not None
    assert ordering is not None


@pytest.mark.parametrize("strict_ligands", [True, False])
def test_prepare_ligands_honors_lenient_mode_for_ligand_preparation_errors(
    default_database, api, monkeypatch, strict_ligands
) -> None:
    """A LigandPreparationError from a ligand is skipped when not strict.

    Preparation raises this directly when a conjugated residue needs chemistry
    tmol does not support. Lenient mode must drop it like any other unknown
    rather than crash.
    """

    def fail(*args, **kwargs):
        raise LigandPreparationError("unsupported element in conjugated partner")

    monkeypatch.setattr(_preparation, "_prepare_ligand_via_smiles", fail)
    monkeypatch.setattr(_preparation, "_prepare_polymer_residue", fail)

    arr = atom_array_from_file(CIF_INPUTS / "parp.ligand.cif")
    if strict_ligands:
        with pytest.raises(LigandPreparationError):
            api.ligand.prepare_ligands(
                arr, param_db=default_database, strict_ligands=True
            )
        return
    param_db, ordering = api.ligand.prepare_ligands(
        arr, param_db=default_database, strict_ligands=False
    )
    assert param_db is not None
    assert ordering is not None


@pytest.mark.parametrize("strict_ligands", [True, False])
def test_prepare_ligands_rejects_incomplete_generated_chemistry(
    default_database, api, monkeypatch, caplog, strict_ligands
) -> None:
    """Authored heavy atoms missing from generated chemistry raise or skip."""
    import logging

    import attr

    arr = atom_array_from_file(CIF_INPUTS / "ada.ligand.cif")
    source_atom_names = arr.atom_name.copy()
    original_prepare = _preparation.prepare_single_ligand

    def omit_c1(*args, **kwargs):
        prep = original_prepare(*args, **kwargs)
        assert any(atom.name == "C1" for atom in prep.residue_type.atoms)
        residue_type = attr.evolve(
            prep.residue_type,
            atoms=tuple(atom for atom in prep.residue_type.atoms if atom.name != "C1"),
        )
        return replace(prep, residue_type=residue_type)

    monkeypatch.setattr(_preparation, "prepare_single_ligand", omit_c1)
    base = default_database

    if strict_ligands:
        with pytest.raises(LigandPreparationError, match=r"L_1.*C1"):
            api.ligand.prepare_ligands(
                arr, param_db=base, strict_ligands=True, seed=1234
            )
    else:
        with caplog.at_level(logging.WARNING, logger=_preparation.__name__):
            prepared, _ = api.ligand.prepare_ligands(
                arr, param_db=base, strict_ligands=False, seed=1234
            )
        assert prepared is base
        assert "Skipping L_1" in caplog.text
        assert "C1" in caplog.text

    assert (arr.atom_name == source_atom_names).all()


def test_prepare_ligands_with_params_files_skips_reprep(
    default_database, api, tmp_path
) -> None:
    """A residue supplied via params_files is already known, so no re-prep."""

    # Build a .tmol for the mol2 ligand named LG1.
    info = api.ligand.nonstandard_residue_info_from_mol2(COMT_MOL2, res_name="LG1")
    prep = api.ligand.prepare_single_ligand(info)
    tmol_file = tmp_path / "lg1.tmol"
    write_params_file([prep], str(tmol_file))

    arr = atom_array_from_file(CIF_INPUTS / "ada.ligand.cif")
    param_db, _ = api.ligand.prepare_ligands(
        arr,
        param_db=default_database,
        params_files=[str(tmol_file)],
    )
    assert any(r.name == "LG1" for r in param_db.chemical.residues)


def test_a_component_of_unbonded_fragments_builds_scores_packs_and_minimizes(
    api,
    backend,
    device,
):
    # ethanol and a hydroxide that is not bonded to it, both in residue ZZF
    names = ["C1", "C2", "O1", "O2", "H1", "H2", "H3", "H4", "H5", "H6", "H7"]
    array = struc.AtomArray(len(names))
    array.atom_name = names
    array.element = [n[0] for n in names]
    array.coord = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.52, 0.0, 0.0],
            [2.02, 1.34, 0.0],
            [5.5, 0.0, 0.0],
            [-0.37, 1.03, 0.0],
            [-0.37, -0.51, 0.89],
            [-0.37, -0.51, -0.89],
            [1.88, -0.51, 0.89],
            [1.88, -0.51, -0.89],
            [2.99, 1.33, 0.0],
            [5.83, 0.93, 0.0],
        ],
        dtype=np.float32,
    )
    array.res_name[:], array.res_id[:], array.chain_id[:] = "ZZF", 1, "A"
    array.hetero[:] = True
    array.set_annotation("charge", np.array([0, 0, 0, -1] + [0] * 7))
    bonds = [(0, 1), (1, 2), (0, 4), (0, 5), (0, 6), (1, 7), (1, 8), (2, 9), (3, 10)]
    array.bonds = struc.BondList(
        len(names), np.array([(a, b, struc.BondType.SINGLE) for a, b in bonds])
    )
    pose, context = api.pose_stack_from_atom_array(
        array,
        device=device,
        prepare_ligands=True,
        return_context=True,
        ligand_seed=0,
        optimize_hydrogens=False,
    )
    database = context.parameter_database
    (residue,) = [r for r in database.chemical.residues if r.name == "ZZF"]
    assert {a.name for a in residue.atoms} == set(names)
    assert {a.name for a in residue.atoms} == {i.name for i in residue.icoors}
    # the tree joins the fragments, but no bond does
    hydroxide = {"O2", "H7"}
    assert all((a in hydroxide) == (b in hydroxide) for a, b, *_ in residue.bonds)

    block_type = pose.packed_block_types.active_block_types[
        int(pose.block_type_ind[0, 0])
    ]
    heavy = ["C1", "C2", "O1", "O2"]
    observed = pose.coords[0, [block_type.atom_to_idx[n] for n in heavy]]
    np.testing.assert_allclose(backend.numpy(observed), array.coord[:4], atol=1e-4)
    backend.assert_ligand_minimizes(pose, database)

    # the packer's rotamer tree and the torsion-space minimizer reach both
    #    fragments through the same tree-only edge
    packed = api.pose_stack_from_atom_array(
        array, device=device, param_db=database, optimize_hydrogens=True
    )
    assert np.isfinite(
        backend.numpy(packed.coords)[backend.numpy(packed.real_atoms)]
    ).all()

    sfxn = api.beta2016_score_function(device=pose.device, param_db=database)
    move_map = api.MoveMap.from_pose_stack(pose)
    move_map.move_all_jumps = True
    move_map.move_all_named_torsions = True
    minimized = api.run_kin_min(
        pose, sfxn, api.FoldForest.reasonable_fold_forest(pose), move_map
    )
    energy = sfxn.render_whole_pose_scoring_module(pose)
    assert np.isfinite(
        backend.numpy(minimized.coords)[backend.numpy(minimized.real_atoms)]
    ).all()
    assert (
        float(energy(minimized.coords).sum()) <= float(energy(pose.coords).sum()) + 1e-3
    )
