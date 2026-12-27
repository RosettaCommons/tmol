"""Prepare CIF ligands with the selected frontend and score the resulting pose."""

import numpy as np
import pytest

from tests.data import data_path
from tmol_core.chemical.default import default_canonical_ordering
from tmol_core.io import atom_array_from_file
from tmol_core.ligand import LigandPreparationError
from tmol_core.ligand._detect import _detect_nonstandard_residues
from tmol_core.ligand._preparation import _prepare_ligand_via_smiles
from tmol_core.ligand._registry import _inject_ligand_preparations


def test_nitric_oxide_is_not_converted_to_nitroxyl(api, device):
    """1KOI NO has no hydrogen; its radical cannot be filled with an H to prepare it."""

    array = atom_array_from_file(
        data_path("sweep_regressions", "nitric_oxide_1koi.cif.zst")
    )
    with pytest.raises(LigandPreparationError, match=r"\[N:1\]=\[O:2\]"):
        api.pose_stack_from_atom_array(
            array,
            device=device,
            prepare_ligands=True,
            strict_ligands=True,
            optimize_hydrogens=False,
        )


def test_isolated_radical_is_not_protonated(api, device):
    from atomworks.io.utils.ccd import atom_array_from_ccd_code

    ligand = atom_array_from_ccd_code("NO", ccd_mirror_path=None)
    ligand.coord = np.array([[0, 0, 0], [1.15, 0, 0]], dtype=np.float32)
    ligand.del_annotation("charge")
    with pytest.raises(LigandPreparationError, match="Open-shell"):
        api.pose_stack_from_atom_array(
            ligand,
            device=device,
            prepare_ligands=True,
            ligand_hydrogens="names",
            optimize_hydrogens=False,
        )


def test_hem_metal_ligand_skipped(cif_155c_with_hem, api, default_database) -> None:
    """HEM contains Fe; metal ligands are unsupported and skipped when lenient."""
    database, _ = api.ligand.prepare_ligands(
        cif_155c_with_hem, param_db=default_database, strict_ligands=False
    )

    assert "HEM" not in {r.name for r in database.chemical.residues}


def test_hem_metal_ligand_raises_when_strict(
    cif_155c_with_hem, api, default_database
) -> None:
    """Strict preparation rejects the first unsupported HEM or linked UNK."""

    with pytest.raises(LigandPreparationError, match="not supported"):
        api.ligand.prepare_ligands(cif_155c_with_hem, param_db=default_database)


def test_pse_partial_occupancy(cif_1a25_with_pse, api, default_database) -> None:
    """Ligand with partial occupancy (PSE, 0.56) still prepares."""
    database, _ = api.ligand.prepare_ligands(
        cif_1a25_with_pse, param_db=default_database
    )

    assert "PSE" in {r.name for r in database.chemical.residues}


def test_inject_ligand_preparations_is_idempotent(
    cif_184l_with_i4b, default_database, conformer_execution
) -> None:
    """Re-injecting an already-registered ligand preparation is a no-op."""
    ligands = _detect_nonstandard_residues(
        cif_184l_with_i4b, default_canonical_ordering()
    )
    i4b = next(ligand for ligand in ligands if ligand.res_name == "I4B")
    prep = _prepare_ligand_via_smiles(i4b, ph=7.4)

    n_before = len(default_database.chemical.residues)
    extended_db = _inject_ligand_preparations(default_database, [prep])
    assert len(extended_db.chemical.residues) > n_before
    assert any(r.name == "I4B" for r in extended_db.chemical.residues)

    again = _inject_ligand_preparations(extended_db, [prep])
    assert len(again.chemical.residues) == len(extended_db.chemical.residues)


def test_ubq_passes_through_unchanged(biotite_1ubq, api, default_database) -> None:
    """A ligand-free structure leaves the parameter database unchanged."""
    n_before = len(default_database.chemical.residues)
    database, _ = api.ligand.prepare_ligands(biotite_1ubq, param_db=default_database)
    assert len(database.chemical.residues) == n_before


def test_ljlk_halogen_params_exist(default_database) -> None:
    """All halogen types (aromatic and non-aromatic) have LJLK params."""

    ljlk_names = {p.name for p in default_database.scoring.ljlk.atom_type_parameters}
    for halogen in ["F", "Cl", "Br", "I", "FR", "ClR", "BrR", "IR"]:
        assert halogen in ljlk_names, f"Missing LJLK params for {halogen}"


def test_prepare_ligands_missing_ligand_atom_fails(
    cif_184l_with_i4b, api, device, default_database
) -> None:
    """Ligands with missing atoms are unsupported; loading must fail."""

    ligand_atoms = np.flatnonzero(cif_184l_with_i4b.res_name == "I4B")
    assert ligand_atoms.size, "No I4B ligand atoms to remove"

    keep_mask = np.arange(len(cif_184l_with_i4b)) != ligand_atoms[0]

    with pytest.raises(
        LigandPreparationError, match="I4B.*missing declared heavy atoms: C1"
    ):
        api.pose_stack_from_atom_array(
            cif_184l_with_i4b[keep_mask],
            device=device,
            prepare_ligands=True,
            param_db=default_database,
            optimize_hydrogens=False,
        )


def test_ddg_from_cif_complex_with_onthefly_ligand_prep(
    cif_1a25_with_pse, api, backend, device
):
    """Use the database returned by preparation to score the newly declared PSE."""
    pose, context = api.pose_stack_from_atom_array(
        cif_1a25_with_pse,
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
        return_context=True,
    )
    database = context.parameter_database
    score = api.beta2016_score_function(device=device, param_db=database)
    ddg, _ = backend.ligand_interface(pose, database, score, "PSE")
    assert np.isfinite(ddg).all(), ddg


def test_prepare_ligand_from_cif_helper_loads_reference_fixture(api, default_database):
    cif_path = data_path("protein_ligand_test", "cif_inputs", "ada.ligand.cif")
    database, _ = api.ligand.prepare_ligand_from_cif(
        str(cif_path), param_db=default_database
    )
    assert any(rt.name == "L_1" for rt in database.chemical.residues)
