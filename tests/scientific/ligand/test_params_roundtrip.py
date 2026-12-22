"""Exported parameters must retain chemistry, score channels and gradients."""

from dataclasses import replace
from functools import partial

import attr
import numpy as np
import pytest
import yaml

from tests.data import data_path
from tests.scientific.execution import score_and_minimize
from tests.scientific.io import assert_finite_score, assert_same_connections
from tests.scientific.pose import block_type_names
from tests.scientific.pack.groups import FIXTURES
from tests.scientific.score import pdb_pose
from tests.scientific.score.cartbonded import peptide_record
from tmol_core.database.context import _inject_residue_params
from tmol_core.ligand import TMOL_FORMAT_VERSION, load_params_file, write_params_file
from tmol_core.ligand._params_io import _CompactDumper
from tmol_core.ligand._registry import _inject_ligand_preparations
from tmol_core.runtime import to_numpy
from .preparation import conjugate_array, single_prep


@pytest.mark.parametrize("ph, protonate", [(2, True), (10, True), (10, False)])
def test_saved_smiles_protonation(api, tmp_path, ph, protonate):
    info = api.ligand.nonstandard_residue_info_from_smiles_via_mol2(
        "CC(=O)O", ph=ph, protonate=protonate, seed=17
    )
    path = tmp_path / "acid.tmol"
    write_params_file(api.ligand.prepare_single_ligand(info), path)
    (prep,) = load_params_file(path)
    metadata = prep.residue_type.properties.protonation
    assert metadata.pH == ph
    assert metadata.method == ("dimorphite" if protonate else "input")
    assert metadata.protonation_state == "neutral"  # Existing packing group.


def _charges(db):
    return {(p.res, p.atom): p.charge for p in db.scoring.elec.atom_charge_parameters}


def _assert_close(actual, expected, *, exact=False):
    # Preserve the original precision-dependent tolerances and dtype check.
    rtol, atol = (1e-7, 1e-7) if actual.dtype == np.float64 else (1.3e-6, 1e-5)
    if exact:
        rtol = atol = 0
    np.testing.assert_allclose(
        actual, expected, rtol=rtol, atol=atol, strict=True, equal_nan=False
    )


def _unweighted_scores(backend, pose, database):
    score = backend.api().beta2016_score_function(
        device=backend.device, param_db=database
    )
    module = score.render_whole_pose_scoring_module(pose)
    # Double precision limits CUDA reduction noise when comparing exports.
    with backend.double_precision():
        coords = backend.array(to_numpy(pose.coords), np.float64)
        values, gradients = backend.scorer_value_and_grad(
            partial(module, sum_terms=False, apply_weights=False), coords
        )
    return score.all_score_types(), values, gradients


BACKBONES = {
    "alpha_aa": "collagen_hyp_1bkv",
    "nonstandard_aa": "beta_peptide_3c3g",
    "dna": "na_dna_5mc_1d17",
    "nonstandard_na": "na_dna_ttd_1ttd",
}

SCORE_GOLDEN_ATOL = 5e-4


@pytest.mark.parametrize("backbone_class", sorted(BACKBONES))
def test_noncanonical_parameter_replay_and_minimization(
    backbone_class, api, backend, device, tmp_path
):
    array = api.atom_array_from_file(
        data_path("ncaa_fixtures", BACKBONES[backbone_class] + ".cif")
    )
    supplied = array.coord.copy()
    path = tmp_path / "prepared.tmol"
    prepare_ligands = api.ligand.prepare_ligands
    prepared, _ = prepare_ligands(array, seed=20250828, params_output=str(path))
    restored, _ = prepare_ligands(array, params_files=[str(path)])
    # Embedding can vary by architecture, even with a fixed seed. Use the
    # committed conformer for absolute scores and check generated params by replay.
    pinned, _ = prepare_ligands(
        array,
        params_files=[
            str(data_path("ligand_params", f"noncanonical_{backbone_class}.tmol"))
        ],
    )
    poses, scores, gradients = [], [], []
    for database in (prepared, restored, pinned):
        pose, context = api.pose_stack_from_atom_array(
            array,
            device=device,
            param_db=database,
            optimize_hydrogens=False,
            return_context=True,
        )
        poses.append(pose)
        active = [
            pose.packed_block_types.active_block_types[i]
            for i in pose.block_type_ind[pose.block_type_ind >= 0].tolist()
        ]
        assert backbone_class in {bt.properties.polymer.backbone_type for bt in active}
        assert np.isfinite(to_numpy(pose.coords)[to_numpy(pose.real_atoms)]).all()
        terms, value, gradient = _unweighted_scores(backend, pose, database)
        assert value.dtype == gradient.dtype == np.float64
        assert np.isfinite(value).all() and np.isfinite(gradient).all()
        by_name = {st.name: float(v.sum()) for st, v in zip(terms, value, strict=True)}
        assert by_name["gen_torsions"] != 0
        scores.append(value)
        gradients.append(gradient)

    for field in (
        "coords",
        "block_type_ind",
        "block_coord_offset",
        "inter_residue_connections",
    ):
        backend.assert_close(getattr(poses[0], field), getattr(poses[1], field))
    exact = backend.requested_device != "cuda"
    _assert_close(scores[0], scores[1], exact=exact)
    _assert_close(gradients[0], gradients[1], exact=exact)

    score_golden = yaml.safe_load(data_path("noncanonical_scores.yaml").read_text())[
        backbone_class
    ]
    assert score_golden.keys() == by_name.keys()
    moved = {
        name: {
            "golden": score_golden[name],
            "observed": value,
            "delta": value - score_golden[name],
        }
        for name, value in by_name.items()
        if not np.isclose(value, score_golden[name], rtol=0, atol=SCORE_GOLDEN_ATOL)
    }
    if moved:
        # Print the complete block when pytest truncates the difference report.
        print(
            f"regenerated {backbone_class} goldens:\n"
            + "".join(
                f"  {name}: {value:.4f}\n" for name, value in sorted(by_name.items())
            )
        )
    assert not moved, moved
    score_and_minimize(poses[-1], context, max_iter=5)
    np.testing.assert_array_equal(array.coord, supplied)


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
@pytest.mark.parametrize("bundle_copies", [1, 2])
def test_conjugate_params_roundtrip(
    tmp_path, fixture, api, backend, device, default_database, bundle_copies
):
    array = conjugate_array(fixture)
    base = default_database
    path = tmp_path / "conjugate.tmol"
    prepared, _ = api.ligand.prepare_ligands(
        array, param_db=base, seed=20250828, params_output=str(path)
    )
    # Distinct files with overlapping definitions must coalesce too; simply
    # avoiding repeated reads of one path does not establish that contract.
    paths = [path]
    for i in range(1, bundle_copies):
        other = tmp_path / f"conjugate_{i}.tmol"
        other.write_bytes(path.read_bytes())
        paths.append(other)
    loaded, _ = api.ligand.prepare_ligands(array, param_db=base, params_files=paths)
    assert len(loaded.chemical.residues) == len(prepared.chemical.residues)
    before = {r.name: r for r in prepared.chemical.residues}
    after = {r.name: r for r in loaded.chemical.residues}
    assert before.keys() == after.keys()
    for name, residue in before.items():
        for field in attr.fields(type(residue)):
            assert getattr(residue, field.name) == getattr(after[name], field.name), (
                name,
                field.name,
                getattr(residue, field.name),
                getattr(after[name], field.name),
            )

    assert _charges(prepared) == _charges(loaded)
    assert (
        prepared.scoring.cartbonded.residue_params
        == loaded.scoring.cartbonded.residue_params
    )
    before_pose, after_pose = [
        api.pose_stack_from_atom_array(
            array, device=device, param_db=db, optimize_hydrogens=False
        )
        for db in (prepared, loaded)
    ]
    assert before_pose.device == after_pose.device
    assert_same_connections(before_pose, after_pose)
    np.testing.assert_array_equal(
        to_numpy(before_pose.block_coord_offset),
        to_numpy(after_pose.block_coord_offset),
        strict=True,
    )
    _assert_close(to_numpy(before_pose.coords), to_numpy(after_pose.coords))
    assert block_type_names(before_pose) == block_type_names(after_pose)
    terms, values, gradients = _unweighted_scores(backend, before_pose, prepared)
    restored_terms, restored_values, restored_gradients = _unweighted_scores(
        backend, after_pose, loaded
    )
    assert terms == restored_terms
    _assert_close(values, restored_values)
    _assert_close(gradients, restored_gradients)

    # The source ligand may already be installed before its attachment bundle.
    preps = load_params_file(path)
    sources = [p for p in preps if p.baseline_sha256 is None]
    source_names = {p.residue_type.name for p in sources}
    partial = [
        replace(
            p,
            adds_patches=tuple(
                v
                for v in p.adds_patches
                if set(v.applies_to.base_names or ()) <= source_names
            ),
            variant_partial_charges={
                name: charges
                for name, charges in (p.variant_partial_charges or {}).items()
                if name.partition(":")[0] in source_names
            },
            connection_params=(),
        )
        for p in sources
    ]
    existing = _inject_ligand_preparations(base, partial)
    enriched = _inject_ligand_preparations(existing, preps)
    assert {r.name: r for r in enriched.chemical.residues} == after
    assert _charges(enriched) == _charges(loaded)
    assert _inject_ligand_preparations(enriched, preps) is enriched


@pytest.mark.parametrize("preinstalled", [False, True])
def test_connection_params_bundle_scores_after_reload(
    tmp_path, ubq_pdb, default_database, backend, prep, preinstalled
):
    pose = pdb_pose(backend, ubq_pdb, (24, 26))
    record = peptide_record(pose)
    plain = replace(prep, atom_type_elements=None)
    prep = replace(plain, connection_params=(record,))
    path = tmp_path / "connections.tmol"
    write_params_file(prep, path)
    loaded = load_params_file(path)
    assert loaded[0].connection_params == (record,)
    assert yaml.safe_load(path.read_text())["version"] == TMOL_FORMAT_VERSION
    base = (
        _inject_ligand_preparations(default_database, [plain])
        if preinstalled
        else default_database
    )
    db = _inject_ligand_preparations(base, loaded)
    reference_db = _inject_residue_params(
        default_database, [], connection_params=(record,)
    )

    def evaluate(database):
        render = backend.term_renderer("cartbonded", database, pose)
        return backend.scorer_value_and_grad(render(), pose.coords)

    for actual, expected in zip(evaluate(db), evaluate(reference_db), strict=True):
        _assert_close(actual, expected)
    assert _inject_ligand_preparations(db, loaded) is db


def test_repeated_exports_do_not_retain_per_record_classes(tmp_path, prep):
    path = tmp_path / "repeated.tmol"
    write_params_file(prep, path)
    registered = len(_CompactDumper.yaml_representers)
    for _ in range(10):
        write_params_file(prep, path)
    assert len(_CompactDumper.yaml_representers) == registered


def test_conflicting_patch_name_rejected(default_database, prep):
    patch = default_database.chemical.variants[0]
    conflicting = attr.evolve(patch, display_name=patch.display_name + "_changed")
    with pytest.raises(ValueError, match="Conflicting patch definition"):
        _inject_ligand_preparations(
            default_database, [replace(prep, adds_patches=(conflicting,))]
        )


@pytest.mark.parametrize("missing", ["NZ", "C11", "both"])
def test_unresolved_biotin_attachment_has_finite_exported_geometry(
    api, backend, device, default_database, tmp_path, missing
):
    array = conjugate_array("biotin")
    first, second = next(
        (int(a), int(b))
        for a, b, _ in array.bonds.as_array()
        if {str(array.atom_name[a]), str(array.atom_name[b])} == {"NZ", "C11"}
    )
    for index in (first, second):
        if missing == "both" or array.atom_name[index] == missing:
            array.coord[index] = np.nan
    source = array.coord.copy()
    path = tmp_path / "unresolved-biotin.tmol"
    database, _ = api.ligand.prepare_ligands(
        array, seed=20250828, params_output=str(path)
    )
    np.testing.assert_array_equal(array.coord, source)
    for rt in database.chemical.residues:
        for ic in rt.icoors:
            assert all(np.isfinite(x) for x in (ic.d, ic.theta, ic.phi)), (
                rt.name,
                ic,
            )
    restored = _inject_ligand_preparations(default_database, load_params_file(path))
    assert database.chemical.residues == restored.chemical.residues
    # Re-injection must also accept the same finite patch metadata.
    _inject_ligand_preparations(database, load_params_file(path))
    for db in (database, restored):
        pose = api.pose_stack_from_atom_array(
            array, device=device, param_db=db, optimize_hydrogens=False
        )
        assert np.isfinite(to_numpy(pose.coords)).all()
        active = block_type_names(pose)
        assert any("conj_NZ" in name for name in active)
        assert "BTN:conj_C11" in active
        assert_finite_score(backend, pose, db)


@pytest.mark.parametrize("in_patch", [False, True])
def test_reference_bundle_version_and_roundtrip(tmp_path, default_database, in_patch):
    prep = single_prep()
    if in_patch:
        patch = next(v for v in default_database.chemical.variants if v.modify_atoms)
        atoms = tuple(
            attr.evolve(a, genbonded_type=a.atom_type) for a in patch.modify_atoms
        )
        prep = replace(prep, adds_patches=(attr.evolve(patch, modify_atoms=atoms),))
    else:
        rt = prep.residue_type
        prep = replace(
            prep,
            residue_type=attr.evolve(
                rt,
                atoms=tuple(
                    attr.evolve(a, genbonded_type=a.atom_type) for a in rt.atoms
                ),
            ),
        )
    path = tmp_path / "refs.tmol"
    write_params_file(prep, path)
    assert yaml.safe_load(path.read_text())["version"] == TMOL_FORMAT_VERSION
    loaded = load_params_file(path)[0]
    assert loaded.residue_type.atoms == prep.residue_type.atoms
    assert loaded.adds_patches == prep.adds_patches
    assert loaded.atom_type_elements == prep.atom_type_elements


@pytest.mark.parametrize("conflict_with_source", [False, True])
def test_contradictory_bonded_bundle_rejected(
    tmp_path, default_database, conflict_with_source
):
    prep = single_prep()
    changed = attr.evolve(prep.cartbonded_params, length_parameters=())
    assert changed != prep.cartbonded_params
    name = prep.residue_type.name if conflict_with_source else "LYS:conj_NZ"
    preps = [replace(prep, additional_cartbonded_params={name: changed})]
    if not conflict_with_source:
        preps.append(
            replace(prep, additional_cartbonded_params={name: prep.cartbonded_params})
        )
    with pytest.raises(ValueError, match="Conflicting bonded parameters"):
        _inject_ligand_preparations(default_database, preps)
    with pytest.raises(ValueError, match="Conflicting bonded parameters"):
        write_params_file(preps, tmp_path / "conflict.tmol")


@pytest.mark.parametrize("single", ["SINGLE", 1])
def test_legacy_conjugate_warns_once_and_preserves_saved_bonds(
    tmp_path, caplog, api, single
):
    array = api.atom_array_from_file(
        data_path("covalent_fixtures", "nglycan_tree_1ax2.cif")
    )
    path = tmp_path / "glycan.tmol"
    api.ligand.prepare_ligands(array, seed=20250828, params_output=str(path))
    load_params_file(path)
    assert "Regenerate the .tmol file" not in caplog.text

    # Older preparations stored the same single bond in each terminal variant.
    raw = yaml.safe_load(path.read_text())
    for rt in raw["chemical"]["residues"]:
        if rt["base_name"] != "ASN":
            continue
        for bond in rt["bonds"]:
            if set(bond[:2]) == {"CG", "ND2"}:
                assert bond[2] == "AROMATIC"
                bond[:3] = ["ND2", "CG", single]
    path.write_text(yaml.safe_dump(raw))
    loaded = load_params_file(path)
    load_params_file(path)
    assert caplog.text.count("Regenerate the .tmol file") == 1
    assert str(path) in caplog.text
    assert "CG–ND2" in caplog.text
    assert any(("ND2", "CG", single, False) in p.residue_type.bonds for p in loaded)
