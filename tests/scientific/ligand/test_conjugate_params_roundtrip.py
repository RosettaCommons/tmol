"""Prepared attachments must retain their chemistry across params export."""

from dataclasses import replace
from functools import partial

import attr
import numpy as np
import pytest
import yaml

from tests.scientific.io import assert_same_connections
from tests.scientific.pack.groups import FIXTURES
from tests.scientific.score import pdb_pose
from tests.scientific.score.cartbonded import peptide_record
from tmol_core.database.context import _inject_residue_params
from tmol_core.ligand import TMOL_FORMAT_VERSION, load_params_file, write_params_file
from tmol_core.ligand._params_io import _CompactDumper
from tmol_core.ligand._registry import _inject_ligand_preparations
from tmol_core.runtime import to_numpy
from .preparation import conjugate_array


def _charges(db):
    return {(p.res, p.atom): p.charge for p in db.scoring.elec.atom_charge_parameters}


def _block_names(pose):
    types = pose.packed_block_types.active_block_types
    return [types[t].name for t in pose.block_type_ind[0].tolist()]


def _assert_close(actual, expected):
    # Preserve the original precision-dependent tolerances and dtype check.
    rtol, atol = (1e-7, 1e-7) if actual.dtype == np.float64 else (1.3e-6, 1e-5)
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
        return backend.scorer_value_and_grad(
            partial(module, sum_terms=False, apply_weights=False), coords
        )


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
    poses = [
        api.pose_stack_from_atom_array(
            array, device=device, param_db=db, optimize_hydrogens=False
        )
        for db in (prepared, loaded)
    ]
    before_pose, after_pose = poses
    assert before_pose.device == after_pose.device
    assert_same_connections(before_pose, after_pose)
    np.testing.assert_array_equal(
        to_numpy(before_pose.block_coord_offset),
        to_numpy(after_pose.block_coord_offset),
        strict=True,
    )
    _assert_close(to_numpy(before_pose.coords), to_numpy(after_pose.coords))
    assert _block_names(before_pose) == _block_names(after_pose)
    values, gradients = _unweighted_scores(backend, before_pose, prepared)
    restored_values, restored_gradients = _unweighted_scores(
        backend, after_pose, loaded
    )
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
