"""Guarded bundles preserve coupled chemistry through the ordinary loader."""

from contextlib import nullcontext
from dataclasses import replace
from functools import cache

import attr
import numpy as np
import pytest
import yaml

from tmol_core.database.context import _inject_residue_params
from tmol_core.ligand import (
    load_params_file,
    write_params_file,
    TMOL_FORMAT_VERSION,
)
from tmol_core.ligand._local_conjugate_params import (
    _generate_conjugate_parameters,
    _install_conjugate_parameters,
)
from tmol_core.ligand._registry import _inject_ligand_preparations
from .preparation import (
    conjugate_array,
    conjugate_corrections,
    prepare_uncorrected_conjugate,
)
from tests.scientific.pack.groups import FIXTURES


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    return cache(
        lambda api, name: _bundle(api, conjugate_array(name), tmp_path_factory)
    )


@pytest.fixture(params=sorted(FIXTURES))
def bundle(request, api, bundles):
    return bundles(api, request.param)


def _bundle(api, array, tmp_path_factory):
    path = tmp_path_factory.mktemp("replacement") / "baseline.tmol"
    prepare_uncorrected_conjugate(
        api.ligand.prepare_ligands, array, seed=20250828, params_output=str(path)
    )
    # The private MMFF-delta diagnostic starts from uncorrected chemistry.
    # Its harmonic records must not overwrite the default Frank-convention fit.
    additions = load_params_file(path)
    baseline = _inject_ligand_preparations(
        api.ParameterDatabase.get_default(), additions
    )
    result = _generate_conjugate_parameters(
        array, baseline, parameter_source="mmff94-harmonic"
    )
    return array, baseline, additions, conjugate_corrections(result), result


def _assert_same(actual, expected):
    # Ordinary additions retain insertion order; residue/type names define
    # identity. Patch order remains significant and is checked unchanged.
    def ordered(db):
        return attr.evolve(
            db.chemical,
            residues=tuple(sorted(db.chemical.residues, key=lambda r: r.name)),
            atom_types=tuple(sorted(db.chemical.atom_types, key=lambda r: r.name)),
        )

    assert ordered(actual) == ordered(expected)
    assert actual.scoring.cartbonded == expected.scoring.cartbonded

    # Effective last-record precedence, independent of override history.
    def charge_index(db):
        return {
            (p.res, p.atom): p.charge for p in db.scoring.elec.atom_charge_parameters
        }

    assert charge_index(actual) == charge_index(expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_complete_bundle_fresh_prepared_and_repeated(api, bundle, tmp_path, reverse):
    array, baseline, additions, corrections, result = bundle
    preps = additions + corrections
    if reverse:
        preps = preps[::-1]
    path = tmp_path / "coupled.tmol"
    write_params_file(preps, path)
    assert yaml.safe_load(path.read_text())["version"] == TMOL_FORMAT_VERSION
    loaded = load_params_file(path)
    expected = _install_conjugate_parameters(baseline, result)
    for database in (api.ParameterDatabase.get_default(), baseline, expected):
        restored = _inject_ligand_preparations(database, loaded)
        _assert_same(restored, expected)
        assert _inject_ligand_preparations(restored, loaded) is restored
        if database is expected:
            assert restored is expected
    # Exercise the public preparation entry point, including its early return.
    restored, _ = api.ligand.prepare_ligands(array, params_files=[str(path)])
    _assert_same(restored, expected)
    # In-memory combined preparations obey the same contract.
    _assert_same(_inject_ligand_preparations(baseline, preps), expected)


def test_combined_bundle_does_not_hide_changed_baseline(bundle):
    _, baseline, additions, corrections, _ = bundle
    targets = {p.residue_type.name for p in corrections}
    name, charges = next(
        (name, q)
        for p in additions
        for name, q in (p.variant_partial_charges or {}).items()
        if name in targets
    )
    atom, charge = next(iter(charges.items()))
    changed = _inject_residue_params(
        baseline, [], partial_charges={name: {atom: charge + 0.125}}
    )
    snapshot = changed.scoring.elec
    with pytest.raises(ValueError, match="baseline changed"):
        _inject_ligand_preparations(changed, additions + corrections)
    assert changed.scoring.elec is snapshot


def test_explicit_baseline_bonded_records_survive_combined_export(
    api, bundle, tmp_path
):
    _, baseline, additions, corrections, result = bundle
    records = baseline.scoring.cartbonded.residue_params
    old = {
        p.residue_type.name: records.get(
            p.residue_type.name, records[p.residue_type.base_name]
        )
        for p in corrections
    }
    additions = [
        replace(additions[0], additional_cartbonded_params=old),
        *additions[1:],
    ]
    path = tmp_path / "bonded.tmol"
    write_params_file(additions + corrections, path)
    loaded = load_params_file(path)
    assert loaded[0].additional_cartbonded_params == old
    expected = _install_conjugate_parameters(baseline, result)
    actual = _inject_ligand_preparations(api.ParameterDatabase.get_default(), loaded)
    _assert_same(actual, expected)
    assert _inject_ligand_preparations(actual, loaded) is actual


def test_conflicting_connection_cannot_be_hidden_by_bundle(bundle):
    _, baseline, additions, corrections, result = bundle
    record = result.connections[0]
    length = record.length_parameters[0]
    incompatible = attr.evolve(
        record,
        length_parameters=(
            attr.evolve(length, K=length.K + 1),
            *record.length_parameters[1:],
        ),
    )
    changed = _inject_residue_params(baseline, [], connection_params=(incompatible,))
    with pytest.raises(ValueError, match="Existing connection parameters differ"):
        _inject_ligand_preparations(changed, additions + corrections)
    assert changed.scoring.cartbonded.connection_params == (incompatible,)


@pytest.mark.parametrize("damage", ["hash", "charge", "nan", "duplicate", "missing"])
def test_invalid_replacement_is_atomic(bundle, damage):
    _, baseline, _, corrections, _ = bundle
    row = corrections[0]
    if damage == "hash":
        records = [replace(row, baseline_sha256="not-a-digest")]
        error = "Invalid replacement baseline"
    elif damage in ("charge", "nan"):
        charges = dict(row.partial_charges)
        atom = next(iter(charges))
        if damage == "charge":
            del charges[atom]
        else:
            charges[atom] = float("nan")
        records = [replace(row, partial_charges=charges)]
        error = "complete finite atom charges"
    elif damage == "duplicate":
        records = [row, replace(row, baseline_sha256="0" * 64)]
        error = "Conflicting residue replacements"
    else:
        records = [
            replace(row, residue_type=attr.evolve(row.residue_type, name="ABSENT"))
        ]
        error = "Missing replacement baseline residue"
    snapshot = (baseline.chemical, baseline.scoring)
    with pytest.raises(ValueError, match=error):
        _inject_ligand_preparations(baseline, records)
    assert baseline.chemical is snapshot[0]
    assert baseline.scoring is snapshot[1]


@pytest.mark.parametrize("damage", ["unknown", "hash", "duplicate", "bonded"])
def test_serialized_replacement_cannot_lose_guard(bundle, tmp_path, damage):
    _, _, _, corrections, _ = bundle
    path = tmp_path / "guard.tmol"
    write_params_file(corrections, path)
    raw = yaml.safe_load(path.read_text())
    name = corrections[0].residue_type.name
    if damage == "unknown":
        raw["chemical"]["replacement_baselines"]["ABSENT"] = "0" * 64
        error = "must name residues"
    elif damage == "hash":
        raw["chemical"]["replacement_baselines"][name] = None
        error = "Invalid replacement baseline"
    elif damage == "bonded":
        del raw["cartbonded"]["residue_params"][name]
        error = "explicit complete bonded record"
    else:
        raw["chemical"]["residues"].append(raw["chemical"]["residues"][0])
        error = "unique residue definitions"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=error):
        load_params_file(path)


@pytest.mark.parametrize("source", ["default", "mmff94-harmonic"])
def test_native_replacement_bundle_scores_and_builds_identically(
    bundle, tmp_path, api, backend, device, record_property, source
):
    array, baseline, additions, corrections, result = bundle
    path = tmp_path / "native.tmol"
    if source == "default":
        expected, _ = api.ligand.prepare_ligands(
            array, seed=20250828, params_output=str(path)
        )
        # Reusing a prepared database must also install and export corrections
        # when there are no new ligands to generate.
        local_path = tmp_path / "local.tmol"
        reused, _ = api.ligand.prepare_ligands(
            array, param_db=baseline, params_output=str(local_path)
        )
        _assert_same(reused, expected)
        _assert_same(
            _inject_ligand_preparations(baseline, load_params_file(local_path)),
            expected,
        )
        reloaded = load_params_file(path)
        assert any(p.baseline_sha256 is not None for p in reloaded)
        # A branched glycan can need another connection while all of its local
        # residue types are already protected by supplied reference records.
        records = expected.scoring.cartbonded.connection_params
        for missing in records:
            retained = tuple(r for r in records if r is not missing)
            protected = {n for r in retained for n in (r.block_type1, r.block_type2)}
            if not {missing.block_type1, missing.block_type2} <= protected:
                continue
            partial = attr.evolve(
                expected,
                scoring=attr.evolve(
                    expected.scoring,
                    cartbonded=attr.evolve(
                        expected.scoring.cartbonded, connection_params=retained
                    ),
                ),
            )
            connection_path = tmp_path / "connection-only.tmol"
            completed, _ = api.ligand.prepare_ligands(
                array, param_db=partial, params_output=str(connection_path)
            )
            assert completed.chemical == expected.chemical
            assert completed.scoring.elec == expected.scoring.elec
            assert {
                attr.evolve(r, provenance="")
                for r in completed.scoring.cartbonded.connection_params
            } == {attr.evolve(r, provenance="") for r in records}
            _assert_same(
                _inject_ligand_preparations(partial, load_params_file(connection_path)),
                completed,
            )
            break
    else:
        write_params_file(additions + corrections, path)
        expected = _install_conjugate_parameters(baseline, result)
    actual, _ = api.ligand.prepare_ligands(array, params_files=[str(path)])
    _assert_same(actual, expected)
    cuda = backend.requested_device == "cuda"
    poses, outputs = [], []
    for db in (expected, actual):
        pose = api.pose_stack_from_atom_array(
            array, device=device, param_db=db, optimize_hydrogens=False
        )
        poses.append(pose)
        scorer = api.beta2016_score_function(
            device=device, param_db=db
        ).render_whole_pose_scoring_module(pose)

        # Compare individual, unweighted channels. Only CUDA needs double
        # precision to keep reduction order noise below the replay tolerance.
        def channels(x):
            return scorer(x, sum_terms=False, apply_weights=False)

        with backend.double_precision() if cuda else nullcontext():
            coords = (
                backend.array(backend.numpy(pose.coords), np.float64)
                if cuda
                else pose.coords
            )
            outputs.append(
                [backend.scorer_value_and_grad(channels, coords) for _ in range(2)]
            )

    for field in (
        "coords",
        "inter_residue_connections",
        "block_coord_offset",
        "block_type_ind",
    ):
        a, b = (backend.numpy(getattr(p, field)) for p in poses)
        np.testing.assert_array_equal(a, b, strict=True)

    for i, name in enumerate(("score", "gradient")):
        first, repeated = zip(*[(run[i], repeat[i]) for run, repeat in outputs])
        record_property(name + "_max_abs", float(np.abs(first[0] - first[1]).max()))
        record_property(
            "repeat_" + name + "_max_abs",
            max(float(np.abs(a - b).max()) for a, b in zip(first, repeated)),
        )
        tolerance = 1e-7 if cuda else 0
        for a, b in (first, *zip(first, repeated)):
            np.testing.assert_allclose(
                a, b, rtol=tolerance, atol=tolerance, strict=True, equal_nan=False
            )
