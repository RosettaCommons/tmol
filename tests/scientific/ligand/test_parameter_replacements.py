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

_inject = _inject_ligand_preparations
_install = _install_conjugate_parameters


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
    # Private MMFF-delta diagnostic starts from uncorrected chemistry.
    additions = load_params_file(path)
    baseline = _inject(api.ParameterDatabase.get_default(), additions)
    result = _generate_conjugate_parameters(
        array, baseline, parameter_source="mmff94-harmonic"
    )
    return array, baseline, additions, conjugate_corrections(result), result


def _roundtrip(preps, path, *, check_version=False):
    write_params_file(preps, path)
    if check_version:
        assert yaml.safe_load(path.read_text())["version"] == TMOL_FORMAT_VERSION
    return load_params_file(path)


def _assert_same(actual, expected):
    # Residue/type names define identity; patch order remains significant.
    def ordered(db):
        return attr.evolve(
            db.chemical,
            residues=tuple(sorted(db.chemical.residues, key=lambda r: r.name)),
            atom_types=tuple(sorted(db.chemical.atom_types, key=lambda r: r.name)),
        )

    def charges(db):
        cps = db.scoring.elec.atom_charge_parameters
        return {(p.res, p.atom): p.charge for p in cps}

    assert ordered(actual) == ordered(expected)
    assert actual.scoring.cartbonded == expected.scoring.cartbonded
    # Effective last-record precedence, independent of override history.
    assert charges(actual) == charges(expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_complete_bundle_fresh_prepared_and_repeated(api, bundle, tmp_path, reverse):
    array, baseline, additions, corrections, result = bundle
    preps = (additions + corrections)[:: -1 if reverse else 1]
    path = tmp_path / "coupled.tmol"
    loaded = _roundtrip(preps, path, check_version=True)
    expected = _install(baseline, result)
    for db in (api.ParameterDatabase.get_default(), baseline, expected):
        restored = _inject(db, loaded)
        _assert_same(restored, expected)
        assert _inject(restored, loaded) is restored
        if db is expected:
            assert restored is expected
    # Exercise public preparation entry point and in-memory combined preparations.
    from_file, _ = api.ligand.prepare_ligands(array, params_files=[str(path)])
    _assert_same(from_file, expected)
    _assert_same(_inject(baseline, preps), expected)


def test_combined_bundle_does_not_hide_changed_baseline(bundle):
    _, baseline, additions, corrections, _ = bundle
    targets = {p.residue_type.name for p in corrections}
    name, charges = next(
        (n, q)
        for p in additions
        for n, q in (p.variant_partial_charges or {}).items()
        if n in targets
    )
    atom, charge = next(iter(charges.items()))
    changed = _inject_residue_params(
        baseline, [], partial_charges={name: {atom: charge + 0.125}}
    )
    snapshot = changed.scoring.elec
    with pytest.raises(ValueError, match="baseline changed"):
        _inject(changed, additions + corrections)
    assert changed.scoring.elec is snapshot


def test_explicit_baseline_bonded_records_survive_combined_export(
    api, bundle, tmp_path
):
    _, baseline, additions, corrections, result = bundle
    recs = baseline.scoring.cartbonded.residue_params
    rts = [p.residue_type for p in corrections]
    old = {r.name: recs.get(r.name, recs[r.base_name]) for r in rts}
    first = replace(additions[0], additional_cartbonded_params=old)
    loaded = _roundtrip([first, *additions[1:], *corrections], tmp_path / "bonded.tmol")
    assert loaded[0].additional_cartbonded_params == old
    actual = _inject(api.ParameterDatabase.get_default(), loaded)
    _assert_same(actual, _install(baseline, result))
    assert _inject(actual, loaded) is actual


def test_conflicting_connection_cannot_be_hidden_by_bundle(bundle):
    _, baseline, additions, corrections, result = bundle
    rec = result.connections[0]
    lp = rec.length_parameters
    incompatible = attr.evolve(
        rec, length_parameters=(attr.evolve(lp[0], K=lp[0].K + 1), *lp[1:])
    )
    changed = _inject_residue_params(baseline, [], connection_params=(incompatible,))
    with pytest.raises(ValueError, match="Existing connection parameters differ"):
        _inject(changed, additions + corrections)
    assert changed.scoring.cartbonded.connection_params == (incompatible,)


@pytest.mark.parametrize("damage", ["hash", "charge", "nan", "duplicate", "missing"])
def test_invalid_replacement_is_atomic(bundle, damage):
    _, baseline, _, corrections, _ = bundle
    row = corrections[0]
    if damage == "hash":
        recs = [replace(row, baseline_sha256="not-a-digest")]
        err = "Invalid replacement baseline"
    elif damage in ("charge", "nan"):
        q = dict(row.partial_charges)
        atom = next(iter(q))
        if damage == "charge":
            del q[atom]
        else:
            q[atom] = float("nan")
        recs, err = [replace(row, partial_charges=q)], "complete finite atom charges"
    elif damage == "duplicate":
        recs = [row, replace(row, baseline_sha256="0" * 64)]
        err = "Conflicting residue replacements"
    else:
        bad_rt = attr.evolve(row.residue_type, name="ABSENT")
        recs = [replace(row, residue_type=bad_rt)]
        err = "Missing replacement baseline residue"
    snap = (baseline.chemical, baseline.scoring)
    with pytest.raises(ValueError, match=err):
        _inject(baseline, recs)
    assert (baseline.chemical, baseline.scoring) == snap
    assert baseline.chemical is snap[0] and baseline.scoring is snap[1]


@pytest.mark.parametrize("damage", ["unknown", "hash", "duplicate", "bonded"])
def test_serialized_replacement_cannot_lose_guard(bundle, tmp_path, damage):
    _, _, _, corrections, _ = bundle
    path = tmp_path / "guard.tmol"
    write_params_file(corrections, path)
    raw = yaml.safe_load(path.read_text())
    name, chem = corrections[0].residue_type.name, raw["chemical"]
    rb = chem["replacement_baselines"]
    if damage == "unknown":
        rb["ABSENT"], err = "0" * 64, "must name residues"
    elif damage == "hash":
        rb[name], err = None, "Invalid replacement baseline"
    elif damage == "bonded":
        del raw["cartbonded"]["residue_params"][name]
        err = "explicit complete bonded record"
    else:
        chem["residues"].append(chem["residues"][0])
        err = "unique residue definitions"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=err):
        load_params_file(path)


def _strip_provenance(records):
    return {attr.evolve(r, provenance="") for r in records}


@pytest.mark.parametrize("source", ["default", "mmff94-harmonic"])
def test_native_replacement_bundle_scores_and_builds_identically(
    bundle, tmp_path, api, backend, device, record_property, source
):
    array, baseline, additions, corrections, result = bundle
    prep, path = api.ligand.prepare_ligands, tmp_path / "native.tmol"
    if source == "default":
        expected, _ = prep(array, seed=20250828, params_output=str(path))
        # Reusing a prepared database must also install and export corrections.
        local_path = tmp_path / "local.tmol"
        reused, _ = prep(array, param_db=baseline, params_output=str(local_path))
        _assert_same(reused, expected)
        _assert_same(_inject(baseline, load_params_file(local_path)), expected)
        assert any(p.baseline_sha256 is not None for p in load_params_file(path))
        # Branched glycans can need another connection while all types are protected.
        ev, sc = attr.evolve, expected.scoring
        cb = sc.cartbonded
        records = cb.connection_params
        for missing in records:
            retained = tuple(r for r in records if r is not missing)
            prot = {n for r in retained for n in (r.block_type1, r.block_type2)}
            if not {missing.block_type1, missing.block_type2} <= prot:
                continue
            cb2 = ev(cb, connection_params=retained)
            partial = ev(expected, scoring=ev(sc, cartbonded=cb2))
            cpath = tmp_path / "connection-only.tmol"
            done, _ = prep(array, param_db=partial, params_output=str(cpath))
            assert done.chemical == expected.chemical and done.scoring.elec == sc.elec
            done_cp = done.scoring.cartbonded.connection_params
            assert _strip_provenance(done_cp) == _strip_provenance(records)
            _assert_same(_inject(partial, load_params_file(cpath)), done)
            break
    else:
        write_params_file(additions + corrections, path)
        expected = _install(baseline, result)
    actual, _ = prep(array, params_files=[str(path)])
    _assert_same(actual, expected)
    cuda = backend.requested_device == "cuda"
    poses, outputs = [], []
    for db in (expected, actual):
        pose = api.pose_stack_from_atom_array(
            array, device=device, param_db=db, optimize_hydrogens=False
        )
        poses.append(pose)
        sfxn = api.beta2016_score_function(device=device, param_db=db)
        scorer = sfxn.render_whole_pose_scoring_module(pose)

        # Unweighted channels; CUDA needs fp64 to keep reduction noise below tolerance.
        def channels(x):
            return scorer(x, sum_terms=False, apply_weights=False)

        with backend.double_precision() if cuda else nullcontext():
            c = pose.coords
            if cuda:
                c = backend.array(backend.numpy(c), np.float64)
            vg = backend.scorer_value_and_grad
            outputs.append([vg(channels, c) for _ in range(2)])

    eq = np.testing.assert_array_equal
    for f in (
        "coords",
        "inter_residue_connections",
        "block_coord_offset",
        "block_type_ind",
    ):
        eq(*(backend.numpy(getattr(p, f)) for p in poses), strict=True)

    tol, allclose = 1e-7 if cuda else 0, np.testing.assert_allclose
    for i, name in enumerate(("score", "gradient")):
        first, rep = zip(*[(run[i], rpt[i]) for run, rpt in outputs])
        record_property(name + "_max_abs", float(np.abs(first[0] - first[1]).max()))
        rep_max = max(float(np.abs(a - b).max()) for a, b in zip(first, rep))
        record_property("repeat_" + name + "_max_abs", rep_max)
        for a, b in (first, *zip(first, rep)):
            allclose(a, b, rtol=tol, atol=tol, strict=True, equal_nan=False)
