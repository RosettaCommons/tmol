"""Local bonded terms, charges, and residue identity for conjugated structures."""

import json
from dataclasses import replace

import attr
import numpy as np
import pytest

from tmol_core.database.context import _inject_residue_params
from tmol_core.ligand import load_params_file, write_params_file
from tmol_core.ligand._registry import _inject_ligand_preparations
from tmol_core.ligand._local_conjugate_params import (
    _correct_bonds,
    _generate_conjugate_parameters,
    _install_conjugate_parameters as install,
)
from tmol_core.runtime import to_numpy
from tests.scientific.execution import score_and_minimize
from tests.scientific.io import assert_finite_score
from tests.scientific.pack.groups import FIXTURES
from .preparation import (
    conjugate_corrections,
    residue_charges,
    transformed_copy,
    reverse_atoms,
)

_gen = _generate_conjugate_parameters
_inject = _inject_ligand_preparations
_approx = pytest.approx


@pytest.fixture(params=sorted(FIXTURES))
def conjugate_input(request, prepared_conjugates, api):
    return prepared_conjugates(api, request.param, uncorrected=True)


def _assert_same_db(actual, expected):
    assert actual.chemical == expected.chemical
    assert actual.scoring.cartbonded == expected.scoring.cartbonded
    assert actual.scoring.elec == expected.scoring.elec


def _residue(db, name):
    return next(r for r in db.chemical.residues if r.name == name)


def test_install_checks_baseline_and_does_not_apply_twice(
    api, conjugate_input, tmp_path
):
    _, array, db = conjugate_input
    ev = attr.evolve
    result = _gen(array, db)
    corrected = install(db, result)
    assert install(corrected, result) is corrected and db is not corrected
    _assert_same_db(install(db, result), corrected)
    with pytest.raises(ValueError, match="already corrected"):
        _gen(array, corrected)

    row = result.residues[0]
    name, atom = row.residue_type.name, next(iter(row.partial_charges))
    bad_q = _inject_residue_params(
        db, [], partial_charges={name: {atom: row.partial_charges[atom] + 0.125}}
    )
    old = _residue(db, name)
    ic0 = old.icoors[0]
    bad_rt = ev(old, icoors=(ev(ic0, d=ic0.d + 0.01), *old.icoors[1:]))
    bad_res = tuple(bad_rt if r.name == name else r for r in db.chemical.residues)
    bad_ic = ev(db, chemical=ev(db.chemical, residues=bad_res))
    for bad in (bad_q, bad_ic):
        with pytest.raises(ValueError, match="baseline changed"):
            install(bad, result)

    conn0 = result.connections[0]
    lps = tuple(ev(r, K=333.0) for r in conn0.length_parameters)
    supplied = ev(conn0, length_parameters=lps)
    protected = {supplied.block_type1, supplied.block_type2}
    ref = _inject_residue_params(db, [], connection_params=(supplied,))
    additions = _gen(array, ref, existing=(supplied,))
    assert not protected.intersection(r.residue_type.name for r in additions.residues)
    updated = install(ref, additions)
    path = tmp_path / "supplied-reference.tmol"
    prep = api.ligand.prepare_ligands
    prepared, _ = prep(array, param_db=ref, params_output=str(path))
    _assert_same_db(prepared, updated)
    if additions.connections:
        _assert_same_db(_inject(ref, load_params_file(path)), prepared)
    assert supplied in updated.scoring.cartbonded.connection_params
    old_by_name = {rt.name: rt for rt in ref.chemical.residues}
    for rt in updated.chemical.residues:
        if rt.name in protected:
            assert rt == old_by_name[rt.name]
            assert residue_charges(updated, rt) == residue_charges(ref, rt)


def test_local_bundle_roundtrip_preserves_correction_and_baseline(
    conjugate_input, tmp_path
):
    _, array, db = conjugate_input
    result = _gen(array, db)
    path = tmp_path / "local.tmol"
    write_params_file(conjugate_corrections(result), path)
    restored = load_params_file(path)
    hashes = {}
    for conn in restored[0].connection_params:
        prov = json.loads(conn.provenance)["local_conjugate"]
        assert prov["charge_model"] == result.charge_model
        hashes.update(prov["baseline_sha256"])
    rows = tuple(
        replace(
            row,
            residue_type=p.residue_type,
            partial_charges=p.partial_charges,
            cartbonded_params=p.cartbonded_params,
            baseline_sha256=hashes[p.residue_type.name],
        )
        for row, p in zip(result.residues, restored, strict=True)
    )
    reloaded = replace(result, residues=rows, connections=restored[0].connection_params)
    assert reloaded == result
    corrected, ordinary = install(db, reloaded), _inject(db, restored)
    _assert_same_db(ordinary, corrected)
    assert _inject(ordinary, restored) is ordinary
    assert install(corrected, reloaded) is corrected
    with pytest.raises(ValueError, match="already corrected"):
        _gen(array, corrected)


def test_generated_local_parameters_preserve_instance_identity(
    conjugate_input, parameterization_calls
):
    fixture, original, db = conjugate_input
    expected_calls = 4 if fixture == "nglycan" else 2
    expected = _gen(original, db)
    assert len(parameterization_calls) == expected_calls
    second = transformed_copy(original, 10000)
    assert _gen(reverse_atoms(second), db) == expected
    parameterization_calls.clear()
    assert _gen(original + second + original, db) == expected
    assert len(parameterization_calls) == expected_calls


@pytest.mark.parametrize("conjugate_input", ["biotin"], indirect=True)
def test_biotin_local_changes_and_canonical_ownership(api, conjugate_input):
    _, array, db = conjugate_input
    result = _gen(array, db, parameter_source="mmff94-harmonic")
    row = next(r for r in result.residues if r.residue_type.name == "LYS:conj_NZ")
    old = _residue(db, row.residue_type.name)
    old_q, new_q = residue_charges(db, old), row.partial_charges
    for atom, delta in (("CE", -0.2029), ("NZ", -0.7771), ("HZ1", -0.08)):
        assert new_q[atom] - old_q[atom] == _approx(delta, abs=1e-12)
    assert sum(new_q.values()) - sum(old_q.values()) == _approx(-1.06, abs=1e-12)
    atoms = {a.name: a for a in row.residue_type.atoms}
    old_atoms = {a.name: a for a in old.atoms}
    assert atoms["NZ"].atom_type == "Nad"
    for atom, exp in (("CE", ("CH2", "CS2")), ("HZ1", ("Hpol", "HN"))):
        assert (atoms[atom].atom_type, atoms[atom].genbonded_type) == exp
    icoors = {ic.name: ic for ic in row.residue_type.icoors}
    old_icoors = {ic.name: ic for ic in old.icoors}
    for name in ("N", "CA", "C", "O", "CB", "CG"):
        assert atoms[name] == old_atoms[name] and new_q[name] == old_q[name]
        assert icoors[name] == old_icoors[name]
    cb = row.cartbonded_params
    for f in ("torsion_parameters", "hxltorsion_parameters"):
        assert all("NZ" not in (p.atm2, p.atm3) for p in getattr(cb, f))
    angs = cb.angle_parameters
    angle = next(
        p for p in angs if p.atm2 == "NZ" and {p.atm1, p.atm3} == {"CE", "HZ1"}
    )
    assert 118 < np.degrees(angle.x0) < 123
    assert icoors["HZ1"].great_grand_parent == "conj_NZ"
    assert icoors["conj_NZ"].great_grand_parent != "HZ1"
    refined = api.chemical.ResidueTypeSet._refine(row.residue_type)
    assert np.isfinite(refined.ideal_coords).all()


@pytest.mark.parametrize("conjugate_input", ["nglycan"], indirect=True)
def test_attached_asparagine_is_not_flipped_independently(api, conjugate_input):
    _, _, db = conjugate_input
    sampler, refine = api.pack.OptHSampler(), api.chemical.ResidueTypeSet._refine
    free = refine(_residue(db, "ASN"))
    sampler._annotate_residue_type(free)
    assert free.opth_sampler_cache.nhq_chi_col == 1
    assert sampler.defines_rotamers_for_residue_type(free)
    for rt in db.chemical.residues:
        if rt.base_name == "ASN" and "conj_ND2" in rt.name:
            refined = refine(rt)
            sampler._annotate_residue_type(refined)
            cache = refined.opth_sampler_cache
            assert cache.nhq_chi_col == -1 and cache.nhq_chi_atom == -1
            has_h = any(cs.is_proton for cs in refined.chi_samples)
            assert sampler.defines_rotamers_for_residue_type(refined) == has_h


@pytest.mark.parametrize("optimize_hydrogens", [False, True])
@pytest.mark.parametrize("parameter_source", ["generator-ideals", "mmff94-harmonic"])
def test_corrected_attachment_pose_charge_geometry_and_gradient(
    conjugate_input, api, backend, device, optimize_hydrogens, parameter_source
):
    fixture, array, db = conjugate_input
    old_types = {r.name: r for r in db.chemical.residues}
    if parameter_source == "generator-ideals":
        result = _gen(array, db)
        assert result.charge_model == "conserved-patched-residue-v1"
        recs = db.scoring.cartbonded.residue_params
        typed = db.scoring.genbonded.rosetta_typed
        for row in result.residues:
            rt = old_types[row.residue_type.name]
            old_at = {a.name: a.atom_type for a in rt.atoms}
            new_at = {a.name: a.atom_type for a in row.residue_type.atoms}
            for c in rt.connections:
                if c.name.startswith("conj_") and old_at[c.atom] in typed:
                    assert new_at[c.atom] == old_at[c.atom]
            assert row.partial_charges == residue_charges(db, rt)
            base = recs.get(rt.name, recs.get(rt.base_name))
            for field, k in (("length_parameters", 300), ("angle_parameters", 80)):
                prev = set(getattr(base, field))
                ps = getattr(row.cartbonded_params, field)
                assert all(p.K == k for p in ps if p not in prev)
        assert all(p.K == 300 for r in result.connections for p in r.length_parameters)
        assert all(p.K == 80 for r in result.connections for p in r.angle_parameters)
    else:
        result = _gen(array, db, parameter_source=parameter_source)

    corrected = install(db, result)
    pose = api.pose_stack_from_atom_array(
        array, device=device, param_db=corrected, optimize_hydrogens=optimize_hydrogens
    )
    coords = to_numpy(pose.coords)
    assert np.isfinite(coords).all()
    bts = pose.packed_block_types.active_block_types
    blocks = [bts[i] for i in pose.block_type_ind[0].tolist()]
    changes = {
        r.residue_type.name: sum(r.partial_charges.values())
        - sum(residue_charges(db, old_types[r.residue_type.name]).values())
        for r in result.residues
    }
    is_mmff = parameter_source == "mmff94-harmonic"
    exp_d = -1.0 if (fixture == "biotin" and is_mmff) else 0.0
    assert sum(changes.get(b.name, 0.0) for b in blocks) == _approx(exp_d, abs=1e-8)
    if fixture == "biotin":
        bi, lys = next(
            (i, b)
            for i, b in enumerate(blocks)
            if b.base_name == "LYS" and "conj_NZ" in b.name
        )
        ci = next(i for i, c in enumerate(lys.connections) if c.atom == "NZ")
        other = int(pose.inter_residue_connections[0, bi, ci, 0])
        off, a2i = to_numpy(pose.block_coord_offset[0]), lys.atom_to_idx
        n, ce, h = (coords[0, off[bi] + a2i[x]] for x in ("NZ", "CE", "HZ1"))
        c = coords[0, off[other] + blocks[other].atom_to_idx["C11"]]
        normal = np.cross(ce - n, c - n)
        assert abs((h - n) @ normal) / np.linalg.norm(normal) < 1e-4
    assert_finite_score(backend, pose, corrected)
    if parameter_source == "generator-ideals":
        build_ctx = api.io.build_context_from_atom_array
        score_and_minimize(pose, build_ctx(array, device=device, param_db=corrected))


@pytest.mark.parametrize("conjugate_input", ["nglycan"], indirect=True)
def test_attaching_glycan_preserves_n_acetyl_resonance(conjugate_input):
    _, array, db = conjugate_input
    rts = [r.residue_type for r in _gen(array, db).residues]
    sugars = [r for r in rts if r.base_name == "NAG"]
    assert sugars
    for sugar in sugars:
        orders = {frozenset((a, b)): order for a, b, order, *_ in sugar.bonds}
        assert orders[frozenset(("N2", "C7"))] == "AROMATIC"
        assert orders[frozenset(("N2", "C2"))] == "SINGLE"


@pytest.mark.parametrize("order, changed", [("AROMATIC", {"C", "N"}), (1, set())])
def test_localization_only_flags_a_change_in_chemistry(order, changed):
    from types import SimpleNamespace
    from rdkit import Chem

    mol = Chem.MolFromSmiles("CNC")
    rt = SimpleNamespace(bonds=(("C", "N", order, False),))
    bonds, changes = _correct_bonds(
        rt, mol, {"C": 0, "N": 1}, {0: "CS3", 1: "Nam"}, roots=set()
    )
    assert bonds == (("C", "N", "SINGLE", False),) and changes == changed
