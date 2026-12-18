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


@pytest.fixture(params=sorted(FIXTURES))
def conjugate_input(request, prepared_conjugates, api):
    return prepared_conjugates(api, request.param, uncorrected=True)


def test_install_checks_baseline_and_does_not_apply_twice(
    api, conjugate_input, tmp_path
):
    _, array, database = conjugate_input
    result = _generate_conjugate_parameters(array, database)
    corrected = install(database, result)
    assert install(corrected, result) is corrected
    repeated = install(database, result)
    assert repeated.chemical == corrected.chemical
    assert repeated.scoring.cartbonded == corrected.scoring.cartbonded
    assert repeated.scoring.elec == corrected.scoring.elec
    assert database is not corrected
    with pytest.raises(ValueError, match="already corrected"):
        _generate_conjugate_parameters(array, corrected)
    row = result.residues[0]
    name = row.residue_type.name
    atom = next(iter(row.partial_charges))
    changed = _inject_residue_params(
        database, [], partial_charges={name: {atom: row.partial_charges[atom] + 0.125}}
    )
    with pytest.raises(ValueError, match="baseline changed"):
        install(changed, result)

    supplied = attr.evolve(
        result.connections[0],
        length_parameters=tuple(
            attr.evolve(row, K=333.0) for row in result.connections[0].length_parameters
        ),
    )
    protected = {supplied.block_type1, supplied.block_type2}
    reference = _inject_residue_params(database, [], connection_params=(supplied,))
    additions = _generate_conjugate_parameters(array, reference, existing=(supplied,))
    assert not protected.intersection(
        row.residue_type.name for row in additions.residues
    )
    updated = install(reference, additions)
    path = tmp_path / "supplied-reference.tmol"
    prepared, _ = api.ligand.prepare_ligands(
        array, param_db=reference, params_output=str(path)
    )
    assert prepared.chemical == updated.chemical
    assert prepared.scoring.cartbonded == updated.scoring.cartbonded
    assert prepared.scoring.elec == updated.scoring.elec
    if additions.connections:
        restored = _inject_ligand_preparations(reference, load_params_file(path))
        assert restored.chemical == prepared.chemical
        assert restored.scoring.cartbonded == prepared.scoring.cartbonded
        assert restored.scoring.elec == prepared.scoring.elec
    assert supplied in updated.scoring.cartbonded.connection_params
    old = {rt.name: rt for rt in reference.chemical.residues}
    for rt in updated.chemical.residues:
        if rt.name in protected:
            assert rt == old[rt.name]
            assert residue_charges(updated, rt) == residue_charges(reference, rt)
    old = next(r for r in database.chemical.residues if r.name == name)
    changed_rt = attr.evolve(
        old,
        icoors=(attr.evolve(old.icoors[0], d=old.icoors[0].d + 0.01), *old.icoors[1:]),
    )
    changed = attr.evolve(
        database,
        chemical=attr.evolve(
            database.chemical,
            residues=tuple(
                changed_rt if r.name == name else r for r in database.chemical.residues
            ),
        ),
    )
    with pytest.raises(ValueError, match="baseline changed"):
        install(changed, result)


def test_local_bundle_roundtrip_preserves_correction_and_baseline(
    conjugate_input, tmp_path
):
    _, array, database = conjugate_input
    result = _generate_conjugate_parameters(array, database)
    preps = conjugate_corrections(result)
    path = tmp_path / "local.tmol"
    write_params_file(preps, path)
    restored = load_params_file(path)
    hashes = {}
    for connection in restored[0].connection_params:
        provenance = json.loads(connection.provenance)["local_conjugate"]
        assert provenance["charge_model"] == result.charge_model
        hashes.update(provenance["baseline_sha256"])
    reloaded = replace(
        result,
        residues=tuple(
            replace(
                row,
                residue_type=prep.residue_type,
                partial_charges=prep.partial_charges,
                cartbonded_params=prep.cartbonded_params,
                baseline_sha256=hashes[prep.residue_type.name],
            )
            for row, prep in zip(result.residues, restored, strict=True)
        ),
        connections=restored[0].connection_params,
    )
    assert reloaded == result
    corrected = install(database, reloaded)
    ordinary = _inject_ligand_preparations(database, restored)
    assert ordinary.chemical == corrected.chemical
    assert ordinary.scoring.elec == corrected.scoring.elec
    assert ordinary.scoring.cartbonded == corrected.scoring.cartbonded
    assert _inject_ligand_preparations(ordinary, restored) is ordinary
    assert install(corrected, reloaded) is corrected
    with pytest.raises(ValueError, match="already corrected"):
        _generate_conjugate_parameters(array, corrected)


def test_generated_local_parameters_preserve_instance_identity(
    conjugate_input, parameterization_calls
):
    fixture, original, database = conjugate_input
    calls = parameterization_calls
    expected = _generate_conjugate_parameters(original, database)
    assert len(calls) == (4 if fixture == "nglycan" else 2)
    second = transformed_copy(original, 10000)
    assert _generate_conjugate_parameters(reverse_atoms(second), database) == expected
    calls.clear()
    assert (
        _generate_conjugate_parameters(original + second + original, database)
        == expected
    )
    assert len(calls) == (4 if fixture == "nglycan" else 2)


@pytest.mark.parametrize("conjugate_input", ["biotin"], indirect=True)
def test_biotin_local_changes_and_canonical_ownership(api, conjugate_input):
    _, array, database = conjugate_input
    result = _generate_conjugate_parameters(
        array, database, parameter_source="mmff94-harmonic"
    )
    row = next(r for r in result.residues if r.residue_type.name == "LYS:conj_NZ")
    old = next(r for r in database.chemical.residues if r.name == row.residue_type.name)
    old_q = residue_charges(database, old)
    assert row.partial_charges["CE"] - old_q["CE"] == pytest.approx(-0.2029, abs=1e-12)
    assert row.partial_charges["NZ"] - old_q["NZ"] == pytest.approx(-0.7771, abs=1e-12)
    assert row.partial_charges["HZ1"] - old_q["HZ1"] == pytest.approx(-0.08, abs=1e-12)
    assert sum(row.partial_charges.values()) - sum(old_q.values()) == pytest.approx(
        -1.06, abs=1e-12
    )
    atoms = {a.name: a for a in row.residue_type.atoms}
    assert atoms["NZ"].atom_type == "Nad"
    assert (atoms["CE"].atom_type, atoms["CE"].genbonded_type) == ("CH2", "CS2")
    assert (atoms["HZ1"].atom_type, atoms["HZ1"].genbonded_type) == ("Hpol", "HN")
    old_atoms = {a.name: a for a in old.atoms}
    for name in ("N", "CA", "C", "O", "CB", "CG"):
        assert atoms[name] == old_atoms[name]
        assert row.partial_charges[name] == old_q[name]
    for field in ("torsion_parameters", "hxltorsion_parameters"):
        assert all(
            "NZ" not in (p.atm2, p.atm3) for p in getattr(row.cartbonded_params, field)
        )
    angle = next(
        p
        for p in row.cartbonded_params.angle_parameters
        if p.atm2 == "NZ" and {p.atm1, p.atm3} == {"CE", "HZ1"}
    )
    assert 118 < np.degrees(angle.x0) < 123
    icoors = {ic.name: ic for ic in row.residue_type.icoors}
    assert icoors["HZ1"].great_grand_parent == "conj_NZ"
    assert icoors["conj_NZ"].great_grand_parent != "HZ1"
    old_icoors = {ic.name: ic for ic in old.icoors}
    for name in ("N", "CA", "C", "O", "CB", "CG"):
        assert icoors[name] == old_icoors[name]

    refined = api.chemical.ResidueTypeSet._refine(row.residue_type)
    assert np.isfinite(refined.ideal_coords).all()


@pytest.mark.parametrize("conjugate_input", ["nglycan"], indirect=True)
def test_attached_asparagine_is_not_flipped_independently(api, conjugate_input):
    _, array, database = conjugate_input

    sampler = api.pack.OptHSampler()
    base = next(r for r in database.chemical.residues if r.name == "ASN")
    free = api.chemical.ResidueTypeSet._refine(base)
    sampler._annotate_residue_type(free)
    assert free.opth_sampler_cache.nhq_chi_col == 1
    assert sampler.defines_rotamers_for_residue_type(free)
    for rt in database.chemical.residues:
        if rt.base_name == "ASN" and "conj_ND2" in rt.name:
            refined = api.chemical.ResidueTypeSet._refine(rt)
            sampler._annotate_residue_type(refined)
            assert refined.opth_sampler_cache.nhq_chi_col == -1
            assert refined.opth_sampler_cache.nhq_chi_atom == -1
            assert sampler.defines_rotamers_for_residue_type(refined) == any(
                cs.is_proton for cs in refined.chi_samples
            )


def _check_generator_ideals(result, database, old_types):
    assert result.charge_model == "conserved-patched-residue-v1"
    for row in result.residues:
        rt = old_types[row.residue_type.name]
        old_atoms = {a.name: a.atom_type for a in rt.atoms}
        new_atoms = {a.name: a.atom_type for a in row.residue_type.atoms}
        for conn in rt.connections:
            if (
                conn.name.startswith("conj_")
                and old_atoms[conn.atom] in database.scoring.genbonded.rosetta_typed
            ):
                assert new_atoms[conn.atom] == old_atoms[conn.atom]
        assert row.partial_charges == residue_charges(database, rt)
        records = database.scoring.cartbonded.residue_params
        baseline = records.get(rt.name, records.get(rt.base_name))
        for field, stiffness in (
            ("length_parameters", 300),
            ("angle_parameters", 80),
        ):
            previous = set(getattr(baseline, field))
            assert all(
                p.K == stiffness
                for p in getattr(row.cartbonded_params, field)
                if p not in previous
            )
    assert all(p.K == 300 for r in result.connections for p in r.length_parameters)
    assert all(p.K == 80 for r in result.connections for p in r.angle_parameters)


def _check_biotin_planarity(pose, blocks, coords):
    bi, lys = next(
        (i, block)
        for i, block in enumerate(blocks)
        if block.base_name == "LYS" and "conj_NZ" in block.name
    )
    ci = next(i for i, c in enumerate(lys.connections) if c.atom == "NZ")
    other = int(pose.inter_residue_connections[0, bi, ci, 0])
    offsets = to_numpy(pose.block_coord_offset[0])
    n, ce, h = [
        coords[offsets[bi] + lys.atom_to_idx[name]] for name in ("NZ", "CE", "HZ1")
    ]
    c = coords[offsets[other] + blocks[other].atom_to_idx["C11"]]
    normal = np.cross(ce - n, c - n)
    distance = abs((h - n) @ normal) / np.linalg.norm(normal)
    assert distance < 1e-4


@pytest.mark.parametrize("optimize_hydrogens", [False, True])
@pytest.mark.parametrize("parameter_source", ["generator-ideals", "mmff94-harmonic"])
def test_corrected_attachment_pose_charge_geometry_and_gradient(
    conjugate_input, api, backend, device, optimize_hydrogens, parameter_source
):
    fixture, array, database = conjugate_input
    old_types = {r.name: r for r in database.chemical.residues}
    if parameter_source == "generator-ideals":
        result = _generate_conjugate_parameters(array, database)
        _check_generator_ideals(result, database, old_types)
    else:
        result = _generate_conjugate_parameters(
            array, database, parameter_source=parameter_source
        )
    corrected = install(database, result)
    pose = api.pose_stack_from_atom_array(
        array, device=device, param_db=corrected, optimize_hydrogens=optimize_hydrogens
    )
    coords = to_numpy(pose.coords)
    assert np.isfinite(coords).all()
    types = pose.packed_block_types.active_block_types
    blocks = [types[i] for i in pose.block_type_ind[0].tolist()]
    changes = {
        row.residue_type.name: sum(row.partial_charges.values())
        - sum(residue_charges(database, old_types[row.residue_type.name]).values())
        for row in result.residues
    }
    delta = sum(changes.get(block.name, 0.0) for block in blocks)
    expected_delta = (
        -1.0 if fixture == "biotin" and parameter_source == "mmff94-harmonic" else 0.0
    )
    assert delta == pytest.approx(expected_delta, abs=1e-8)
    if fixture == "biotin":
        _check_biotin_planarity(pose, blocks, coords[0])
    assert_finite_score(backend, pose, corrected)
    if parameter_source == "generator-ideals":
        context = api.io.build_context_from_atom_array(
            array, device=device, param_db=corrected
        )
        score_and_minimize(pose, context)


@pytest.mark.parametrize("conjugate_input", ["nglycan"], indirect=True)
def test_attaching_glycan_preserves_n_acetyl_resonance(conjugate_input):
    _, array, database = conjugate_input
    result = _generate_conjugate_parameters(array, database)
    sugars = [
        row.residue_type
        for row in result.residues
        if row.residue_type.base_name == "NAG"
    ]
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
    assert bonds == (("C", "N", "SINGLE", False),)
    assert changes == changed
