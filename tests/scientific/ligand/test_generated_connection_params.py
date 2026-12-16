"""Chemical model, independent RDKit curvature and native attachment checks."""

import json
import math
from dataclasses import replace

import attr
import biotite.structure as struc
import numpy as np
import pytest

from tmol_core.database.cartbonded import CartBondedDatabase
from tmol_core.scoring.channels import TERM_CHANNELS
from tmol_core.runtime import to_numpy
from tmol_core.ligand._connection_params import _generate_conjugate_connection_params
from tmol_core.ligand import (
    _connection_params,
    load_params_file,
    write_params_file,
)
from tmol_core.ligand._registry import _inject_ligand_preparations
from .preparation import prepare_uncorrected_conjugate, transformed_copy, reverse_atoms


def test_generated_records_ignore_coordinates_and_instance_numbering(conjugate_input):
    _, original, database = conjugate_input
    expected = _generate_conjugate_connection_params(original, database)
    assert expected
    second = reverse_atoms(transformed_copy(original, 1000))
    assert _generate_conjugate_connection_params(second, database) == expected
    assert (
        _generate_conjugate_connection_params(original + second, database) == expected
    )
    for record in expected:
        provenance = json.loads(record.provenance)
        assert provenance["method"] == "tmol-generator-ideals-cartbonded-v1"
        assert provenance["length_K"] == 300.0
        assert provenance["angle_K"] == 80.0
        assert provenance["ph"] == 7.4
        assert provenance["protonation"]["selection"] == "first ordered variant"
        assert len(provenance["protonation"]["rules_sha256"]) == 64
        assert provenance["capped_smiles"]
        assert len(record.length_parameters) == 1
        for row in (*record.length_parameters, *record.angle_parameters):
            assert math.isfinite(row.K) and row.K > 0
            assert math.isfinite(row.x0) and row.x0 > 0


@pytest.mark.parametrize("conjugate_input", ["biotin"], indirect=True)
def test_reused_residue_name_with_changed_attachment_chemistry_raises(conjugate_input):
    _, original, database = conjugate_input
    second = original.copy()
    second.chain_id[:] = "ZZ"
    carbon = int(
        np.flatnonzero((second.res_name == "BTN") & (second.atom_name == "C11"))[0]
    )
    neighbors, orders = second.bonds.get_bonds(carbon)
    oxygen = next(
        int(i)
        for i, order in zip(neighbors, orders)
        if order == struc.BondType.DOUBLE and second.element[i] == "O"
    )
    second.bonds.remove_bond(carbon, oxygen)
    second.bonds.add_bond(carbon, oxygen, struc.BondType.SINGLE)
    with pytest.raises(
        ValueError, match="Incompatible conjugate chemistry shares residue identity"
    ) as error:
        _generate_conjugate_connection_params(original + second, database)
    assert "ZZ:" in str(error.value) and "differ at" in str(error.value)


@pytest.mark.parametrize("conjugate_input", ["biotin"], indirect=True)
def test_attachment_hydrogen_inventory_must_match_patched_type(conjugate_input):
    _, original, database = conjugate_input
    residues = tuple(
        (
            attr.evolve(
                rt,
                atoms=tuple(a for a in rt.atoms if a.name != "HZ1"),
                bonds=tuple(b for b in rt.bonds if "HZ1" not in b[:2]),
            )
            if rt.base_name == "LYS" and "conj_NZ" in rt.name
            else rt
        )
        for rt in database.chemical.residues
    )
    bad_database = attr.evolve(
        database, chemical=attr.evolve(database.chemical, residues=residues)
    )
    with pytest.raises(ValueError, match="Attachment neighborhood differs"):
        _generate_conjugate_connection_params(original, bad_database)


def test_duplicate_groups_parameterized_once_per_call(
    conjugate_input, parameterization_calls
):
    fixture, original, database = conjugate_input
    copies = []
    for i in range(3):
        copy = original.copy()
        copy.res_id += 10000 * i
        copies.append(copy)
    combined = struc.concatenate(copies)
    calls = parameterization_calls
    count = 2 if fixture == "nglycan" else 1
    _generate_conjugate_connection_params(combined, database)
    assert calls == [7.4] * count
    # No cached molecule/assignment survives the call or a pH change.
    _generate_conjugate_connection_params(combined, database, ph=6.4)
    assert calls == [7.4] * count + [6.4] * count


def test_generated_record_bundle_preserves_model_provenance(
    api, default_database, conjugate_input, tmp_path, monkeypatch
):
    _, array, database = conjugate_input
    records = database.scoring.cartbonded.connection_params
    generated = _generate_conjugate_connection_params(array, database, seed=20250828)
    assert tuple(attr.evolve(r, provenance="") for r in records) == tuple(
        attr.evolve(r, provenance="") for r in generated
    )
    path = tmp_path / "generated.tmol"
    api.ligand.prepare_ligands(array, seed=20250828, params_output=str(path))
    restored = load_params_file(path)
    assert restored[0].connection_params == records
    for base in (default_database, database):
        enriched = _inject_ligand_preparations(base, restored)
        assert enriched.scoring.cartbonded.connection_params == records
        assert _inject_ligand_preparations(enriched, restored) is enriched

    # Older bundles without attachment records acquire them on preparation.
    prepare_uncorrected_conjugate(
        api.ligand.prepare_ligands, array, seed=20250828, params_output=str(path)
    )
    regenerated, _ = api.ligand.prepare_ligands(
        array, params_files=[str(path)], seed=20250828
    )
    assert regenerated.scoring.cartbonded.connection_params == records

    # Explicit records are authoritative, including a different scientific fit.
    custom = attr.evolve(
        records[0],
        length_parameters=(attr.evolve(records[0].length_parameters[0], K=123.0),),
        provenance="user supplied reference",
    )
    restored[0] = replace(restored[0], connection_params=(custom, *records[1:]))
    write_params_file(restored, path)

    def unexpected_generation(*args, **kwargs):
        pytest.fail("Supplied attachment parameters must not be regenerated")

    monkeypatch.setattr(
        _connection_params, "_parameterized_model", unexpected_generation
    )
    reused, _ = api.ligand.prepare_ligands(array, params_files=[str(path)], seed=123)
    assert reused.scoring.cartbonded.connection_params == restored[0].connection_params
    # Reusing this database for an ordinary protein does not require a graph
    # describing attachments that the new input never declared.
    protein = array[~array.hetero]
    assert len(protein)
    protein.bonds = None
    unrelated, _ = api.ligand.prepare_ligands(protein, param_db=reused)
    assert unrelated is reused


def test_attachment_bond_order_must_match_patched_type(conjugate_input):
    _, array, database = conjugate_input
    residues = tuple(
        attr.evolve(
            rt,
            connections=tuple(
                attr.evolve(c, type="DOUBLE") if c.name.startswith("conj_") else c
                for c in rt.connections
            ),
        )
        for rt in database.chemical.residues
    )
    bad_database = attr.evolve(
        database, chemical=attr.evolve(database.chemical, residues=residues)
    )
    with pytest.raises(ValueError, match="Attachment bond order differs"):
        _generate_conjugate_connection_params(array, bad_database)


def _pose_record_paths(pose, records):
    by_key = {
        (r.block_type1, r.connection1, r.block_type2, r.connection2): r for r in records
    }
    connections = to_numpy(pose.inter_residue_connections)
    offsets = to_numpy(pose.block_coord_offset)
    types = to_numpy(pose.block_type_ind)
    blocks = pose.packed_block_types.active_block_types
    paths = []
    # Enumerate each inter-residue bond once, then orient it as in the record.
    for p, i, ci in np.argwhere(
        connections[..., 0] > np.arange(types.shape[1])[:, None]
    ):
        j, cj = connections[p, i, ci]
        left, right = blocks[types[p, i]], blocks[types[p, j]]
        key = (
            left.name,
            left.connections[ci].name,
            right.name,
            right.connections[cj].name,
        )
        if key in by_key:
            record, order = by_key[key], (i, j)
        elif (reverse := (*key[2:], *key[:2])) in by_key:
            record, order = by_key[reverse], (j, i)
        else:
            continue

        def atom(name):
            block = order[name.startswith("+")]
            bt = blocks[types[p, block]]
            return offsets[p, block] + bt.atom_to_idx[name.removeprefix("+")]

        terms = []
        for kind, params in enumerate(
            (record.length_parameters, record.angle_parameters)
        ):
            for row in params:
                indices = [atom(row.atm1), atom(row.atm2)]
                if kind:
                    indices.append(atom(row.atm3))
                # Tables store float32 parameters even with double coordinates.
                terms.append(
                    (kind, indices, float(np.float32(row.x0)), float(np.float32(row.K)))
                )
        paths.append((p, i, j, terms))
    return paths


def _reference(backend, coords, paths, pair_weights):
    """Evaluate lengths and angles independently of the native kernels."""
    energies = []
    xp = backend.xp

    def norm(x):
        return (x * x).sum(-1) ** 0.5

    for kind in (0, 1):
        rows = [
            (p, i, j, atoms, target, k)
            for p, i, j, terms in paths
            for term, atoms, target, k in terms
            if term == kind
        ]
        p, i, j, atoms, target, k = map(np.asarray, zip(*rows))
        xyz = coords[p[:, None], atoms]
        first = xyz[:, 0] - xyz[:, 1]
        if kind == 0:
            value = norm(first)
        else:
            second = xyz[:, 2] - xyz[:, 1]
            value = xp.atan2(
                norm(xp.linalg.cross(first, second)), (first * second).sum(-1)
            )
        cost = 0.5 * backend.array(k) * (value - backend.array(target)) ** 2
        energies.append((pair_weights[p, i, j] * cost).sum())
    return xp.stack(energies)


@pytest.mark.parametrize("block_pairs", [False, True])
def test_generated_attachment_energy_and_gradients(
    conjugate_input, api, backend, device, block_pairs
):
    fixture, array, database = conjugate_input
    records = database.scoring.cartbonded.connection_params
    assert records
    pose = api.pose_stack_from_atom_array(
        array, device=device, param_db=database, optimize_hydrogens=False
    )
    # Isolate generated terms, so a legacy wildcard cannot mask missing rows.
    isolated = attr.evolve(
        database,
        scoring=attr.evolve(
            database.scoring,
            cartbonded=CartBondedDatabase.from_cartres_dict({}, records),
        ),
    )
    score = api.ScoreFunction(isolated, device=device)
    for channel in TERM_CHANNELS["cartbonded"]:
        score.set_weight(api.ScoreType[channel], 1.0)
    module = (
        score.render_block_pair_scoring_module
        if block_pairs
        else score.render_whole_pose_scoring_module
    )(pose)
    paths = _pose_record_paths(pose, records)
    links, angles = {"biotin": (1, 4), "nglycan": (8, 33), "oglycan": (6, 24)}[fixture]
    assert len(paths) == links
    assert sum(kind == 1 for _, _, _, rows in paths for kind, *_ in rows) == angles

    def wave(shape):
        return np.sin(np.arange(np.prod(shape), dtype=np.float32)).reshape(shape)

    with backend.double_precision():
        coords = backend.array(
            backend.numpy(pose.coords).astype(np.float64)
            + 0.03 * wave(pose.coords.shape)
        )
        weights = np.ones((pose.n_poses, pose.max_n_blocks, pose.max_n_blocks))
        if block_pairs:
            weights += 0.2 * wave(weights.shape)
        weights = backend.array(weights)

        def channels(x):
            values = module(x, sum_terms=False, apply_weights=False)[:2]
            return (values * weights).sum((1, 2, 3)) if block_pairs else values.sum(1)

        def reference(x):
            return _reference(backend, x, paths, weights)

        term_weights = backend.array([0.7, 1.9])
        actual, grad = backend.scorer_value_and_grad(
            channels, coords, weights=term_weights
        )
        expected, expected_grad = backend.scorer_value_and_grad(
            reference, coords, weights=term_weights
        )
    assert np.all(expected > 0)
    for got, want in ((actual, expected), (grad, expected_grad)):
        np.testing.assert_allclose(
            got, want, rtol=1e-7, atol=1e-7, strict=True, equal_nan=False
        )
