"""Patched parameters change only the targeted residue variant."""

from dataclasses import replace
import logging

import attr
import numpy as np
import pytest

from tests.data import data_path
from tests.scientific.molecules import MolecularCase
from tests.scientific.ligand.fragments import (
    annotate_at_bridge,
    build_complex,
    load_fixture,
)
from tests.scientific.ligand.preparation import conjugate_array
from tmol_core.database.cartbonded import CartBondedDatabase
from tmol_core.database.context import _inject_residue_params
from tmol_core.ligand import load_params_file, write_params_file
from tmol_core.ligand._registry import _inject_ligand_preparations
from tmol_core.ligand._parameter_replacements import _local_identity
from tmol_core.runtime import to_numpy
from tmol_core.scoring.atom_ids import packed_atom_ids
from tmol_core.scoring.cartbonded import CartBondedPreparation
from . import pdb_pose, perturb_coords, repack_rotamers
from .cartbonded import assert_close, harmonic


def _modified(original, path, target=2.3, force=199.0):
    field = "length_parameters" if len(path) == 2 else "angle_parameters"
    rows = getattr(original, field)
    old = next(
        row
        for row in rows
        if tuple(getattr(row, f"atm{i + 1}") for i in range(len(path))) == path
    )
    new = attr.evolve(old, x0=target, K=force)
    updated = tuple(new if row is old else row for row in rows)
    return attr.evolve(original, **{field: updated}), old, new


@pytest.mark.parametrize("kind", ["length", "angle"])
@pytest.mark.parametrize("block_pairs", [False, True])
@pytest.mark.parametrize("changed_first", [False, True])
def test_exact_variant_parameters_are_isolated(
    api, backend, device, default_database, kind, block_pairs, changed_first
):
    pose = api.extended_pose_stack_from_sequences(["AAA", "AAAA"], device=device)
    pbt = pose.packed_block_types
    types = to_numpy(pose.block_type_ind)
    names = {pbt.active_block_types[t].name for t in types[types >= 0]}
    assert len(names) == 3
    target = next(n for n in names if "nterm" in n and "cterm" not in n)
    path = ("CA", "CB") if kind == "length" else ("N", "CA", "CB")
    _check_alanine(
        backend, default_database, pose, target, path, changed_first, block_pairs
    )


@pytest.mark.parametrize("block_pairs", [False, True])
@pytest.mark.parametrize("changed_first", [False, True])
def test_injected_parameters_have_independent_scoring_annotations(
    ubq_pdb, default_database, backend, block_pairs, changed_first
):
    pose = pdb_pose(backend, ubq_pdb, (24, 30))
    _check_alanine(
        backend, default_database, pose, "ALA", ("CA", "CB"), changed_first, block_pairs
    )


def _check_alanine(
    backend, default_database, pose, target, path, changed_first, block_pairs
):
    base = target == "ALA"
    pbt = pose.packed_block_types
    types = to_numpy(pose.block_type_ind)
    original = default_database.scoring.cartbonded.residue_params["ALA"]
    replacement, old, new = _modified(original, path)
    changed = _inject_residue_params(
        default_database, [], cartbonded_params={target: replacement}
    )
    databases = (default_database, changed)
    modules = {}
    for i in ((1, 0) if changed_first else (0, 1)):
        modules[i] = backend.term_renderer(
            "cartbonded", databases[i], pose, block_pairs=block_pairs
        )()
    assert default_database.scoring.cartbonded.residue_params["ALA"] is original
    assert changed.scoring.cartbonded.hash != default_database.scoring.cartbonded.hash
    # Torch exposes the shared IDs on the palette. Exact variants need private IDs.
    if backend.framework == "torch":
        shared = packed_atom_ids(pbt.active_block_types, pbt.max_n_atoms)
        np.testing.assert_array_equal(
            to_numpy(pbt.atom_unique_ids), shared.atom_unique_ids, strict=True
        )
    offsets = to_numpy(pose.block_coord_offset)
    selected = [
        (i, j, pose.block_type(i, j))
        for i, j in np.argwhere(types >= 0)
        if target in (pose.block_type(i, j).name, pose.block_type(i, j).base_name)
    ]

    assert selected

    def energy(coords):
        def total(module):
            values = module(coords)
            if base:
                values = values[0]
                if block_pairs:
                    values = values[0].diagonal()
            return (values * weights).sum() if block_pairs else values.sum()

        return total(modules[1]) - total(modules[0])

    def reference(coords):
        delta = 0.0
        for i, j, bt in selected:

            def xyz(name):
                return coords[i, offsets[i, j] + bt.atom_to_idx[name]]

            diff = harmonic(backend.xp, xyz, new) - harmonic(backend.xp, xyz, old)
            weight = weights[j] if base else weights[i, j, j]
            delta = delta + diff * (weight if block_pairs else 1)
        return delta

    with backend.double_precision():
        coords = perturb_coords(backend, pose.coords, 0.1)
        shape = (
            (pose.max_n_blocks,)
            if base
            else (pose.n_poses, pose.max_n_blocks, pose.max_n_blocks)
        )
        weights = backend.array(0.3 + np.arange(np.prod(shape)).reshape(shape))
        delta, actual = backend.scorer_value_and_grad(energy, coords)
        value, expected = backend.scorer_value_and_grad(reference, coords)
    assert abs(value) > 1
    atol = 1e-7 if base else 1e-6
    np.testing.assert_allclose(delta, value, rtol=1e-7, atol=atol, strict=True)
    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=atol, strict=True)


def test_variant_rotamer_energies_and_gradients(api, backend, device, default_database):
    pose = api.extended_pose_stack_from_sequences(["KKK", "KKKK"], device=device)
    pose, rotamers = repack_rotamers(api, pose, default_database)
    blocks = pose.packed_block_types.active_block_types
    target = next(i for i, bt in enumerate(blocks) if bt.name == "LYS:nterm")
    bt = blocks[target]
    original = default_database.scoring.cartbonded.residue_params["LYS"]
    replacement, old, new = _modified(original, ("CE", "NZ"))
    changed = _inject_residue_params(
        default_database, [], cartbonded_params={bt.name: replacement}
    )
    modules = [
        backend.term_renderer("cartbonded", db, pose, rotamers=rotamers)()
        for db in (default_database, changed)
    ]
    with backend.double_precision():
        coords = perturb_coords(backend, rotamers.coords, 0.1)
        before, after = [
            backend.rotamer_value_and_grad(module, coords, weight_end=1.3)
            for module in modules
        ]
        scores, indices, grad, weights = after
        np.testing.assert_array_equal(before[1], indices, strict=True)
        r1, r2 = indices[1:3]
        mask = to_numpy(rotamers.block_type_ind_for_rot) == target
        selected = (r1 == r2) & mask[r1]
        assert selected.sum() == mask.sum() > 1
        starts = to_numpy(rotamers.coord_offset_for_rot)[r1[selected]]

        def reference(x):
            def xyz(name):
                return x[starts + bt.atom_to_idx[name]]

            return harmonic(backend.xp, xyz, new) - harmonic(backend.xp, xyz, old)

        values, expected_grad = backend.scorer_value_and_grad(
            reference, coords, weights=backend.array(weights[0, selected], np.float64)
        )
    expected = np.zeros_like(scores)
    expected[0, selected] = values
    assert_close(scores - before[0], expected)
    assert_close(grad - before[2], expected_grad)


def test_biotin_variant_params_survive_bundle_reload(
    tmp_path, api, backend, device, default_database
):
    aa = conjugate_array("biotin")
    path = tmp_path / "biotin.tmol"
    prepared, _ = api.ligand.prepare_ligands(aa, seed=20250828, params_output=str(path))
    pose = api.pose_stack_from_atom_array(
        aa, device=device, param_db=prepared, optimize_hydrogens=False
    )
    pbt = pose.packed_block_types
    bi, bt = next(
        (bi, pbt.active_block_types[ti])
        for bi, ti in enumerate(pose.block_type_ind[0].tolist())
        if pbt.active_block_types[ti].name == "LYS:conj_NZ"
    )
    original = prepared.scoring.cartbonded.residue_params[bt.name]
    replacement, old, new = _modified(original, ("CE", "NZ", "HZ1"), 2.2, 173.0)
    preps = load_params_file(path)
    index = next(i for i, p in enumerate(preps) if p.residue_type.name == bt.name)
    previous = preps[index]
    preps[index] = replace(previous, cartbonded_params=replacement)
    write_params_file(preps, path)
    loaded = load_params_file(path)
    assert loaded[index].cartbonded_params == replacement
    database = _inject_ligand_preparations(default_database, loaded)
    with pytest.raises(ValueError, match="Residue baseline changed"):
        _inject_ligand_preparations(prepared, loaded)
    rebased = replace(
        loaded[index],
        baseline_sha256=_local_identity(
            previous.residue_type, previous.partial_charges, original
        ),
    )
    enriched = _inject_ligand_preparations(prepared, [rebased])
    assert _inject_ligand_preparations(enriched, [rebased]) is enriched
    before, after, rebased_score = [
        backend.term_renderer("cartbonded", db, pose)()
        for db in (prepared, database, enriched)
    ]
    start = int(pose.block_coord_offset[0, bi])

    def reference(coords):
        def xyz(name):
            return coords[0, start + bt.atom_to_idx[name]]

        return harmonic(backend.xp, xyz, new) - harmonic(backend.xp, xyz, old)

    with backend.double_precision():
        coords = backend.array(to_numpy(pose.coords), np.float64)
        assert_close(after(coords), rebased_score(coords))
        delta, actual = backend.scorer_value_and_grad(
            lambda x: after(x) - before(x), coords
        )
        value, expected = backend.scorer_value_and_grad(reference, coords)
        channels = np.zeros_like(delta)
        channels[1, 0] = value
        assert_close(delta, channels)
        assert_close(actual, expected)


@pytest.mark.parametrize("independent_records", [False, True])
def test_fragment_cut_energy_and_gradient_preserve_source_parameters(
    backend, device, independent_records
):
    structure, params_path, preparation = load_fixture()
    structure = structure[structure.res_name == "LG1"]
    split = annotate_at_bridge(structure, preparation)
    whole, whole_context, _ = build_complex(structure, params_path, device)
    fragmented, fragment_context, mapping = build_complex(split, params_path, device)
    assert fragmented.max_n_blocks == 2 and whole.max_n_blocks == 1
    modules = []
    for pose, context in ((whole, whole_context), (fragmented, fragment_context)):
        database = context.parameter_database
        source = database.scoring.cartbonded.residue_params["LG1"]
        rows = {"LG1": source}
        for bt in pose.packed_block_types.active_block_types:
            if bt.is_ligand_fragment:
                rows[bt.name] = attr.evolve(source) if independent_records else source
        database = attr.evolve(
            database,
            scoring=attr.evolve(
                database.scoring, cartbonded=CartBondedDatabase.from_cartres_dict(rows)
            ),
        )
        modules.append(backend.term_renderer("cartbonded", database, pose)())
    coordinates = [
        to_numpy(pose.coords).astype(np.float64) for pose in (whole, fragmented)
    ]
    indices = []
    for pose in (whole, fragmented):
        atom_map = {}
        for bi, ti in enumerate(pose.block_type_ind[0].tolist()):
            bt = pose.packed_block_types.active_block_types[ti]
            atom_map.update(
                (atom.name, int(pose.block_coord_offset[0, bi]) + ai)
                for ai, atom in enumerate(bt.atoms)
            )
        indices.append(atom_map)
    assert indices[0].keys() == indices[1].keys()
    last = max(mapping.entries, key=lambda entry: entry.block_ind)
    bt = fragmented.packed_block_types.active_block_types[
        int(fragmented.block_type_ind[0, last.block_ind])
    ]
    # Move one complete piece so cross-cut springs have substantial nonzero
    # energy and force. Equilibrium fixtures can hide a missing term.
    for xyz, atom_map in zip(coordinates, indices):
        xyz[0, [atom_map[atom.name] for atom in bt.atoms]] += [0.23, -0.11, 0.17]
    with backend.double_precision():
        (before, grad), (after, split_grad) = [
            backend.scorer_value_and_grad(module, backend.array(xyz))
            for module, xyz in zip(modules, coordinates)
        ]
    assert before[:2].sum() > 1.0
    assert_close(before, after)
    names = sorted(indices[0])
    assert_close(
        grad[0, [indices[0][name] for name in names]],
        split_grad[0, [indices[1][name] for name in names]],
    )


def _sweep_pose(api, device, sample):
    structure = api.atom_array_from_file(data_path("sweep_regressions", sample))
    pose, context = api.pose_stack_from_atom_array(
        structure, device=device, return_context=True, optimize_hydrogens=False
    )
    return pose, context.parameter_database


def test_real_pose_bonds_and_angles_are_parameterized(api, backend, device):
    """9CF0 starts DNA and RNA chains with a 5'-phosphate."""
    pose, database = _sweep_pose(api, device, "five_prime_phosphate_9cf0.cif.zst")
    pbt = pose.packed_block_types
    used = {int(i) for i in to_numpy(pose.block_type_ind).flat if i >= 0}
    names = {pbt.active_block_types[i].name for i in used}
    assert {"DA:na5primephos", "RU:na5primephos"} <= names
    _assert_bonds_and_angles_parameterized(backend, database, pbt, used, pose=pose)


def test_default_bonds_and_angles_are_parameterized(default_database, pbt, backend):
    used = {i for i, bt in enumerate(pbt.active_block_types) if bt.base_name != "HOH"}
    names = {pbt.active_block_types[i].name for i in used}
    assert {"PRO:nterm", "DPRO:nterm", "PRO:cterm:nterm", "DPRO:cterm:nterm"} <= names
    _assert_bonds_and_angles_parameterized(backend, default_database, pbt, used)


def _assert_bonds_and_angles_parameterized(backend, database, pbt, used, *, pose=None):
    cls = backend.term_classes().CartBondedEnergyTerm
    if backend.framework == "torch":
        ann = cls(database, device=backend.device).setup_packed_block_types(pbt)
    else:
        scoring = database.scoring
        ann = CartBondedPreparation(
            scoring.cartbonded, scoring.genbonded.rosetta_typed
        ).prepare_packed(pbt.active_block_types)
        if pose is not None:
            expected = ann.native_arrays()
            params = cls(database).setup_for_pose_stack(pose).parameters
            for array, host in zip(params[-len(expected) :], expected, strict=True):
                np.testing.assert_array_equal(to_numpy(array), host, strict=True)
    subgraphs = to_numpy(ann.cartbonded_subgraphs)
    offsets = to_numpy(ann.cartbonded_subgraph_offsets)
    counts = to_numpy(ann.cartbonded_subgraph_type_counts)
    type_offsets = to_numpy(ann.cartbonded_subgraph_type_offsets)
    param_indices = to_numpy(ann.cartbonded_subgraph_param_indices)
    missing = []
    for i in sorted(used):
        block_type = pbt.active_block_types[i]
        virtual = set(block_type.properties.virtual)
        virtual.update(a.name for a in block_type.atoms if a.atom_type == "Vrt")
        start = offsets[i] + type_offsets[i][0]
        for j in range(start, start + counts[i][0] + counts[i][1]):
            atoms = [block_type.atoms[a].name for a in subgraphs[j] if a >= 0]
            if param_indices[j] < 0 and not virtual & set(atoms):
                missing.append(f"{block_type.name} {'-'.join(atoms)}")
    assert not missing, f"unparameterized lengths/angles: {missing}"


def _bond_lengths(pose_stack, block_type_name):
    """Every bond length of the blocks of one type, keyed by block and atom names."""
    coords = to_numpy(pose_stack.coords[0])
    pbt = pose_stack.packed_block_types
    lengths = {}
    for block, type_ind in enumerate(pose_stack.block_type_ind[0].tolist()):
        if type_ind < 0 or pbt.active_block_types[type_ind].name != block_type_name:
            continue
        block_type = pbt.active_block_types[type_ind]
        offset = int(pose_stack.block_coord_offset[0, block])
        for i, j in block_type.bond_indices.tolist():
            if i < j:
                key = (block, block_type.atoms[i].name, block_type.atoms[j].name)
                lengths[key] = float(
                    np.linalg.norm(coords[offset + i] - coords[offset + j])
                )
    return lengths


@pytest.fixture
def his_pos(api, device):
    return _sweep_pose(api, device, "his_pos_nmr_2lny.cif.zst")


def test_his_pos_keeps_its_bonds_in_minimization(api, device, his_pos):
    """Without HIS_POS parameters minimization stretched the ring in 2LNY by 4 Å."""
    pose, database = his_pos
    before = _bond_lengths(pose, "HIS_POS")
    assert len(before) == 18
    sfxn = api.beta2016_score_function(device=device, param_db=database)
    after = _bond_lengths(api.run_cart_min(pose, sfxn), "HIS_POS")
    for bond, length in before.items():
        assert abs(after[bond] - length) <= 0.1, bond


def test_a_residue_type_without_parameters_is_reported(
    backend, his_pos, caplog, monkeypatch
):
    pose, database = his_pos
    cartbonded = database.scoring.cartbonded
    without_his_pos = attr.evolve(
        cartbonded,
        residue_params={
            name: params
            for name, params in cartbonded.residue_params.items()
            if name != "HIS_POS"
        },
    )

    def reported(cartbonded):
        # an evolved (distinct) database is set up afresh rather than from cache
        param_db = attr.evolve(
            database, scoring=attr.evolve(database.scoring, cartbonded=cartbonded)
        )
        monkeypatch.setattr(CartBondedPreparation, "_warned_unparameterized", set())
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=CartBondedPreparation.__module__):
            backend.term_renderer("cartbonded", param_db, pose)()
        return [
            r.getMessage()
            for r in caplog.records
            if r.getMessage().startswith("cart_bonded has no parameters")
        ]

    assert reported(attr.evolve(cartbonded)) == []
    (message,) = reported(without_his_pos)
    assert message.startswith("cart_bonded has no parameters for HIS_POS ")


def test_planarity_impropers_resist_both_displacements(backend, default_database):
    residues = {r.name: r for r in default_database.chemical.residues}
    params = default_database.scoring.cartbonded.residue_params
    names = "ASN ASP GLN GLU DASN DASP DGLN DGLU DA DC DG DT RA RC RG RU".split()
    rows = []
    for name in names:
        # A proper torsion follows a path. An improper is centred on atom 3.
        bonds = {frozenset(b[:2]) for b in residues[name].bonds}
        for p in params[name].torsion_parameters:
            atoms = (p.atm1, p.atm2, p.atm3, p.atm4)
            for pair in zip(atoms, atoms[1:]):
                assert frozenset(pair) in bonds, (name, p)
        for p in params[name].improper_parameters:
            for neighbour in (p.atm1, p.atm2, p.atm4):
                assert frozenset((p.atm3, neighbour)) in bonds, (name, p)
            if p.atm3 != "CA":  # exclude backbone chirality
                rows.append((name, p))
    assert len(rows) == 8 + 40

    # One single-residue pose per restraint. Only the fourth atom moves.
    case = MolecularCase((), tuple((n,) for n, _ in rows), ((1,),) * len(rows))
    backend.molecule(case, terms=("cart_impropers",))
    xyz = backend.coords().copy()
    moved = []
    for i, (name, p) in enumerate(rows):
        atoms = [a.name for a in residues[name].atoms]
        indices = [atoms.index(a) for a in (p.atm1, p.atm2, p.atm3, p.atm4)]
        xyz[i, indices] = [(-1, 1, 0), (1, 0, 0), (0, 0, 0), (-1, -1, 0)]
        moved.append(indices[-1])

    planar, _ = backend.value_and_grad(xyz)
    z = (np.arange(len(rows)), moved, 2)
    for displacement in (-0.3, 0.3):
        xyz[z] = displacement
        energy, gradient = backend.value_and_grad(xyz)
        for i, row in enumerate(rows):
            assert energy[i] > planar[i], row
            assert gradient[i, moved[i], 2] * displacement > 0, row
