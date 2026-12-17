"""Independent reference for connection-owned harmonic lengths and angles."""

import attr
import cattr
import numpy as np
import pytest
import yaml

from tmol_core.database.cartbonded import (
    AngleGroup,
    CartBondedDatabase,
    ConnectionCartRes,
    LengthGroup,
)
from tmol_core.database.context import _inject_residue_params
from tmol_core.runtime import to_numpy
from tmol_core.scoring.cartbonded_connections import _compile_connection_parameters
from . import pdb_pose, perturb_coords, repack_rotamers
from .cartbonded import assert_close, check_gradients, peptide_record


@pytest.fixture
def peptide(backend, ubq_pdb):
    return pdb_pose(backend, ubq_pdb, (24, 26))


def _with_connections(database, records, *, retain_legacy=False):
    cart = CartBondedDatabase.from_cartres_dict(
        database.scoring.cartbonded.residue_params if retain_legacy else {},
        records,
    )
    return attr.evolve(database, scoring=attr.evolve(database.scoring, cartbonded=cart))


def reverse_record(record):
    def reverse_row(row):
        names = {
            field: (
                getattr(row, field)[1:]
                if getattr(row, field).startswith("+")
                else "+" + getattr(row, field)
            )
            for field in ("atm1", "atm2", "atm3")
            if hasattr(row, field)
        }
        return attr.evolve(row, **names)

    return attr.evolve(
        record,
        block_type1=record.block_type2,
        connection1=record.connection2,
        block_type2=record.block_type1,
        connection2=record.connection1,
        length_parameters=tuple(reverse_row(row) for row in record.length_parameters),
        angle_parameters=tuple(reverse_row(row) for row in record.angle_parameters),
    )


def _harmonic(xp, xyz, record):
    """Use float32 table parameters even when differentiating double coordinates."""

    def norm(v):
        return (v * v).sum(-1) ** 0.5

    terms = []
    for rows in (record.length_parameters, record.angle_parameters):
        total = 0.0
        for row in rows:
            first = xyz(row.atm1) - xyz(row.atm2)
            if hasattr(row, "atm3"):
                second = xyz(row.atm3) - xyz(row.atm2)
                value = xp.acos((first * second).sum(-1) / (norm(first) * norm(second)))
            else:
                value = norm(first)
            target, force = float(np.float32(row.x0)), float(np.float32(row.K))
            total = total + 0.5 * force * (value - target) ** 2
        terms.append(total)
    return xp.stack(terms)


def _reference(backend, pose, coords, record):
    blocks = [pose.block_type(0, i) for i in range(2)]
    offsets = to_numpy(pose.block_coord_offset[0])

    def xyz(name):
        side = int(name.startswith("+"))
        return coords[
            0, offsets[side] + blocks[side].atom_to_idx[name.removeprefix("+")]
        ]

    return _harmonic(backend.xp, xyz, record)


@pytest.mark.parametrize("block_pairs", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("retain_legacy", [False, True])
def test_connection_energy_gradient_and_single_ownership(
    peptide, default_database, backend, block_pairs, reverse, retain_legacy
):
    record = peptide_record(peptide)
    # Including equivalent records in both directions must not score twice.
    records = (reverse_record(record), record) if reverse else (record,)
    database = _with_connections(default_database, records, retain_legacy=retain_legacy)
    module = backend.term_renderer(
        "cartbonded", database, peptide, block_pairs=block_pairs
    )()
    if retain_legacy and not block_pairs:
        baseline = backend.term_renderer(
            "cartbonded", default_database, peptide, block_pairs=True
        )()

    def score(coords):
        values = module(coords)[:2, 0]
        if block_pairs:
            return values[:, 0, 1]
        if retain_legacy:
            pairs = baseline(coords)[:2, 0]
            values = values - (pairs[:, 0, 0] + pairs[:, 1, 1])
        return values

    def reference(coords):
        return _reference(backend, peptide, coords, record)

    with backend.double_precision():
        coords = perturb_coords(backend, peptide.coords, 0.2)
        expected = check_gradients(backend, coords, score, reference, [0.7, 1.9])
    assert expected.sum() > 0.1


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "duplicate",
        "extraneous",
        "conflict",
        "nan",
        "wrong_type",
        "unknown_connection",
    ],
)
def test_invalid_connection_records_raise_before_native_scoring(peptide, problem):
    record = peptide_record(peptide)
    angles = record.angle_parameters
    (length,) = record.length_parameters
    if problem == "missing":
        bad = attr.evolve(record, angle_parameters=angles[:-1])
    elif problem == "duplicate":
        bad = attr.evolve(record, length_parameters=(length, length))
    elif problem == "extraneous":
        extra = AngleGroup("CA", "C", "O", 2.0, 10.0)
        bad = attr.evolve(record, angle_parameters=(*angles, extra))
    elif problem == "unknown_connection":
        bad = attr.evolve(record, connection1="absent")
    else:
        changes = {
            "conflict": {"K": 7.0},
            "nan": {"x0": np.nan},
            "wrong_type": {"type": 3},
        }
        bad = attr.evolve(
            record, length_parameters=(attr.evolve(length, **changes[problem]),)
        )
    rows = (record, bad) if problem == "conflict" else (bad,)
    with pytest.raises(ValueError):
        _compile_connection_parameters(rows, peptide.packed_block_types, 0)


def test_connection_records_survive_database_serialization(
    peptide, default_database, backend, tmp_path
):
    record = peptide_record(peptide)
    original = CartBondedDatabase.from_cartres_dict({}, (record,))
    path = tmp_path / "cartbonded.yaml"
    extension_data = {
        "connection_params": cattr.unstructure(original.connection_params)
    }
    path.write_text(yaml.safe_dump({"residue_params": {}, **extension_data}))
    restored = CartBondedDatabase.from_file(path)
    assert restored.connection_params == original.connection_params
    assert restored.hash == original.hash
    path.write_text(yaml.safe_dump(cattr.unstructure(restored)))
    assert CartBondedDatabase.from_file(path) == restored
    extension = tmp_path / "connections.yaml"
    extension.write_text(yaml.safe_dump(extension_data))
    path.write_text(yaml.safe_dump({"residue_params": {}}))
    assert CartBondedDatabase.from_file(path, generated=(extension,)) == restored
    assert restored.hash != CartBondedDatabase.from_cartres_dict({}).hash
    database = attr.evolve(
        default_database,
        scoring=attr.evolve(default_database.scoring, cartbonded=restored),
    )
    module = backend.term_renderer("cartbonded", database, peptide)()
    with backend.double_precision():
        coords = backend.array(to_numpy(peptide.coords), np.float64)
        assert_close(
            module(coords)[:2, 0], _reference(backend, peptide, coords, record)
        )


def test_rotamer_connection_pairs_and_gradients(
    peptide, default_database, api, backend, device
):
    record = peptide_record(peptide)
    pose = api.PoseStackBuilder.from_poses([peptide, peptide], device=device)
    pose, rotamers = repack_rotamers(api, pose, default_database)
    database = _with_connections(default_database, (record,))
    scorer = backend.term_renderer("cartbonded", database, pose, rotamers=rotamers)()
    blocks = to_numpy(rotamers.block_ind_for_rot)
    offsets = to_numpy(rotamers.coord_offset_for_rot)
    counts = to_numpy(rotamers.n_rots_for_block)

    def pair_weights(indices, shape):
        first, second = indices[1:3]
        cross = blocks[first] != blocks[second]
        assert cross.sum() == (counts[:, 0] * counts[:, 1]).sum()
        assert np.all(blocks[first[cross]] == 0)
        assert np.all(blocks[second[cross]] == 1)
        # Differentiate only the length and angle channels on cross-block pairs.
        weights = np.zeros(shape, dtype=np.float32)
        n = 2 * int(cross.sum())
        weights[:2, cross] = 0.2 + np.arange(n, dtype=np.float32).reshape(2, -1) / n
        return weights

    with backend.double_precision():
        coords = perturb_coords(backend, rotamers.coords, 0.13)
        scores, indices, grad, weights = backend.rotamer_value_and_grad(
            scorer, coords, pair_weights=pair_weights
        )
        cross = blocks[indices[1]] != blocks[indices[2]]
        atom_ids = [pose.block_type(0, i).atom_to_idx for i in range(2)]

        def reference(x):
            def xyz(name):
                side = int(name.startswith("+"))
                atom = atom_ids[side][name.removeprefix("+")]
                return x[offsets[indices[1 + side, cross]] + atom]

            return _harmonic(backend.xp, xyz, record)

        expected, expected_gradient = backend.scorer_value_and_grad(
            reference, coords, weights=backend.array(weights[:2, cross], np.float64)
        )
    assert_close(scores[:2, cross], expected)
    assert_close(grad, expected_gradient)


@pytest.mark.parametrize("asymmetric", [False, True])
def test_identical_connection_types_require_exchange_symmetry(pbt, asymmetric):
    bt = next(bt for bt in pbt.active_block_types if bt.name == "CYD")
    record = ConnectionCartRes(
        bt.name,
        "dslf",
        bt.name,
        "dslf",
        length_parameters=(LengthGroup("SG", "+SG", 2.03, 201.0),),
        angle_parameters=(
            AngleGroup("CB", "SG", "+SG", 1.9, 81.0),
            AngleGroup("+CB", "+SG", "SG", 1.9, 82.0 if asymmetric else 81.0),
        ),
    )
    if asymmetric:
        with pytest.raises(ValueError, match="exchange-symmetric"):
            _compile_connection_parameters((record,), pbt, 0)
    else:
        keys, spans, paths, values = _compile_connection_parameters(
            (record, reverse_record(record)), pbt, 0
        )
        assert keys.shape == (2, 5)
        assert spans.tolist() == [[0, 3]]
        assert len(paths) == len(values) == 3


def test_connection_records_are_scoped_in_a_mixed_pose_batch(
    peptide, ubq_pdb, default_database, api, backend, device
):
    unmatched = pdb_pose(backend, ubq_pdb, (1, 3))
    record = peptide_record(peptide)
    pose = api.PoseStackBuilder.from_poses([peptide, unmatched, peptide], device=device)
    database = _with_connections(default_database, (record,))
    module = backend.term_renderer("cartbonded", database, pose)()

    def reference(coords):
        first = _reference(backend, peptide, coords[:1], record)
        last = _reference(backend, peptide, coords[2:3], record)
        return backend.xp.stack([first, backend.xp.zeros_like(first), last]).T

    with backend.double_precision():
        coords = perturb_coords(backend, pose.coords, 0.1)
        check_gradients(
            backend,
            coords,
            lambda x: module(x)[:2],
            reference,
            [[0.3, 0.7, 1.2], [1.7, 0.9, 0.4]],
        )


def test_cartesian_minimization_restores_explicit_connection_length(
    peptide, default_database, backend, api, device
):
    record = peptide_record(peptide)
    database = _with_connections(default_database, (record,), retain_legacy=True)
    score = api.ScoreFunction(database, device=device)
    score.set_weight(api.ScoreType.cart_lengths, 1.0)
    score.set_weight(api.ScoreType.cart_angles, 1.0)
    first, second = peptide.block_type(0, 0), peptide.block_type(0, 1)
    start = int(peptide.block_coord_offset[0, 1])
    carbon = first.atom_to_idx["C"]
    nitrogen = start + second.atom_to_idx["N"]
    coords = to_numpy(peptide.coords).copy()
    axis = coords[0, nitrogen] - coords[0, carbon]
    movable = slice(start, start + len(second.atoms))
    coords[0, movable] += axis / np.linalg.norm(axis)
    assert np.linalg.norm(coords[0, nitrogen] - coords[0, carbon]) > 2.0
    mask = np.zeros(peptide.real_atoms.shape, dtype=bool)
    mask[0, movable] = True
    pose = peptide.replace(coords=backend.array(coords))
    module = score.render_whole_pose_scoring_module(pose)
    before = to_numpy(module(pose.coords))
    result = api.run_cart_min(
        pose, score, coord_mask=backend.array(mask), optimizer_kwargs={"max_iter": 200}
    )
    assert np.all(to_numpy(module(result.coords)) < before)
    minimized = to_numpy(result.coords)[0]
    distance = np.linalg.norm(minimized[nitrogen] - minimized[carbon])
    assert abs(distance - record.length_parameters[0].x0) < 0.005
    np.testing.assert_array_equal(minimized[:start], coords[0, :start], strict=True)


def test_public_injection_retains_connection_records_when_residue_rows_change(
    peptide, default_database, backend
):
    record = peptide_record(peptide)
    first = _inject_residue_params(
        default_database, residue_types=[], connection_params=(record,)
    )
    before = backend.term_renderer("cartbonded", first, peptide, block_pairs=True)()
    old_ala = first.scoring.cartbonded.residue_params["ALA"]
    changed_ala = attr.evolve(
        old_ala,
        length_parameters=tuple(
            attr.evolve(row, K=row.K + 1) for row in old_ala.length_parameters
        ),
    )
    second = _inject_residue_params(
        first, residue_types=[], cartbonded_params={"ALA": changed_ala}
    )
    assert second.scoring.cartbonded.connection_params == (record,)
    assert second.scoring.cartbonded.hash != first.scoring.cartbonded.hash
    after = backend.term_renderer("cartbonded", second, peptide, block_pairs=True)()
    with backend.double_precision():
        coords = backend.array(to_numpy(peptide.coords), np.float64)
        expected = _reference(backend, peptide, coords, record)
        for module in (before, after):
            assert_close(module(coords)[:2, 0, 0, 1], expected)


def test_packing_uses_explicit_connection_parameters(
    peptide, backend, default_database
):
    from tests.scientific.pack import pack_and_check_score
    from tmol_core.pack.task import PackerTask
    from tmol_core.runtime import get_runtime

    database = _with_connections(
        default_database, (peptide_record(peptide),), retain_legacy=True
    )
    task = PackerTask(peptide)
    task.restrict_to_repacking()
    task.set_chi_sample_budget(128, 64)
    task.add_conformer_sampler(
        get_runtime().dunbrack_sampler(default_database, device=peptide.device)
    )
    score = backend.api().beta2016_score_function(
        device=peptide.device, param_db=database
    )
    pack_and_check_score(backend, peptide, score, task)
