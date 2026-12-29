"""Reusing chemical annotations must preserve each rendered scorer."""

from attr import evolve
import numpy as np
import pytest

from tests.data import DATA
from tmol_core.pack.rotamer_set import ConformerContext
from tmol_core.runtime import to_numpy
from tmol_core.scoring.channels import TERM_CHANNELS, TERM_CLASSES
from . import fresh_pose, pdb_pose, repack_rotamers, switched_modules

_ANNOTATIONS = tuple(
    "atom_types heavy_atom_inds atom_unique atom_wildcard atom_cross "
    "backbone_torsion_ ref_weight ljlk_ lk_ball_ hbbt_ _atom_type_ _hbond_ "
    "_backbone_torsion_ _ref_ _ljlk_ _lk_ball_".split()
)


def _rev(seq):
    return tuple(reversed(seq))


def _fresh_inputs(pose, rotamers):
    clean = fresh_pose(pose, _ANNOTATIONS)
    if rotamers is not None:
        # Only the palette identity changed. Keep coordinates and all indices.
        rotamers = evolve(rotamers, context=ConformerContext(clean))
    return clean, rotamers


def _database_change(database, kind):
    sc, hb = database.scoring, database.scoring.hbond
    if kind == "type_order":
        ch = database.chemical
        return evolve(database, chemical=evolve(ch, atom_types=_rev(ch.atom_types)))
    if kind == "table_order":
        rama = evolve(sc.rama, rama_tables=sc.rama.rama_tables[::-1])
        patch = dict(rama=evolve(rama, uniq_id=rama.content_id()))
    elif kind == "ref_weights":
        weights = {k: v + 1.0 for k, v in sc.ref.weights.items()}
        patch = dict(ref=evolve(sc.ref, weights=weights))
    elif kind == "hbond_family_order":
        fields = ("donor_type_params", "acceptor_type_params", "pair_parameters")
        patch = dict(hbond=evolve(hb, **{k: _rev(getattr(hb, k)) for k in fields}))
    elif kind == "ownership":
        patch = dict(genbonded=evolve(sc.genbonded, rosetta_typed=frozenset()))
    elif kind == "donors":
        empty = hb.donor_type_mapper.iloc[:0].copy()
        patch = dict(hbond=evolve(hb, donor_atom_types=(), donor_type_mapper=empty))
    elif kind == "solvation":
        params = tuple(
            evolve(r, lk_dgfree=1.5 * r.lk_dgfree) for r in sc.ljlk.atom_type_parameters
        )
        patch = dict(ljlk=evolve(sc.ljlk, atom_type_parameters=params))
    else:
        raise AssertionError(kind)
    return evolve(database, scoring=evolve(sc, **patch))


def _changes(*, rotamers=False):
    for term, changes in (
        ("backbone_torsion", ("table_order",)),
        ("ref", ("ref_weights",)),
        ("ljlk", ("type_order", "ownership")),
        ("lk_ball", ("type_order", "donors", "solvation")),
        ("hbond", ("donors", "hbond_family_order")),
    ):
        for change in changes:
            if rotamers and (term, change) == ("lk_ball", "type_order"):
                continue
            yield pytest.param(term, change, id=f"{TERM_CLASSES[term]}-{change}")


def _assert_matches(actual, expected):
    for value, reference in zip(actual, expected, strict=True):
        assert value.dtype == reference.dtype and value.shape == reference.shape
        if value.dtype.kind in "iu":
            np.testing.assert_array_equal(value, reference)
        else:
            np.testing.assert_allclose(
                value, reference, rtol=2e-6, atol=2e-6, equal_nan=False
            )


def _check_reuse(
    backend,
    pose,
    term,
    change,
    changed_first,
    evaluate,
    block_pairs=False,
    rotamers=None,
):
    database = backend.api().ParameterDatabase.get_default()
    databases = database, _database_change(database, change)

    def setup(state, inputs):
        target, conformers = inputs
        return backend.term_renderer(
            term, databases[state], target, block_pairs=block_pairs, rotamers=conformers
        )

    expected = [evaluate(setup(s, _fresh_inputs(pose, rotamers))()) for s in (0, 1)]
    assert np.abs(expected[0][0]).sum() > 0.01
    if change in ("type_order", "table_order", "hbond_family_order"):
        _assert_matches(*expected)
    elif change == "donors" and term == "hbond" and rotamers is None:
        assert all(np.count_nonzero(v) == 0 for v in expected[1])
    else:
        assert not np.allclose(expected[0][0], expected[1][0], rtol=1e-5, atol=1e-8)

    shared = _fresh_inputs(pose, rotamers)
    for module, state in switched_modules(lambda i: setup(i, shared), changed_first):
        _assert_matches(evaluate(module), expected[state])


@pytest.mark.parametrize("term,change", list(_changes()))
@pytest.mark.parametrize("changed_first", [False, True])
@pytest.mark.parametrize("block_pairs", [False, True])
def test_reused_pose_retains_each_database_energy_and_gradient(
    backend, term, change, changed_first, block_pairs
):
    pose = pdb_pose(backend, DATA / "pdb/1ubq.pdb", (0, 16))
    with backend.double_precision():
        coords = backend.array(to_numpy(pose.coords), np.float64)
        sequence = backend.array(np.arange(np.prod(coords.shape)), np.float32)
        coords = coords + 0.025 * backend.xp.sin(sequence).reshape(coords.shape)
        weights = None
        if block_pairs:
            n = pose.max_n_blocks
            matrix = 0.3 + np.arange(n * n, dtype=np.float32).reshape(n, n) / 100
            shape = (len(TERM_CHANNELS[term]), 1, n, n)
            weights = backend.array(np.broadcast_to(matrix, shape).copy(), np.float64)

        def evaluate(module):
            return backend.scorer_value_and_grad(
                module, coords, weights=weights, allow_constant=term == "ref"
            )

        _check_reuse(
            backend,
            pose,
            term,
            change,
            changed_first,
            evaluate,
            block_pairs=block_pairs,
        )


@pytest.mark.parametrize("term,change", list(_changes(rotamers=True)))
@pytest.mark.parametrize("changed_first", [False, True])
def test_reused_rotamer_pose_retains_each_database(
    api, backend, default_database, device, term, change, changed_first
):
    poses = [pdb_pose(backend, DATA / "pdb/1ubq.pdb", (0, n)) for n in (4, 8)]
    pose = api.PoseStackBuilder.from_poses(poses, device=device)
    pose, rotamers = repack_rotamers(api, pose, default_database)
    with backend.double_precision():
        coords = backend.array(to_numpy(rotamers.coords), np.float64)

        def evaluate(module):
            values, indices, grad, _ = backend.rotamer_value_and_grad(
                module, coords, allow_constant=term == "ref"
            )
            return values, indices, grad

        _check_reuse(
            backend, pose, term, change, changed_first, evaluate, rotamers=rotamers
        )
