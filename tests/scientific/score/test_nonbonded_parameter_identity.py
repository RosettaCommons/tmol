"""Reusing chemical annotations must preserve each rendered nonbonded scorer."""

import copy

import attr
import numpy as np
import pytest

from tests.data import DATA
from tests.scientific.score import pdb_pose
from tmol_core.pack.rotamer_set import ConformerContext
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import get_runtime, to_numpy
from tmol_core.scoring.channels import TERM_CHANNELS, TERM_CLASSES

_ANNOTATIONS = (
    "atom_types",
    "heavy_atom_inds",
    "atom_unique",
    "atom_wildcard",
    "atom_cross",
    "ljlk_",
    "lk_ball_",
    "hbbt_",
    "_atom_type_",
    "_hbond_",
    "_ljlk_",
    "_lk_ball_",
)


def _fresh_inputs(pose, rotamers):
    old = pose.packed_block_types
    blocks = [copy.copy(bt) for bt in old.active_block_types]
    for bt in blocks:
        for name in tuple(vars(bt)):
            if name.startswith(_ANNOTATIONS):
                delattr(bt, name)
    pbt = type(old).from_restype_list(
        old.chem_db, old.restype_set, blocks, device=pose.device
    )
    clean = pose.replace(packed_block_types=pbt)
    if rotamers is not None:
        # Only the palette identity changed. Keep coordinates and all indices.
        rotamers = attr.evolve(rotamers, context=ConformerContext(clean))
    return clean, rotamers


def _database_change(database, kind):
    scoring = database.scoring
    hb = scoring.hbond
    if kind == "type_order":
        chem = database.chemical
        return attr.evolve(
            database,
            chemical=attr.evolve(chem, atom_types=tuple(reversed(chem.atom_types))),
        )
    if kind == "hbond_family_order":
        hb = attr.evolve(
            hb,
            donor_type_params=tuple(reversed(hb.donor_type_params)),
            acceptor_type_params=tuple(reversed(hb.acceptor_type_params)),
            pair_parameters=tuple(reversed(hb.pair_parameters)),
        )
        scoring = attr.evolve(scoring, hbond=hb)
    elif kind == "ownership":
        scoring = attr.evolve(
            scoring, genbonded=attr.evolve(scoring.genbonded, rosetta_typed=frozenset())
        )
    elif kind == "donors":
        hb = attr.evolve(
            hb,
            donor_atom_types=(),
            donor_type_mapper=hb.donor_type_mapper.iloc[:0].copy(),
        )
        scoring = attr.evolve(scoring, hbond=hb)
    elif kind == "solvation":
        params = tuple(
            attr.evolve(row, lk_dgfree=1.5 * row.lk_dgfree)
            for row in scoring.ljlk.atom_type_parameters
        )
        scoring = attr.evolve(
            scoring, ljlk=attr.evolve(scoring.ljlk, atom_type_parameters=params)
        )
    else:
        raise AssertionError(kind)
    return attr.evolve(database, scoring=scoring)


def _changes(*, rotamers=False):
    for term, changes in (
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
        assert value.dtype == reference.dtype
        assert value.shape == reference.shape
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
    *,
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

    expected = []
    for state in (0, 1):
        render = setup(state, _fresh_inputs(pose, rotamers))
        expected.append(evaluate(render()))
    assert np.abs(expected[0][0]).sum() > 0.01
    if change in ("type_order", "hbond_family_order"):
        _assert_matches(*expected)
    elif change == "donors" and term == "hbond" and rotamers is None:
        for value in expected[1]:
            assert np.count_nonzero(value) == 0
    else:
        assert not np.allclose(expected[0][0], expected[1][0], rtol=1e-5, atol=1e-8)

    # Re-render after switching databases, then use both old modules.
    first, second = (1, 0) if changed_first else (0, 1)
    shared = _fresh_inputs(pose, rotamers)
    render = setup(first, shared)
    original = render()
    other = setup(second, shared)()
    again = render()
    for module, state in ((original, first), (other, second), (again, first)):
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
            weights = backend.array(
                np.broadcast_to(matrix, (len(TERM_CHANNELS[term]), 1, n, n)).copy(),
                np.float64,
            )

        def evaluate(module):
            return backend.scorer_value_and_grad(module, coords, weights=weights)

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
    pose = api.PoseStackBuilder.from_poses(
        [pdb_pose(backend, DATA / "pdb/1ubq.pdb", (0, n)) for n in (4, 8)],
        device=device,
    )
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.set_chi_sample_budget(128, 64)
    task.add_conformer_sampler(
        get_runtime().dunbrack_sampler(default_database, device=device)
    )
    pose, rotamers = api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), default_database.chemical
    )
    with backend.double_precision():
        coords = backend.array(to_numpy(rotamers.coords), np.float64)

        def evaluate(module):
            return backend.rotamer_value_and_grad(module, coords)

        _check_reuse(
            backend, pose, term, change, changed_first, evaluate, rotamers=rotamers
        )
