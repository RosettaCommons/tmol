"""Metal coordination energies, block pairs and gradients against an independent oracle."""

from collections import Counter

import attr
import numpy as np
import pytest

from tests.scientific.io.metal_fixtures import EXPECTED, FIXTURE_DIR, residue_key
from tmol_core.chemical import _is_metal_cluster
from tmol_core.database.metal_coordination import MetalWellDepth
from tmol_core.runtime import get_runtime, to_numpy

from . import metal_oracle
from .masks import block_mask
from .metal_oracle import global_index


@pytest.fixture(autouse=True)
def double_precision(backend):
    with backend.double_precision():
        yield


def _metal_score(api, pose, database):
    score = api.ScoreFunction(database, device=pose.device)
    score.set_weight(api.ScoreType.metal_coordination, 1.0)
    return score


def _assert_close(actual, expected):
    np.testing.assert_allclose(
        actual, expected, rtol=1e-7, atol=1e-7, strict=True, equal_nan=False
    )


def _residuals(param_db, pose_stack, coords):
    site_rows, site_params, fan_rows, fan_params = metal_oracle.restraints(
        param_db, pose_stack
    )
    served = Counter((pose, block, atom) for pose, _, _, _, block, atom in site_rows)
    for pose, block, a, b in fan_rows:
        for atom in (a, b):
            if served[(pose, block, atom)]:
                served[(pose, block, atom)] += 1
    contested = {k for k, n in served.items() if n > 1}
    offsets = to_numpy(pose_stack.block_coord_offset)
    blocks = to_numpy(pose_stack.block_type_ind)
    types = pose_stack.packed_block_types.active_block_types
    rows = []

    def at(p, b, a):
        return coords[p, offsets[p, b] + a]

    def record(kind, a, b, energy, shared, ideal=None):
        def lbl(p, bl, at_i):
            bt = types[blocks[p, bl]]
            return f"{bt.name}:{bt.atoms[at_i].name}"

        detail = f"{kind} {lbl(*a)}-{lbl(*b)} d={np.linalg.norm(at(*a) - at(*b)):.2f}"
        if ideal is not None:
            detail += f" ideal={ideal:.2f}"
        rows.append((float(energy), detail, shared))

    for (p, mb, ma, va, db, da), params in zip(site_rows, site_params):
        metal, donor = (p, mb, ma), (p, db, da)
        e = metal_oracle.site_energies(
            np,
            at(*metal),
            at(*donor),
            at(p, mb, max(va, 0)),
            np.asarray(va >= 0),
            np.asarray(params),
        )
        record("site", metal, donor, e, donor in contested, params[0])
    for (p, block, i, j), params in zip(fan_rows, fan_params):
        a, b = (p, block, i), (p, block, j)
        e = metal_oracle.fan_energies(at(*a), at(*b), np.asarray(params))
        record("fan", a, b, e, a in contested or b in contested, params[0])
    for (p, b1, m1, b2, m2), params in zip(*metal_oracle.bridges(param_db, pose_stack)):
        a, b = (p, b1, m1), (p, b2, m2)
        e = metal_oracle.bridge_energies(np, at(*a), at(*b), np.asarray(params))
        record("bridge", a, b, e, True)

    settled = sum(e for e, _, shared in rows if not shared)
    irreducible = sum(e for e, _, shared in rows if shared)
    worst = ", ".join(f"{t} -> {e:.3f}" for e, t, _ in sorted(rows, reverse=True)[:5])
    return (
        settled,
        irreducible,
        f"settled {settled:.3f}, irreducible {irreducible:.3f}, worst {worst}",
    )


def _idealized(param_db, pose_stack):
    coords = to_numpy(pose_stack.coords).astype(np.float64)
    pbt = pose_stack.packed_block_types
    indices = to_numpy(pose_stack.block_type_ind)
    offsets = to_numpy(pose_stack.block_coord_offset)
    for pose, block in np.argwhere(indices >= 0):
        bt = pbt.active_block_types[indices[pose, block]]
        if not _is_metal_cluster(bt):
            continue
        start = offsets[pose, block]
        ideal = np.array(
            [bt.ideal_coords[bt.icoors_index[a.name]] for a in bt.atoms],
            dtype=coords.dtype,
        )
        real = [j for j in range(bt.n_atoms) if not bt.atoms[j].name.startswith("V")]
        a, b = ideal[real], coords[pose, start + np.array(real)]
        ca, cb = a.mean(0), b.mean(0)
        u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
        coords[pose, start : start + bt.n_atoms] = (ideal - ca) @ (u @ vt) + cb
    site_rows, site_params, _, _ = metal_oracle.restraints(param_db, pose_stack)
    for (pose, mblock, matom, vatom, dblock, datom), params in zip(
        site_rows, site_params
    ):
        metal = coords[pose, offsets[pose, mblock] + matom]
        donor = offsets[pose, dblock] + datom
        ray = (
            coords[pose, offsets[pose, mblock] + vatom] - metal
            if vatom >= 0
            else coords[pose, donor] - metal
        )
        coords[pose, donor] = metal + params[0] * ray / np.linalg.norm(ray)
    return coords, site_rows


def test_oracle_gradcheck(backend):
    xp = backend.xp
    has_virt = backend.array([True, True, False, True, False])
    site_params = backend.array([[2.1, -1.0, 0.1, 0.25]] * 5)
    fan_params = backend.array([[2.1, 0.05]] * 5)

    def site(metal, donor, virt):
        return metal_oracle.site_energies(xp, metal, donor, virt, has_virt, site_params)

    def fan(a, b):
        return metal_oracle.fan_energies(a, b, fan_params)

    if backend.framework == "torch":
        gen = xp.Generator().manual_seed(0)
        coords = tuple(
            xp.randn(5, 3, generator=gen, dtype=xp.float64, device="cpu")
            .to(backend.device)
            .requires_grad_()
            for _ in range(3)
        )
        xp.autograd.gradcheck(site, coords)
        xp.autograd.gradcheck(fan, coords[:2])
    else:
        coords = np.random.default_rng(0).normal(size=(3, 5, 3))
        for i in range(5):
            backend.gradcheck(lambda x: site(*x)[i], coords)
            backend.gradcheck(lambda x: fan(*x)[i], coords[:2])


@pytest.mark.parametrize("stem", EXPECTED)
def test_site_pairing_matches_detection(metal_fixture, stem, default_database):
    pose_stack, _ = metal_fixture(stem)
    site_rows, _, _, _ = metal_oracle.restraints(default_database, pose_stack)
    pbt = pose_stack.packed_block_types
    found = {}
    for pose, mblock, _, _, dblock, datom in site_rows:
        bt = pbt.active_block_types[int(pose_stack.block_type_ind[pose, dblock])]
        found.setdefault(residue_key(pose_stack, pose, mblock), set()).add(
            (*residue_key(pose_stack, pose, dblock), bt.atoms[datom].name)
        )
    for metal in EXPECTED[stem]["metals"]:
        expected = {
            (d["chain"], d["res"], d["atom"])
            for d in EXPECTED[stem]["donors"][
                f"{metal['chain']}/{metal['comp']}/{metal['res']}"
            ]
        }
        assert found.get((metal["chain"], metal["res"]), set()) == expected


@pytest.mark.parametrize("stem", EXPECTED)
def test_kernel_matches_oracle(api, backend, metal_fixture, stem, default_database):
    pose_stack, _ = metal_fixture(stem)
    score = _metal_score(api, pose_stack, default_database)
    coords, site_rows = _idealized(default_database, pose_stack)
    perturbed = backend.array(
        coords + np.random.default_rng(0).normal(scale=0.1, size=coords.shape)
    )

    def evaluate(fn):
        return backend.scorer_value_and_grad(
            fn, perturbed, allow_constant=not site_rows
        )

    expected, expected_grad = evaluate(
        lambda x: metal_oracle.block_pair_energies(
            backend.xp, default_database, pose_stack, x
        )
    )
    whole, grad = evaluate(score.render_whole_pose_scoring_module(pose_stack))
    _assert_close(whole, expected.sum(axis=(1, 2)))
    _assert_close(grad, expected_grad)
    pairs, grad = evaluate(score.render_block_pair_scoring_module(pose_stack))
    _assert_close(pairs, expected)
    _assert_close(grad, expected_grad)


@pytest.mark.parametrize("stem", EXPECTED)
def test_ideal_sites_score_zero(api, backend, metal_fixture, stem, default_database):
    pose_stack, _ = metal_fixture(stem)
    whole_mod = _metal_score(
        api, pose_stack, default_database
    ).render_whole_pose_scoring_module(pose_stack)
    coords, _ = _idealized(default_database, pose_stack)
    settled, irreducible, detail = _residuals(default_database, pose_stack, coords)
    assert settled < 1e-6, f"{stem}: {detail}"
    energy = float(whole_mod(backend.array(coords)).sum())
    assert energy == pytest.approx(
        settled + irreducible, rel=1e-5, abs=1e-6
    ), f"{stem}: {detail}"


def test_a_donor_behind_its_zinc_site_is_penalized(
    api, backend, metal_fixture, default_database
):
    pose_stack, _ = metal_fixture("zn_tetrahedral_3ks3")
    ideal, rows = _idealized(default_database, pose_stack)
    pose, mb, ma, _, db, da = rows[0]
    metal = ideal[pose, global_index(pose_stack, pose, mb, ma)]
    donor = global_index(pose_stack, pose, db, da)
    delta = ideal[pose, donor] - metal

    score = _metal_score(
        api, pose_stack, default_database
    ).render_whole_pose_scoring_module(pose_stack)
    before = float(score(backend.array(ideal)).sum())
    behind = ideal.copy()
    behind[pose, donor] = metal - delta
    behind_arr = backend.array(behind)
    after, grad = backend.scorer_value_and_grad(score, behind_arr)
    _, parameters, _, _ = metal_oracle.restraints(default_database, pose_stack)
    assert after.sum() - before == pytest.approx(
        (delta @ delta) / parameters[0][3] ** 2, rel=1e-5
    )
    expected, expected_grad = backend.scorer_value_and_grad(
        lambda x: metal_oracle.block_pair_energies(
            backend.xp, default_database, pose_stack, x
        ),
        behind_arr,
    )
    _assert_close(after.sum(), expected.sum())
    _assert_close(grad, expected_grad)


def test_known_distortions(api, backend, metal_fixture, default_database):
    pose_stack, _ = metal_fixture("zn_tetrahedral_3ks3")
    no_wells_db = attr.evolve(
        default_database,
        scoring=attr.evolve(
            default_database.scoring,
            metal_coordination=attr.evolve(
                default_database.scoring.metal_coordination, well_depths=()
            ),
        ),
    )
    nw_score = _metal_score(
        api, pose_stack, no_wells_db
    ).render_whole_pose_scoring_module(pose_stack)
    ideal, rows = _idealized(default_database, pose_stack)
    pose, mb, ma, _, db, da = rows[0]
    metal = ideal[pose, global_index(pose_stack, pose, mb, ma)]
    donor = global_index(pose_stack, pose, db, da)
    delta = ideal[pose, donor] - metal
    sd_radial, sd_lateral = default_database.scoring.metal_coordination.widths("Zn2p")
    baseline = float(nw_score(backend.array(ideal)).sum())
    u = delta / np.linalg.norm(delta)
    perp = np.cross(u, [1.0, 0.0, 0.0])
    perp /= np.linalg.norm(perp)
    radial = ideal.copy()
    radial[pose, donor] += 0.05 * u
    assert float(nw_score(backend.array(radial)).sum()) - baseline == pytest.approx(
        (0.05 / sd_radial) ** 2, rel=1e-5
    )
    lateral = ideal.copy()
    lateral[pose, donor] += 0.1 * perp
    d0 = float(np.linalg.norm(delta))
    stretch = (d0**2 + 0.01) ** 0.5 - d0
    assert float(nw_score(backend.array(lateral)).sum()) - baseline == pytest.approx(
        (0.1 / sd_lateral) ** 2 + (stretch / sd_radial) ** 2, rel=1e-5
    )


def test_well_depth_counts_once_per_site(api, backend, metal_fixture, default_database):
    pose_stack, _ = metal_fixture("zn_tetrahedral_3ks3")
    well_db = attr.evolve(
        default_database,
        scoring=attr.evolve(
            default_database.scoring,
            metal_coordination=attr.evolve(
                default_database.scoring.metal_coordination,
                well_depths=(MetalWellDepth(atom_type="Zn2p", donor="N", depth=-5.0),),
            ),
        ),
    )
    _, site_params, _, _ = metal_oracle.restraints(well_db, pose_stack)
    n_nitrogen = sum(params[1] != 0 for params in site_params)
    assert n_nitrogen > 0
    w_score = _metal_score(api, pose_stack, well_db).render_whole_pose_scoring_module(
        pose_stack
    )
    w_coords, _ = _idealized(well_db, pose_stack)
    assert float(w_score(backend.array(w_coords)).sum()) == pytest.approx(
        -5.0 * n_nitrogen, abs=1e-5
    )


def test_built_fan_is_at_rest(metal_fixture, default_database):
    sod_pose, _ = metal_fixture("cu_zn_sod_3f7l")
    _, _, fan_rows, fan_params = metal_oracle.restraints(default_database, sod_pose)
    assert len(fan_rows) > 0
    sod_xyz = to_numpy(sod_pose.coords, np.float64)
    for (p, block, a, b), (l0, _) in zip(fan_rows, fan_params):
        assert np.linalg.norm(
            sod_xyz[p, global_index(sod_pose, p, block, a)]
            - sod_xyz[p, global_index(sod_pose, p, block, b)]
        ) == pytest.approx(l0, abs=1e-4)


def test_block_pair_sums_to_whole_pose(
    api, backend, metal_fixture, default_database, monkeypatch
):
    pose_stack, _ = metal_fixture("mg_one_donor_4e3y")
    score = _metal_score(api, pose_stack, default_database)
    coords, site_rows = _idealized(default_database, pose_stack)
    p, mblock, matom = site_rows[0][:3]
    coords[p, global_index(pose_stack, p, mblock, matom)] += 0.3
    coords = backend.array(coords)
    whole = score.render_whole_pose_scoring_module(pose_stack)(coords)
    pairs = score.render_block_pair_scoring_module(pose_stack)(coords)
    _assert_close(to_numpy(pairs).sum(axis=(1, 2)), to_numpy(whole))
    assert np.count_nonzero(to_numpy(whole))

    frozen = score.render_block_pair_scoring_module(
        pose_stack, movable_blocks=block_mask(pose_stack, [])
    )
    values, grad = backend.scorer_value_and_grad(frozen, coords)
    np.testing.assert_array_equal(values, 0)
    np.testing.assert_array_equal(grad, 0)

    disabled = _metal_score(api, pose_stack, default_database)
    (term,) = disabled.all_terms()
    monkeypatch.setattr(term, "applies", lambda types, indices: False)
    for render, expected in (
        (disabled.render_whole_pose_scoring_module, whole),
        (disabled.render_block_pair_scoring_module, pairs),
    ):
        scorer = render(pose_stack)
        result = scorer(coords, sum_terms=False)
        _, grad = backend.scorer_value_and_grad(scorer, coords)
        np.testing.assert_array_equal(grad, 0)
        np.testing.assert_array_equal(
            to_numpy(result), np.zeros_like(to_numpy(expected))[None], strict=True
        )


def test_beta2016_includes_metal_coordination(api, device):
    assert (
        float(
            api.beta2016_score_function(device=device).get_weight(
                api.ScoreType.metal_coordination
            )
        )
        == 1.0
    )


def test_pose_without_metals_is_zero(api, ubiquitin, backend, default_database):
    pose = ubiquitin()
    assert api.redetect_metal_coordination(pose) is pose
    if backend.framework == "torch":
        from tests.scientific.execution import setup_torch_term

        t = setup_torch_term("MetalCoordinationEnergyTerm", default_database, pose)
        assert t.pose_score_term_is_invariant_zero(pose)
        zero_scorer = t.render_whole_pose_scoring_module(pose)
    else:
        assert backend.prepare_term("metal", default_database)(pose) == ()
        zero_scorer = backend.term_renderer("metal", default_database, pose)()
    assert not np.count_nonzero(to_numpy(zero_scorer(pose.coords)))


def test_rotamer_scores_match_oracle(api, backend, default_database, device):
    """Check all metal and donor rotamer pairs and each metal's fan."""
    from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask

    pose_stack, context = api.pose_stack_from_atom_array(
        api.atom_array_from_file(FIXTURE_DIR / "zn_tetrahedral_3ks3.cif.zst"),
        device=device,
        prepare_ligands=True,
        optimize_hydrogens=False,
        return_context=True,
    )
    task = PackerTask(pose_stack, PackerPalette())
    task.restrict_to_repacking()
    sampler_db = (
        context.parameter_database if backend.framework == "jax" else default_database
    )
    task.add_conformer_sampler(
        get_runtime().dunbrack_sampler(sampler_db, device=device)
    )
    pose_stack, rotamer_set = api.pack.build_rotamers(
        pose_stack,
        SetPackerTask.from_packer_task(task),
        pose_stack.packed_block_types.chem_db,
    )
    values, indices = backend.single_channel_rotamer_scores(
        "metal", default_database, pose_stack, rotamer_set
    )
    got = {}
    for key, value in zip(map(tuple, indices.T), values, strict=True):
        got[key] = got.get(key, 0.0) + float(value)

    site_rows, site_params, fan_rows, fan_params = metal_oracle.restraints(
        default_database, pose_stack
    )
    coords = to_numpy(rotamer_set.coords, np.float64)
    offset = to_numpy(rotamer_set.coord_offset_for_rot)
    rot_offset = to_numpy(rotamer_set.rot_offset_for_block)
    n_rots = to_numpy(rotamer_set.n_rots_for_block)
    bt_for_rot = to_numpy(rotamer_set.block_type_ind_for_rot)
    block_types = to_numpy(pose_stack.block_type_ind64)

    def rots(pose, block):
        start = int(rot_offset[pose, block])
        return range(start, start + int(n_rots[pose, block]))

    expected = {}
    donor_rot_counts = []
    for (pose, mblock, matom, vatom, dblock, datom), params in zip(
        site_rows, site_params
    ):
        donor_rots = rots(pose, dblock)
        donor_rot_counts.append(len(donor_rots))
        for rm in rots(pose, mblock):
            for rd in donor_rots:
                assert bt_for_rot[rd] == block_types[pose, dblock]
                e = metal_oracle.site_energies(
                    np,
                    coords[offset[rm] + matom],
                    coords[offset[rd] + datom],
                    coords[offset[rm] + max(vatom, 0)],
                    np.asarray(vatom >= 0),
                    np.asarray(params, dtype=np.float64),
                )
                key = (pose, min(rm, rd), max(rm, rd))
                expected[key] = expected.get(key, 0.0) + float(e)
    for (pose, block, a, b), params in zip(fan_rows, fan_params):
        for rm in rots(pose, block):
            e = metal_oracle.fan_energies(
                coords[offset[rm] + a],
                coords[offset[rm] + b],
                np.asarray(params, dtype=np.float64),
            )
            key = (pose, rm, rm)
            expected[key] = expected.get(key, 0.0) + float(e)

    assert max(donor_rot_counts) > 1, "no metal donor was given rotamers"
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        assert got[key] == pytest.approx(value, rel=1e-4, abs=1e-3), key
