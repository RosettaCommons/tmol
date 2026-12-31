"""Regression tests for RT1-01 mainchain constraints and RT2 BUG-09 solver safety."""

import io
from pathlib import Path

import numpy as np
import pytest
import zstandard

from tests.data import data_path
from tmol_core.io import atom_array_from_file
from tmol_core.relax import CartesianRelaxMinimizer
from tmol_core.runtime import to_numpy


def _load_pose_and_sfxn(api, device, path: Path, *, prepare_ligands: bool = True):
    if path.suffix == ".zst":
        raw = zstandard.ZstdDecompressor().decompress(path.read_bytes()).decode("utf-8")
        ps, ctx = api.pose_stack_from_file(
            io.StringIO(raw),
            file_format="cif",
            device=device,
            prepare_ligands=prepare_ligands,
            return_context=True,
        )
    else:
        ps, ctx = api.pose_stack_from_file(
            str(path),
            device=device,
            prepare_ligands=prepare_ligands,
            return_context=True,
        )
    sfxn = api.beta2016_score_function(param_db=ctx.parameter_database, device=device)
    return ps, ctx, sfxn


def _expected_polymer_mainchain_atoms(pose_stack):
    pbt = pose_stack.packed_block_types
    bti = to_numpy(pose_stack.block_type_ind, dtype=np.int64)
    expected = []
    non_polymer_blocks = set()
    for p in range(bti.shape[0]):
        for b in range(bti.shape[1]):
            idx = int(bti[p, b])
            if idx < 0:
                continue
            bt = pbt.active_block_types[idx]
            names = getattr(bt.properties.polymer, "mainchain_atoms", None) or ()
            if not names:
                non_polymer_blocks.add((p, b))
            for name in names:
                expected.append((p, b, bt.atom_to_idx[name]))
    return expected, non_polymer_blocks


def _apply_mainchain_constraints(backend, pose_stack):
    if backend.framework == "torch":
        from tmol.score import create_mainchain_coordinate_constraints

        constrained = create_mainchain_coordinate_constraints(pose_stack)
        return constrained, constrained.constraint_set, 1
    from tmol_jax.score.constraint import create_mainchain_coordinate_constraints

    cs = create_mainchain_coordinate_constraints(pose_stack, atom_names=None)
    return pose_stack.replace(constraint_set=cs), cs, 0


@pytest.mark.parametrize(
    "fixture_rel",
    [
        ("metal_fixtures", "heme_myoglobin_5yce.cif.zst"),
        ("cif", "184l__1__1.A__1.E.cif"),
    ],
    ids=["5yce_heme", "184l_ligand"],
)
def test_mainchain_coordinate_constraints_with_non_polymer_blocks(
    api, backend, device, fixture_rel
):
    """RT1-01: mainchain coordinate constraints skip non-polymer blocks safely."""
    ps, _, sfxn = _load_pose_and_sfxn(api, device, data_path(*fixture_rel))
    expected_atoms, non_polymer_blocks = _expected_polymer_mainchain_atoms(ps)
    assert len(expected_atoms) > 0
    assert len(non_polymer_blocks) > 0

    ps_c, cs, target_start = _apply_mainchain_constraints(backend, ps)
    assert cs is not None
    assert cs.n_constraints == len(expected_atoms)

    actual_atoms = [tuple(row) for row in to_numpy(cs.constraint_atoms[:, 0]).tolist()]
    assert actual_atoms == expected_atoms
    for p, b, _ in actual_atoms:
        assert (p, b) not in non_polymer_blocks

    # Target xyz matches initial pose coordinates and evaluates to zero energy.
    offsets = to_numpy(ps.block_coord_offset, dtype=np.int64)
    coords_np = to_numpy(ps.coords)
    expected_xyz = np.asarray(
        [coords_np[p, offsets[p, b] + a] for p, b, a in expected_atoms],
        dtype=np.float32,
    )
    np.testing.assert_allclose(
        to_numpy(cs.constraint_params[:, target_start : target_start + 3]),
        expected_xyz,
        rtol=1e-6,
        atol=1e-6,
    )

    cst_sfxn = api.ScoreFunction(param_db=sfxn.param_db, device=device)
    cst_sfxn.set_weight(api.ScoreType.constraint, 1.0)
    scorer = cst_sfxn.render_whole_pose_scoring_module(ps_c)
    np.testing.assert_allclose(to_numpy(scorer(ps_c.coords)), [0.0], atol=1e-6)

    # Perturbing a non-polymer block incurs zero constraint penalty; perturbing a
    # polymer mainchain atom incurs a positive constraint penalty.
    np_p, np_b = next(iter(non_polymer_blocks))
    perturbed_np = coords_np.copy()
    perturbed_np[np_p, offsets[np_p, np_b]] += 2.0
    np.testing.assert_allclose(
        to_numpy(scorer(backend.array(perturbed_np))), [0.0], atol=1e-6
    )

    mc_p, mc_b, mc_a = expected_atoms[0]
    perturbed_mc = coords_np.copy()
    perturbed_mc[mc_p, offsets[mc_p, mc_b] + mc_a] += 2.0
    assert float(to_numpy(scorer(backend.array(perturbed_mc)))[0]) > 0.0

    # End-to-end constrained fast_relax succeeds cleanly on the heme complex.
    if fixture_rel[1].startswith("heme_myoglobin_5yce"):
        sfxn_c = sfxn.clone()
        sfxn_c.set_weight(api.ScoreType.constraint, 1.0)
        relaxed = api.fast_relax(
            ps_c,
            sfxn_c,
            minimizer=CartesianRelaxMinimizer(max_iter=2, cuda_graph=False),
            schedule=[dict(fa_rep_pack_frac=0.5, fa_rep_min_frac=1.0, min_rtol=1e-2)],
            num_repeats=1,
            seed=42,
        )
        assert np.isfinite(to_numpy(relaxed.coords)[to_numpy(relaxed.real_atoms)]).all()


def test_mainchain_coordinate_constraints_ligand_only_pose(api, backend, device):
    """RT1-01: a pose with zero polymer blocks returns zero constraints cleanly."""
    arr = atom_array_from_file(str(data_path("cif", "184l__1__1.A__1.E.cif")))
    lig = arr[arr.res_name == "I4B"].copy()
    assert len(lig) > 0
    ps, ctx = api.pose_stack_from_atom_array(
        lig, device=device, prepare_ligands=True, return_context=True
    )

    ps_c, cs, _ = _apply_mainchain_constraints(backend, ps)
    assert cs is not None
    assert cs.n_constraints == 0

    cst_sfxn = api.ScoreFunction(param_db=ctx.parameter_database, device=device)
    cst_sfxn.set_weight(api.ScoreType.constraint, 1.0)
    vals, grad = backend.score_and_grad(ps_c, cst_sfxn)
    np.testing.assert_allclose(vals, [0.0], atol=1e-6)
    np.testing.assert_allclose(grad, 0.0, atol=1e-6)

    if backend.framework == "torch":
        from tmol.score import create_mainchain_coordinate_constraints

        # Existing constraints are preserved when zero mainchain atoms are added.
        (term,) = cst_sfxn.all_terms()
        existing = api.ConstraintSet.create_empty(
            n_poses=ps.n_poses, device=device
        ).add_constraints(
            term.harmonic_coordinate,
            backend.array([[[0, 0, 0]]], np.int32),
            backend.array([[0.0, 0.0, 0.0, 0.0, 1.0]], np.float32),
        )
        preserved = create_mainchain_coordinate_constraints(
            ps.replace(constraint_set=existing)
        )
        assert preserved.constraint_set.n_constraints == 1


@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), -float("inf")],
    ids=["nan", "pos_inf", "neg_inf"],
)
def test_solvers_reject_nonfinite_real_atom_coords(
    api, backend, device, ubq_pdb, bad_value
):
    """RT2 BUG-09: solvers raise ValueError on non-finite real-atom coordinates."""
    arr = atom_array_from_file(ubq_pdb)
    ps = api.pose_stack_from_atom_array(arr[arr.res_id <= 8].copy(), device=device)
    sfxn = api.beta2016_score_function(device=device)

    bad_coords = to_numpy(ps.coords).copy()
    bad_coords[0, 1, 0] = bad_value  # MET 1 CA (real atom)
    ps_bad = ps.replace(coords=backend.array(bad_coords))

    with pytest.raises(ValueError, match="finite"):
        api.run_cart_min(ps_bad, sfxn, optimizer_kwargs={"max_iter": 2})

    # Even when the corrupted real atom is fixed in coord_mask, reject it.
    mask = np.ones(bad_coords.shape[:2], dtype=bool)
    mask[0, 1] = False
    with pytest.raises(ValueError, match="finite"):
        api.run_cart_min(
            ps_bad,
            sfxn,
            coord_mask=backend.array(mask),
            optimizer_kwargs={"max_iter": 2},
        )

    ff = api.FoldForest.reasonable_fold_forest(ps_bad)
    mm = api.MoveMap.from_pose_stack(ps_bad)
    mm.move_all_mc = True
    with pytest.raises(ValueError, match="finite"):
        api.run_kin_min(ps_bad, sfxn, ff, mm, optimizer_kwargs={"max_iter": 2})

    if backend.framework == "torch":
        with pytest.raises(ValueError, match="finite"):
            api.fast_relax(ps_bad, sfxn, num_repeats=1, seed=0)
        with pytest.raises(ValueError, match="finite"):
            api.fast_relax(ps_bad, sfxn, num_repeats=0, seed=0)


def test_solvers_accept_ragged_batch_with_padding_slots(api, backend, device, ubq_pdb):
    """RT2 BUG-09: valid ragged multi-pose batches with padding slots succeed."""
    arr = atom_array_from_file(ubq_pdb)
    p_long = api.pose_stack_from_atom_array(arr[arr.res_id <= 8].copy(), device=device)
    p_short = api.pose_stack_from_atom_array(arr[arr.res_id <= 3].copy(), device=device)
    batch = api.PoseStackBuilder.from_poses([p_long, p_short], device=device)
    real = to_numpy(batch.real_atoms)
    assert not real.all()

    if backend.framework == "torch":
        # Torch minimizers and fast_relax explicitly tolerate NaN in padding slots.
        padded_coords = to_numpy(batch.coords).copy()
        padded_coords[~real] = np.nan
        batch = batch.replace(coords=backend.array(padded_coords))

    sfxn = api.beta2016_score_function(device=device)
    cart_out = api.run_cart_min(batch, sfxn, optimizer_kwargs={"max_iter": 2})
    assert np.isfinite(to_numpy(cart_out.coords)[real]).all()

    ff = api.FoldForest.reasonable_fold_forest(batch)
    mm = api.MoveMap.from_pose_stack(batch)
    mm.move_all_mc = True
    kin_out = api.run_kin_min(batch, sfxn, ff, mm, optimizer_kwargs={"max_iter": 2})
    assert np.isfinite(to_numpy(kin_out.coords)[real]).all()

    relax_out = api.fast_relax(
        batch,
        sfxn,
        minimizer=CartesianRelaxMinimizer(max_iter=2, cuda_graph=False),
        schedule=[dict(fa_rep_pack_frac=0.5, fa_rep_min_frac=1.0, min_rtol=1e-2)],
        num_repeats=1,
        seed=0,
    )
    assert np.isfinite(to_numpy(relax_out.coords)[real]).all()

    if backend.framework == "torch":
        # Host NumPy block_coord_offset (including negative-stride views) must work.
        off_np = to_numpy(batch.block_coord_offset)
        host_off = batch.replace(block_coord_offset=off_np[:, ::-1].copy()[:, ::-1])
        host_out = api.run_cart_min(host_off, sfxn, optimizer_kwargs={"max_iter": 2})
        assert np.isfinite(to_numpy(host_out.coords)[real]).all()


def test_fast_relax_topology_validation_and_vmap(api, backend, device):
    """Topology shape/dtype bounds and real-atom finiteness are enforced eagerly and under vmap."""
    if backend.framework != "torch":
        pytest.skip("Torch-only topology and torch.vmap validation")

    import torch

    ps = api.extended_pose_stack_from_sequences(["AG", "AG"], device=device)
    sfxn = api.beta2016_score_function(device=device)

    with pytest.raises(ValueError, match="shape mismatch"):
        api.fast_relax(
            ps.replace(block_type_ind=ps.block_type_ind[:1]), sfxn, num_repeats=0
        )

    u64_bad = torch.full_like(ps.block_type_ind, (1 << 64) - 1, dtype=torch.uint64)
    with pytest.raises(ValueError, match="int64"):
        api.fast_relax(ps.replace(block_type_ind=u64_bad), sfxn, num_repeats=0)

    be_u64_bad = np.full(ps.block_type_ind.shape, (1 << 64) - 1, dtype=">u8")
    with pytest.raises(ValueError, match="int64"):
        api.fast_relax(ps.replace(block_type_ind=be_u64_bad), sfxn, num_repeats=0)

    td_bad = np.ones(ps.block_type_ind.shape, dtype="timedelta64[D]")
    with pytest.raises(TypeError, match="integer dtype"):
        api.fast_relax(ps.replace(block_type_ind=td_bad), sfxn, num_repeats=0)

    with pytest.raises(ValueError, match="coords"):
        api.fast_relax(ps.replace(coords=ps.coords[..., :0]), sfxn, num_repeats=0)

    from types import SimpleNamespace
    from tmol.optimization._minimizers import _check_finite_real_coords

    # 0-D NumPy scalar n_atoms must not be promoted to 1-D; unaligned struct stride must work.
    z_coords = torch.zeros((1, 1, 3), device=device)
    z_idx = torch.zeros((1, 1), dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="n_atoms"):
        _check_finite_real_coords(
            SimpleNamespace(
                coords=z_coords,
                block_type_ind=z_idx,
                block_coord_offset=z_idx,
                packed_block_types=SimpleNamespace(n_atoms=np.array(1, dtype=np.int64)),
            )
        )
    unaligned = np.ones(1, dtype=[("count", "i8"), ("tag", "u1")])["count"]
    _check_finite_real_coords(
        SimpleNamespace(
            coords=z_coords,
            block_type_ind=z_idx,
            block_coord_offset=z_idx,
            packed_block_types=SimpleNamespace(n_atoms=unaligned),
        )
    )
    # Upper-bound bti >= n_atoms.numel() must raise IndexError cleanly via bounded
    # gather rather than an out-of-bounds device index.
    n_bt = ps.packed_block_types.n_atoms.numel()
    with pytest.raises(IndexError, match="missing packed block types"):
        api.fast_relax(
            ps.replace(block_type_ind=torch.full_like(ps.block_type_ind, n_bt)),
            sfxn,
            num_repeats=0,
        )

    # Overlapping / inconsistent packed offsets must be rejected so real_atoms
    # prefix atoms cannot hide a NaN.
    bad_coords = ps.coords.clone()
    bad_coords[0, -1, 0] = torch.nan
    bad_overlap = ps.replace(
        coords=bad_coords,
        block_coord_offset=torch.zeros_like(ps.block_coord_offset),
    )
    with pytest.raises(ValueError, match="block coordinate offsets"):
        api.fast_relax(bad_overlap, sfxn, num_repeats=0)
    with pytest.raises(ValueError, match="block coordinate offsets"):
        api.run_cart_min(
            bad_overlap, sfxn, coord_mask=torch.zeros_like(bad_overlap.real_atoms)
        )

    stacked = torch.stack((ps.coords, ps.coords + 1.0))
    vmapped = torch.vmap(
        lambda c: api.fast_relax(ps.replace(coords=c), sfxn, num_repeats=0).coords
    )(stacked)
    assert torch.equal(vmapped, stacked)

    # Empty vmap batches and zero-pose stacks (leading and trailing mapped dims)
    # succeed cleanly across int32 and uint64 topology indices.
    for field in ("coords", "block_type_ind", "block_coord_offset"):
        base = getattr(ps, field)
        for dim in (0, -1):
            empty = base.unsqueeze(0).expand(0, *base.shape).movedim(0, dim)
            out = torch.vmap(
                lambda v, f=field: getattr(
                    api.fast_relax(ps.replace(**{f: v}), sfxn, num_repeats=0), f
                ),
                in_dims=dim,
            )(empty)
            assert out.shape == (0, *base.shape)

    ps0 = ps[:0]
    ps_zero_blk = ps.replace(
        block_type_ind=ps.block_type_ind[:, :0],
        block_coord_offset=ps.block_coord_offset[:, :0],
    )
    for empty_ps in (ps0, ps_zero_blk):
        for dt in (torch.int32, torch.uint64):
            x0 = empty_ps.block_type_ind.to(dt).unsqueeze(-1).expand(-1, -1, 2)
            out0 = torch.vmap(
                lambda b, ep=empty_ps: api.fast_relax(
                    ep.replace(block_type_ind=b), sfxn, num_repeats=0
                ).block_type_ind,
                in_dims=-1,
            )(x0)
            assert out0.shape == (2, *empty_ps.block_type_ind.shape)

    # Invalid negative block_type_ind (< -1) is rejected as IndexError.
    bad_neg_bti = ps.block_type_ind.clone()
    bad_neg_bti[0, -1] = -2
    with pytest.raises(IndexError, match="block_type_ind"):
        api.fast_relax(ps.replace(block_type_ind=bad_neg_bti), sfxn, num_repeats=0)

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        bad_coords = stacked.clone()
        bad_coords[1, 0, 0, 0] = bad_val
        with pytest.raises(ValueError, match="finite"):
            torch.vmap(
                lambda c: api.fast_relax(
                    ps.replace(coords=c), sfxn, num_repeats=0
                ).coords
            )(bad_coords)

    bad_offsets = torch.stack((ps.block_coord_offset, ps.block_coord_offset.clone()))
    bad_offsets[1, 0, 0] = ps.coords.shape[1]
    with pytest.raises(ValueError, match="bounds"):
        torch.vmap(
            lambda o: api.fast_relax(
                ps.replace(block_coord_offset=o), sfxn, num_repeats=0
            ).block_coord_offset
        )(bad_offsets)


@pytest.mark.parametrize(
    "layout", ["reordered", "gapped_last_atom", "monatomic_reversed"]
)
def test_cart_min_respects_disjoint_and_gapped_block_spans(
    api, backend, device, layout
):
    """Cartesian minimization moves atoms covered by validated reordered or gapped spans."""
    if backend.framework != "torch":
        pytest.skip("Torch-only Cartesian span layout test")

    import torch
    from biotite.structure import Atom, array as biotite_array
    from tmol.optimization._minimizers import CartesianSfxnNetwork

    if layout == "monatomic_reversed":
        # Monatomic blocks have n_blocks == max_atoms; atom coord_mask must NOT
        # be misread as a block mask on reordered spans.
        atoms = biotite_array(
            [
                Atom(
                    [x, 0.0, 0.0],
                    chain_id="A",
                    res_id=i + 1,
                    res_name="CA",
                    atom_name="CA",
                    element="CA",
                    hetero=True,
                )
                for i, x in enumerate((0.0, 3.1, 6.2))
            ]
        )
        ps = api.pose_stack_from_atom_array(atoms, device=device)
        sfxn = api.beta2016_score_function(device=device)
        for st in sfxn.all_score_types():
            sfxn.set_weight(st, 1.0 if st == sfxn._score_type.fa_elec else 0.0)
        cm_ref = torch.tensor([[True, False, False]], device=device)
        out_ref = api.run_cart_min(
            ps, sfxn, coord_mask=cm_ref, optimizer_kwargs={"max_iter": 2}
        )
        rev = ps.replace(
            coords=ps.coords.flip(1),
            block_coord_offset=ps.block_coord_offset.new_tensor([[2, 1, 0]]),
        )
        cm_rev = torch.tensor([[False, False, True]], device=device)
        out_rev = api.run_cart_min(
            rev, sfxn, coord_mask=cm_rev, optimizer_kwargs={"max_iter": 2}
        )
        dx_ref = (out_ref.coords[0, 0, 0] - ps.coords[0, 0, 0]).item()
        dx_rev = (out_rev.coords[0, 2, 0] - rev.coords[0, 2, 0]).item()
        assert abs(dx_ref) > 1.0
        assert np.isclose(dx_rev, dx_ref, atol=1e-5, rtol=1e-5)
        net = CartesianSfxnNetwork(sfxn, rev, coord_mask=cm_rev)
        assert net._frozen_indices.tolist() == [0, 1]
        perturbed = rev.coords.clone()
        perturbed[0, 0, 0] += 0.5
        assert not net._reset(sfxn, rev.replace(coords=perturbed), coord_mask=cm_rev)
        # Zero block columns with padding-only coordinates must not crash _init_score_tracking.
        empty_blk = rev.replace(
            coords=torch.zeros((1, 4, 3), dtype=rev.coords.dtype, device=device),
            block_type_ind=torch.empty((1, 0), dtype=torch.int32, device=device),
            block_coord_offset=torch.empty((1, 0), dtype=torch.int32, device=device),
        )
        net._init_score_tracking(
            sfxn, empty_blk, torch.empty((1, 0), dtype=torch.bool, device=device)
        )
        assert net._frozen_indices.numel() == 0
        return

    ps = api.extended_pose_stack_from_sequences(["AG"], device=device)
    sfxn = api.beta2016_score_function(device=device)
    if layout == "reordered":
        alt = ps.replace(
            coords=torch.cat((ps.coords[:, 12:], ps.coords[:, :12]), dim=1),
            block_coord_offset=ps.block_coord_offset.new_tensor([[8, 0]]),
        )
        out_alt = api.run_cart_min(alt, sfxn, optimizer_kwargs={"max_iter": 2})
        out_ref = api.run_cart_min(ps, sfxn, optimizer_kwargs={"max_iter": 2})
        assert torch.allclose(
            torch.cat((out_alt.coords[:, 8:], out_alt.coords[:, :8]), dim=1),
            out_ref.coords,
            atol=1e-6,
            rtol=1e-6,
        )
    else:
        gap = torch.full((1, 1, 3), float("nan"), dtype=ps.coords.dtype, device=device)
        alt = ps.replace(
            coords=torch.cat((ps.coords[:, :12], gap, ps.coords[:, 12:]), dim=1),
            block_coord_offset=ps.block_coord_offset.new_tensor([[0, 13]]),
        )
        cm_ref = torch.zeros(ps.coords.shape[:2], dtype=torch.bool, device=device)
        cm_ref[:, -1] = True
        cm_alt = torch.zeros(alt.coords.shape[:2], dtype=torch.bool, device=device)
        cm_alt[:, -1] = True
        out_ref = api.run_cart_min(
            ps, sfxn, coord_mask=cm_ref, optimizer_kwargs={"max_iter": 2}
        )
        out_alt = api.run_cart_min(
            alt, sfxn, coord_mask=cm_alt, optimizer_kwargs={"max_iter": 2}
        )
        disp_ref = (out_ref.coords[:, -1] - ps.coords[:, -1]).abs().max().item()
        disp_alt = (out_alt.coords[:, -1] - alt.coords[:, -1]).abs().max().item()
        assert disp_ref > 1e-3
        assert np.isclose(disp_alt, disp_ref, atol=1e-6, rtol=1e-6)
        assert torch.allclose(
            out_alt.coords[:, -1], out_ref.coords[:, -1], atol=1e-6, rtol=1e-6
        )


def test_fast_relax_finite_validation_single_host_read(backend, device):
    """Empty and nonempty finite poses perform a single host read across all integer dtypes."""
    if backend.framework != "torch":
        pytest.skip("Torch-only host read count check")

    from types import SimpleNamespace
    import torch
    from tmol.optimization._minimizers import _check_finite_real_coords

    class _HostReadCounter(torch.overrides.TorchFunctionMode):
        def __init__(self):
            self.reads = []

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func in (
                torch.Tensor.tolist,
                torch.Tensor.__bool__,
                torch.Tensor.item,
            ):
                self.reads.append(func.__name__)
            return func(*args, **(kwargs or {}))

    int_dtypes = (
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
        torch.uint8,
        torch.uint16,
        torch.uint32,
        torch.uint64,
    )
    for dt in int_dtypes:
        nan_pad = torch.zeros((1, 4, 3), device=device)
        nan_pad[0, 1] = float("nan")
        cases = (
            SimpleNamespace(
                coords=torch.empty((1, 0, 3), device=device),
                block_type_ind=torch.empty((1, 0), dtype=dt, device=device),
                block_coord_offset=torch.empty((1, 0), dtype=dt, device=device),
                packed_block_types=SimpleNamespace(
                    n_atoms=torch.empty((0,), dtype=dt, device=device)
                ),
            ),
            SimpleNamespace(
                coords=torch.zeros((1, 2, 3), device=device),
                block_type_ind=torch.zeros((1, 1), dtype=dt, device=device),
                block_coord_offset=torch.zeros((1, 1), dtype=dt, device=device),
                packed_block_types=SimpleNamespace(
                    n_atoms=torch.full((1,), 2, dtype=dt, device=device)
                ),
            ),
            SimpleNamespace(
                coords=nan_pad,
                block_type_ind=torch.zeros((1, 2), dtype=dt, device=device),
                block_coord_offset=torch.tensor([[0, 3]], dtype=dt, device=device),
                packed_block_types=SimpleNamespace(
                    n_atoms=torch.ones((1,), dtype=dt, device=device)
                ),
            ),
        )
        for case in cases:
            counter = _HostReadCounter()
            with counter:
                _check_finite_real_coords(case)
            assert counter.reads == ["tolist"], (dt, counter.reads)

        # Two-lane vmap over valid block_type_ind (finite and NaN-padded) also
        # performs a single host read.
        for ps_v in cases[1:]:
            batched_bti = ps_v.block_type_ind.unsqueeze(0).expand(2, -1, -1)
            counter_v = _HostReadCounter()
            with counter_v:
                torch.vmap(
                    lambda b, pv=ps_v: (
                        _check_finite_real_coords(
                            SimpleNamespace(
                                coords=pv.coords,
                                block_type_ind=b,
                                block_coord_offset=pv.block_coord_offset,
                                packed_block_types=pv.packed_block_types,
                            )
                        ),
                        b,
                    )[1]
                )(batched_bti)
            assert counter_v.reads == ["tolist"], (dt, counter_v.reads)


def test_mainchain_constraints_preserve_missing_field_error(backend, device):
    """Missing mainchain_atoms field still raises AttributeError (only None is skipped)."""
    from types import SimpleNamespace

    bad_bt = SimpleNamespace(
        properties=SimpleNamespace(polymer=SimpleNamespace()),
        atom_to_idx={"CA": 0},
    )
    bad_ps = SimpleNamespace(
        packed_block_types=SimpleNamespace(active_block_types=[bad_bt]),
        block_type_ind=backend.array(np.zeros((1, 1), dtype=np.int32)),
        block_coord_offset=backend.array(np.zeros((1, 1), dtype=np.int32)),
        coords=backend.array(np.zeros((1, 1, 3), dtype=np.float32)),
        device=device,
        n_poses=1,
        constraint_set=None,
        replace=lambda **kw: None,
    )
    with pytest.raises(AttributeError, match="mainchain_atoms"):
        _apply_mainchain_constraints(backend, bad_ps)
