from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from tmol.score import ElecEnergyTerm
from tmol.score.gridscore import GridScorer, GridSet, build_grid
from tmol.score.gridscore.grid import (
    GridGeometry,
    _pack_parameter_tensors,
    _setup_scoring_parameters,
    compute_cubic_bspline_coefficients,
    compute_grid_geometry,
    compute_receptor_grids,
    ixform_rep,
    probe_atom_types_from_name3,
    xform_rep,
)
from tmol.score.gridscore.scorer import interpolate_grid
from tmol.score.ljlk._params import LJLKParamResolver
from tests.scientific.ligand.interface import GOLDEN_PER_TERM, LIGAND_RES_NAME
from tmol.tests.ligand.complexes import ligand_scoring_inputs, load_target_pose


@pytest.mark.parametrize(
    "dims, message",
    [
        ((1, 2), "dims must contain 3"),
        ((1 << 32, 1 << 32, 1), "overflows"),
        ((1 << 20, 1 << 12, 1), "32-bit work indices"),
        ((1, 1, 1), "receptor_waters"),
    ],
)
def test_native_grid_checks_shapes_before_allocation(dims, message):
    from tmol.score.gridscore.potentials.compiled import build_grid as native_grid

    # These invalid inputs must fail before reading any scoring tables.
    empty = torch.empty(0)
    with pytest.raises((RuntimeError, OverflowError), match=message):
        native_grid(
            torch.zeros((1, 3)),
            empty,
            empty,
            empty,
            torch.zeros(1, dtype=torch.int64),
            *([empty] * 9),
            torch.tensor(dims, dtype=torch.int64),
            0.5,
            True,
        )


def test_grid_geometry_index_conventions():
    ligand_coords = torch.tensor(
        [[-8.0, 1.0, 2.0], [8.0, 1.0, 2.0]], dtype=torch.float64
    )
    geometry = compute_grid_geometry(ligand_coords)

    assert geometry.max_radius == 8.0
    assert geometry.dims == (96, 96, 96)
    torch.testing.assert_close(
        geometry.ligand_com, torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        geometry.origin, torch.tensor([-12.0, -11.0, -10.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        geometry.cartesian_from_zero_based_index((3, 4, 5)),
        torch.tensor([-11.25, -10.0, -8.75], dtype=torch.float64),
    )
    torch.testing.assert_close(
        geometry.zero_based_index_from_cartesian(
            geometry.cartesian_from_zero_based_index((3, 4, 5))
        ),
        torch.tensor([3.0, 4.0, 5.0], dtype=torch.float64),
    )

    floored = compute_grid_geometry(torch.zeros((2, 3), dtype=torch.float64))
    assert floored.max_radius == 6.0
    assert floored.dims == (80, 80, 80)
    torch.testing.assert_close(
        floored.origin, torch.full((3,), -10.0, dtype=torch.float64)
    )


def test_grid_serialization_round_trip(tmp_path):
    geometry = GridGeometry(
        origin=torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64),
        dims=(2, 3, 4),
        voxel_spacing=0.5,
        ligand_com=torch.tensor([2.0, 3.0, 4.0], dtype=torch.float64),
        max_radius=7.5,
    )
    typed = torch.arange(48, dtype=torch.float64).reshape(2, 2, 3, 4)
    shared = torch.arange(24, dtype=torch.float64).reshape(2, 3, 4)
    grids = GridSet(
        geometry=geometry,
        atom_type_names=("CH1", "OOC"),
        atom_type_indices=torch.tensor([1, 2], dtype=torch.int64),
        fa_atr=typed,
        fa_rep=typed + 1,
        fa_sol=typed + 2,
        fa_elec=shared,
        lk_ball=typed + 3,
        lk_ball_water=typed + 4,
        lk_bridge=typed + 5,
        lk_ball_enabled=True,
        lk_bridge_enabled=True,
    )

    path = tmp_path / "receptor_grids.pt"
    grids.save(path)
    loaded = GridSet.load(path)

    assert loaded.atom_type_names == grids.atom_type_names
    assert loaded.atom_type_to_grid == {"CH1": 0, "OOC": 1}
    assert loaded.geometry.dims == grids.geometry.dims
    assert loaded.lk_ball_enabled
    assert loaded.lk_bridge_enabled
    torch.testing.assert_close(loaded.geometry.origin, grids.geometry.origin)
    torch.testing.assert_close(loaded.atom_type_indices, grids.atom_type_indices)
    torch.testing.assert_close(loaded.fa_atr, grids.fa_atr)
    torch.testing.assert_close(loaded.fa_rep, grids.fa_rep)
    torch.testing.assert_close(loaded.fa_lk, grids.fa_sol)
    torch.testing.assert_close(loaded.fa_elec, grids.fa_elec)
    torch.testing.assert_close(loaded.lk_ball, grids.lk_ball)
    torch.testing.assert_close(loaded.lk_ball_water, grids.lk_ball_water)
    torch.testing.assert_close(loaded.lk_bridge, grids.lk_bridge)
    torch.testing.assert_close(loaded.fa_atr_coeffs, grids.fa_atr_coeffs)
    torch.testing.assert_close(loaded.fa_rep_coeffs, grids.fa_rep_coeffs)
    torch.testing.assert_close(loaded.fa_sol_coeffs, grids.fa_sol_coeffs)
    torch.testing.assert_close(loaded.fa_elec_coeffs, grids.fa_elec_coeffs)
    torch.testing.assert_close(loaded.lk_ball_coeffs, grids.lk_ball_coeffs)
    torch.testing.assert_close(loaded.lk_ball_water_coeffs, grids.lk_ball_water_coeffs)
    torch.testing.assert_close(loaded.lk_bridge_coeffs, grids.lk_bridge_coeffs)

    # Reuse follows the caller's current PyTorch defaults and caches by both.
    old_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        cpu_copy = grids.on(device="cpu")
        assert cpu_copy.fa_atr_coeffs.dtype == torch.float32
        assert cpu_copy is grids.on(device="cpu")
        assert cpu_copy.atom_type_indices.dtype == torch.int64
        with torch.device("meta"):
            assert grids.on().fa_atr_coeffs.device.type == "meta"
            assert GridSet.load(path).fa_atr.device.type == "meta"
            assert GridSet.load(path, device="cpu").fa_atr.device.type == "cpu"
        assert (
            grids.on(dtype=torch.float64, device="cpu").fa_atr_coeffs.dtype
            == torch.float64
        )
    finally:
        torch.set_default_dtype(old_dtype)


def test_cubic_bspline_round_trip_at_every_node():
    generator = torch.Generator().manual_seed(1977)
    values = torch.randn((2, 5, 6, 7), dtype=torch.float64, generator=generator)
    coefficients = compute_cubic_bspline_coefficients(values)

    node_indices = torch.cartesian_prod(
        torch.arange(5, dtype=torch.float64),
        torch.arange(6, dtype=torch.float64),
        torch.arange(7, dtype=torch.float64),
    )
    all_indices = node_indices.repeat(2, 1)
    grid_indices = torch.arange(2, dtype=torch.int64).repeat_interleave(
        node_indices.shape[0]
    )
    interpolated = interpolate_grid(coefficients, all_indices, grid_indices)
    error = torch.max(torch.abs(interpolated - values.reshape(-1)))

    print(f"cubic B-spline all-node round-trip max-abs error: {float(error):.3e}")
    torch.testing.assert_close(interpolated, values.reshape(-1), rtol=0.0, atol=1.0e-9)
    # The Rosetta origin sentinel is intentionally absent: this value is data.
    torch.testing.assert_close(interpolated[0], values[0, 0, 0, 0])


def _grid_channels(grids, coords, atom_types, charges):
    """Weighted atr/rep/sol/elec grid energies of one pose ``[n_atoms, 3]``."""
    scorer = GridScorer(
        grids, atom_types, charges, device=coords.device, dtype=coords.dtype
    )
    return scorer.grid_channels(coords[None])[0]


def _independent_receptor_extraction(pose_stack):
    pbt = pose_stack.packed_block_types
    coords = []
    atom_type_names = []
    charges = []
    ligand_coords = []
    for block_index, block_type_index_tensor in enumerate(pose_stack.block_type_ind[0]):
        block_type_index = int(block_type_index_tensor)
        if block_type_index < 0:
            continue
        block_type = pbt.active_block_types[block_type_index]
        n_atoms = int(pbt.n_atoms[block_type_index])
        offset = int(pose_stack.block_coord_offset64[0, block_index])
        block_coords = pose_stack.coords[0, offset : offset + n_atoms]
        if block_type.name3 == LIGAND_RES_NAME:
            ligand_coords.append(block_coords)
            continue
        coords.append(block_coords)
        atom_type_names.extend(atom.atom_type for atom in block_type.atoms[:n_atoms])
        charges.append(pbt.elec_partial_charge[block_type_index, :n_atoms])
    return (
        torch.cat(coords).to(torch.float64).contiguous(),
        tuple(atom_type_names),
        torch.cat(charges).to(torch.float64).contiguous(),
        torch.cat(ligand_coords).to(torch.float64).contiguous(),
    )


def _sample_voxel_indices(geometry, receptor_coords):
    dims = torch.tensor(geometry.dims, dtype=torch.int64)
    indices = {
        (0, 0, 0),
        tuple((dims // 2).tolist()),
        tuple((dims - 1).tolist()),
    }
    continuous = geometry.zero_based_index_from_cartesian(receptor_coords)
    for index in torch.round(continuous).to(torch.int64):
        if bool(torch.all(index >= 0) and torch.all(index < dims)):
            indices.add(tuple(index.tolist()))
        if len(indices) >= 12:
            break
    return sorted(indices)


def test_cdk2_grid_matches_independent_pair_sums(tmp_path):
    from tmol.tests.score.ljlk.potentials._compiled import (
        elec_V,
        lj_score_V,
        lk_isotropic_score_V,
    )

    pose_stack, param_db = load_target_pose()
    probe_names = probe_atom_types_from_name3(pose_stack, LIGAND_RES_NAME)
    grids = build_grid(
        pose_stack,
        probe_names,
        param_db,
        ligand_name3=LIGAND_RES_NAME,
    )

    receptor_coords, receptor_type_names, receptor_charges, ligand_coords = (
        _independent_receptor_extraction(pose_stack)
    )
    expected_geometry = compute_grid_geometry(ligand_coords)
    assert grids.geometry.dims == expected_geometry.dims
    assert grids.geometry.voxel_spacing == 0.25
    torch.testing.assert_close(grids.geometry.origin, expected_geometry.origin)

    # This oracle deliberately resolves every atom type by name and calls the
    # pre-existing test bindings for the production pair potentials. It does
    # not share gridscore's type-index packing or its C++ pair evaluator.
    ljlk_params = LJLKParamResolver.from_database(
        param_db.chemical, param_db.scoring.ljlk, torch.device("cpu")
    )
    elec_params = ElecEnergyTerm(param_db, device=torch.device("cpu"))
    receptor_params = [
        ljlk_params.type_params[ljlk_params.atom_type_index.get_loc(receptor_type_name)]
        for receptor_type_name in receptor_type_names
    ]
    elec_global = elec_params.global_params

    max_errors = {"fa_atr": 0.0, "fa_rep": 0.0, "fa_sol": 0.0, "fa_elec": 0.0}
    sample_indices = _sample_voxel_indices(grids.geometry, receptor_coords)
    for index in sample_indices:
        xyz = grids.geometry.cartesian_from_zero_based_index(index)
        distances = torch.linalg.vector_norm(receptor_coords - xyz, dim=1)
        reference_elec = sum(
            elec_V(
                float(distance),
                1.0,
                float(charge),
                5.0,
                float(elec_global.elec_sigmoidal_die_D),
                float(elec_global.elec_sigmoidal_die_D0),
                float(elec_global.elec_sigmoidal_die_S),
                float(elec_global.elec_min_dis),
                float(elec_global.elec_max_dis),
            )
            for distance, charge in zip(distances, receptor_charges)
        )
        for probe_grid_index, probe_name in enumerate(grids.atom_type_names):
            probe_params = ljlk_params.type_params[
                ljlk_params.atom_type_index.get_loc(probe_name)
            ]
            reference_atr = 0.0
            reference_rep = 0.0
            reference_sol = 0.0
            for distance, recept_params in zip(distances, receptor_params):
                atr, rep = lj_score_V(
                    float(distance),
                    5.0,
                    probe_params,
                    recept_params,
                    ljlk_params.global_params,
                )
                reference_atr += atr
                reference_rep += rep
                reference_sol += lk_isotropic_score_V(
                    float(distance),
                    5.0,
                    probe_params,
                    recept_params,
                    ljlk_params.global_params,
                )
            reference = torch.tensor(
                [reference_atr, reference_rep, reference_sol, reference_elec],
                dtype=torch.float64,
            )
            actual = torch.stack(
                [
                    grids.fa_atr[probe_grid_index][index],
                    ixform_rep(grids.fa_rep[probe_grid_index][index]),
                    grids.fa_sol[probe_grid_index][index],
                    grids.fa_elec[index],
                ]
            )
            torch.testing.assert_close(
                grids.fa_rep[probe_grid_index][index],
                xform_rep(reference[1]),
                rtol=1e-6,
                atol=1e-6,
            )
            for term, error in zip(max_errors, torch.abs(actual - reference)):
                max_errors[term] = max(max_errors[term], float(error))
            torch.testing.assert_close(actual, reference, rtol=1e-6, atol=1e-6)

    print(
        "cdk2 grid max-abs errors: "
        + ", ".join(f"{term}={error:.3e}" for term, error in max_errors.items())
    )
    assert torch.isfinite(grids.fa_atr).all()
    assert torch.isfinite(grids.fa_rep).all()
    assert torch.isfinite(grids.fa_sol).all()
    assert torch.isfinite(grids.fa_elec).all()
    assert float(grids.fa_atr.min()) < 0
    assert float(ixform_rep(grids.fa_rep).max()) > 10
    assert float(grids.fa_elec.min()) < 0 < float(grids.fa_elec.max())

    serialized = tmp_path / "cdk2_grid.pt"
    grids.save(serialized)
    reloaded = GridSet.load(serialized)
    assert reloaded.atom_type_to_grid == grids.atom_type_to_grid
    torch.testing.assert_close(reloaded.fa_atr, grids.fa_atr)
    torch.testing.assert_close(reloaded.fa_rep, grids.fa_rep)
    torch.testing.assert_close(reloaded.fa_sol, grids.fa_sol)
    torch.testing.assert_close(reloaded.fa_elec, grids.fa_elec)

    assert math.isfinite(max(max_errors.values()))


@pytest.mark.slow
@pytest.mark.parametrize("target", ("cdk2", "ache"))
def test_grid_interface_characterization_against_t1(target):

    pose_stack, param_db = load_target_pose(target)
    probe_names = probe_atom_types_from_name3(pose_stack, LIGAND_RES_NAME)
    grids = build_grid(
        pose_stack,
        probe_names,
        param_db,
        ligand_name3=LIGAND_RES_NAME,
    )
    ligand_coords, ligand_atom_types, ligand_charges = ligand_scoring_inputs(pose_stack)
    grid_score = _grid_channels(grids, ligand_coords, ligand_atom_types, ligand_charges)
    exact = torch.tensor(GOLDEN_PER_TERM[target]["interface"][:4], dtype=torch.float64)
    absolute_error = torch.abs(grid_score - exact)
    relative_error = absolute_error / torch.clamp(torch.abs(exact), min=1.0e-12)

    term_names = ("fa_atr", "fa_rep", "fa_sol", "fa_elec")
    print(
        f"{target} grid-vs-T1: "
        + ", ".join(
            f"{name} abs={float(abs_err):.6g} rel={float(rel_err):.6g}"
            for name, abs_err, rel_err in zip(
                term_names, absolute_error, relative_error
            )
        )
    )
    assert torch.isfinite(grid_score).all()
    assert torch.isfinite(absolute_error).all()
    assert torch.isfinite(relative_error).all()
    # Measurement-derived per-term regression bound (F11). The original 0.5 A
    # characterization observed max-abs across cdk2+ache of fa_atr 0.022, fa_rep
    # 0.253, fa_sol 0.022, and fa_elec 0.042 REU. These bounds are retained for
    # the finer 0.25 A grid, whose interpolation error should be smaller
    # (fa_rep remains the stiff outlier).
    bound = torch.tensor([0.05, 0.50, 0.05, 0.10], dtype=torch.float64)
    assert torch.all(absolute_error <= bound), (
        f"{target} grid-vs-T1 per-term abs error {absolute_error.tolist()} "
        f"exceeds bound {bound.tolist()}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_grids_built_on_cuda_match_cpu():
    pose_stack, param_db = load_target_pose()
    probe_names = probe_atom_types_from_name3(pose_stack, LIGAND_RES_NAME)
    kwargs = dict(ligand_name3=LIGAND_RES_NAME, build_lk_ball=True, voxel_spacing=0.5)
    cpu = build_grid(pose_stack, probe_names, param_db, **kwargs)
    cuda = build_grid(pose_stack, probe_names, param_db, device="cuda", **kwargs)
    for name in (
        "fa_atr",
        "fa_rep",
        "fa_sol",
        "fa_elec",
        "lk_ball",
        "lk_ball_water",
        "lk_bridge",
    ):
        torch.testing.assert_close(
            getattr(cuda, name).cpu(), getattr(cpu, name), rtol=1e-10, atol=1e-10
        )
        torch.testing.assert_close(
            getattr(cuda, f"{name}_coeffs").cpu(),
            getattr(cpu, f"{name}_coeffs"),
            rtol=1e-10,
            atol=1e-10,
        )


def test_quantize_grid_coefficients_and_validation_guards():
    """Grid quantization covers FP32/64/BF16/FP16/FP8 scaling and rejects invalid inputs."""
    from tmol.score.gridscore.grid import _quantize_grid_coefficients

    cpu = torch.device("cpu")
    assert _quantize_grid_coefficients(
        None, None, device=cpu, target_dtype=torch.float32
    ) == (
        None,
        None,
    )

    grid4d = torch.linspace(-10.0, 10.0, 2 * 2 * 2 * 2, dtype=torch.float32).reshape(
        2, 2, 2, 2
    )
    grid3d = grid4d[0]

    for dt in (torch.float32, torch.float64, torch.bfloat16, torch.float16):
        q, sc = _quantize_grid_coefficients(grid4d, None, device=cpu, target_dtype=dt)
        assert q.dtype == dt and sc is None

    # FP16 overflow triggers per-grid scaling; re-quantizing same dtype preserves scales.
    huge4d = grid4d * 1e4
    q16, sc16 = _quantize_grid_coefficients(
        huge4d, None, device=cpu, target_dtype=torch.float16
    )
    assert q16.dtype == torch.float16 and sc16 is not None and sc16.shape == (2,)
    q16_same, sc16_same = _quantize_grid_coefficients(
        q16, sc16, device=cpu, target_dtype=torch.float16
    )
    assert q16_same.dtype == torch.float16 and torch.equal(sc16_same, sc16)
    # Dequantizing pre-scaled tensor back to float32 restores values.
    restored, sc_none = _quantize_grid_coefficients(
        q16, sc16, device=cpu, target_dtype=torch.float32
    )
    assert sc_none is None
    torch.testing.assert_close(restored, huge4d, rtol=2e-3, atol=10.0)

    # FP8 quantization on both 4D and 3D grids, plus unsupported dtype guard.
    q8_4d, sc8_4d = _quantize_grid_coefficients(
        grid4d, None, device=cpu, target_dtype=torch.float8_e4m3fn
    )
    assert q8_4d.dtype == torch.float8_e4m3fn and sc8_4d.shape == (2,)
    q8_3d, sc8_3d = _quantize_grid_coefficients(
        grid3d, None, device=cpu, target_dtype=torch.float8_e4m3fn
    )
    assert q8_3d.dtype == torch.float8_e4m3fn and sc8_3d.shape == (1,)
    with pytest.raises(ValueError, match="unsupported grid_dtype"):
        _quantize_grid_coefficients(grid4d, None, device=cpu, target_dtype=torch.int32)

    # B-spline prefilter dimension guards.
    with pytest.raises(ValueError, match="at least three dimensions"):
        compute_cubic_bspline_coefficients(torch.zeros((2, 2)))
    with pytest.raises(ValueError, match="positive"):
        compute_cubic_bspline_coefficients(torch.zeros((2, 0, 2)))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "dims,n_probes,with_waters", [((1, 1, 1), 1, False), ((3, 5, 7), 3, True)]
)
def test_partial_spatial_and_probe_tiles(dims, n_probes, with_waters):
    # Include empty CSR rows, padded lanes in all three axes, and a final
    # probe tile with only one valid lane. Compare every voxel and channel.
    pose, database = load_target_pose()
    params = _pack_parameter_tensors(*_setup_scoring_parameters(pose, database))
    types = torch.unique(pose.packed_block_types.atom_types.long())
    types = types[types >= 0][:3]
    coords = torch.tensor(
        [[0.2, 0.3, -1.0], [19.0, 0.0, 0.0], [2.8, 1.3, 0.1]], dtype=torch.float64
    )
    charges = coords.new_tensor([0.5, -0.4, 0.3])
    args = (
        coords,
        types,
        charges,
        types[:n_probes],
        coords.new_zeros(3),
        dims,
        0.5,
        *params,
    )
    waters = coords.new_full((3, 4, 3), float("nan"))
    waters[:, 0] = coords + 1
    options = (
        dict(receptor_waters=waters, lk_ball_weights=coords.new_ones(4))
        if with_waters
        else {}
    )
    reference = compute_receptor_grids(*args, **options, device="cpu")
    result = compute_receptor_grids(*args, **options, device="cuda")
    for actual, expected in zip(result, reference, strict=True):
        torch.testing.assert_close(actual.cpu(), expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("with_waters", [False, True])
@pytest.mark.parametrize("n_probes", [1, 5, 6, 8, 9])
def test_grid_build_tile_boundaries_zero_dist_and_zero_lk(dtype, with_waters, n_probes):
    pose, database = load_target_pose()
    ljlk_params, elec_params = _setup_scoring_parameters(pose, database)
    packed = _pack_parameter_tensors(ljlk_params, elec_params)
    type_params, lj_global, elec_global = (t.to(dtype) for t in packed)

    all_types = torch.unique(pose.packed_block_types.atom_types.long())
    all_types = all_types[all_types >= 0]
    probe_types = all_types[:n_probes]

    # Pick a zero-LK atom type (e.g. hydrogen) plus heavy/polar receptor atoms.
    zero_lk_mask = (type_params[:, 2] == 0) & (type_params[:, 4] == 0)
    zero_lk_type = int(torch.nonzero(zero_lk_mask, as_tuple=False)[0, 0])
    rec_types = torch.tensor(
        [zero_lk_type, int(all_types[0]), int(all_types[1])], dtype=torch.long
    )
    # Include an atom at exact distance 0 from voxel (0, 0, 0).
    coords = torch.tensor(
        [[0.0, 0.0, 0.0], [1.25, 0.5, 0.25], [2.4, 1.1, 0.7]], dtype=dtype
    )
    charges = coords.new_tensor([0.2, -0.5, 0.3])
    waters = coords.new_full((3, 4, 3), float("nan"))
    waters[0, 0] = coords[0] + 0.8  # finite water on zero-LK atom
    waters[1, 0] = coords[1] + 0.9
    waters[1, 2] = coords[1] - 0.7

    args = (
        coords,
        rec_types,
        charges,
        probe_types,
        coords.new_zeros(3),
        (3, 3, 3),
        0.5,
        type_params,
        lj_global,
        elec_global,
    )
    options = (
        dict(
            receptor_waters=waters,
            lk_ball_weights=torch.tensor([0.9, -0.4, -0.3, 0.25], dtype=torch.float64),
        )
        if with_waters
        else {}
    )
    cpu_out = compute_receptor_grids(*args, **options, device="cpu")
    for tensor in cpu_out:
        assert torch.isfinite(tensor).all()

    if torch.cuda.is_available():
        cuda_out = compute_receptor_grids(*args, **options, device="cuda")
        tol = 1e-4 if dtype == torch.float32 else 1e-12
        for actual, expected in zip(cuda_out, cpu_out, strict=True):
            assert torch.isfinite(actual).all()
            torch.testing.assert_close(actual.cpu(), expected, atol=tol, rtol=tol)


def _native_build_grid_args(
    *,
    dtype: torch.dtype = torch.float64,
    device: str | torch.device = "cpu",
    coords_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    water_xyz: tuple[float, float, float] | None = None,
    lj_max_dis: float | None = None,
    lk_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    build_lk_ball: bool = True,
):
    from tmol_core.scoring.elec import native_elec_global_parameters
    from tmol_core.scoring.ljlk import LJLK_GRID_TYPE_FIELDS, ljlk_type_columns

    pose, database = load_target_pose()
    type_params, lj_global, elec_global = _pack_parameter_tensors(
        *_setup_scoring_parameters(pose, database)
    )
    type_params = type_params.to(dtype)
    lj_global = lj_global.to(dtype).clone()
    if lj_max_dis is not None:
        lj_global[0, 0] = lj_max_dis
    fields = dict(zip(LJLK_GRID_TYPE_FIELDS, type_params.unbind(1), strict=True))
    fields["is_hydrogen"] = torch.zeros_like(fields["lj_radius"])
    native_types = torch.stack(ljlk_type_columns(fields, torch.sqrt), dim=1)
    polar_mask = (fields["is_donor"] > 0) | (fields["is_acceptor"] > 0)
    polar_idx = int(torch.nonzero(polar_mask, as_tuple=False)[0].item())
    native_elec = torch.from_numpy(
        native_elec_global_parameters(
            elec_global.cpu(),
            dtype=np.float32 if dtype == torch.float32 else np.float64,
        )
    )
    dev = torch.device(device)
    coords = torch.tensor([list(coords_xyz)], dtype=dtype, device=dev)
    rec_types = torch.tensor([polar_idx], dtype=torch.long, device=dev)
    charges = torch.tensor([0.5], dtype=dtype, device=dev)
    waters = torch.full((1, 4, 3), float("nan"), dtype=dtype, device=dev)
    if water_xyz is not None:
        waters[0, 0] = torch.tensor(list(water_xyz), dtype=dtype, device=dev)
    probes = torch.tensor([polar_idx], dtype=torch.long, device=dev)
    lk_w = torch.tensor(list(lk_weights), dtype=torch.float64)
    cell_off = torch.tensor([0, 1], dtype=torch.long, device=dev)
    cell_idx = torch.tensor([0], dtype=torch.long, device=dev)
    cell_ori = torch.tensor([-1.0, -1.0, -1.0], dtype=dtype, device=dev)
    cell_dims = torch.tensor([1, 1, 1], dtype=torch.long, device=dev)
    origin = torch.zeros(3, dtype=dtype, device=dev)
    dims = torch.tensor([1, 1, 1], dtype=torch.long)
    return [
        coords,
        rec_types,
        charges,
        waters,
        probes,
        native_types.to(dev).contiguous(),
        lj_global.cpu().contiguous(),
        native_elec.cpu().contiguous(),
        lk_w,
        cell_off,
        cell_idx,
        cell_ori,
        cell_dims,
        origin,
        dims,
        0.5,
        build_lk_ball,
    ]


def test_build_grid_native_input_validation():
    from tmol.score.gridscore.potentials.compiled import build_grid as op

    base_args = _native_build_grid_args(dtype=torch.float64, device="cpu")
    ok = op(*base_args)
    assert len(ok) == 7
    assert all(torch.isfinite(t).all() for t in ok)

    # Representable subnormal/tiny positive spacing is allowed (spacing is only multiplied).
    tiny_args = list(base_args)
    tiny_args[15] = 1e-309
    assert all(torch.isfinite(t).all() for t in op(*tiny_args))

    for bad_spacing in (0.0, -0.5, float("nan"), float("inf")):
        bad = list(base_args)
        bad[15] = bad_spacing
        with pytest.raises(RuntimeError, match="voxel_spacing"):
            op(*bad)

    bad_dims = list(base_args)
    bad_dims[14] = torch.tensor([2, 0, 2], dtype=torch.long)
    with pytest.raises(RuntimeError, match="grid dimensions must be positive"):
        op(*bad_dims)

    bad_waters = list(base_args)
    bad_waters[3] = torch.empty((0, 4, 3), dtype=torch.float64)
    with pytest.raises(RuntimeError, match="receptor_waters"):
        op(*bad_waters)


@pytest.mark.parametrize(
    "bad_spacing", [0.0, -0.5, float("nan"), float("inf"), float("-inf")]
)
def test_grid_geometry_rejects_nonfinite_or_nonpositive_spacing(bad_spacing):
    with pytest.raises(ValueError, match="voxel_spacing"):
        GridGeometry(
            origin=torch.zeros(3),
            dims=(4, 4, 4),
            voxel_spacing=bad_spacing,
            ligand_com=torch.zeros(3),
            max_radius=1.0,
        )


@pytest.mark.parametrize(
    ("dtype", "cutoff"),
    [
        (torch.float32, 3.000159502029419),
        (torch.float64, 3.0000440002200013),
    ],
)
def test_build_grid_exact_cutoff_boundary_and_overflow(dtype, cutoff):
    from tmol.score.gridscore.potentials.compiled import build_grid as op

    # Axial distance == lj_max_dis must keep the neighbor (including bridge and fa_atr).
    cpu_args = _native_build_grid_args(
        dtype=dtype,
        device="cpu",
        coords_xyz=(cutoff, 0.0, 0.0),
        water_xyz=(0.0, 0.0, 0.0),
        lj_max_dis=cutoff,
        lk_weights=(1.0, 1.0, 0.0, 1.0),
        build_lk_ball=True,
    )
    cpu_out = op(*cpu_args)
    assert float(cpu_out[6].item()) == pytest.approx(1.0)
    if torch.cuda.is_available():
        cuda_args = _native_build_grid_args(
            dtype=dtype,
            device="cuda",
            coords_xyz=(cutoff, 0.0, 0.0),
            water_xyz=(0.0, 0.0, 0.0),
            lj_max_dis=cutoff,
            lk_weights=(1.0, 1.0, 0.0, 1.0),
            build_lk_ball=True,
        )
        cuda_out = op(*cuda_args)
        tol = 1e-5 if dtype == torch.float32 else 1e-12
        for actual, expected in zip(cuda_out, cpu_out, strict=True):
            torch.testing.assert_close(actual.cpu(), expected, atol=tol, rtol=tol)

    # Overflowing dist2 with huge finite cutoff must not produce NaN outside cutoff.
    huge = 1e20 if dtype == torch.float32 else 1e155
    for dev in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
        huge_args = _native_build_grid_args(
            dtype=dtype,
            device=dev,
            coords_xyz=(1.1 * huge, 0.0, 0.0),
            lj_max_dis=huge,
            build_lk_ball=False,
        )
        out = op(*huge_args)
        assert all(torch.isfinite(t).all() for t in out)
        assert float(out[0].item()) == 0.0
        assert float(out[1].item()) == pytest.approx(1.0)
        assert float(out[2].item()) == 0.0

    # Short positive cutoff (spline_start < 0) evaluates endpoint instead of zeroing.
    short_cpu = op(
        *_native_build_grid_args(
            dtype=dtype,
            device="cpu",
            coords_xyz=(0.25, 0.0, 0.0),
            lj_max_dis=1.2,
            build_lk_ball=False,
        )
    )
    assert abs(float(short_cpu[2].item())) > 1.0
    if torch.cuda.is_available():
        short_cuda = op(
            *_native_build_grid_args(
                dtype=dtype,
                device="cuda",
                coords_xyz=(0.25, 0.0, 0.0),
                lj_max_dis=1.2,
                build_lk_ball=False,
            )
        )
        tol = 1e-4 if dtype == torch.float32 else 1e-12
        for actual, expected in zip(short_cuda, short_cpu, strict=True):
            torch.testing.assert_close(actual.cpu(), expected, atol=tol, rtol=tol)

    # Short positive cutoffs evaluated at the exact endpoint (dist == max_dis < sigma),
    # including cutoffs where CUDA FP32 dist2 * rsqrt(dist2) rounds down by 1 ULP:
    # LJ and LK fades must both vanish at the endpoint while keeping the bridge.
    expected_rep = (1.0 + 0.55**2) ** (-0.25)
    for ep_cutoff in (0.407, 1.2, 1.5000009536743164):
        for build_lk in (False, True):
            for dev in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
                ep_args = _native_build_grid_args(
                    dtype=dtype,
                    device=dev,
                    coords_xyz=(ep_cutoff, 0.0, 0.0),
                    water_xyz=(0.0, 0.0, 0.0),
                    lj_max_dis=ep_cutoff,
                    lk_weights=(1.0, 1.0, 0.0, 1.0),
                    build_lk_ball=build_lk,
                )
                row = torch.tensor(
                    [[1.85, 0.55, 10.0, 0.2, 0.08, 8.0]], dtype=dtype, device=dev
                )
                ep_args[1] = torch.tensor([0], dtype=torch.long, device=dev)
                ep_args[4] = torch.tensor([0], dtype=torch.long, device=dev)
                ep_args[5] = row
                ep_out = op(*ep_args)
                tol = 1e-6 if dtype == torch.float32 else 1e-12
                assert float(ep_out[1].item()) == pytest.approx(expected_rep, abs=tol)
                assert float(ep_out[0].item()) == pytest.approx(-(0.55**2), abs=tol)
                assert float(ep_out[2].item()) == pytest.approx(0.0, abs=tol)
                if build_lk:
                    assert float(ep_out[6].item()) == pytest.approx(1.0, abs=tol)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="requires at least 2 CUDA devices",
)
def test_build_grid_on_non_default_cuda_device():
    import subprocess
    import sys

    from tmol.score.gridscore.potentials.compiled import (
        interpolate_with_derivatives_scaled,
    )

    pose, database = load_target_pose("cdk2")
    torch.cuda.set_device(0)
    g0 = build_grid(
        pose,
        ["CR", "HC"],
        database,
        voxel_spacing=1.0,
        build_lk_ball=True,
        device=torch.device("cuda:0"),
    )
    g1 = build_grid(
        pose,
        ["CR", "HC"],
        database,
        voxel_spacing=1.0,
        build_lk_ball=True,
        device=torch.device("cuda:1"),
    )
    for name in (
        "fa_atr",
        "fa_rep",
        "fa_sol",
        "fa_elec",
        "lk_ball",
        "lk_ball_water",
        "lk_bridge",
    ):
        t0, t1 = getattr(g0, name), getattr(g1, name)
        assert t1.device == torch.device("cuda:1")
        torch.testing.assert_close(t1.cpu(), t0.cpu(), atol=1e-12, rtol=1e-12)
    assert torch.cuda.current_device() == 0

    # Cross-device scale tensor must be rejected cleanly even with zero points.
    coeffs = torch.zeros((2, 4, 4, 4), dtype=torch.float16, device="cuda:1")
    bad_scales = torch.ones((2,), dtype=torch.float32, device="cuda:0")
    idx = torch.zeros((0, 3), dtype=torch.float32, device="cuda:1")
    gidx = torch.zeros((0,), dtype=torch.long, device="cuda:1")
    with pytest.raises(RuntimeError, match="grid scale tensor"):
        interpolate_with_derivatives_scaled(coeffs, bad_scales, idx, gidx, 1.0)

    # Cold first call on cuda:1 in a fresh process must match CPU and preserve current_device()==0.
    code = "\n".join(
        [
            "import torch",
            "from tmol.score.gridscore.potentials.compiled import build_grid as op",
            "from tmol.tests.score.gridscore.test_gridscore import _native_build_grid_args",
            "cuda_args = _native_build_grid_args(dtype=torch.float64, device='cuda:1', coords_xyz=(2.0, 0.0, 0.0), build_lk_ball=False)",
            "out1 = op(*cuda_args)",
            "assert torch.cuda.current_device() == 0, f'current_device changed to {torch.cuda.current_device()}'",
            "cpu_out = op(*_native_build_grid_args(dtype=torch.float64, device='cpu', coords_xyz=(2.0, 0.0, 0.0), build_lk_ball=False))",
            "for a, b in zip(out1, cpu_out, strict=True):",
            "    torch.testing.assert_close(a.cpu(), b, atol=1e-12, rtol=1e-12)",
            "assert abs(float(out1[0].item())) > 1e-3",
        ]
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


@pytest.mark.parametrize("empty", [False, True])
def test_cell_list_preserves_site_order_across_empty_bins(torch_device, empty):
    from tmol.score.gridscore._common import build_cell_list, cell_grid

    # The two sites in cell 3 are separated in source order. Cell 2 is empty.
    x = torch.tensor([2.5, -0.5, 2.0, 0.25], device=torch_device)
    sites = torch.zeros((4, 6), device=torch_device)[:, ::2]
    sites[:, 0] = x
    source = torch.tensor([11, 19, 3, 7], device=torch_device)
    if empty:
        sites, source = sites[:0], source[:0]
    origin, dims = cell_grid(sites, 1.0)
    offsets, indices = build_cell_list(sites, origin, dims, 1.0, source)
    assert offsets.tolist() == ([0, 0] if empty else [0, 1, 2, 2, 4])
    assert indices.tolist() == ([] if empty else [19, 7, 11, 3])


def test_grid_scorer_cpu_bf16_autocast_and_live_elec_set():
    from tmol.score.gridscore._movable import resolve_ligand_block
    from tmol.score.gridscore.live_lk_ball import build_live_lk_ball_data

    pose, database = load_target_pose("cdk2")
    _setup_scoring_parameters(pose, database)
    lig_coords, lig_types, lig_charges = ligand_scoring_inputs(pose)
    lig_block = resolve_ligand_block(pose, LIGAND_RES_NAME)
    probes = probe_atom_types_from_name3(pose, LIGAND_RES_NAME)
    grids = build_grid(
        pose, probes, database, build_lk_ball=False, voxel_spacing=0.5, device="cpu"
    )
    lk = build_live_lk_ball_data(pose, lig_block, database)
    scorer = GridScorer(
        grids,
        lig_types,
        lig_charges,
        live_lk_ball=lk,
        lk_ball_grid=False,
        device="cpu",
        dtype=torch.float32,
    )
    coords = lig_coords.to(torch.float32).unsqueeze(0).contiguous()
    e_ref, g_ref = scorer.value_and_grad(coords)
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        e_ac, g_ac = scorer.value_and_grad(coords)
    torch.testing.assert_close(e_ac, e_ref, atol=0, rtol=0)
    torch.testing.assert_close(g_ac, g_ref, atol=0, rtol=0)

    scorer.grids.fa_elec_coeffs.set_(torch.zeros_like(scorer.grids.fa_elec_coeffs))
    e_mut, _ = scorer.value_and_grad(coords)
    fresh = GridScorer(
        scorer.grids,
        lig_types,
        lig_charges,
        live_lk_ball=lk,
        lk_ball_grid=False,
        device="cpu",
        dtype=torch.float32,
    )
    e_fresh, _ = fresh.value_and_grad(coords)
    torch.testing.assert_close(e_mut, e_fresh, atol=0, rtol=0)


@pytest.mark.parametrize("missing", ["fa_atr", "fa_rep", "fa_sol", "fa_elec"])
def test_grid_set_rejects_none_base_grid_and_keeps_scorer_helpers_private(missing):
    from tmol.score.gridscore import scorer as scorer_mod

    assert not hasattr(scorer_mod, "validate_ligand_coords")
    geom = GridGeometry(
        origin=torch.zeros(3, dtype=torch.float64),
        dims=(2, 2, 2),
        voxel_spacing=0.5,
        ligand_com=torch.zeros(3, dtype=torch.float64),
        max_radius=1.0,
    )
    fields = {
        "fa_atr": torch.zeros((1, 2, 2, 2), dtype=torch.float64),
        "fa_rep": torch.zeros((1, 2, 2, 2), dtype=torch.float64),
        "fa_sol": torch.zeros((1, 2, 2, 2), dtype=torch.float64),
        "fa_elec": torch.zeros((2, 2, 2), dtype=torch.float64),
    }
    fields[missing] = None
    with pytest.raises(ValueError, match=missing):
        GridSet(
            geometry=geom,
            atom_type_names=("C",),
            atom_type_indices=torch.zeros((1,), dtype=torch.int64),
            **fields,
        )
