#include <tmol/utility/tensor/native_library.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>
#ifdef WITH_CUDA
#include <optional>
#include <tmol/utility/tensor/native_cuda.hh>
#endif

#include <tmol/score/common/counting.hh>
#include <tmol/score/common/device_operations.hh>
#include <tmol/score/gridscore/potentials/bspline_prefilter.hh>
#include <tmol/score/gridscore/potentials/grid_build.hh>
#include <tmol/score/gridscore/potentials/grid_interp_pose_score.hh>
#include <tmol/score/gridscore/potentials/grid_score.hh>
#include <tmol/score/gridscore/potentials/live_hbond.hh>
#include <tmol/score/gridscore/potentials/live_lk_ball.hh>
#include <tmol/utility/function_dispatch/aten.hh>
#include <tmol/utility/tensor/TensorCast.h>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol {
namespace score {
namespace gridscore {
namespace potentials {

using tmol::native::Tensor;
using tmol::score::elec::potentials::ElecGlobalParams;
using tmol::score::ljlk::potentials::LJGlobalParams;

ContextManager interpolation_context;

namespace {

struct ScopedCUDAGuard {
#ifdef WITH_CUDA
  std::optional<tmol::native::CUDAGuard> guard;
  explicit ScopedCUDAGuard(Tensor const& t) {
    if (t.is_cuda()) guard.emplace(t.device());
  }
#else
  explicit ScopedCUDAGuard(Tensor const&) {}
#endif
};

void check_positive_scalar(
    double value, tmol::native::ScalarType dtype, char const* name) {
  bool ok = std::isfinite(value) && value > 0.0;
  if (ok && dtype == tmol::native::ScalarType::Float) {
    float const f = static_cast<float>(value);
    ok = std::isfinite(f) && f > 0.0f;
  }
  TORCH_CHECK(
      ok,
      name,
      " must be finite, positive, and representable in coordinate dtype");
}

// Only offsets inside one channel are narrowed in the CUDA stencil loops.
void check_grid_plane(Tensor const& grid) {
  int64_t const nx = grid.size(1), ny = grid.size(2), nz = grid.size(3);
  TORCH_CHECK(
      nx > 0 && ny > 0 && nz > 0, "grid spatial dimensions must be positive");
  TORCH_CHECK(
      nx <= std::numeric_limits<int>::max() / ny / nz,
      "grid channel exceeds signed 32-bit voxel index range");
}

struct LiveInputs {
  tmol::native::Device device;
  tmol::native::ScalarType dtype;

  explicit LiveInputs(Tensor const& ligand_coords)
      : device(ligand_coords.device()), dtype(ligand_coords.scalar_type()) {
    TORCH_CHECK(
        ligand_coords.dim() == 3 && ligand_coords.size(2) == 3
            && ligand_coords.size(0) > 0 && ligand_coords.size(1) > 0,
        "ligand_coords must have shape [n_poses, n_atoms, 3]");
    TORCH_CHECK(
        ligand_coords.is_contiguous(), "ligand_coords must be contiguous");
  }

  void real(Tensor const& value, char const* name) const {
    TORCH_CHECK(
        value.scalar_type() == dtype, name, " must match coordinate dtype");
    check(value, name);
  }

  void indices(Tensor const& value, char const* name) const {
    TORCH_CHECK(
        value.scalar_type() == tmol::native::ScalarType::Long,
        name,
        " must be int64");
    check(value, name);
  }

  void check(Tensor const& value, char const* name) const {
    TORCH_CHECK(
        value.device() == device, name, " must match coordinate device");
    TORCH_CHECK(value.is_contiguous(), name, " must be contiguous");
  }
};

template <typename T>
T const* host_values(Tensor const& values, int count, char const* name) {
  TORCH_CHECK(
      values.device().is_cpu() && values.is_contiguous()
          && values.numel() == count,
      name,
      " must contain ",
      count,
      " contiguous CPU values");
  return values.data_ptr<T>();
}

template <typename Params>
Params host_parameter(TView<Params, 1, tmol::Device::CPU> values) {
  TORCH_CHECK(values.size(0) == 1, "expected one row of global parameters");
  return values[0];
}

}  // namespace

// In-place mirror-boundary cubic B-spline prefilter along the three spatial
// axes of a contiguous [batch, nx, ny, nz] float64 tensor on CPU or CUDA.
Tensor bspline_prefilter_3d_inplace(Tensor coefficients) {
  ScopedCUDAGuard cuda_guard(coefficients);
  TORCH_CHECK(
      coefficients.dim() == 4,
      "bspline_prefilter_3d_inplace expects a 4D [batch, nx, ny, nz] tensor");
  TORCH_CHECK(
      coefficients.is_contiguous(),
      "bspline_prefilter_3d_inplace requires a contiguous tensor");
  TORCH_CHECK(
      coefficients.scalar_type() == tmol::native::kFloat64,
      "bspline_prefilter_3d_inplace requires float64");
  TORCH_CHECK(
      coefficients.size(1) > 0 && coefficients.size(2) > 0
          && coefficients.size(3) > 0,
      "spatial grid dimensions must be positive");
  if (coefficients.numel() == 0) return coefficients;
  auto const dt = coefficients.device().type();
  if (dt == tmol::native::kCPU) {
    BSplinePrefilterDispatch<common::DeviceOperations, tmol::Device::CPU>::
        prefilter_3d_inplace(
            interpolation_context,
            view_tensor<double, 4, tmol::Device::CPU>(coefficients));
  } else if (dt == tmol::native::kCUDA) {
#ifdef WITH_CUDA
    BSplinePrefilterDispatch<common::DeviceOperations, tmol::Device::CUDA>::
        prefilter_3d_inplace(
            interpolation_context,
            view_tensor<double, 4, tmol::Device::CUDA>(coefficients));
#else
    TORCH_CHECK(false, "CUDA backend not enabled");
#endif
  } else {
    TORCH_CHECK(
        false, "bspline_prefilter_3d_inplace is supported on CPU and CUDA");
  }
  return coefficients;
}

// Receptor-vs-probe grids for every probe atom type, on the device of the
// receptor tensors. Outputs are flattened over space: [probe, nx*ny*nz] and
// [nx*ny*nz]. Cutoff-wide cells (a CSR cell list over the receptor atoms)
// bound the neighbor search; host-side scalars (global parameters, LK-ball
// weights, grid dimensions) are CPU tensors. Without LK-ball the last three
// outputs are omitted.
std::vector<Tensor> build_grid(
    Tensor receptor_coords,
    Tensor receptor_atom_types,
    Tensor receptor_charges,
    Tensor receptor_waters,
    Tensor probe_atom_types,
    Tensor ljlk_type_params,
    Tensor ljlk_global_params,
    Tensor elec_global_params,
    Tensor lk_ball_weights,
    Tensor cell_offsets,
    Tensor cell_indices,
    Tensor cell_origin,
    Tensor cell_dims,
    Tensor origin,
    Tensor dims,
    double voxel_spacing,
    bool build_lk_ball) {
  ScopedCUDAGuard cuda_guard(receptor_coords);
  TORCH_CHECK(
      receptor_coords.dim() == 2 && receptor_coords.size(1) == 3
          && receptor_coords.size(0) > 0 && receptor_coords.is_contiguous()
          && (receptor_coords.scalar_type() == tmol::native::kFloat32
              || receptor_coords.scalar_type() == tmol::native::kFloat64),
      "receptor_coords must be contiguous float32/float64 with shape [n_atoms "
      "> 0, 3]");
  TORCH_CHECK(
      probe_atom_types.dim() == 1 && probe_atom_types.size(0) > 0,
      "at least one probe type is required");
  check_positive_scalar(
      voxel_spacing, receptor_coords.scalar_type(), "voxel_spacing");
  auto const dev = receptor_coords.device();
  auto const real_dtype = receptor_coords.scalar_type();
  int64_t const n_receptor = receptor_coords.size(0);
  int64_t const* dims_ptr = host_values<int64_t>(dims, 3, "dims");
  int64_t const nx = dims_ptr[0], ny = dims_ptr[1], nz = dims_ptr[2];
  int64_t const n_probes = probe_atom_types.size(0);
  TORCH_CHECK(nx > 0 && ny > 0 && nz > 0, "grid dimensions must be positive");
  int64_t const n_voxels = common::checked_count_product(
      common::checked_count_product(nx, ny, "grid dimensions"),
      nz,
      "grid dimensions");
  TORCH_CHECK(
      n_voxels <= (std::numeric_limits<int32_t>::max() - 1) / n_probes,
      "grid dimensions must fit 32-bit work indices");
  TORCH_CHECK(
      receptor_waters.dim() == 3
          && (!build_lk_ball
              || (receptor_waters.size(0) == n_receptor
                  && receptor_waters.size(1) == 4
                  && receptor_waters.size(2) == 3)),
      "LK-Ball requires receptor_waters with shape [n_atoms, 4, 3]");
  auto check_dev_real = [&](Tensor const& t, char const* name) {
    TORCH_CHECK(
        t.device() == dev && t.scalar_type() == real_dtype && t.is_contiguous(),
        name,
        " must be contiguous on the receptor device with matching dtype");
  };
  auto check_dev_i64 = [&](Tensor const& t, char const* name) {
    TORCH_CHECK(
        t.device() == dev && t.scalar_type() == tmol::native::ScalarType::Long
            && t.is_contiguous(),
        name,
        " must be contiguous int64 on the receptor device");
  };
  check_dev_i64(receptor_atom_types, "receptor_atom_types");
  check_dev_real(receptor_charges, "receptor_charges");
  check_dev_real(receptor_waters, "receptor_waters");
  check_dev_i64(probe_atom_types, "probe_atom_types");
  check_dev_real(ljlk_type_params, "ljlk_type_params");
  check_dev_i64(cell_offsets, "cell_offsets");
  check_dev_i64(cell_indices, "cell_indices");
  check_dev_real(cell_origin, "cell_origin");
  check_dev_i64(cell_dims, "cell_dims");
  check_dev_real(origin, "origin");
  TORCH_CHECK(
      receptor_atom_types.dim() == 1
          && receptor_atom_types.size(0) == n_receptor
          && receptor_charges.dim() == 1
          && receptor_charges.size(0) == n_receptor,
      "receptor_atom_types and receptor_charges must have shape [n_atoms]");
  TORCH_CHECK(
      ljlk_type_params.dim() == 2 && ljlk_type_params.size(0) > 0,
      "ljlk_type_params must be a non-empty 2D table");
  TORCH_CHECK(
      cell_offsets.dim() == 1 && cell_offsets.size(0) >= 2
          && cell_indices.dim() == 1,
      "cell_offsets (len >= 2) and cell_indices must be 1D");
  TORCH_CHECK(
      cell_origin.dim() == 1 && cell_origin.size(0) == 3 && cell_dims.dim() == 1
          && cell_dims.size(0) == 3 && origin.dim() == 1 && origin.size(0) == 3,
      "cell_origin, cell_dims, and origin must have shape [3]");
  TORCH_CHECK(
      ljlk_global_params.device().is_cpu() && ljlk_global_params.is_contiguous()
          && ljlk_global_params.scalar_type() == real_dtype
          && ljlk_global_params.dim() == 2 && ljlk_global_params.size(0) == 1
          && elec_global_params.device().is_cpu()
          && elec_global_params.is_contiguous()
          && elec_global_params.scalar_type() == real_dtype
          && elec_global_params.dim() == 2 && elec_global_params.size(0) == 1,
      "global parameter tensors must be contiguous CPU [1, *] tensors matching "
      "receptor dtype");
  auto const* weights =
      host_values<double>(lk_ball_weights, 4, "lk_ball_weights");

  auto options = receptor_coords.options();
  int64_t const lk_probes = build_lk_ball ? n_probes : 0;
  int64_t const lk_voxels = build_lk_ball ? n_voxels : 0;
  Tensor atr = tmol::native::empty({n_probes, n_voxels}, options);
  Tensor rep = tmol::native::empty({n_probes, n_voxels}, options);
  Tensor sol = tmol::native::empty({n_probes, n_voxels}, options);
  Tensor elec_grid = tmol::native::empty({n_voxels}, options);
  Tensor lk_ball = tmol::native::empty({lk_probes, lk_voxels}, options);
  Tensor lk_water = tmol::native::empty({lk_probes, lk_voxels}, options);
  Tensor lk_bridge = tmol::native::empty({lk_probes, lk_voxels}, options);

  TMOL_DISPATCH_FLOATING_DEVICE(
      options, "build_grid", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        GridBuildDispatch<common::DeviceOperations, Dev, Real, int64_t>::build(
            interpolation_context,
            TCAST(receptor_coords),
            TCAST(receptor_atom_types),
            TCAST(receptor_charges),
            TCAST(receptor_waters),
            TCAST(probe_atom_types),
            TCAST(ljlk_type_params),
            host_parameter<LJGlobalParams<Real>>(TCAST(ljlk_global_params)),
            host_parameter<ElecGlobalParams<Real>>(TCAST(elec_global_params)),
            GridBuildLKWeights<Real>{
                Real(weights[0]),
                Real(weights[1]),
                Real(weights[2]),
                Real(weights[3])},
            TCAST(cell_offsets),
            TCAST(cell_indices),
            TCAST(cell_origin),
            TCAST(cell_dims),
            TCAST(origin),
            nx,
            ny,
            nz,
            Real(voxel_spacing),
            build_lk_ball,
            TCAST(atr),
            TCAST(rep),
            TCAST(sol),
            TCAST(lk_ball),
            TCAST(lk_water),
            TCAST(lk_bridge),
            TCAST(elec_grid));
      }));
  if (build_lk_ball) {
    return {atr, rep, sol, elec_grid, lk_ball, lk_water, lk_bridge};
  }
  return {atr, rep, sol, elec_grid};
}

namespace {

template <typename Storage, tmol::Device Dev>
TView<Storage, 4, Dev> view_grid_storage_4d(Tensor const& t) {
  TORCH_CHECK(t.dim() == 4, "grid coefficient tensor must be 4D");
  TORCH_CHECK(t.is_contiguous(), "grid coefficient tensor must be contiguous");
  TORCH_CHECK(
      Dev == t.device().type(), "grid coefficient tensor device mismatch");
  if constexpr (std::is_same_v<Storage, float>) {
    TORCH_CHECK(
        t.scalar_type() == tmol::native::ScalarType::Float,
        "expected float32 grid tensor");
  } else if constexpr (std::is_same_v<Storage, GridHalf>) {
    TORCH_CHECK(
        t.scalar_type() == tmol::native::ScalarType::Half,
        "expected float16 grid tensor");
  } else if constexpr (std::is_same_v<Storage, GridBFloat16>) {
    TORCH_CHECK(
        t.scalar_type() == tmol::native::ScalarType::BFloat16,
        "expected bfloat16 grid tensor");
  } else if constexpr (std::is_same_v<Storage, GridFP8E4M3>) {
    TORCH_CHECK(
        t.scalar_type() == tmol::native::ScalarType::Float8_e4m3fn,
        "expected float8_e4m3fn grid tensor");
  }
  int64_t sizes[4] = {t.size(0), t.size(1), t.size(2), t.size(3)};
  int64_t strides[4] = {t.stride(0), t.stride(1), t.stride(2), t.stride(3)};
  return TView<Storage, 4, Dev>(
      reinterpret_cast<Storage*>(t.data_ptr()), sizes, strides);
}

template <tmol::Device Dev>
TView<float, 1, Dev> view_optional_scale_1d(
    Tensor const& t, Tensor const& grid) {
  if (!t.defined() || t.numel() == 0) return TView<float, 1, Dev>();
  TORCH_CHECK(
      t.dim() == 1 && t.is_contiguous()
          && t.scalar_type() == tmol::native::ScalarType::Float
          && t.device() == grid.device() && t.size(0) == grid.size(0),
      "grid scale tensor must be contiguous 1D float32 on the grid device with "
      "matching channel count");
  int64_t sizes[1] = {t.size(0)};
  int64_t strides[1] = {t.stride(0)};
  return TView<float, 1, Dev>(
      reinterpret_cast<float*>(t.data_ptr()), sizes, strides);
}

inline bool is_low_precision_grid_dtype(tmol::native::ScalarType st) {
  return st == tmol::native::ScalarType::Half
         || st == tmol::native::ScalarType::BFloat16
         || st == tmol::native::ScalarType::Float8_e4m3fn;
}

template <typename T>
struct StorageTag {
  using type = T;
};

template <tmol::Device Dev>
struct DeviceTag {
  static constexpr tmol::Device value = Dev;
};

template <typename Fn>
void dispatch_grid_device_storage(
    tmol::native::DeviceType dt, tmol::native::ScalarType st, Fn&& fn) {
  auto with_dev = [&](auto dev_tag) {
    switch (st) {
      case tmol::native::ScalarType::Float:
        fn(dev_tag, StorageTag<float>{});
        break;
      case tmol::native::ScalarType::Half:
        fn(dev_tag, StorageTag<GridHalf>{});
        break;
      case tmol::native::ScalarType::BFloat16:
        fn(dev_tag, StorageTag<GridBFloat16>{});
        break;
      case tmol::native::ScalarType::Float8_e4m3fn:
        fn(dev_tag, StorageTag<GridFP8E4M3>{});
        break;
      default:
        TORCH_CHECK(
            false,
            "unsupported grid coefficient dtype (expected float32, float16, "
            "bfloat16, or float8_e4m3fn)");
    }
  };
  if (dt == tmol::native::kCPU) {
    with_dev(DeviceTag<tmol::Device::CPU>{});
  } else if (dt == tmol::native::kCUDA) {
#ifdef WITH_CUDA
    with_dev(DeviceTag<tmol::Device::CUDA>{});
#else
    TORCH_CHECK(false, "CUDA backend not enabled");
#endif
  } else {
    TORCH_CHECK(
        false, "low-precision grid storage is supported on CPU and CUDA");
  }
}

void check_interp_inputs(
    Tensor const& coefficients,
    Tensor const& indices,
    Tensor const& grid_indices,
    double out_of_bounds_penalty,
    bool scaled) {
  TORCH_CHECK(
      coefficients.dim() == 4,
      "coefficients must have shape [n_grids, nx, ny, nz]");
  TORCH_CHECK(
      indices.dim() == 2 && indices.size(1) == 3,
      "indices must have shape [n_points, 3]");
  TORCH_CHECK(
      grid_indices.dim() == 1 && grid_indices.size(0) == indices.size(0),
      "grid_indices must have shape [n_points]");
  TORCH_CHECK(
      coefficients.is_contiguous() && indices.is_contiguous()
          && grid_indices.is_contiguous(),
      "interpolation inputs must be contiguous");
  if (scaled) {
    TORCH_CHECK(
        indices.scalar_type() == tmol::native::ScalarType::Float,
        "scaled/low-precision grid interpolation requires float32 indices");
  } else {
    TORCH_CHECK(
        coefficients.scalar_type() == indices.scalar_type(),
        "coefficients and indices must have the same dtype");
  }
  TORCH_CHECK(
      grid_indices.scalar_type() == tmol::native::ScalarType::Long,
      "grid_indices must be int64");
  TORCH_CHECK(
      coefficients.device() == indices.device()
          && coefficients.device() == grid_indices.device(),
      "interpolation inputs must be on the same device");
  TORCH_CHECK(
      coefficients.size(0) > 0, "coefficient dimensions must be positive");
  check_grid_plane(coefficients);
  TORCH_CHECK(
      indices.size(0) <= std::numeric_limits<int>::max(),
      "too many interpolation points");
  TORCH_CHECK(
      std::isfinite(out_of_bounds_penalty) && out_of_bounds_penalty >= 0.0,
      "out_of_bounds_penalty must be finite and nonnegative");
}

}  // namespace

std::tuple<Tensor, Tensor, Tensor, Tensor> interpolate_with_derivatives_scaled(
    Tensor coefficients,
    Tensor scales,
    Tensor indices,
    Tensor grid_indices,
    double out_of_bounds_penalty) {
  ScopedCUDAGuard cuda_guard(indices);
  check_interp_inputs(
      coefficients, indices, grid_indices, out_of_bounds_penalty, true);
  Tensor values, derivatives, penalties, penalty_derivatives;
  dispatch_grid_device_storage(
      indices.device().type(),
      coefficients.scalar_type(),
      [&](auto dev_tag, auto storage_tag) {
        constexpr tmol::Device Dev = decltype(dev_tag)::value;
        using S = typename decltype(storage_tag)::type;
        auto result = GridInterpDispatch<
            common::DeviceOperations,
            Dev,
            float,
            int64_t,
            S,
            true>::
            forward_with_derivatives(
                interpolation_context,
                view_grid_storage_4d<S, Dev>(coefficients),
                view_tensor<Vec<float, 3>, 1, Dev>(indices),
                view_tensor<int64_t, 1, Dev>(grid_indices),
                float(out_of_bounds_penalty),
                view_optional_scale_1d<Dev>(scales, coefficients));
        values = std::get<0>(result).tensor;
        derivatives = std::get<1>(result).tensor;
        penalties = std::get<2>(result).tensor;
        penalty_derivatives = std::get<3>(result).tensor;
      });
  return std::make_tuple(values, derivatives, penalties, penalty_derivatives);
}

std::tuple<Tensor, Tensor, Tensor, Tensor> interpolate_with_derivatives(
    Tensor coefficients,
    Tensor indices,
    Tensor grid_indices,
    double out_of_bounds_penalty) {
  if (is_low_precision_grid_dtype(coefficients.scalar_type())) {
    return interpolate_with_derivatives_scaled(
        coefficients, Tensor(), indices, grid_indices, out_of_bounds_penalty);
  }
  ScopedCUDAGuard cuda_guard(coefficients);
  check_interp_inputs(
      coefficients, indices, grid_indices, out_of_bounds_penalty, false);
  Tensor values, derivatives, penalties, penalty_derivatives;
  TMOL_DISPATCH_FLOATING_DEVICE(
      coefficients.options(), "grid_interp_derivatives", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        constexpr bool kHasScales = std::is_same_v<Real, float>;
        auto result = GridInterpDispatch<
            common::DeviceOperations,
            Dev,
            Real,
            int64_t,
            Real,
            kHasScales>::
            forward_with_derivatives(
                interpolation_context,
                TCAST(coefficients),
                TCAST(indices),
                TCAST(grid_indices),
                Real(out_of_bounds_penalty));
        values = std::get<0>(result).tensor;
        derivatives = std::get<1>(result).tensor;
        penalties = std::get<2>(result).tensor;
        penalty_derivatives = std::get<3>(result).tensor;
      }));
  return std::make_tuple(values, derivatives, penalties, penalty_derivatives);
}

static void check_live_hbond_inputs(
    Tensor const& ligand_coords,
    Tensor const& ligand_donor_atoms,
    Tensor const& ligand_donor_types,
    Tensor const& ligand_acceptor_atoms,
    Tensor const& ligand_acceptor_types,
    Tensor const& receptor_donors,
    Tensor const& receptor_donor_types,
    Tensor const& receptor_acceptors,
    Tensor const& receptor_acceptor_types,
    Tensor const& cell_origin,
    Tensor const& cell_dims,
    Tensor const& receptor_donor_cell_offsets,
    Tensor const& receptor_donor_cell_indices,
    Tensor const& receptor_acceptor_cell_offsets,
    Tensor const& receptor_acceptor_cell_indices,
    Tensor const& pair_params,
    Tensor const& pair_polynomials,
    Tensor const& global_params) {
  LiveInputs inputs(ligand_coords);
  inputs.real(receptor_donors, "receptor_donors");
  inputs.real(receptor_acceptors, "receptor_acceptors");
  inputs.real(cell_origin, "cell_origin");
  inputs.real(pair_params, "pair_params");
  inputs.real(global_params, "global_params");
  TORCH_CHECK(
      pair_polynomials.device() == inputs.device
          && pair_polynomials.scalar_type() == tmol::native::kFloat64
          && pair_polynomials.is_contiguous(),
      "pair_polynomials must be contiguous float64 on the coordinate device");
  inputs.indices(ligand_donor_atoms, "ligand_donor_atoms");
  inputs.indices(ligand_donor_types, "ligand_donor_types");
  inputs.indices(ligand_acceptor_atoms, "ligand_acceptor_atoms");
  inputs.indices(ligand_acceptor_types, "ligand_acceptor_types");
  inputs.indices(receptor_donor_types, "receptor_donor_types");
  inputs.indices(receptor_acceptor_types, "receptor_acceptor_types");
  inputs.indices(cell_dims, "cell_dims");
  inputs.indices(receptor_donor_cell_offsets, "receptor_donor_cell_offsets");
  inputs.indices(receptor_donor_cell_indices, "receptor_donor_cell_indices");
  inputs.indices(
      receptor_acceptor_cell_offsets, "receptor_acceptor_cell_offsets");
  inputs.indices(
      receptor_acceptor_cell_indices, "receptor_acceptor_cell_indices");

  TORCH_CHECK(
      ligand_donor_atoms.dim() == 3 && ligand_donor_atoms.size(2) == 2
          && ligand_donor_types.dim() == 2
          && ligand_donor_types.size(0) == ligand_donor_atoms.size(0)
          && ligand_donor_types.size(1) == ligand_donor_atoms.size(1),
      "ligand donor arrays have inconsistent shapes");
  TORCH_CHECK(
      ligand_acceptor_atoms.dim() == 3 && ligand_acceptor_atoms.size(2) == 3
          && ligand_acceptor_types.dim() == 2
          && ligand_acceptor_types.size(0) == ligand_acceptor_atoms.size(0)
          && ligand_acceptor_types.size(1) == ligand_acceptor_atoms.size(1),
      "ligand acceptor arrays have inconsistent shapes");
  TORCH_CHECK(
      ligand_donor_types.size(0) > 0
          && ligand_acceptor_types.size(0) == ligand_donor_types.size(0)
          && ligand_coords.size(0) % ligand_donor_types.size(0) == 0,
      "ligand site tables need one row per pool pose, dividing the batch");
  TORCH_CHECK(
      receptor_donors.dim() == 3 && receptor_donors.size(1) == 2
          && receptor_donors.size(2) == 3 && receptor_donor_types.dim() == 1
          && receptor_donor_types.size(0) == receptor_donors.size(0),
      "receptor donor arrays have inconsistent shapes");
  TORCH_CHECK(
      receptor_acceptors.dim() == 3 && receptor_acceptors.size(1) == 3
          && receptor_acceptors.size(2) == 3
          && receptor_acceptor_types.dim() == 1
          && receptor_acceptor_types.size(0) == receptor_acceptors.size(0),
      "receptor acceptor arrays have inconsistent shapes");
  TORCH_CHECK(
      cell_origin.dim() == 1 && cell_origin.size(0) == 3 && cell_dims.dim() == 1
          && cell_dims.size(0) == 3,
      "cell origin and dimensions must have shape [3]");
  TORCH_CHECK(
      pair_params.dim() == 3 && pair_params.size(2) == 3
          && pair_polynomials.dim() == 3 && pair_polynomials.size(2) == 48
          && pair_polynomials.size(0) == pair_params.size(0)
          && pair_polynomials.size(1) == pair_params.size(1),
      "hbond pair parameter tables have inconsistent shapes");
  TORCH_CHECK(
      global_params.dim() == 2 && global_params.size(0) == 1
          && global_params.size(1) == 6,
      "global_params must have shape [1, 6]");
  TORCH_CHECK(
      ligand_coords.size(0) <= std::numeric_limits<int>::max()
          && ligand_coords.size(1) <= std::numeric_limits<int>::max(),
      "live hbond dimensions exceed kernel integer range");

  int64_t const n_cells = receptor_donor_cell_offsets.size(0) - 1;
  TORCH_CHECK(
      receptor_donor_cell_offsets.dim() == 1 && n_cells > 0
          && receptor_acceptor_cell_offsets.dim() == 1
          && receptor_acceptor_cell_offsets.size(0) == n_cells + 1,
      "receptor cell offset arrays must have matching positive lengths");
  TORCH_CHECK(
      receptor_donor_cell_indices.dim() == 1
          && receptor_donor_cell_indices.size(0) == receptor_donors.size(0)
          && receptor_acceptor_cell_indices.dim() == 1
          && receptor_acceptor_cell_indices.size(0)
                 == receptor_acceptors.size(0),
      "cell index arrays must contain every receptor site once");
}

std::tuple<Tensor, Tensor> live_hbond(
    Tensor ligand_coords,
    Tensor ligand_donor_atoms,
    Tensor ligand_donor_types,
    Tensor ligand_acceptor_atoms,
    Tensor ligand_acceptor_types,
    Tensor receptor_donors,
    Tensor receptor_donor_types,
    Tensor receptor_acceptors,
    Tensor receptor_acceptor_types,
    Tensor cell_origin,
    Tensor cell_dims,
    Tensor receptor_donor_cell_offsets,
    Tensor receptor_donor_cell_indices,
    Tensor receptor_acceptor_cell_offsets,
    Tensor receptor_acceptor_cell_indices,
    Tensor pair_params,
    Tensor pair_polynomials,
    Tensor global_params) {
  ScopedCUDAGuard cuda_guard(ligand_coords);
  check_live_hbond_inputs(
      ligand_coords,
      ligand_donor_atoms,
      ligand_donor_types,
      ligand_acceptor_atoms,
      ligand_acceptor_types,
      receptor_donors,
      receptor_donor_types,
      receptor_acceptors,
      receptor_acceptor_types,
      cell_origin,
      cell_dims,
      receptor_donor_cell_offsets,
      receptor_donor_cell_indices,
      receptor_acceptor_cell_offsets,
      receptor_acceptor_cell_indices,
      pair_params,
      pair_polynomials,
      global_params);

  Tensor energies;
  Tensor gradients;
  TMOL_DISPATCH_FLOATING_DEVICE(
      ligand_coords.options(), "live_hbond", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        auto result =
            LiveHBondDispatch<common::DeviceOperations, Dev, Real, int64_t>::
                forward(
                    interpolation_context,
                    TCAST(ligand_coords),
                    TCAST(ligand_donor_atoms),
                    TCAST(ligand_donor_types),
                    TCAST(ligand_acceptor_atoms),
                    TCAST(ligand_acceptor_types),
                    TCAST(receptor_donors),
                    TCAST(receptor_donor_types),
                    TCAST(receptor_acceptors),
                    TCAST(receptor_acceptor_types),
                    TCAST(cell_origin),
                    TCAST(cell_dims),
                    TCAST(receptor_donor_cell_offsets),
                    TCAST(receptor_donor_cell_indices),
                    TCAST(receptor_acceptor_cell_offsets),
                    TCAST(receptor_acceptor_cell_indices),
                    TCAST(pair_params),
                    TCAST(pair_polynomials),
                    TCAST(global_params));
        energies = std::get<0>(result).tensor;
        gradients = std::get<1>(result).tensor;
      }));
  return std::make_tuple(energies, gradients);
}

Tensor live_hbond_energy(
    Tensor ligand_coords,
    Tensor ligand_donor_atoms,
    Tensor ligand_donor_types,
    Tensor ligand_acceptor_atoms,
    Tensor ligand_acceptor_types,
    Tensor receptor_donors,
    Tensor receptor_donor_types,
    Tensor receptor_acceptors,
    Tensor receptor_acceptor_types,
    Tensor cell_origin,
    Tensor cell_dims,
    Tensor receptor_donor_cell_offsets,
    Tensor receptor_donor_cell_indices,
    Tensor receptor_acceptor_cell_offsets,
    Tensor receptor_acceptor_cell_indices,
    Tensor pair_params,
    Tensor pair_polynomials,
    Tensor global_params) {
  ScopedCUDAGuard cuda_guard(ligand_coords);
  check_live_hbond_inputs(
      ligand_coords,
      ligand_donor_atoms,
      ligand_donor_types,
      ligand_acceptor_atoms,
      ligand_acceptor_types,
      receptor_donors,
      receptor_donor_types,
      receptor_acceptors,
      receptor_acceptor_types,
      cell_origin,
      cell_dims,
      receptor_donor_cell_offsets,
      receptor_donor_cell_indices,
      receptor_acceptor_cell_offsets,
      receptor_acceptor_cell_indices,
      pair_params,
      pair_polynomials,
      global_params);

  Tensor energies;
  TMOL_DISPATCH_FLOATING_DEVICE(
      ligand_coords.options(), "live_hbond_energy", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        auto result =
            LiveHBondDispatch<common::DeviceOperations, Dev, Real, int64_t>::
                forward_energy(
                    interpolation_context,
                    TCAST(ligand_coords),
                    TCAST(ligand_donor_atoms),
                    TCAST(ligand_donor_types),
                    TCAST(ligand_acceptor_atoms),
                    TCAST(ligand_acceptor_types),
                    TCAST(receptor_donors),
                    TCAST(receptor_donor_types),
                    TCAST(receptor_acceptors),
                    TCAST(receptor_acceptor_types),
                    TCAST(cell_origin),
                    TCAST(cell_dims),
                    TCAST(receptor_donor_cell_offsets),
                    TCAST(receptor_donor_cell_indices),
                    TCAST(receptor_acceptor_cell_offsets),
                    TCAST(receptor_acceptor_cell_indices),
                    TCAST(pair_params),
                    TCAST(pair_polynomials),
                    TCAST(global_params));
        energies = result.tensor;
      }));
  return energies;
}

static void check_live_lk_ball_inputs(
    Tensor const& ligand_coords,
    Tensor const& ligand_atom_params,
    Tensor const& ligand_heavy_atoms,
    Tensor const& ligand_polar_atoms,
    Tensor const& ligand_atom_to_polar,
    Tensor const& ligand_water_kinds,
    Tensor const& ligand_water_atoms,
    Tensor const& ligand_water_params,
    Tensor const& ligand_water_is_ring,
    Tensor const& receptor_coords,
    Tensor const& receptor_params,
    Tensor const& receptor_waters,
    Tensor const& cell_origin,
    Tensor const& cell_dims,
    Tensor const& receptor_cell_offsets,
    Tensor const& receptor_cell_indices,
    Tensor const& receptor_polar_cell_offsets,
    Tensor const& receptor_polar_cell_indices,
    Tensor const& global_params) {
  LiveInputs inputs(ligand_coords);
  inputs.real(ligand_atom_params, "ligand_atom_params");
  inputs.real(ligand_water_params, "ligand_water_params");
  inputs.real(receptor_coords, "receptor_coords");
  inputs.real(receptor_params, "receptor_params");
  inputs.real(receptor_waters, "receptor_waters");
  inputs.real(cell_origin, "cell_origin");
  inputs.real(global_params, "global_params");
  inputs.indices(ligand_heavy_atoms, "ligand_heavy_atoms");
  inputs.indices(ligand_polar_atoms, "ligand_polar_atoms");
  inputs.indices(ligand_atom_to_polar, "ligand_atom_to_polar");
  inputs.indices(ligand_water_kinds, "ligand_water_kinds");
  inputs.indices(ligand_water_atoms, "ligand_water_atoms");
  inputs.indices(ligand_water_is_ring, "ligand_water_is_ring");
  inputs.indices(cell_dims, "cell_dims");
  inputs.indices(receptor_cell_offsets, "receptor_cell_offsets");
  inputs.indices(receptor_cell_indices, "receptor_cell_indices");
  inputs.indices(receptor_polar_cell_offsets, "receptor_polar_cell_offsets");
  inputs.indices(receptor_polar_cell_indices, "receptor_polar_cell_indices");

  int64_t const n_atoms = ligand_coords.size(1);
  // Ligand tables are [table pose, ...]; batch pose p reads row p % rows.
  int64_t const n_tables = ligand_atom_params.size(0);
  int64_t const n_ligand_polar =
      ligand_polar_atoms.dim() == 2 ? ligand_polar_atoms.size(1) : -1;
  int64_t const n_receptor = receptor_coords.size(0);
  TORCH_CHECK(
      ligand_atom_params.dim() == 3 && ligand_atom_params.size(1) == n_atoms
          && ligand_atom_params.size(2) == 5,
      "ligand_atom_params must have shape [table pose, n_atoms, 5]");
  TORCH_CHECK(
      n_tables > 0 && ligand_coords.size(0) % n_tables == 0,
      "ligand LK-ball tables need one row per pool pose, dividing the batch");
  TORCH_CHECK(
      ligand_heavy_atoms.dim() == 2 && ligand_polar_atoms.dim() == 2
          && ligand_atom_to_polar.dim() == 2
          && ligand_heavy_atoms.size(0) == n_tables
          && ligand_polar_atoms.size(0) == n_tables
          && ligand_atom_to_polar.size(0) == n_tables
          && ligand_atom_to_polar.size(1) == n_atoms,
      "ligand atom index arrays have inconsistent shapes");
  TORCH_CHECK(
      ligand_water_kinds.dim() == 3 && ligand_water_kinds.size(0) == n_tables
          && ligand_water_kinds.size(1) == n_ligand_polar
          && ligand_water_kinds.size(2) == 4 && ligand_water_atoms.dim() == 4
          && ligand_water_atoms.size(0) == n_tables
          && ligand_water_atoms.size(1) == n_ligand_polar
          && ligand_water_atoms.size(2) == 4 && ligand_water_atoms.size(3) == 3
          && ligand_water_params.dim() == 4
          && ligand_water_params.sizes() == ligand_water_atoms.sizes()
          && ligand_water_is_ring.dim() == 3
          && ligand_water_is_ring.sizes() == ligand_water_kinds.sizes(),
      "ligand water arrays have inconsistent shapes");
  TORCH_CHECK(
      receptor_coords.dim() == 2 && receptor_coords.size(1) == 3
          && n_receptor > 0 && receptor_params.dim() == 2
          && receptor_params.size(0) == n_receptor
          && receptor_params.size(1) == 5 && receptor_waters.dim() == 3
          && receptor_waters.size(0) == n_receptor
          && receptor_waters.size(1) == 4 && receptor_waters.size(2) == 3,
      "receptor LK-ball arrays have inconsistent shapes");
  TORCH_CHECK(
      cell_origin.dim() == 1 && cell_origin.size(0) == 3 && cell_dims.dim() == 1
          && cell_dims.size(0) == 3,
      "cell origin and dimensions must have shape [3]");
  int64_t const n_cells = receptor_cell_offsets.size(0) - 1;
  TORCH_CHECK(
      receptor_cell_offsets.dim() == 1 && n_cells > 0
          && receptor_polar_cell_offsets.dim() == 1
          && receptor_polar_cell_offsets.size(0) == n_cells + 1,
      "receptor cell offset arrays must have matching positive lengths");
  TORCH_CHECK(
      receptor_cell_indices.dim() == 1
          && receptor_cell_indices.size(0) == n_receptor
          && receptor_polar_cell_indices.dim() == 1,
      "receptor cell index arrays have inconsistent shapes");
  TORCH_CHECK(
      global_params.dim() == 2 && global_params.size(0) == 1
          && global_params.size(1) == 5,
      "global_params must have shape [1, 5]");
  TORCH_CHECK(
      ligand_coords.size(0) <= std::numeric_limits<int>::max()
          && n_atoms <= std::numeric_limits<int>::max()
          && n_ligand_polar <= std::numeric_limits<int>::max(),
      "live LK-ball dimensions exceed kernel integer range");
}

std::tuple<Tensor, Tensor> live_lk_ball(
    Tensor ligand_coords,
    Tensor ligand_atom_params,
    Tensor ligand_heavy_atoms,
    Tensor ligand_polar_atoms,
    Tensor ligand_atom_to_polar,
    Tensor ligand_water_kinds,
    Tensor ligand_water_atoms,
    Tensor ligand_water_params,
    Tensor ligand_water_is_ring,
    Tensor receptor_coords,
    Tensor receptor_params,
    Tensor receptor_waters,
    Tensor cell_origin,
    Tensor cell_dims,
    Tensor receptor_cell_offsets,
    Tensor receptor_cell_indices,
    Tensor receptor_polar_cell_offsets,
    Tensor receptor_polar_cell_indices,
    Tensor global_params,
    bool use_cell_list) {
  ScopedCUDAGuard cuda_guard(ligand_coords);
  check_live_lk_ball_inputs(
      ligand_coords,
      ligand_atom_params,
      ligand_heavy_atoms,
      ligand_polar_atoms,
      ligand_atom_to_polar,
      ligand_water_kinds,
      ligand_water_atoms,
      ligand_water_params,
      ligand_water_is_ring,
      receptor_coords,
      receptor_params,
      receptor_waters,
      cell_origin,
      cell_dims,
      receptor_cell_offsets,
      receptor_cell_indices,
      receptor_polar_cell_offsets,
      receptor_polar_cell_indices,
      global_params);

  Tensor energies;
  Tensor gradients;
  TMOL_DISPATCH_FLOATING_DEVICE(
      ligand_coords.options(), "live_lk_ball", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        auto result =
            LiveLKBallDispatch<common::DeviceOperations, Dev, Real, int64_t>::
                forward(
                    interpolation_context,
                    TCAST(ligand_coords),
                    TCAST(ligand_atom_params),
                    TCAST(ligand_heavy_atoms),
                    TCAST(ligand_polar_atoms),
                    TCAST(ligand_atom_to_polar),
                    TCAST(ligand_water_kinds),
                    TCAST(ligand_water_atoms),
                    TCAST(ligand_water_params),
                    TCAST(ligand_water_is_ring),
                    TCAST(receptor_coords),
                    TCAST(receptor_params),
                    TCAST(receptor_waters),
                    TCAST(cell_origin),
                    TCAST(cell_dims),
                    TCAST(receptor_cell_offsets),
                    TCAST(receptor_cell_indices),
                    TCAST(receptor_polar_cell_offsets),
                    TCAST(receptor_polar_cell_indices),
                    TCAST(global_params),
                    use_cell_list);
        energies = std::get<0>(result).tensor;
        gradients = std::get<1>(result).tensor;
      }));
  return std::make_tuple(energies, gradients);
}

Tensor live_lk_ball_energy(
    Tensor ligand_coords,
    Tensor ligand_atom_params,
    Tensor ligand_heavy_atoms,
    Tensor ligand_polar_atoms,
    Tensor ligand_atom_to_polar,
    Tensor ligand_water_kinds,
    Tensor ligand_water_atoms,
    Tensor ligand_water_params,
    Tensor ligand_water_is_ring,
    Tensor receptor_coords,
    Tensor receptor_params,
    Tensor receptor_waters,
    Tensor cell_origin,
    Tensor cell_dims,
    Tensor receptor_cell_offsets,
    Tensor receptor_cell_indices,
    Tensor receptor_polar_cell_offsets,
    Tensor receptor_polar_cell_indices,
    Tensor global_params,
    bool use_cell_list) {
  ScopedCUDAGuard cuda_guard(ligand_coords);
  check_live_lk_ball_inputs(
      ligand_coords,
      ligand_atom_params,
      ligand_heavy_atoms,
      ligand_polar_atoms,
      ligand_atom_to_polar,
      ligand_water_kinds,
      ligand_water_atoms,
      ligand_water_params,
      ligand_water_is_ring,
      receptor_coords,
      receptor_params,
      receptor_waters,
      cell_origin,
      cell_dims,
      receptor_cell_offsets,
      receptor_cell_indices,
      receptor_polar_cell_offsets,
      receptor_polar_cell_indices,
      global_params);

  Tensor energies;
  TMOL_DISPATCH_FLOATING_DEVICE(
      ligand_coords.options(), "live_lk_ball_energy", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        auto result =
            LiveLKBallDispatch<common::DeviceOperations, Dev, Real, int64_t>::
                forward_energy(
                    interpolation_context,
                    TCAST(ligand_coords),
                    TCAST(ligand_atom_params),
                    TCAST(ligand_heavy_atoms),
                    TCAST(ligand_polar_atoms),
                    TCAST(ligand_atom_to_polar),
                    TCAST(ligand_water_kinds),
                    TCAST(ligand_water_atoms),
                    TCAST(ligand_water_params),
                    TCAST(ligand_water_is_ring),
                    TCAST(receptor_coords),
                    TCAST(receptor_params),
                    TCAST(receptor_waters),
                    TCAST(cell_origin),
                    TCAST(cell_dims),
                    TCAST(receptor_cell_offsets),
                    TCAST(receptor_cell_indices),
                    TCAST(receptor_polar_cell_offsets),
                    TCAST(receptor_polar_cell_indices),
                    TCAST(global_params),
                    use_cell_list);
        energies = result.tensor;
      }));
  return energies;
}

static void check_grid_layout(std::initializer_list<Tensor const*> grids) {
  auto const& first = **grids.begin();
  for (auto grid : grids) {
    TORCH_CHECK(grid->dim() == 4, "grid coefficients must be 4D");
    TORCH_CHECK(grid->is_contiguous(), "grid coefficients must be contiguous");
    TORCH_CHECK(
        grid->size(1) == first.size(1) && grid->size(2) == first.size(2)
            && grid->size(3) == first.size(3),
        "grid spatial dimensions must match");
  }
  check_grid_plane(first);
}

static void check_atom_grid_inputs(
    Tensor const& coords,
    Tensor const& grid_atoms,
    Tensor const& atom_types,
    Tensor const& charges,
    Tensor const& atr,
    Tensor const& rep,
    Tensor const& sol,
    Tensor const& elec,
    Tensor const& lk_ball,
    Tensor const& origin,
    Tensor const& weights,
    bool scaled,
    std::initializer_list<Tensor const*> scales = {}) {
  check_grid_layout({&atr, &rep, &sol, &elec, &lk_ball});
  TORCH_CHECK(
      coords.dim() == 3 && coords.size(2) == 3 && coords.is_contiguous(),
      "coords must be a contiguous [n_poses, n_atoms, 3] tensor");
  TORCH_CHECK(
      grid_atoms.dim() == 1 && grid_atoms.is_contiguous(),
      "grid_atoms must be a contiguous 1D tensor");
  TORCH_CHECK(
      atom_types.is_contiguous() && charges.is_contiguous(),
      "atom_types and charges must be contiguous");
  TORCH_CHECK(
      origin.dim() == 1 && origin.size(0) == 3 && origin.is_contiguous(),
      "origin must be a contiguous [3] tensor");
  TORCH_CHECK(
      weights.dim() == 1 && weights.size(0) >= 4 && weights.is_contiguous(),
      "weights must be a contiguous 1D tensor of at least 4 elements");
  int64_t const n_types = atr.size(0);
  TORCH_CHECK(
      n_types > 0 && rep.size(0) == n_types && sol.size(0) == n_types
          && elec.size(0) == 1
          && (lk_ball.size(0) == 0 || lk_ball.size(0) == n_types),
      "atom coefficient grids have incompatible channel counts");
  auto const dev = coords.device();
  for (auto input :
       {&grid_atoms,
        &atom_types,
        &charges,
        &atr,
        &rep,
        &sol,
        &elec,
        &lk_ball,
        &origin,
        &weights}) {
    TORCH_CHECK(input->device() == dev, "atom grid input device mismatch");
  }
  for (auto scale : scales) {
    if (scale->defined()) {
      TORCH_CHECK(
          scale->device() == dev, "atom grid scale tensor device mismatch");
    }
  }
  if (scaled) {
    TORCH_CHECK(
        coords.scalar_type() == tmol::native::ScalarType::Float,
        "scaled/low-precision grid_score_atoms requires float32 coords");
    auto const st = atr.scalar_type();
    TORCH_CHECK(
        rep.scalar_type() == st && sol.scalar_type() == st
            && elec.scalar_type() == st && lk_ball.scalar_type() == st,
        "all coefficient grids must share the same storage dtype");
  }
  TORCH_CHECK(
      atom_types.dim() == 2 && charges.dim() == 2
          && atom_types.size(0) == charges.size(0)
          && atom_types.size(1) == grid_atoms.size(0)
          && charges.size(1) == grid_atoms.size(0),
      "atom_types and charges must have shape [table pose, grid atom]");
  TORCH_CHECK(
      atom_types.size(0) > 0 && coords.size(0) % atom_types.size(0) == 0,
      "grid atom tables need one row per pool pose, dividing the batch");
  constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
  TORCH_CHECK(
      coords.size(0) <= kMaxInt && coords.size(1) <= kMaxInt
          && grid_atoms.size(0) <= kMaxInt && n_types <= kMaxInt
          && (grid_atoms.size(0) == 0
              || coords.size(0) <= kMaxInt / grid_atoms.size(0)),
      "grid_score_atoms dimensions exceed kernel integer range");
}

static void check_water_grid_inputs(
    Tensor const& coords,
    Tensor const& polar_atoms,
    Tensor const& water_kinds,
    Tensor const& water_atoms,
    Tensor const& water_params,
    Tensor const& water_is_ring,
    Tensor const& polar_types,
    Tensor const& water_grid,
    Tensor const& bridge_grid,
    Tensor const& origin,
    bool bridge_enabled,
    Tensor const& energy,
    Tensor const& gradient,
    bool scaled,
    std::initializer_list<Tensor const*> scales = {}) {
  check_grid_layout({&water_grid, &bridge_grid});
  TORCH_CHECK(
      coords.dim() == 3 && coords.size(2) == 3 && coords.is_contiguous(),
      "coords must be a contiguous [n_poses, n_atoms, 3] tensor");
  TORCH_CHECK(
      origin.dim() == 1 && origin.size(0) == 3 && origin.is_contiguous(),
      "origin must be a contiguous [3] tensor");
  TORCH_CHECK(
      energy.dim() == 1 && energy.size(0) == coords.size(0)
          && energy.is_contiguous()
          && energy.scalar_type() == coords.scalar_type(),
      "energy must be a contiguous [n_poses] tensor matching coords dtype");
  if (gradient.defined()) {
    TORCH_CHECK(
        gradient.dim() == 3 && gradient.sizes() == coords.sizes()
            && gradient.is_contiguous()
            && gradient.scalar_type() == coords.scalar_type(),
        "gradient must be a contiguous tensor matching coords shape and dtype");
  }
  TORCH_CHECK(
      water_grid.size(0) > 0
          && (!bridge_enabled || bridge_grid.size(0) == water_grid.size(0)),
      "water and bridge coefficient grids have incompatible channel counts");
  auto const dev = coords.device();
  for (auto input :
       {&polar_atoms,
        &water_kinds,
        &water_atoms,
        &water_params,
        &water_is_ring,
        &polar_types,
        &water_grid,
        &bridge_grid,
        &origin,
        &energy}) {
    TORCH_CHECK(input->device() == dev, "water grid input device mismatch");
    TORCH_CHECK(input->is_contiguous(), "water grid inputs must be contiguous");
  }
  if (gradient.defined()) {
    TORCH_CHECK(
        gradient.device() == dev, "water grid gradient device mismatch");
  }
  for (auto scale : scales) {
    if (scale->defined()) {
      TORCH_CHECK(
          scale->device() == dev, "water grid scale tensor device mismatch");
    }
  }
  if (scaled) {
    TORCH_CHECK(
        coords.scalar_type() == tmol::native::ScalarType::Float,
        "scaled/low-precision grid_score_waters requires float32 coords");
    TORCH_CHECK(
        bridge_grid.scalar_type() == water_grid.scalar_type(),
        "water_grid and bridge_grid must share the same storage dtype");
  }
  int64_t const n_tables = water_kinds.size(0);
  int64_t const n_polar = polar_atoms.dim() == 2 ? polar_atoms.size(1) : -1;
  TORCH_CHECK(
      polar_atoms.dim() == 2 && polar_types.dim() == 2 && water_kinds.dim() == 3
          && water_atoms.dim() == 4 && water_params.dim() == 4
          && water_is_ring.dim() == 3,
      "grid LK-ball water tables must carry a leading table-pose axis");
  TORCH_CHECK(
      polar_atoms.size(0) == n_tables && polar_types.size(0) == n_tables
          && water_atoms.size(0) == n_tables && water_params.size(0) == n_tables
          && water_is_ring.size(0) == n_tables && polar_types.size(1) == n_polar
          && water_kinds.size(1) == n_polar && water_atoms.size(1) == n_polar
          && water_params.size(1) == n_polar && water_is_ring.size(1) == n_polar
          && water_kinds.size(2) == 4 && water_atoms.size(2) == 4
          && water_atoms.size(3) == 3 && water_params.size(2) == 4
          && water_params.size(3) == 3 && water_is_ring.size(2) == 4,
      "grid LK-ball water tables have inconsistent shapes");
  TORCH_CHECK(
      n_tables > 0 && coords.size(0) % n_tables == 0,
      "grid LK-ball tables need one row per pool pose, dividing the batch");
  constexpr int64_t kMaxInt = std::numeric_limits<int>::max();
  TORCH_CHECK(
      coords.size(0) <= kMaxInt && coords.size(1) <= kMaxInt
          && water_grid.size(0) <= kMaxInt && n_polar <= kMaxInt / 4
          && (n_polar == 0 || coords.size(0) <= kMaxInt / (n_polar * 4)),
      "grid_score_waters dimensions exceed kernel integer range");
}

std::tuple<Tensor, Tensor> grid_score_atoms_scaled(
    Tensor coords,
    Tensor grid_atoms,
    Tensor atom_types,
    Tensor charges,
    Tensor atr,
    Tensor rep,
    Tensor sol,
    Tensor elec,
    Tensor lk_ball,
    Tensor atr_scale,
    Tensor rep_scale,
    Tensor sol_scale,
    Tensor elec_scale,
    Tensor lk_ball_scale,
    Tensor origin,
    double voxel_spacing,
    Tensor weights,
    double out_of_bounds_penalty) {
  ScopedCUDAGuard cuda_guard(coords);
  check_atom_grid_inputs(
      coords,
      grid_atoms,
      atom_types,
      charges,
      atr,
      rep,
      sol,
      elec,
      lk_ball,
      origin,
      weights,
      true,
      {&atr_scale, &rep_scale, &sol_scale, &elec_scale, &lk_ball_scale});
  Tensor energy, gradient;
  dispatch_grid_device_storage(
      coords.device().type(),
      atr.scalar_type(),
      [&](auto dev_tag, auto storage_tag) {
        constexpr tmol::Device Dev = decltype(dev_tag)::value;
        using S = typename decltype(storage_tag)::type;
        auto result = GridScoreDispatch<
            common::DeviceOperations,
            Dev,
            float,
            int64_t,
            S,
            true>::
            atoms(
                interpolation_context,
                view_tensor<GridVec<float, 3>, 2, Dev>(coords),
                view_tensor<int64_t, 1, Dev>(grid_atoms),
                view_tensor<int64_t, 2, Dev>(atom_types),
                view_tensor<float, 2, Dev>(charges),
                view_grid_storage_4d<S, Dev>(atr),
                view_grid_storage_4d<S, Dev>(rep),
                view_grid_storage_4d<S, Dev>(sol),
                view_grid_storage_4d<S, Dev>(elec),
                view_grid_storage_4d<S, Dev>(lk_ball),
                view_tensor<float, 1, Dev>(origin),
                float(voxel_spacing),
                view_tensor<float, 1, Dev>(weights),
                float(out_of_bounds_penalty),
                view_optional_scale_1d<Dev>(atr_scale, atr),
                view_optional_scale_1d<Dev>(rep_scale, rep),
                view_optional_scale_1d<Dev>(sol_scale, sol),
                view_optional_scale_1d<Dev>(elec_scale, elec),
                view_optional_scale_1d<Dev>(lk_ball_scale, lk_ball));
        energy = std::get<0>(result).tensor;
        gradient = std::get<1>(result).tensor;
      });
  return {energy, gradient};
}

std::tuple<Tensor, Tensor> grid_score_atoms(
    Tensor coords,
    Tensor grid_atoms,
    Tensor atom_types,
    Tensor charges,
    Tensor atr,
    Tensor rep,
    Tensor sol,
    Tensor elec,
    Tensor lk_ball,
    Tensor origin,
    double voxel_spacing,
    Tensor weights,
    double out_of_bounds_penalty) {
  if (is_low_precision_grid_dtype(atr.scalar_type())) {
    return grid_score_atoms_scaled(
        coords,
        grid_atoms,
        atom_types,
        charges,
        atr,
        rep,
        sol,
        elec,
        lk_ball,
        Tensor(),
        Tensor(),
        Tensor(),
        Tensor(),
        Tensor(),
        origin,
        voxel_spacing,
        weights,
        out_of_bounds_penalty);
  }
  ScopedCUDAGuard cuda_guard(coords);
  check_atom_grid_inputs(
      coords,
      grid_atoms,
      atom_types,
      charges,
      atr,
      rep,
      sol,
      elec,
      lk_ball,
      origin,
      weights,
      false);
  Tensor energy, gradient;
  TMOL_DISPATCH_FLOATING_DEVICE_MPS(coords.options(), "grid_score_atoms", ([&] {
                                      using Real = scalar_t;
                                      constexpr tmol::Device Dev = device_t;
                                      constexpr bool kHasScales =
                                          std::is_same_v<Real, float>
                                          && Dev != tmol::Device::MPS;
                                      auto result = GridScoreDispatch<
                                          common::DeviceOperations,
                                          Dev,
                                          Real,
                                          int64_t,
                                          Real,
                                          kHasScales>::
                                          atoms(
                                              interpolation_context,
                                              TCAST(coords),
                                              TCAST(grid_atoms),
                                              TCAST(atom_types),
                                              TCAST(charges),
                                              TCAST(atr),
                                              TCAST(rep),
                                              TCAST(sol),
                                              TCAST(elec),
                                              TCAST(lk_ball),
                                              TCAST(origin),
                                              Real(voxel_spacing),
                                              TCAST(weights),
                                              Real(out_of_bounds_penalty));
                                      energy = std::get<0>(result).tensor;
                                      gradient = std::get<1>(result).tensor;
                                    }));
  return {energy, gradient};
}

Tensor grid_score_atoms_energy_scaled(
    Tensor coords,
    Tensor grid_atoms,
    Tensor atom_types,
    Tensor charges,
    Tensor atr,
    Tensor rep,
    Tensor sol,
    Tensor elec,
    Tensor lk_ball,
    Tensor atr_scale,
    Tensor rep_scale,
    Tensor sol_scale,
    Tensor elec_scale,
    Tensor lk_ball_scale,
    Tensor origin,
    double voxel_spacing,
    Tensor weights,
    double out_of_bounds_penalty) {
  ScopedCUDAGuard cuda_guard(coords);
  check_atom_grid_inputs(
      coords,
      grid_atoms,
      atom_types,
      charges,
      atr,
      rep,
      sol,
      elec,
      lk_ball,
      origin,
      weights,
      true,
      {&atr_scale, &rep_scale, &sol_scale, &elec_scale, &lk_ball_scale});
  Tensor energy;
  dispatch_grid_device_storage(
      coords.device().type(),
      atr.scalar_type(),
      [&](auto dev_tag, auto storage_tag) {
        constexpr tmol::Device Dev = decltype(dev_tag)::value;
        using S = typename decltype(storage_tag)::type;
        auto result = GridScoreDispatch<
            common::DeviceOperations,
            Dev,
            float,
            int64_t,
            S,
            true>::
            atoms_energy(
                interpolation_context,
                view_tensor<GridVec<float, 3>, 2, Dev>(coords),
                view_tensor<int64_t, 1, Dev>(grid_atoms),
                view_tensor<int64_t, 2, Dev>(atom_types),
                view_tensor<float, 2, Dev>(charges),
                view_grid_storage_4d<S, Dev>(atr),
                view_grid_storage_4d<S, Dev>(rep),
                view_grid_storage_4d<S, Dev>(sol),
                view_grid_storage_4d<S, Dev>(elec),
                view_grid_storage_4d<S, Dev>(lk_ball),
                view_tensor<float, 1, Dev>(origin),
                float(voxel_spacing),
                view_tensor<float, 1, Dev>(weights),
                float(out_of_bounds_penalty),
                view_optional_scale_1d<Dev>(atr_scale, atr),
                view_optional_scale_1d<Dev>(rep_scale, rep),
                view_optional_scale_1d<Dev>(sol_scale, sol),
                view_optional_scale_1d<Dev>(elec_scale, elec),
                view_optional_scale_1d<Dev>(lk_ball_scale, lk_ball));
        energy = result.tensor;
      });
  return energy;
}

Tensor grid_score_atoms_energy(
    Tensor coords,
    Tensor grid_atoms,
    Tensor atom_types,
    Tensor charges,
    Tensor atr,
    Tensor rep,
    Tensor sol,
    Tensor elec,
    Tensor lk_ball,
    Tensor origin,
    double voxel_spacing,
    Tensor weights,
    double out_of_bounds_penalty) {
  if (is_low_precision_grid_dtype(atr.scalar_type())) {
    return grid_score_atoms_energy_scaled(
        coords,
        grid_atoms,
        atom_types,
        charges,
        atr,
        rep,
        sol,
        elec,
        lk_ball,
        Tensor(),
        Tensor(),
        Tensor(),
        Tensor(),
        Tensor(),
        origin,
        voxel_spacing,
        weights,
        out_of_bounds_penalty);
  }
  ScopedCUDAGuard cuda_guard(coords);
  check_atom_grid_inputs(
      coords,
      grid_atoms,
      atom_types,
      charges,
      atr,
      rep,
      sol,
      elec,
      lk_ball,
      origin,
      weights,
      false);
  Tensor energy;
  TMOL_DISPATCH_FLOATING_DEVICE_MPS(
      coords.options(), "grid_score_atoms_energy", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        constexpr bool kHasScales =
            std::is_same_v<Real, float> && Dev != tmol::Device::MPS;
        auto result = GridScoreDispatch<
            common::DeviceOperations,
            Dev,
            Real,
            int64_t,
            Real,
            kHasScales>::
            atoms_energy(
                interpolation_context,
                TCAST(coords),
                TCAST(grid_atoms),
                TCAST(atom_types),
                TCAST(charges),
                TCAST(atr),
                TCAST(rep),
                TCAST(sol),
                TCAST(elec),
                TCAST(lk_ball),
                TCAST(origin),
                Real(voxel_spacing),
                TCAST(weights),
                Real(out_of_bounds_penalty));
        energy = result.tensor;
      }));
  return energy;
}

Tensor grid_score_waters_scaled(
    Tensor coords,
    Tensor polar_atoms,
    Tensor water_kinds,
    Tensor water_atoms,
    Tensor water_params,
    Tensor water_is_ring,
    Tensor polar_types,
    Tensor water_grid,
    Tensor bridge_grid,
    Tensor water_scale,
    Tensor bridge_scale,
    Tensor origin,
    double voxel_spacing,
    double water_distance,
    double fade,
    bool bridge_enabled,
    Tensor energy,
    Tensor gradient) {
  ScopedCUDAGuard cuda_guard(coords);
  check_water_grid_inputs(
      coords,
      polar_atoms,
      water_kinds,
      water_atoms,
      water_params,
      water_is_ring,
      polar_types,
      water_grid,
      bridge_grid,
      origin,
      bridge_enabled,
      energy,
      gradient,
      true,
      {&water_scale, &bridge_scale});
  dispatch_grid_device_storage(
      coords.device().type(),
      water_grid.scalar_type(),
      [&](auto dev_tag, auto storage_tag) {
        constexpr tmol::Device Dev = decltype(dev_tag)::value;
        using S = typename decltype(storage_tag)::type;
        GridScoreDispatch<
            common::DeviceOperations,
            Dev,
            float,
            int64_t,
            S,
            true>::
            waters(
                interpolation_context,
                view_tensor<GridVec<float, 3>, 2, Dev>(coords),
                view_tensor<int64_t, 2, Dev>(polar_atoms),
                view_tensor<int64_t, 3, Dev>(water_kinds),
                view_tensor<int64_t, 4, Dev>(water_atoms),
                view_tensor<GridVec<float, 3>, 3, Dev>(water_params),
                view_tensor<int64_t, 3, Dev>(water_is_ring),
                view_tensor<int64_t, 2, Dev>(polar_types),
                view_grid_storage_4d<S, Dev>(water_grid),
                view_grid_storage_4d<S, Dev>(bridge_grid),
                view_tensor<float, 1, Dev>(origin),
                float(voxel_spacing),
                float(water_distance),
                float(fade),
                bridge_enabled,
                view_tensor<float, 1, Dev>(energy),
                view_tensor<GridVec<float, 3>, 2, Dev>(gradient),
                nullptr,
                view_optional_scale_1d<Dev>(water_scale, water_grid),
                view_optional_scale_1d<Dev>(bridge_scale, bridge_grid));
      });
  return energy;
}

// Adds the gridded LK-ball water terms to ``energy`` and ``gradient`` in place.
Tensor grid_score_waters_packed(
    Tensor coords,
    Tensor polar_atoms,
    Tensor water_kinds,
    Tensor water_atoms,
    Tensor water_params,
    Tensor water_is_ring,
    Tensor polar_types,
    Tensor water_grid,
    Tensor bridge_grid,
    Tensor origin,
    double voxel_spacing,
    double water_distance,
    double fade,
    bool bridge_enabled,
    Tensor energy,
    Tensor gradient,
    Tensor packed) {
  ScopedCUDAGuard cuda_guard(coords);
  if (packed.defined()) {
    TORCH_CHECK(
        coords.is_cuda() && coords.scalar_type() == tmol::native::kFloat32
            && packed.scalar_type() == coords.scalar_type() && bridge_enabled,
        "packed water grids require active float32 CUDA bridge coefficients");
    for (auto input :
         {&packed,
          &polar_atoms,
          &water_kinds,
          &water_atoms,
          &water_params,
          &water_is_ring,
          &polar_types,
          &water_grid,
          &bridge_grid,
          &origin,
          &energy,
          &gradient})
      TORCH_CHECK(
          input->device() == coords.device(),
          "packed water input device mismatch");
    TORCH_CHECK(
        packed.dim() == 5 && packed.size(4) == 2 && packed.is_contiguous()
            && (reinterpret_cast<uintptr_t>(packed.data_ptr()) & 7) == 0,
        "expected an aligned contiguous [types, nx, ny, nz, 2] water grid");
    TORCH_CHECK(
        water_grid.dim() == 4 && bridge_grid.sizes() == water_grid.sizes()
            && water_grid.scalar_type() == coords.scalar_type()
            && bridge_grid.scalar_type() == coords.scalar_type(),
        "water and bridge grids must be matching 4D float32 grids");
    for (int axis = 0; axis < 4; ++axis)
      TORCH_CHECK(
          packed.size(axis) == water_grid.size(axis),
          "packed water dimensions must match");
  }
  if (is_low_precision_grid_dtype(water_grid.scalar_type())) {
    return grid_score_waters_scaled(
        coords,
        polar_atoms,
        water_kinds,
        water_atoms,
        water_params,
        water_is_ring,
        polar_types,
        water_grid,
        bridge_grid,
        Tensor(),
        Tensor(),
        origin,
        voxel_spacing,
        water_distance,
        fade,
        bridge_enabled,
        energy,
        gradient);
  }
  check_water_grid_inputs(
      coords,
      polar_atoms,
      water_kinds,
      water_atoms,
      water_params,
      water_is_ring,
      polar_types,
      water_grid,
      bridge_grid,
      origin,
      bridge_enabled,
      energy,
      gradient,
      false);
  TMOL_DISPATCH_FLOATING_DEVICE(
      coords.options(), "grid_score_waters", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        constexpr bool kHasScales = std::is_same_v<Real, float>;
        GridScoreDispatch<
            common::DeviceOperations,
            Dev,
            Real,
            int64_t,
            Real,
            kHasScales>::
            waters(
                interpolation_context,
                TCAST(coords),
                TCAST(polar_atoms),
                TCAST(water_kinds),
                TCAST(water_atoms),
                TCAST(water_params),
                TCAST(water_is_ring),
                TCAST(polar_types),
                TCAST(water_grid),
                TCAST(bridge_grid),
                TCAST(origin),
                Real(voxel_spacing),
                Real(water_distance),
                Real(fade),
                bridge_enabled,
                TCAST(energy),
                TCAST(gradient),
                packed.defined() ? packed.data_ptr<float>() : nullptr);
      }));
  return energy;
}

Tensor grid_score_waters(
    Tensor coords,
    Tensor polar_atoms,
    Tensor water_kinds,
    Tensor water_atoms,
    Tensor water_params,
    Tensor water_is_ring,
    Tensor polar_types,
    Tensor water_grid,
    Tensor bridge_grid,
    Tensor origin,
    double voxel_spacing,
    double water_distance,
    double fade,
    bool bridge_enabled,
    Tensor energy,
    Tensor gradient) {
  return grid_score_waters_packed(
      coords,
      polar_atoms,
      water_kinds,
      water_atoms,
      water_params,
      water_is_ring,
      polar_types,
      water_grid,
      bridge_grid,
      origin,
      voxel_spacing,
      water_distance,
      fade,
      bridge_enabled,
      energy,
      gradient,
      Tensor());
}

Tensor grid_score_waters_energy_scaled(
    Tensor coords,
    Tensor polar_atoms,
    Tensor water_kinds,
    Tensor water_atoms,
    Tensor water_params,
    Tensor water_is_ring,
    Tensor polar_types,
    Tensor water_grid,
    Tensor bridge_grid,
    Tensor water_scale,
    Tensor bridge_scale,
    Tensor origin,
    double voxel_spacing,
    double water_distance,
    double fade,
    bool bridge_enabled,
    Tensor energy) {
  ScopedCUDAGuard cuda_guard(coords);
  check_water_grid_inputs(
      coords,
      polar_atoms,
      water_kinds,
      water_atoms,
      water_params,
      water_is_ring,
      polar_types,
      water_grid,
      bridge_grid,
      origin,
      bridge_enabled,
      energy,
      Tensor(),
      true,
      {&water_scale, &bridge_scale});
  dispatch_grid_device_storage(
      coords.device().type(),
      water_grid.scalar_type(),
      [&](auto dev_tag, auto storage_tag) {
        constexpr tmol::Device Dev = decltype(dev_tag)::value;
        using S = typename decltype(storage_tag)::type;
        GridScoreDispatch<
            common::DeviceOperations,
            Dev,
            float,
            int64_t,
            S,
            true>::
            waters_energy(
                interpolation_context,
                view_tensor<GridVec<float, 3>, 2, Dev>(coords),
                view_tensor<int64_t, 2, Dev>(polar_atoms),
                view_tensor<int64_t, 3, Dev>(water_kinds),
                view_tensor<int64_t, 4, Dev>(water_atoms),
                view_tensor<GridVec<float, 3>, 3, Dev>(water_params),
                view_tensor<int64_t, 3, Dev>(water_is_ring),
                view_tensor<int64_t, 2, Dev>(polar_types),
                view_grid_storage_4d<S, Dev>(water_grid),
                view_grid_storage_4d<S, Dev>(bridge_grid),
                view_tensor<float, 1, Dev>(origin),
                float(voxel_spacing),
                float(water_distance),
                float(fade),
                bridge_enabled,
                view_tensor<float, 1, Dev>(energy),
                nullptr,
                view_optional_scale_1d<Dev>(water_scale, water_grid),
                view_optional_scale_1d<Dev>(bridge_scale, bridge_grid));
      });
  return energy;
}

Tensor grid_score_waters_energy_packed(
    Tensor coords,
    Tensor polar_atoms,
    Tensor water_kinds,
    Tensor water_atoms,
    Tensor water_params,
    Tensor water_is_ring,
    Tensor polar_types,
    Tensor water_grid,
    Tensor bridge_grid,
    Tensor origin,
    double voxel_spacing,
    double water_distance,
    double fade,
    bool bridge_enabled,
    Tensor energy,
    Tensor packed) {
  ScopedCUDAGuard cuda_guard(coords);
  if (packed.defined()) {
    TORCH_CHECK(
        coords.is_cuda() && coords.scalar_type() == tmol::native::kFloat32
            && packed.scalar_type() == coords.scalar_type() && bridge_enabled,
        "packed water grids require active float32 CUDA bridge coefficients");
    for (auto input :
         {&packed,
          &polar_atoms,
          &water_kinds,
          &water_atoms,
          &water_params,
          &water_is_ring,
          &polar_types,
          &water_grid,
          &bridge_grid,
          &origin,
          &energy})
      TORCH_CHECK(
          input->device() == coords.device(),
          "packed water input device mismatch");
    TORCH_CHECK(
        packed.dim() == 5 && packed.size(4) == 2 && packed.is_contiguous()
            && (reinterpret_cast<uintptr_t>(packed.data_ptr()) & 7) == 0,
        "expected an aligned contiguous [types, nx, ny, nz, 2] water grid");
    TORCH_CHECK(
        water_grid.dim() == 4 && bridge_grid.sizes() == water_grid.sizes()
            && water_grid.scalar_type() == coords.scalar_type()
            && bridge_grid.scalar_type() == coords.scalar_type(),
        "water and bridge grids must be matching 4D float32 grids");
    for (int axis = 0; axis < 4; ++axis)
      TORCH_CHECK(
          packed.size(axis) == water_grid.size(axis),
          "packed water dimensions must match");
  }
  if (is_low_precision_grid_dtype(water_grid.scalar_type())) {
    return grid_score_waters_energy_scaled(
        coords,
        polar_atoms,
        water_kinds,
        water_atoms,
        water_params,
        water_is_ring,
        polar_types,
        water_grid,
        bridge_grid,
        Tensor(),
        Tensor(),
        origin,
        voxel_spacing,
        water_distance,
        fade,
        bridge_enabled,
        energy);
  }
  check_water_grid_inputs(
      coords,
      polar_atoms,
      water_kinds,
      water_atoms,
      water_params,
      water_is_ring,
      polar_types,
      water_grid,
      bridge_grid,
      origin,
      bridge_enabled,
      energy,
      Tensor(),
      false);
  TMOL_DISPATCH_FLOATING_DEVICE(
      coords.options(), "grid_score_waters_energy", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        constexpr bool kHasScales = std::is_same_v<Real, float>;
        GridScoreDispatch<
            common::DeviceOperations,
            Dev,
            Real,
            int64_t,
            Real,
            kHasScales>::
            waters_energy(
                interpolation_context,
                TCAST(coords),
                TCAST(polar_atoms),
                TCAST(water_kinds),
                TCAST(water_atoms),
                TCAST(water_params),
                TCAST(water_is_ring),
                TCAST(polar_types),
                TCAST(water_grid),
                TCAST(bridge_grid),
                TCAST(origin),
                Real(voxel_spacing),
                Real(water_distance),
                Real(fade),
                bridge_enabled,
                TCAST(energy),
                packed.defined() ? packed.data_ptr<float>() : nullptr);
      }));
  return energy;
}

Tensor grid_score_waters_energy(
    Tensor coords,
    Tensor polar_atoms,
    Tensor water_kinds,
    Tensor water_atoms,
    Tensor water_params,
    Tensor water_is_ring,
    Tensor polar_types,
    Tensor water_grid,
    Tensor bridge_grid,
    Tensor origin,
    double voxel_spacing,
    double water_distance,
    double fade,
    bool bridge_enabled,
    Tensor energy) {
  return grid_score_waters_energy_packed(
      coords,
      polar_atoms,
      water_kinds,
      water_atoms,
      water_params,
      water_is_ring,
      polar_types,
      water_grid,
      bridge_grid,
      origin,
      voxel_spacing,
      water_distance,
      fade,
      bridge_enabled,
      energy,
      Tensor());
}

TMOL_LIBRARY(tmol_gridscore, m) {
  m.def(
      "bspline_prefilter_3d_inplace(Tensor(a!) coefficients) -> Tensor(a!)",
      TMOL_FN(&bspline_prefilter_3d_inplace));
  m.def(
      "grid_score_waters_packed("
      "Tensor coords, Tensor polar_atoms, Tensor water_kinds, "
      "Tensor water_atoms, Tensor water_params, Tensor water_is_ring, "
      "Tensor polar_types, Tensor water_grid, Tensor bridge_grid, "
      "Tensor origin, float voxel_spacing, float water_distance, "
      "float fade, bool bridge_enabled, "
      "Tensor(a!) energy, Tensor(b!) gradient, Tensor packed) -> Tensor(a!)",
      TMOL_FN(&grid_score_waters_packed));
  m.def(
      "grid_score_waters_energy_packed("
      "Tensor coords, Tensor polar_atoms, Tensor water_kinds, "
      "Tensor water_atoms, Tensor water_params, Tensor water_is_ring, "
      "Tensor polar_types, Tensor water_grid, Tensor bridge_grid, "
      "Tensor origin, float voxel_spacing, float water_distance, "
      "float fade, bool bridge_enabled, "
      "Tensor(a!) energy, Tensor packed) -> Tensor(a!)",
      TMOL_FN(&grid_score_waters_energy_packed));
  m.def("build_grid", TMOL_FN(&build_grid));
  m.def("interpolate_with_derivatives", TMOL_FN(&interpolate_with_derivatives));
  m.def(
      "interpolate_with_derivatives_scaled",
      TMOL_FN(&interpolate_with_derivatives_scaled));
  m.def("live_hbond", TMOL_FN(&live_hbond));
  m.def("live_hbond_energy", TMOL_FN(&live_hbond_energy));
  m.def("live_lk_ball", TMOL_FN(&live_lk_ball));
  m.def("live_lk_ball_energy", TMOL_FN(&live_lk_ball_energy));
  m.def("grid_score_atoms", TMOL_FN(&grid_score_atoms));
  m.def("grid_score_atoms_scaled", TMOL_FN(&grid_score_atoms_scaled));
  m.def("grid_score_atoms_energy", TMOL_FN(&grid_score_atoms_energy));
  m.def(
      "grid_score_atoms_energy_scaled",
      TMOL_FN(&grid_score_atoms_energy_scaled));
  m.def(
      "grid_score_waters("
      "Tensor coords, Tensor polar_atoms, Tensor water_kinds, "
      "Tensor water_atoms, Tensor water_params, Tensor water_is_ring, "
      "Tensor polar_types, Tensor water_grid, Tensor bridge_grid, "
      "Tensor origin, float voxel_spacing, float water_distance, "
      "float fade, bool bridge_enabled, "
      "Tensor(a!) energy, Tensor(b!) gradient) -> Tensor(a!)",
      TMOL_FN(&grid_score_waters));
  m.def(
      "grid_score_waters_scaled("
      "Tensor coords, Tensor polar_atoms, Tensor water_kinds, "
      "Tensor water_atoms, Tensor water_params, Tensor water_is_ring, "
      "Tensor polar_types, Tensor water_grid, Tensor bridge_grid, "
      "Tensor water_scale, Tensor bridge_scale, Tensor origin, "
      "float voxel_spacing, float water_distance, float fade, "
      "bool bridge_enabled, "
      "Tensor(a!) energy, Tensor(b!) gradient) -> Tensor(a!)",
      TMOL_FN(&grid_score_waters_scaled));
  m.def(
      "grid_score_waters_energy("
      "Tensor coords, Tensor polar_atoms, Tensor water_kinds, "
      "Tensor water_atoms, Tensor water_params, Tensor water_is_ring, "
      "Tensor polar_types, Tensor water_grid, Tensor bridge_grid, "
      "Tensor origin, float voxel_spacing, float water_distance, "
      "float fade, bool bridge_enabled, "
      "Tensor(a!) energy) -> Tensor(a!)",
      TMOL_FN(&grid_score_waters_energy));
  m.def(
      "grid_score_waters_energy_scaled("
      "Tensor coords, Tensor polar_atoms, Tensor water_kinds, "
      "Tensor water_atoms, Tensor water_params, Tensor water_is_ring, "
      "Tensor polar_types, Tensor water_grid, Tensor bridge_grid, "
      "Tensor water_scale, Tensor bridge_scale, Tensor origin, "
      "float voxel_spacing, float water_distance, float fade, "
      "bool bridge_enabled, "
      "Tensor(a!) energy) -> Tensor(a!)",
      TMOL_FN(&grid_score_waters_energy_scaled));
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
