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
  TORCH_CHECK(
      receptor_coords.dim() == 2 && receptor_coords.size(1) == 3
          && receptor_coords.size(0) > 0,
      "receptor_coords must have shape [n_atoms > 0, 3]");
  TORCH_CHECK(
      probe_atom_types.size(0) > 0, "at least one probe type is required");
  TORCH_CHECK(
      std::isfinite(voxel_spacing) && voxel_spacing > 0,
      "voxel_spacing must be finite and positive");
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
      !build_lk_ball
          || (receptor_waters.dim() == 3
              && receptor_waters.size(0) == receptor_coords.size(0)
              && receptor_waters.size(1) == 4 && receptor_waters.size(2) == 3),
      "LK-Ball requires receptor_waters with shape [n_atoms, 4, 3]");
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
TView<float, 1, Dev> view_optional_scale_1d(Tensor const& t) {
  if (!t.defined() || t.numel() == 0) return TView<float, 1, Dev>();
  TORCH_CHECK(
      t.dim() == 1 && t.is_contiguous()
          && t.scalar_type() == tmol::native::ScalarType::Float
          && Dev == t.device().type(),
      "grid scale tensor must be contiguous 1D float32 on the compute device");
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
struct StorageTag {};

template <tmol::Device Dev>
struct DeviceTag {};

template <typename Fn>
void dispatch_grid_storage(tmol::native::ScalarType st, Fn&& fn) {
  switch (st) {
    case tmol::native::ScalarType::Float:
      fn(StorageTag<float>{});
      break;
    case tmol::native::ScalarType::Half:
      fn(StorageTag<GridHalf>{});
      break;
    case tmol::native::ScalarType::BFloat16:
      fn(StorageTag<GridBFloat16>{});
      break;
    case tmol::native::ScalarType::Float8_e4m3fn:
      fn(StorageTag<GridFP8E4M3>{});
      break;
    default:
      TORCH_CHECK(
          false,
          "unsupported grid coefficient dtype (expected float32, float16, "
          "bfloat16, or float8_e4m3fn)");
  }
}

template <typename Fn>
void dispatch_cpu_cuda_device(tmol::native::DeviceType dt, Fn&& fn) {
  if (dt == tmol::native::kCPU) {
    fn(DeviceTag<tmol::Device::CPU>{});
  } else if (dt == tmol::native::kCUDA) {
#ifdef WITH_CUDA
    fn(DeviceTag<tmol::Device::CUDA>{});
#else
    TORCH_CHECK(false, "CUDA backend not enabled");
#endif
  } else {
    TORCH_CHECK(
        false, "low-precision grid storage is supported on CPU and CUDA");
  }
}

}  // namespace

std::tuple<Tensor, Tensor, Tensor, Tensor> interpolate_with_derivatives_scaled(
    Tensor coefficients,
    Tensor scales,
    Tensor indices,
    Tensor grid_indices,
    double out_of_bounds_penalty) {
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
  TORCH_CHECK(
      indices.scalar_type() == tmol::native::ScalarType::Float,
      "scaled/low-precision grid interpolation requires float32 indices");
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

  Tensor values, derivatives, penalties, penalty_derivatives;
  dispatch_cpu_cuda_device(indices.device().type(), [&](auto dev_tag) {
    constexpr tmol::Device Dev =
        std::is_same_v<decltype(dev_tag), DeviceTag<tmol::Device::CPU>>
            ? tmol::Device::CPU
            : tmol::Device::CUDA;
    dispatch_grid_storage(coefficients.scalar_type(), [&](auto storage_tag) {
      using S = typename std::conditional_t<
          std::is_same_v<decltype(storage_tag), StorageTag<float>>,
          float,
          std::conditional_t<
              std::is_same_v<decltype(storage_tag), StorageTag<GridHalf>>,
              GridHalf,
              std::conditional_t<
                  std::is_same_v<
                      decltype(storage_tag),
                      StorageTag<GridBFloat16>>,
                  GridBFloat16,
                  GridFP8E4M3>>>;
      auto result = GridInterpStorageDispatch<
          common::DeviceOperations,
          Dev,
          float,
          S,
          int64_t>::
          forward_with_derivatives(
              interpolation_context,
              view_grid_storage_4d<S, Dev>(coefficients),
              view_optional_scale_1d<Dev>(scales),
              view_tensor<Vec<float, 3>, 1, Dev>(indices),
              view_tensor<int64_t, 1, Dev>(grid_indices),
              float(out_of_bounds_penalty));
      values = std::get<0>(result).tensor;
      derivatives = std::get<1>(result).tensor;
      penalties = std::get<2>(result).tensor;
      penalty_derivatives = std::get<3>(result).tensor;
    });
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
  TORCH_CHECK(
      coefficients.scalar_type() == indices.scalar_type(),
      "coefficients and indices must have the same dtype");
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

  Tensor values;
  Tensor derivatives;
  Tensor penalties;
  Tensor penalty_derivatives;
  TMOL_DISPATCH_FLOATING_DEVICE(
      coefficients.options(), "grid_interp_derivatives", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        auto result =
            GridInterpDispatch<common::DeviceOperations, Dev, Real, int64_t>::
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
    Tensor receptor_polar_atoms,
    Tensor cell_origin,
    Tensor cell_dims,
    Tensor receptor_cell_offsets,
    Tensor receptor_cell_indices,
    Tensor receptor_polar_cell_offsets,
    Tensor receptor_polar_cell_indices,
    Tensor global_params,
    bool use_cell_list) {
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
  inputs.indices(receptor_polar_atoms, "receptor_polar_atoms");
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
  int64_t const n_receptor_polar = receptor_polar_atoms.size(0);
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
          && receptor_waters.size(1) == 4 && receptor_waters.size(2) == 3
          && receptor_polar_atoms.dim() == 1,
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
          && receptor_polar_cell_indices.dim() == 1
          && receptor_polar_cell_indices.size(0) == n_receptor_polar,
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
                    TCAST(receptor_polar_atoms),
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
  check_grid_layout({&atr, &rep, &sol, &elec, &lk_ball});
  TORCH_CHECK(
      coords.scalar_type() == tmol::native::ScalarType::Float,
      "scaled/low-precision grid_score_atoms requires float32 coords");
  TORCH_CHECK(
      atom_types.dim() == 2 && charges.dim() == 2
          && atom_types.size(0) == charges.size(0)
          && atom_types.size(1) == grid_atoms.size(0)
          && charges.size(1) == grid_atoms.size(0),
      "atom_types and charges must have shape [table pose, grid atom]");
  TORCH_CHECK(
      atom_types.size(0) > 0 && coords.size(0) % atom_types.size(0) == 0,
      "grid atom tables need one row per pool pose, dividing the batch");
  auto const st = atr.scalar_type();
  TORCH_CHECK(
      rep.scalar_type() == st && sol.scalar_type() == st
          && elec.scalar_type() == st && lk_ball.scalar_type() == st,
      "all coefficient grids must share the same storage dtype");
  Tensor energy, gradient;
  dispatch_cpu_cuda_device(coords.device().type(), [&](auto dev_tag) {
    constexpr tmol::Device Dev =
        std::is_same_v<decltype(dev_tag), DeviceTag<tmol::Device::CPU>>
            ? tmol::Device::CPU
            : tmol::Device::CUDA;
    dispatch_grid_storage(st, [&](auto storage_tag) {
      using S = typename std::conditional_t<
          std::is_same_v<decltype(storage_tag), StorageTag<float>>,
          float,
          std::conditional_t<
              std::is_same_v<decltype(storage_tag), StorageTag<GridHalf>>,
              GridHalf,
              std::conditional_t<
                  std::is_same_v<
                      decltype(storage_tag),
                      StorageTag<GridBFloat16>>,
                  GridBFloat16,
                  GridFP8E4M3>>>;
      auto result = GridScoreStorageDispatch<
          common::DeviceOperations,
          Dev,
          float,
          S,
          int64_t>::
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
              view_optional_scale_1d<Dev>(atr_scale),
              view_optional_scale_1d<Dev>(rep_scale),
              view_optional_scale_1d<Dev>(sol_scale),
              view_optional_scale_1d<Dev>(elec_scale),
              view_optional_scale_1d<Dev>(lk_ball_scale),
              view_tensor<float, 1, Dev>(origin),
              float(voxel_spacing),
              view_tensor<float, 1, Dev>(weights),
              float(out_of_bounds_penalty));
      energy = std::get<0>(result).tensor;
      gradient = std::get<1>(result).tensor;
    });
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
  check_grid_layout({&atr, &rep, &sol, &elec, &lk_ball});
  TORCH_CHECK(
      atom_types.dim() == 2 && charges.dim() == 2
          && atom_types.size(0) == charges.size(0)
          && atom_types.size(1) == grid_atoms.size(0)
          && charges.size(1) == grid_atoms.size(0),
      "atom_types and charges must have shape [table pose, grid atom]");
  TORCH_CHECK(
      atom_types.size(0) > 0 && coords.size(0) % atom_types.size(0) == 0,
      "grid atom tables need one row per pool pose, dividing the batch");
  Tensor energy, gradient;
  TMOL_DISPATCH_FLOATING_DEVICE_MPS(
      coords.options(), "grid_score_atoms", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        auto result =
            GridScoreDispatch<common::DeviceOperations, Dev, Real, int64_t>::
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
  check_grid_layout({&water_grid, &bridge_grid});
  TORCH_CHECK(
      coords.scalar_type() == tmol::native::ScalarType::Float,
      "scaled/low-precision grid_score_waters requires float32 coords");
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
          && water_params.size(1) == n_polar
          && water_is_ring.size(1) == n_polar,
      "grid LK-ball water tables have inconsistent shapes");
  TORCH_CHECK(
      n_tables > 0 && coords.size(0) % n_tables == 0,
      "grid LK-ball tables need one row per pool pose, dividing the batch");
  auto const st = water_grid.scalar_type();
  TORCH_CHECK(
      bridge_grid.scalar_type() == st,
      "water_grid and bridge_grid must share the same storage dtype");
  dispatch_cpu_cuda_device(coords.device().type(), [&](auto dev_tag) {
    constexpr tmol::Device Dev =
        std::is_same_v<decltype(dev_tag), DeviceTag<tmol::Device::CPU>>
            ? tmol::Device::CPU
            : tmol::Device::CUDA;
    dispatch_grid_storage(st, [&](auto storage_tag) {
      using S = typename std::conditional_t<
          std::is_same_v<decltype(storage_tag), StorageTag<float>>,
          float,
          std::conditional_t<
              std::is_same_v<decltype(storage_tag), StorageTag<GridHalf>>,
              GridHalf,
              std::conditional_t<
                  std::is_same_v<
                      decltype(storage_tag),
                      StorageTag<GridBFloat16>>,
                  GridBFloat16,
                  GridFP8E4M3>>>;
      GridScoreStorageDispatch<
          common::DeviceOperations,
          Dev,
          float,
          S,
          int64_t>::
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
              view_optional_scale_1d<Dev>(water_scale),
              view_optional_scale_1d<Dev>(bridge_scale),
              view_tensor<float, 1, Dev>(origin),
              float(voxel_spacing),
              float(water_distance),
              float(fade),
              bridge_enabled,
              view_tensor<float, 1, Dev>(energy),
              view_tensor<GridVec<float, 3>, 2, Dev>(gradient));
    });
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
#ifdef WITH_CUDA
  std::optional<tmol::native::CUDAGuard> guard;
#endif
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
#ifdef WITH_CUDA
    guard.emplace(coords.device());
#endif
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
  check_grid_layout({&water_grid, &bridge_grid});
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
          && water_params.size(1) == n_polar
          && water_is_ring.size(1) == n_polar,
      "grid LK-ball water tables have inconsistent shapes");
  TORCH_CHECK(
      n_tables > 0 && coords.size(0) % n_tables == 0,
      "grid LK-ball tables need one row per pool pose, dividing the batch");
  TMOL_DISPATCH_FLOATING_DEVICE(
      coords.options(), "grid_score_waters", ([&] {
        using Real = scalar_t;
        constexpr tmol::Device Dev = device_t;
        GridScoreDispatch<common::DeviceOperations, Dev, Real, int64_t>::waters(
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

TMOL_LIBRARY(tmol_gridscore, m) {
  m.def("grid_score_waters_packed", TMOL_FN(&grid_score_waters_packed));
  m.def("build_grid", TMOL_FN(&build_grid));
  m.def("interpolate_with_derivatives", TMOL_FN(&interpolate_with_derivatives));
  m.def(
      "interpolate_with_derivatives_scaled",
      TMOL_FN(&interpolate_with_derivatives_scaled));
  m.def("live_hbond", TMOL_FN(&live_hbond));
  m.def("live_lk_ball", TMOL_FN(&live_lk_ball));
  m.def("grid_score_atoms", TMOL_FN(&grid_score_atoms));
  m.def("grid_score_atoms_scaled", TMOL_FN(&grid_score_atoms_scaled));
  m.def("grid_score_waters", TMOL_FN(&grid_score_waters));
  m.def("grid_score_waters_scaled", TMOL_FN(&grid_score_waters_scaled));
}

}  // namespace potentials
}  // namespace gridscore
}  // namespace score
}  // namespace tmol
