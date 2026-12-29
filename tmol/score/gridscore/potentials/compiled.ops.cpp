#include <tmol/utility/tensor/native_library.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <tuple>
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

namespace tmol::score::gridscore::potentials {

using tmol::native::ScalarType;
using tmol::native::Tensor;
using tmol::score::elec::potentials::ElecGlobalParams;
using tmol::score::ljlk::potentials::LJGlobalParams;

ContextManager interpolation_context;

namespace {

constexpr int64_t kMaxInt = std::numeric_limits<int>::max();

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

void check_positive_scalar(double value, ScalarType dtype, char const* name) {
  bool ok = std::isfinite(value) && value > 0.0;
  if (ok && dtype == ScalarType::Float) {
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
      nx <= kMaxInt / ny / nz,
      "grid channel exceeds signed 32-bit voxel index range");
}

bool has_shape(Tensor const& t, std::initializer_list<int64_t> shape) {
  return t.dim() == static_cast<int64_t>(shape.size())
         && std::equal(shape.begin(), shape.end(), t.sizes().begin());
}

bool water_shapes(
    Tensor const& kinds,
    Tensor const& atoms,
    Tensor const& params,
    Tensor const& rings,
    int64_t tables,
    int64_t polar) {
  return has_shape(kinds, {tables, polar, 4})
         && has_shape(atoms, {tables, polar, 4, 3})
         && params.sizes() == atoms.sizes() && rings.sizes() == kinds.sizes();
}

struct LiveInputs {
  ScopedCUDAGuard guard;
  tmol::native::Device device;
  ScalarType dtype;

  explicit LiveInputs(Tensor const& ligand_coords)
      : guard(ligand_coords),
        device(ligand_coords.device()),
        dtype(ligand_coords.scalar_type()) {
    TORCH_CHECK(
        ligand_coords.dim() == 3 && ligand_coords.size(2) == 3
            && ligand_coords.size(0) > 0 && ligand_coords.size(1) > 0,
        "ligand_coords must have shape [n_poses, n_atoms, 3]");
    TORCH_CHECK(
        ligand_coords.is_contiguous(), "ligand_coords must be contiguous");
  }

  void check(TCast x) const {
    TORCH_CHECK(
        x.tensor.device() == device, x.name, " must match coordinate device");
    TORCH_CHECK(x.tensor.is_contiguous(), x.name, " must be contiguous");
  }
  void real(TCast x) const {
    TORCH_CHECK(
        x.tensor.scalar_type() == dtype,
        x.name,
        " must match coordinate dtype");
    check(x);
  }
  void i64(TCast x) const {
    TORCH_CHECK(
        x.tensor.scalar_type() == ScalarType::Long, x.name, " must be int64");
    check(x);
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

template <class Fn>
void dispatch_cpu_cuda(Tensor const& input, char const* operation, Fn fn) {
  auto const dt = input.device().type();
  if (dt == tmol::native::kCPU) {
    fn(std::integral_constant<tmol::Device, tmol::Device::CPU>{});
  } else if (dt == tmol::native::kCUDA) {
#ifdef WITH_CUDA
    fn(std::integral_constant<tmol::Device, tmol::Device::CUDA>{});
#else
    TORCH_CHECK(false, "CUDA backend not enabled");
#endif
  } else {
    TORCH_CHECK(false, operation, " is supported on CPU and CUDA");
  }
}

template <typename T, size_t Rank, tmol::Device Dev>
TView<T, Rank, Dev> raw_view(Tensor const& t) {
  return TView<T, Rank, Dev>(
      reinterpret_cast<T*>(t.data_ptr()), t.sizes().data(), t.strides().data());
}

template <typename Storage, tmol::Device Dev>
TView<Storage, 4, Dev> view_grid_storage_4d(Tensor const& t) {
  TORCH_CHECK(t.dim() == 4, "grid coefficient tensor must be 4D");
  TORCH_CHECK(t.is_contiguous(), "grid coefficient tensor must be contiguous");
  TORCH_CHECK(
      Dev == t.device().type(), "grid coefficient tensor device mismatch");
  constexpr auto expected = []() -> std::pair<ScalarType, char const*> {
    if constexpr (std::is_same_v<Storage, float>)
      return {ScalarType::Float, "float32"};
    else if constexpr (std::is_same_v<Storage, GridHalf>)
      return {ScalarType::Half, "float16"};
    else if constexpr (std::is_same_v<Storage, GridBFloat16>)
      return {ScalarType::BFloat16, "bfloat16"};
    else
      return {ScalarType::Float8_e4m3fn, "float8_e4m3fn"};
  }();
  TORCH_CHECK(
      t.scalar_type() == expected.first,
      "expected ",
      expected.second,
      " grid tensor");
  return raw_view<Storage, 4, Dev>(t);
}

template <tmol::Device Dev>
TView<float, 1, Dev> view_optional_scale_1d(
    Tensor const& t, Tensor const& grid) {
  if (!t.defined() || t.numel() == 0) return {};
  TORCH_CHECK(
      t.dim() == 1 && t.is_contiguous() && t.scalar_type() == ScalarType::Float
          && t.device() == grid.device() && t.size(0) == grid.size(0),
      "grid scale tensor must be contiguous 1D float32 on the grid device with "
      "matching channel count");
  return raw_view<float, 1, Dev>(t);
}

bool is_low_precision_grid_dtype(ScalarType st) {
  return st == ScalarType::Half || st == ScalarType::BFloat16
         || st == ScalarType::Float8_e4m3fn;
}

template <tmol::Device D, class R, class S, bool HS, bool G>
using GridScoreOp =
    GridScoreDispatch<common::DeviceOperations, D, R, int64_t, S, HS, G>;

template <tmol::Device D, class R, class S, bool HS>
using GridInterpOp =
    GridInterpDispatch<common::DeviceOperations, D, R, int64_t, S, HS>;

// Scaled grids have float arithmetic with independent coefficient storage.
// Keep named casts for unscaled schemas and raw views for scaled ones.
template <
    tmol::Device Dev,
    class Real,
    class Storage = Real,
    bool Scaled = false>
struct GridViews {
  using Scalar = Real;
  static constexpr auto device = Dev;
  static constexpr bool has_scales =
      std::is_same_v<Real, float> && Dev != tmol::Device::MPS;
  template <bool Grad>
  using Score = GridScoreOp<Dev, Real, Storage, has_scales, Grad>;
  using Interp = GridInterpOp<Dev, Real, Storage, has_scales>;

  TView<Storage, 4, Dev> grid(TCast x) const {
    if constexpr (Scaled)
      return view_grid_storage_4d<Storage, Dev>(x.tensor);
    else
      return x;
  }
  TView<Real, 1, Dev> scale(Tensor const& v, Tensor const& g) const {
    if constexpr (Scaled)
      return view_optional_scale_1d<Dev>(v, g);
    else
      return {};
  }
  template <class T, size_t R>
  TView<T, R, Dev> view(TCast x) const {
    if constexpr (Scaled)
      return view_tensor<T, R, Dev>(x.tensor);
    else
      return x;
  }
  template <size_t R>
  TView<Real, R, Dev> real(TCast x) const {
    return view<Real, R>(x);
  }
  template <size_t R>
  TView<int64_t, R, Dev> i64(TCast x) const {
    return view<int64_t, R>(x);
  }
  template <size_t R>
  TView<GridVec<Real, 3>, R, Dev> vec3(TCast x) const {
    return view<GridVec<Real, 3>, R>(x);
  }
};

template <bool AllowMetal = false, class Fn>
void dispatch_grid(
    Tensor const& coords,
    Tensor const& grid,
    bool scaled,
    char const* name,
    Fn fn) {
  if (!scaled) {
    auto options = coords.options();
    if constexpr (AllowMetal) {
      TMOL_DISPATCH_FLOATING_DEVICE_MPS(
          options, name, ([&] { fn(GridViews<device_t, scalar_t>{}); }));
    } else {
      TMOL_DISPATCH_FLOATING_DEVICE(
          options, name, ([&] { fn(GridViews<device_t, scalar_t>{}); }));
    }
    return;
  }
  auto const st = grid.scalar_type();
  dispatch_cpu_cuda(coords, "low-precision grid storage", [&](auto dev_tag) {
    constexpr auto Dev = decltype(dev_tag)::value;
    switch (st) {
      case ScalarType::Float:
        return fn(GridViews<Dev, float, float, true>{});
      case ScalarType::Half:
        return fn(GridViews<Dev, float, GridHalf, true>{});
      case ScalarType::BFloat16:
        return fn(GridViews<Dev, float, GridBFloat16, true>{});
      case ScalarType::Float8_e4m3fn:
        return fn(GridViews<Dev, float, GridFP8E4M3, true>{});
      default:
        TORCH_CHECK(
            false,
            "unsupported grid coefficient dtype (expected float32, float16, "
            "bfloat16, or float8_e4m3fn)");
    }
  });
}

void check_grid_layout(
    Tensor const& coords, std::initializer_list<Tensor const*> grids) {
  auto const& first = **grids.begin();
  for (auto g : grids) {
    TORCH_CHECK(g->dim() == 4, "grid coefficients must be 4D");
    TORCH_CHECK(g->is_contiguous(), "grid coefficients must be contiguous");
    TORCH_CHECK(
        g->size(1) == first.size(1) && g->size(2) == first.size(2)
            && g->size(3) == first.size(3),
        "grid spatial dimensions must match");
  }
  check_grid_plane(first);
  TORCH_CHECK(
      coords.dim() == 3 && coords.size(2) == 3 && coords.is_contiguous(),
      "coords must be a contiguous [n_poses, n_atoms, 3] tensor");
}

void check_cells(Tensor const& origin, Tensor const& dims) {
  TORCH_CHECK(
      has_shape(origin, {3}) && has_shape(dims, {3}),
      "cell origin and dimensions must have shape [3]");
}

void check_cell_offsets(Tensor const& first, Tensor const& second) {
  TORCH_CHECK(
      first.dim() == 1 && first.size(0) > 1
          && has_shape(second, {first.size(0)}),
      "receptor cell offset arrays must have matching positive lengths");
}

template <size_t N>
void check_scales(
    std::array<Tensor, N> const& scales,
    tmol::native::Device dev,
    char const* kind) {
  for (auto const& s : scales)
    if (s.defined())
      TORCH_CHECK(
          s.device() == dev, kind, " grid scale tensor device mismatch");
}

template <bool WithGrad>
using ScoreResult =
    std::conditional_t<WithGrad, std::tuple<Tensor, Tensor>, Tensor>;

template <bool WithGrad, class Output>
ScoreResult<WithGrad> score_result(Output const& out) {
  if constexpr (WithGrad)
    return {std::get<0>(out).tensor, std::get<1>(out).tensor};
  else
    return out.tensor;
}

template <
    bool WithGrad,
    template <
        template <tmol::Device> class,
        tmol::Device,
        class,
        class,
        bool> class Op,
    class... Args>
ScoreResult<WithGrad> dispatch_live(
    char const* name, TCast coords, Args&&... args) {
  ScoreResult<WithGrad> result;
  TMOL_DISPATCH_FLOATING_DEVICE(
      coords.tensor.options(), name, ([&] {
        result = score_result<WithGrad>(
            Op<common::DeviceOperations,
               device_t,
               scalar_t,
               int64_t,
               WithGrad>::forward(interpolation_context, coords, args...));
      }));
  return result;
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
  dispatch_cpu_cuda(
      coefficients, "bspline_prefilter_3d_inplace", [&](auto tag) {
        constexpr auto Dev = decltype(tag)::value;
        BSplinePrefilterDispatch<common::DeviceOperations, Dev>::
            prefilter_3d_inplace(
                interpolation_context,
                view_tensor<double, 4, Dev>(coefficients));
      });
  return coefficients;
}

// Receptor-vs-probe grids for every probe atom type, on the device of the
// receptor tensors. Outputs are flattened over space: [probe, nx*ny*nz] and
// [nx*ny*nz]. Cutoff-wide cells (a CSR cell list over the receptor atoms)
// bound the neighbor search; host-side scalars are CPU tensors.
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
          && (!build_lk_ball || has_shape(receptor_waters, {n_receptor, 4, 3})),
      "LK-Ball requires receptor_waters with shape [n_atoms, 4, 3]");
  auto check_tensor = [&](TCast x, ScalarType st) {
    TORCH_CHECK(
        x.tensor.device() == dev && x.tensor.scalar_type() == st
            && x.tensor.is_contiguous(),
        x.name,
        st == ScalarType::Long
            ? " must be contiguous int64 on the receptor device"
            : " must be contiguous on the receptor device with matching dtype");
  };
  check_tensor(TCAST(receptor_atom_types), ScalarType::Long);
  check_tensor(TCAST(receptor_charges), real_dtype);
  check_tensor(TCAST(receptor_waters), real_dtype);
  check_tensor(TCAST(probe_atom_types), ScalarType::Long);
  check_tensor(TCAST(ljlk_type_params), real_dtype);
  check_tensor(TCAST(cell_offsets), ScalarType::Long);
  check_tensor(TCAST(cell_indices), ScalarType::Long);
  check_tensor(TCAST(cell_origin), real_dtype);
  check_tensor(TCAST(cell_dims), ScalarType::Long);
  check_tensor(TCAST(origin), real_dtype);
  TORCH_CHECK(
      has_shape(receptor_atom_types, {n_receptor})
          && has_shape(receptor_charges, {n_receptor}),
      "receptor_atom_types and receptor_charges must have shape [n_atoms]");
  TORCH_CHECK(
      ljlk_type_params.dim() == 2 && ljlk_type_params.size(0) > 0,
      "ljlk_type_params must be a non-empty 2D table");
  TORCH_CHECK(
      cell_offsets.dim() == 1 && cell_offsets.size(0) >= 2
          && cell_indices.dim() == 1,
      "cell_offsets (len >= 2) and cell_indices must be 1D");
  TORCH_CHECK(
      has_shape(cell_origin, {3}) && has_shape(cell_dims, {3})
          && has_shape(origin, {3}),
      "cell_origin, cell_dims, and origin must have shape [3]");
  auto host_table = [&](Tensor const& t) {
    return t.device().is_cpu() && t.is_contiguous()
           && t.scalar_type() == real_dtype && t.dim() == 2 && t.size(0) == 1;
  };
  TORCH_CHECK(
      host_table(ljlk_global_params) && host_table(elec_global_params),
      "global parameter tensors must be contiguous CPU [1, *] tensors matching "
      "receptor dtype");
  auto const* w = host_values<double>(lk_ball_weights, 4, "lk_ball_weights");

  auto options = receptor_coords.options();
  int64_t const lk_p = build_lk_ball ? n_probes : 0;
  int64_t const lk_v = build_lk_ball ? n_voxels : 0;
  Tensor atr = tmol::native::empty({n_probes, n_voxels}, options);
  Tensor rep = tmol::native::empty({n_probes, n_voxels}, options);
  Tensor sol = tmol::native::empty({n_probes, n_voxels}, options);
  Tensor elec_grid = tmol::native::empty({n_voxels}, options);
  Tensor lk_ball = tmol::native::empty({lk_p, lk_v}, options);
  Tensor lk_water = tmol::native::empty({lk_p, lk_v}, options);
  Tensor lk_bridge = tmol::native::empty({lk_p, lk_v}, options);

  TMOL_DISPATCH_FLOATING_DEVICE(
      options, "build_grid", ([&] {
        using Real = scalar_t;
        GridBuildDispatch<common::DeviceOperations, device_t, Real, int64_t>::
            build(
                interpolation_context,
                TCAST(receptor_coords),
                TCAST(receptor_atom_types),
                TCAST(receptor_charges),
                TCAST(receptor_waters),
                TCAST(probe_atom_types),
                TCAST(ljlk_type_params),
                host_parameter<LJGlobalParams<Real>>(TCAST(ljlk_global_params)),
                host_parameter<ElecGlobalParams<Real>>(
                    TCAST(elec_global_params)),
                GridBuildLKWeights<Real>{
                    Real(w[0]), Real(w[1]), Real(w[2]), Real(w[3])},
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
  if (build_lk_ball)
    return {atr, rep, sol, elec_grid, lk_ball, lk_water, lk_bridge};
  return {atr, rep, sol, elec_grid};
}

using Interpolation = std::tuple<Tensor, Tensor, Tensor, Tensor>;

template <typename... Scales>
static Interpolation interpolate_with_derivatives(
    Tensor const& coefficients,
    Scales... scales,
    Tensor const& indices,
    Tensor const& grid_indices,
    double out_of_bounds_penalty) {
  static_assert(sizeof...(Scales) == 0 || sizeof...(Scales) == 1);
  std::array<Tensor, 1> const scale_inputs{std::move(scales)...};
  bool const scaled =
      sizeof...(Scales) != 0
      || is_low_precision_grid_dtype(coefficients.scalar_type());
  auto const& input = scaled ? indices : coefficients;
  ScopedCUDAGuard cuda_guard(input);
  TORCH_CHECK(
      coefficients.dim() == 4,
      "coefficients must have shape [n_grids, nx, ny, nz]");
  TORCH_CHECK(
      indices.dim() == 2 && indices.size(1) == 3,
      "indices must have shape [n_points, 3]");
  TORCH_CHECK(
      has_shape(grid_indices, {indices.size(0)}),
      "grid_indices must have shape [n_points]");
  TORCH_CHECK(
      coefficients.is_contiguous() && indices.is_contiguous()
          && grid_indices.is_contiguous(),
      "interpolation inputs must be contiguous");
  if (scaled) {
    TORCH_CHECK(
        indices.scalar_type() == ScalarType::Float,
        "scaled/low-precision grid interpolation requires float32 indices");
  } else {
    TORCH_CHECK(
        coefficients.scalar_type() == indices.scalar_type(),
        "coefficients and indices must have the same dtype");
  }
  TORCH_CHECK(
      grid_indices.scalar_type() == ScalarType::Long,
      "grid_indices must be int64");
  TORCH_CHECK(
      coefficients.device() == indices.device()
          && coefficients.device() == grid_indices.device(),
      "interpolation inputs must be on the same device");
  TORCH_CHECK(
      coefficients.size(0) > 0, "coefficient dimensions must be positive");
  check_grid_plane(coefficients);
  TORCH_CHECK(indices.size(0) <= kMaxInt, "too many interpolation points");
  TORCH_CHECK(
      std::isfinite(out_of_bounds_penalty) && out_of_bounds_penalty >= 0.0,
      "out_of_bounds_penalty must be finite and nonnegative");

  Interpolation outputs;
  dispatch_grid(
      input, coefficients, scaled, "grid_interp_derivatives", [&](auto v) {
        using Real = typename decltype(v)::Scalar;
        auto res = decltype(v)::Interp::forward_with_derivatives(
            interpolation_context,
            v.grid(TCAST(coefficients)),
            v.template view<Vec<Real, 3>, 1>(TCAST(indices)),
            v.template i64<1>(TCAST(grid_indices)),
            Real(out_of_bounds_penalty),
            v.scale(scale_inputs[0], coefficients));
        outputs = std::apply(
            [](auto const&... packs) { return Interpolation{packs.tensor...}; },
            res);
      });
  return outputs;
}

template <bool WithGrad>
static ScoreResult<WithGrad> live_hbond(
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
  LiveInputs in(ligand_coords);
  in.real(TCAST(receptor_donors));
  in.real(TCAST(receptor_acceptors));
  in.real(TCAST(cell_origin));
  in.real(TCAST(pair_params));
  in.real(TCAST(global_params));
  TORCH_CHECK(
      pair_polynomials.device() == in.device
          && pair_polynomials.scalar_type() == tmol::native::kFloat64
          && pair_polynomials.is_contiguous(),
      "pair_polynomials must be contiguous float64 on the coordinate device");
  in.i64(TCAST(ligand_donor_atoms));
  in.i64(TCAST(ligand_donor_types));
  in.i64(TCAST(ligand_acceptor_atoms));
  in.i64(TCAST(ligand_acceptor_types));
  in.i64(TCAST(receptor_donor_types));
  in.i64(TCAST(receptor_acceptor_types));
  in.i64(TCAST(cell_dims));
  in.i64(TCAST(receptor_donor_cell_offsets));
  in.i64(TCAST(receptor_donor_cell_indices));
  in.i64(TCAST(receptor_acceptor_cell_offsets));
  in.i64(TCAST(receptor_acceptor_cell_indices));
  auto lig = [](Tensor const& a, Tensor const& t, int w) {
    return a.dim() == 3 && a.size(2) == w
           && has_shape(t, {a.size(0), a.size(1)});
  };
  auto rec = [](Tensor const& s, Tensor const& t, int w) {
    return s.dim() == 3 && s.size(1) == w && s.size(2) == 3
           && has_shape(t, {s.size(0)});
  };
  TORCH_CHECK(
      lig(ligand_donor_atoms, ligand_donor_types, 2),
      "ligand donor arrays have inconsistent shapes");
  TORCH_CHECK(
      lig(ligand_acceptor_atoms, ligand_acceptor_types, 3),
      "ligand acceptor arrays have inconsistent shapes");
  TORCH_CHECK(
      ligand_donor_types.size(0) > 0
          && ligand_acceptor_types.size(0) == ligand_donor_types.size(0)
          && ligand_coords.size(0) % ligand_donor_types.size(0) == 0,
      "ligand site tables need one row per pool pose, dividing the batch");
  TORCH_CHECK(
      rec(receptor_donors, receptor_donor_types, 2),
      "receptor donor arrays have inconsistent shapes");
  TORCH_CHECK(
      rec(receptor_acceptors, receptor_acceptor_types, 3),
      "receptor acceptor arrays have inconsistent shapes");
  check_cells(cell_origin, cell_dims);
  TORCH_CHECK(
      pair_params.dim() == 3 && pair_params.size(2) == 3
          && has_shape(
              pair_polynomials, {pair_params.size(0), pair_params.size(1), 48}),
      "hbond pair parameter tables have inconsistent shapes");
  TORCH_CHECK(
      has_shape(global_params, {1, 6}), "global_params must have shape [1, 6]");
  TORCH_CHECK(
      ligand_coords.size(0) <= kMaxInt && ligand_coords.size(1) <= kMaxInt,
      "live hbond dimensions exceed kernel integer range");
  check_cell_offsets(
      receptor_donor_cell_offsets, receptor_acceptor_cell_offsets);
  TORCH_CHECK(
      has_shape(receptor_donor_cell_indices, {receptor_donors.size(0)})
          && has_shape(
              receptor_acceptor_cell_indices, {receptor_acceptors.size(0)}),
      "cell index arrays must contain every receptor site once");
  return dispatch_live<WithGrad, LiveHBondDispatch>(
      WithGrad ? "live_hbond" : "live_hbond_energy",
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
}

template <bool WithGrad>
static ScoreResult<WithGrad> live_lk_ball(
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
    Tensor const& global_params,
    bool use_cell_list) {
  LiveInputs in(ligand_coords);
  in.real(TCAST(ligand_atom_params));
  in.real(TCAST(ligand_water_params));
  in.real(TCAST(receptor_coords));
  in.real(TCAST(receptor_params));
  in.real(TCAST(receptor_waters));
  in.real(TCAST(cell_origin));
  in.real(TCAST(global_params));
  in.i64(TCAST(ligand_heavy_atoms));
  in.i64(TCAST(ligand_polar_atoms));
  in.i64(TCAST(ligand_atom_to_polar));
  in.i64(TCAST(ligand_water_kinds));
  in.i64(TCAST(ligand_water_atoms));
  in.i64(TCAST(ligand_water_is_ring));
  in.i64(TCAST(cell_dims));
  in.i64(TCAST(receptor_cell_offsets));
  in.i64(TCAST(receptor_cell_indices));
  in.i64(TCAST(receptor_polar_cell_offsets));
  in.i64(TCAST(receptor_polar_cell_indices));
  int64_t const n_atoms = ligand_coords.size(1);
  int64_t const n_tables = ligand_atom_params.size(0);
  int64_t const n_polar =
      ligand_polar_atoms.dim() == 2 ? ligand_polar_atoms.size(1) : -1;
  int64_t const n_receptor = receptor_coords.size(0);
  TORCH_CHECK(
      has_shape(ligand_atom_params, {n_tables, n_atoms, 5}),
      "ligand_atom_params must have shape [table pose, n_atoms, 5]");
  TORCH_CHECK(
      n_tables > 0 && ligand_coords.size(0) % n_tables == 0,
      "ligand LK-ball tables need one row per pool pose, dividing the batch");
  TORCH_CHECK(
      ligand_heavy_atoms.dim() == 2 && ligand_polar_atoms.dim() == 2
          && ligand_heavy_atoms.size(0) == n_tables
          && ligand_polar_atoms.size(0) == n_tables
          && has_shape(ligand_atom_to_polar, {n_tables, n_atoms}),
      "ligand atom index arrays have inconsistent shapes");
  TORCH_CHECK(
      water_shapes(
          ligand_water_kinds,
          ligand_water_atoms,
          ligand_water_params,
          ligand_water_is_ring,
          n_tables,
          n_polar),
      "ligand water arrays have inconsistent shapes");
  TORCH_CHECK(
      has_shape(receptor_coords, {n_receptor, 3}) && n_receptor > 0
          && has_shape(receptor_params, {n_receptor, 5})
          && has_shape(receptor_waters, {n_receptor, 4, 3}),
      "receptor LK-ball arrays have inconsistent shapes");
  check_cells(cell_origin, cell_dims);
  check_cell_offsets(receptor_cell_offsets, receptor_polar_cell_offsets);
  TORCH_CHECK(
      has_shape(receptor_cell_indices, {n_receptor})
          && receptor_polar_cell_indices.dim() == 1,
      "receptor cell index arrays have inconsistent shapes");
  TORCH_CHECK(
      has_shape(global_params, {1, 5}), "global_params must have shape [1, 5]");
  TORCH_CHECK(
      ligand_coords.size(0) <= kMaxInt && n_atoms <= kMaxInt
          && n_polar <= kMaxInt,
      "live LK-ball dimensions exceed kernel integer range");
  return dispatch_live<WithGrad, LiveLKBallDispatch>(
      WithGrad ? "live_lk_ball" : "live_lk_ball_energy",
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
}

// The scaled schemas insert one scale per coefficient grid before origin.
// Bind those argument types at registration so both schemas use one body.
template <bool WithGrad, typename... Scales>
static ScoreResult<WithGrad> grid_score_atoms(
    Tensor const& coords,
    Tensor const& grid_atoms,
    Tensor const& atom_types,
    Tensor const& charges,
    Tensor const& atr,
    Tensor const& rep,
    Tensor const& sol,
    Tensor const& elec,
    Tensor const& lk_ball,
    Scales... scales,
    Tensor const& origin,
    double voxel_spacing,
    Tensor const& weights,
    double out_of_bounds_penalty) {
  static_assert(sizeof...(Scales) == 0 || sizeof...(Scales) == 5);
  std::array<Tensor, 5> const scale_inputs{std::move(scales)...};
  bool const scaled =
      sizeof...(Scales) != 0 || is_low_precision_grid_dtype(atr.scalar_type());
  ScopedCUDAGuard cuda_guard(coords);
  auto const grids = {&atr, &rep, &sol, &elec, &lk_ball};
  check_grid_layout(coords, grids);
  TORCH_CHECK(
      grid_atoms.dim() == 1 && grid_atoms.is_contiguous(),
      "grid_atoms must be a contiguous 1D tensor");
  TORCH_CHECK(
      atom_types.is_contiguous() && charges.is_contiguous(),
      "atom_types and charges must be contiguous");
  TORCH_CHECK(
      has_shape(origin, {3}) && origin.is_contiguous(),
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
  for (auto t :
       {&grid_atoms,
        &atom_types,
        &charges,
        &origin,
        &weights,
        &atr,
        &rep,
        &sol,
        &elec,
        &lk_ball})
    TORCH_CHECK(t->device() == dev, "atom grid input device mismatch");
  check_scales(scale_inputs, dev, "atom");
  if (scaled) {
    TORCH_CHECK(
        coords.scalar_type() == ScalarType::Float,
        "scaled/low-precision grid_score_atoms requires float32 coords");
    for (auto g : grids)
      TORCH_CHECK(
          g->scalar_type() == atr.scalar_type(),
          "all coefficient grids must share the same storage dtype");
  }
  TORCH_CHECK(
      atom_types.dim() == 2 && atom_types.size(1) == grid_atoms.size(0)
          && charges.sizes() == atom_types.sizes(),
      "atom_types and charges must have shape [table pose, grid atom]");
  TORCH_CHECK(
      atom_types.size(0) > 0 && coords.size(0) % atom_types.size(0) == 0,
      "grid atom tables need one row per pool pose, dividing the batch");
  TORCH_CHECK(
      coords.size(0) <= kMaxInt && coords.size(1) <= kMaxInt
          && grid_atoms.size(0) <= kMaxInt && n_types <= kMaxInt
          && (grid_atoms.size(0) == 0
              || coords.size(0) <= kMaxInt / grid_atoms.size(0)),
      "grid_score_atoms dimensions exceed kernel integer range");

  ScoreResult<WithGrad> result;
  constexpr auto name =
      WithGrad ? "grid_score_atoms" : "grid_score_atoms_energy";
  dispatch_grid<true>(coords, atr, scaled, name, [&](auto v) {
    using Views = decltype(v);
    using Real = typename Views::Scalar;
    using Dispatch = typename Views::template Score<
        WithGrad || Views::device == tmol::Device::MPS>;
    typename Dispatch::CtxT ctx{};
    ctx.coords = v.template vec3<2>(TCAST(coords));
    ctx.grid_atoms = v.template i64<1>(TCAST(grid_atoms));
    ctx.atom_types = v.template i64<2>(TCAST(atom_types));
    ctx.charges = v.template real<2>(TCAST(charges));
    ctx.atr = v.grid(TCAST(atr));
    ctx.rep = v.grid(TCAST(rep));
    ctx.sol = v.grid(TCAST(sol));
    ctx.elec = v.grid(TCAST(elec));
    ctx.lk_ball = v.grid(TCAST(lk_ball));
    ctx.origin = v.template real<1>(TCAST(origin));
    ctx.voxel_spacing = Real(voxel_spacing);
    ctx.weights = v.template real<1>(TCAST(weights));
    ctx.out_of_bounds_penalty = Real(out_of_bounds_penalty);
    if constexpr (Views::has_scales) {
      ctx.scales = {
          v.scale(scale_inputs[0], atr),
          v.scale(scale_inputs[1], rep),
          v.scale(scale_inputs[2], sol),
          v.scale(scale_inputs[3], elec),
          v.scale(scale_inputs[4], lk_ball)};
    }
    auto out = Dispatch::atoms(interpolation_context, ctx);
    if constexpr (!WithGrad && Dispatch::computes_gradient)
      result = std::get<0>(out).tensor;  // Metal always produces both outputs.
    else
      result = score_result<WithGrad>(out);
  });
  return result;
}

template <typename... Scales>
struct WaterOp {
  template <bool WithGrad, typename... Outputs>
  static Tensor score(
      Tensor const& coords,
      Tensor const& polar_atoms,
      Tensor const& water_kinds,
      Tensor const& water_atoms,
      Tensor const& water_params,
      Tensor const& water_is_ring,
      Tensor const& polar_types,
      Tensor const& water_grid,
      Tensor const& bridge_grid,
      Scales... scales,
      Tensor const& origin,
      double voxel_spacing,
      double water_distance,
      double fade,
      bool bridge_enabled,
      Tensor const& energy,
      Outputs... outputs) {
    static_assert(sizeof...(Scales) == 0 || sizeof...(Scales) == 2);
    static_assert(
        sizeof...(Outputs) == size_t(WithGrad)
        || (sizeof...(Scales) == 0
            && sizeof...(Outputs) == size_t(WithGrad) + 1));
    Tensor const dummy{};
    auto outs = std::tie(outputs..., dummy, dummy);
    Tensor const& gradient =
        WithGrad ? static_cast<Tensor const&>(std::get<0>(outs)) : dummy;
    Tensor const& packed = std::get<size_t(WithGrad)>(outs);
    std::array<Tensor, 2> const scale_inputs{std::move(scales)...};
    ScopedCUDAGuard cuda_guard(coords);
    auto const inputs = {
        &polar_atoms,
        &water_kinds,
        &water_atoms,
        &water_params,
        &water_is_ring,
        &polar_types,
        &water_grid,
        &bridge_grid,
        &origin,
        &energy};
    auto check_inputs = [&](char const* dmsg, char const* cmsg) {
      auto const dev = coords.device();
      for (auto t : inputs) {
        TORCH_CHECK(t->device() == dev, dmsg);
        if (cmsg) TORCH_CHECK(t->is_contiguous(), cmsg);
      }
      if (cmsg) {
        if (gradient.defined())
          TORCH_CHECK(
              gradient.device() == dev, "water grid gradient device mismatch");
      } else if constexpr (WithGrad) {
        TORCH_CHECK(gradient.device() == dev, dmsg);
      }
    };
    if (packed.defined()) {
      TORCH_CHECK(
          coords.is_cuda() && coords.scalar_type() == tmol::native::kFloat32
              && packed.scalar_type() == coords.scalar_type() && bridge_enabled,
          "packed water grids require active float32 CUDA bridge coefficients");
      TORCH_CHECK(
          packed.device() == coords.device(),
          "packed water input device mismatch");
      check_inputs("packed water input device mismatch", nullptr);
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
    bool const scaled =
        sizeof...(Scales) != 0
        || is_low_precision_grid_dtype(water_grid.scalar_type());
    check_grid_layout(coords, {&water_grid, &bridge_grid});
    TORCH_CHECK(
        has_shape(origin, {3}) && origin.is_contiguous(),
        "origin must be a contiguous [3] tensor");
    TORCH_CHECK(
        has_shape(energy, {coords.size(0)}) && energy.is_contiguous()
            && energy.scalar_type() == coords.scalar_type(),
        "energy must be a contiguous [n_poses] tensor matching coords dtype");
    if (gradient.defined())
      TORCH_CHECK(
          gradient.sizes() == coords.sizes() && gradient.is_contiguous()
              && gradient.scalar_type() == coords.scalar_type(),
          "gradient must be a contiguous tensor matching coords shape and "
          "dtype");
    TORCH_CHECK(
        water_grid.size(0) > 0
            && (!bridge_enabled || bridge_grid.size(0) == water_grid.size(0)),
        "water and bridge coefficient grids have incompatible channel counts");
    check_inputs(
        "water grid input device mismatch",
        "water grid inputs must be contiguous");
    check_scales(scale_inputs, coords.device(), "water");
    if (scaled) {
      TORCH_CHECK(
          coords.scalar_type() == ScalarType::Float,
          "scaled/low-precision grid_score_waters requires float32 coords");
      TORCH_CHECK(
          bridge_grid.scalar_type() == water_grid.scalar_type(),
          "water_grid and bridge_grid must share the same storage dtype");
    }
    int64_t const n_tables = water_kinds.size(0);
    int64_t const n_polar = polar_atoms.dim() == 2 ? polar_atoms.size(1) : -1;
    TORCH_CHECK(
        polar_atoms.dim() == 2 && polar_types.dim() == 2
            && water_kinds.dim() == 3 && water_atoms.dim() == 4
            && water_params.dim() == 4 && water_is_ring.dim() == 3,
        "grid LK-ball water tables must carry a leading table-pose axis");
    TORCH_CHECK(
        has_shape(polar_atoms, {n_tables, n_polar})
            && polar_types.sizes() == polar_atoms.sizes()
            && water_shapes(
                water_kinds,
                water_atoms,
                water_params,
                water_is_ring,
                n_tables,
                n_polar),
        "grid LK-ball water tables have inconsistent shapes");
    TORCH_CHECK(
        n_tables > 0 && coords.size(0) % n_tables == 0,
        "grid LK-ball tables need one row per pool pose, dividing the batch");
    TORCH_CHECK(
        coords.size(0) <= kMaxInt && coords.size(1) <= kMaxInt
            && water_grid.size(0) <= kMaxInt && n_polar <= kMaxInt / 4
            && (n_polar == 0 || coords.size(0) <= kMaxInt / (n_polar * 4)),
        "grid_score_waters dimensions exceed kernel integer range");
    constexpr auto name =
        WithGrad ? "grid_score_waters" : "grid_score_waters_energy";
    dispatch_grid(coords, water_grid, scaled, name, [&](auto v) {
      using Views = decltype(v);
      using Real = typename Views::Scalar;
      TView<GridVec<Real, 3>, 2, Views::device> grad{};
      if constexpr (WithGrad) grad = v.template vec3<2>(TCAST(gradient));
      Views::template Score<WithGrad>::waters(
          interpolation_context,
          v.template vec3<2>(TCAST(coords)),
          v.template i64<2>(TCAST(polar_atoms)),
          v.template i64<3>(TCAST(water_kinds)),
          v.template i64<4>(TCAST(water_atoms)),
          v.template vec3<3>(TCAST(water_params)),
          v.template i64<3>(TCAST(water_is_ring)),
          v.template i64<2>(TCAST(polar_types)),
          v.grid(TCAST(water_grid)),
          v.grid(TCAST(bridge_grid)),
          v.template real<1>(TCAST(origin)),
          Real(voxel_spacing),
          Real(water_distance),
          Real(fade),
          bridge_enabled,
          v.template real<1>(TCAST(energy)),
          grad,
          !scaled && packed.defined() ? packed.data_ptr<float>() : nullptr,
          v.scale(scale_inputs[0], water_grid),
          v.scale(scale_inputs[1], bridge_grid));
    });
    return energy;
  }
};

using ScaledWaterOp = WaterOp<Tensor, Tensor>;

TMOL_LIBRARY(tmol_gridscore, m) {
  m.def(
      "bspline_prefilter_3d_inplace(Tensor(a!) coefficients) -> Tensor(a!)",
      TMOL_FN(&bspline_prefilter_3d_inplace));
#define TMOL_WATER_INPUTS                                           \
  "Tensor coords, Tensor polar_atoms, Tensor water_kinds, "         \
  "Tensor water_atoms, Tensor water_params, Tensor water_is_ring, " \
  "Tensor polar_types, Tensor water_grid, Tensor bridge_grid, "
#define TMOL_WATER_OPTIONS                                     \
  "Tensor origin, float voxel_spacing, float water_distance, " \
  "float fade, bool bridge_enabled, Tensor(a!) energy"
  m.def(
      "grid_score_waters_packed(" TMOL_WATER_INPUTS TMOL_WATER_OPTIONS
      ", Tensor(b!) gradient, Tensor packed) -> Tensor(a!)",
      TMOL_FN(&WaterOp<>::score<true, Tensor, Tensor>));
  m.def(
      "grid_score_waters_energy_packed(" TMOL_WATER_INPUTS TMOL_WATER_OPTIONS
      ", Tensor packed) -> Tensor(a!)",
      TMOL_FN(&WaterOp<>::score<false, Tensor>));
  m.def("build_grid", TMOL_FN(&build_grid));
  m.def(
      "interpolate_with_derivatives", TMOL_FN(&interpolate_with_derivatives<>));
  m.def(
      "interpolate_with_derivatives_scaled",
      TMOL_FN(&interpolate_with_derivatives<Tensor>));
  m.def("live_hbond", TMOL_FN(&live_hbond<true>));
  m.def("live_hbond_energy", TMOL_FN(&live_hbond<false>));
  m.def("live_lk_ball", TMOL_FN(&live_lk_ball<true>));
  m.def("live_lk_ball_energy", TMOL_FN(&live_lk_ball<false>));
  m.def("grid_score_atoms", TMOL_FN(&grid_score_atoms<true>));
  m.def(
      "grid_score_atoms_scaled",
      TMOL_FN(&grid_score_atoms<true, Tensor, Tensor, Tensor, Tensor, Tensor>));
  m.def("grid_score_atoms_energy", TMOL_FN(&grid_score_atoms<false>));
  m.def(
      "grid_score_atoms_energy_scaled",
      TMOL_FN(
          &grid_score_atoms<false, Tensor, Tensor, Tensor, Tensor, Tensor>));
  m.def(
      "grid_score_waters(" TMOL_WATER_INPUTS TMOL_WATER_OPTIONS
      ", Tensor(b!) gradient) -> Tensor(a!)",
      TMOL_FN(&WaterOp<>::score<true, Tensor>));
  m.def(
      "grid_score_waters_scaled(" TMOL_WATER_INPUTS
      "Tensor water_scale, Tensor bridge_scale, " TMOL_WATER_OPTIONS
      ", Tensor(b!) gradient) -> Tensor(a!)",
      TMOL_FN(&ScaledWaterOp::score<true, Tensor>));
  m.def(
      "grid_score_waters_energy(" TMOL_WATER_INPUTS TMOL_WATER_OPTIONS
      ") -> Tensor(a!)",
      TMOL_FN(&WaterOp<>::score<false>));
  m.def(
      "grid_score_waters_energy_scaled(" TMOL_WATER_INPUTS
      "Tensor water_scale, Tensor bridge_scale, " TMOL_WATER_OPTIONS
      ") -> Tensor(a!)",
      TMOL_FN(&ScaledWaterOp::score<false>));
#undef TMOL_WATER_OPTIONS
#undef TMOL_WATER_INPUTS
}

}  // namespace tmol::score::gridscore::potentials
