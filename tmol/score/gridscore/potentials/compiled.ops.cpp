#include <tmol/utility/tensor/native_library.hh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
#ifdef WITH_CUDA
#include <optional>
#include <tmol/utility/tensor/native_cuda.hh>
#endif

#include <tmol/score/common/counting.hh>
#include <tmol/score/common/device_operations.hh>
#include <tmol/score/gridscore/potentials/grid_build.hh>
#include <tmol/backends/torch/grid.hh>
#include <tmol/score/gridscore/potentials/grid_score.hh>
#include <tmol/score/gridscore/potentials/live_hbond.hh>
#include <tmol/score/gridscore/potentials/live_lk_ball.hh>
#include <tmol/utility/function_dispatch/aten.hh>
#include <tmol/utility/tensor/TensorUtil.h>
#include <tmol/utility/tensor/context_manager.hh>

namespace tmol::score::gridscore::potentials {

using tmol::native::ScalarType;
using tmol::native::Tensor;
using tmol::score::elec::potentials::ElecGlobalParams;
using tmol::score::ljlk::potentials::LJGlobalParams;

ContextManager interpolation_context;

namespace {

constexpr int64_t kMaxInt = std::numeric_limits<int>::max();

template <class... Args>
void chk(bool ok, Args const&... args) {
  TORCH_CHECK(ok, args...);
}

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

struct NamedTensor {
  Tensor const* tensor;
  char const* name;

  Tensor const& raw() const { return *tensor; }

  template <typename T, size_t N, Device D, PtrTag P>
  operator TView<T, N, D, P>() const {
    return view_tensor<T, N, D, P>(*tensor, std::string(name));
  }
};
#define NT(NAME) \
  NamedTensor { &(NAME), #NAME }

enum class K { Skip, Real, F64, I64 };
struct Spec {
  K kind;
  NamedTensor arg;
};

// Only offsets inside one channel are narrowed in the CUDA stencil loops.
void check_grid_plane(Tensor const& g) {
  int64_t const nx = g.size(1), ny = g.size(2), nz = g.size(3);
  chk(nx > 0 && ny > 0 && nz > 0, "grid spatial dimensions must be positive");
  chk(nx <= kMaxInt / ny / nz,
      "grid channel exceeds signed 32-bit voxel index range");
}

bool has_shape(Tensor const& t, std::initializer_list<int64_t> s) {
  return t.dim() == static_cast<int64_t>(s.size())
         && std::equal(s.begin(), s.end(), t.sizes().begin());
}

template <size_t N>
void check_all(
    tmol::native::Device dev,
    char const* dmsg,
    char const* cmsg,
    std::array<NamedTensor, N> const& ts) {
  for (size_t i = 1; i < N; ++i) {
    chk(ts[i].raw().device() == dev, dmsg);
    if (cmsg) chk(ts[i].raw().is_contiguous(), cmsg);
  }
}

void check_scaled_inputs(
    Tensor const& coords,
    std::initializer_list<Tensor const*> grids,
    Tensor const* scales,
    size_t n_scales,
    bool scaled,
    bool is_atom) {
  for (size_t i = 0; i < n_scales; ++i)
    if (scales[i].defined())
      chk(scales[i].device() == coords.device(),
          is_atom ? "atom" : "water",
          " grid scale tensor device mismatch");
  if (!scaled) return;
  chk(coords.scalar_type() == ScalarType::Float,
      "scaled/low-precision grid_score_",
      is_atom ? "atoms" : "waters",
      " requires float32 coords");
  auto const st = (*grids.begin())->scalar_type();
  char const* msg =
      is_atom ? "all coefficient grids must share the same storage dtype"
              : "water_grid and bridge_grid must share the same storage dtype";
  for (auto g : grids) chk(g->scalar_type() == st, msg);
}

Tensor const& raw(NamedTensor const& x) { return x.raw(); }
Tensor const& raw(Spec const& x) { return x.arg.raw(); }

template <class E>
bool water_shapes(E const* w, int64_t t, int64_t n) {
  auto const &k = raw(w[0]), &a = raw(w[1]), &p = raw(w[2]), &r = raw(w[3]);
  return has_shape(k, {t, n, 4}) && has_shape(a, {t, n, 4, 3})
         && p.sizes() == a.sizes() && r.sizes() == k.sizes();
}

void check_table_rows(int64_t batch, int64_t tables, char const* what) {
  chk(tables > 0 && batch % tables == 0,
      what,
      " need one row per pool pose, dividing the batch");
}

bool fits_grid_work(
    Tensor const& coords, int64_t n_ch, int64_t n_sites, int64_t mult) {
  int64_t const np = coords.size(0);
  return np <= kMaxInt && coords.size(1) <= kMaxInt && n_ch <= kMaxInt
         && n_sites <= kMaxInt / mult
         && (n_sites == 0 || np <= kMaxInt / (n_sites * mult));
}

struct LiveInputs {
  ScopedCUDAGuard guard;
  tmol::native::Device dev;
  ScalarType dt;

  explicit LiveInputs(Tensor const& c)
      : guard(c), dev(c.device()), dt(c.scalar_type()) {
    chk(c.dim() == 3 && c.size(2) == 3 && c.size(0) > 0 && c.size(1) > 0,
        "ligand_coords must have shape [n_poses, n_atoms, 3]");
    chk(c.is_contiguous(), "ligand_coords must be contiguous");
  }

  template <size_t N>
  void check(std::array<Spec, N> const& xs) const {
    auto one = [&](NamedTensor const& x, ScalarType st, char const* msg) {
      chk(x.raw().scalar_type() == st, x.name, msg);
      chk(x.raw().device() == dev, x.name, " must match coordinate device");
      chk(x.raw().is_contiguous(), x.name, " must be contiguous");
    };
    for (auto const& [k, x] : xs)
      if (k == K::Real) one(x, dt, " must match coordinate dtype");
    for (auto const& [k, x] : xs)
      if (k == K::F64)
        chk(x.raw().device() == dev
                && x.raw().scalar_type() == tmol::native::kFloat64
                && x.raw().is_contiguous(),
            x.name,
            " must be contiguous float64 on the coordinate device");
    for (auto const& [k, x] : xs)
      if (k == K::I64) one(x, ScalarType::Long, " must be int64");
  }

  static void check_cell_box(Tensor const& origin, Tensor const& dims) {
    chk(has_shape(origin, {3}) && has_shape(dims, {3}),
        "cell origin and dimensions must have shape [3]");
  }
  static void check_cell_offsets(Tensor const& a, Tensor const& b) {
    chk(a.dim() == 1 && a.size(0) > 1 && has_shape(b, {a.size(0)}),
        "receptor cell offset arrays must have matching positive lengths");
  }
};

template <typename T>
T const* host_values(Tensor const& v, int n, char const* name) {
  chk(v.device().is_cpu() && v.is_contiguous() && v.numel() == n,
      name,
      " must contain ",
      n,
      " contiguous CPU values");
  return v.data_ptr<T>();
}

template <class Fn>
void dispatch_cpu_cuda(Tensor const& t, char const* op, Fn fn) {
  auto const d = t.device().type();
  if (d == tmol::native::kCPU)
    fn(std::integral_constant<tmol::Device, tmol::Device::CPU>{});
  else if (d == tmol::native::kCUDA) {
#ifdef WITH_CUDA
    fn(std::integral_constant<tmol::Device, tmol::Device::CUDA>{});
#else
    chk(false, "CUDA backend not enabled");
#endif
  } else
    chk(false, op, " is supported on CPU and CUDA");
}

bool is_low_prec(ScalarType st) {
  return st == ScalarType::Half || st == ScalarType::BFloat16
         || st == ScalarType::Float8_e4m3fn;
}

template <size_t B, class Arr, class Fn, size_t... I>
void slice_apply_i(Arr const& a, Fn&& fn, std::index_sequence<I...>) {
  fn(a[B + I]...);
}

template <size_t B, size_t N, class Arr, class Fn>
void slice_apply(Arr const& a, Fn&& fn) {
  slice_apply_i<B>(a, fn, std::make_index_sequence<N>{});
}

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
  template <bool G>
  using Score = GridScoreDispatch<
      common::DeviceOperations,
      Dev,
      Real,
      int64_t,
      Storage,
      has_scales,
      G>;
  struct Arg {
    NamedTensor x;
    template <class T, size_t R, tmol::PtrTag P>
    operator TView<T, R, Dev, P>() const {
      return Scaled ? view_tensor<T, R, Dev, P>(x.raw())
                    : view_tensor<T, R, Dev, P>(x.raw(), std::string(x.name));
    }
  };
  Arg operator()(NamedTensor x) const { return {x}; }

  TView<Storage, 4, Dev> grid(NamedTensor x) const {
    if constexpr (!Scaled)
      return view_tensor<Storage, 4, Dev>(x.raw(), std::string(x.name));
    else
      return {
          reinterpret_cast<Storage*>(x.raw().data_ptr()),
          x.raw().sizes().data(),
          x.raw().strides().data()};
  }

  TView<Real, 1, Dev> scale(Tensor const& t, Tensor const& g) const {
    if constexpr (!Scaled) {
      return {};
    } else {
      if (!t.defined() || t.numel() == 0) return {};
      chk(t.dim() == 1 && t.is_contiguous()
              && t.scalar_type() == ScalarType::Float
              && t.device() == g.device() && t.size(0) == g.size(0),
          "grid scale tensor must be contiguous 1D float32 on the grid device "
          "with matching channel count");
      return {t.data_ptr<float>(), t.sizes().data(), t.strides().data()};
    }
  }
};

template <class Fn>
void dispatch_grid(
    Tensor const& c, Tensor const& g, bool scaled, char const* name, Fn fn) {
  if (!scaled) {
    auto opt = c.options();
    TMOL_DISPATCH_FLOATING_DEVICE(
        opt, name, ([&] { fn(GridViews<device_t, scalar_t>{}); }));
    return;
  }
  auto const st = g.scalar_type();
  dispatch_cpu_cuda(c, "low-precision grid storage", [&](auto tag) {
    constexpr auto Dev = decltype(tag)::value;
    auto run = [&](auto s) { fn(GridViews<Dev, float, decltype(s), true>{}); };
    if (st == ScalarType::Float)
      run(float{});
    else if (st == ScalarType::Half)
      run(GridHalf{});
    else if (st == ScalarType::BFloat16)
      run(GridBFloat16{});
    else if (st == ScalarType::Float8_e4m3fn)
      run(GridFP8E4M3{});
    else
      chk(false,
          "unsupported grid coefficient dtype (expected float32, float16, "
          "bfloat16, or float8_e4m3fn)");
  });
}

void check_grid_layout(
    Tensor const& c,
    std::initializer_list<Tensor const*> grids,
    Tensor const* origin = nullptr) {
  auto const& f = **grids.begin();
  for (auto g : grids) {
    chk(g->dim() == 4, "grid coefficients must be 4D");
    chk(g->is_contiguous(), "grid coefficients must be contiguous");
    chk(g->size(1) == f.size(1) && g->size(2) == f.size(2)
            && g->size(3) == f.size(3),
        "grid spatial dimensions must match");
  }
  check_grid_plane(f);
  chk(c.dim() == 3 && c.size(2) == 3 && c.is_contiguous(),
      "coords must be a contiguous [n_poses, n_atoms, 3] tensor");
  if (origin)
    chk(has_shape(*origin, {3}) && origin->is_contiguous(),
        "origin must be a contiguous [3] tensor");
}

template <bool WithGrad>
using ScoreResult =
    std::conditional_t<WithGrad, std::tuple<Tensor, Tensor>, Tensor>;

template <bool WithGrad, class Out>
ScoreResult<WithGrad> score_result(Out const& o) {
  if constexpr (WithGrad)
    return {std::get<0>(o).tensor, std::get<1>(o).tensor};
  else
    return o.tensor;
}

template <
    bool WithGrad,
    template <template <Device> class, Device, class, class, bool> class Op,
    size_t N,
    class... Extra>
ScoreResult<WithGrad> dispatch_live(
    char const* name, std::array<Spec, N> const& args, Extra... extra) {
  ScoreResult<WithGrad> res;
  TMOL_DISPATCH_FLOATING_DEVICE(
      args[0].arg.raw().options(), name, ([&] {
        res = score_result<WithGrad>(std::apply(
            [&](auto const&... x) {
              return Op<
                  common::DeviceOperations,
                  device_t,
                  scalar_t,
                  int64_t,
                  WithGrad>::forward(interpolation_context, x.arg..., extra...);
            },
            args));
      }));
  return res;
}

}  // namespace

// In-place mirror-boundary cubic B-spline prefilter along the three spatial
// axes of a contiguous [batch, nx, ny, nz] float64 tensor on CPU or CUDA.
Tensor bspline_prefilter_3d_inplace(Tensor coefficients) {
  auto const& c = coefficients;
  ScopedCUDAGuard cuda_guard(c);
  chk(c.dim() == 4,
      "bspline_prefilter_3d_inplace expects a 4D [batch, nx, ny, nz] tensor");
  chk(c.is_contiguous(),
      "bspline_prefilter_3d_inplace requires a contiguous tensor");
  chk(c.scalar_type() == tmol::native::kFloat64,
      "bspline_prefilter_3d_inplace requires float64");
  chk(c.size(1) > 0 && c.size(2) > 0 && c.size(3) > 0,
      "spatial grid dimensions must be positive");
  if (c.numel() == 0) return coefficients;
  dispatch_cpu_cuda(c, "bspline_prefilter_3d_inplace", [&](auto tag) {
    auto ref = tmol::torch_bridge::to_ref(c);
    tmol::kernels::StageCtx stage{
        {&ref, 1}, {&ref, 1}, int64_t(tmol::kernels::GridOp::Prefilter)};
    tmol::torch_bridge::run_grid<decltype(tag)::value>(c, stage, 1.0, 0.0);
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
  auto const& rc = receptor_coords;
  ScopedCUDAGuard cuda_guard(rc);
  auto const dev = rc.device();
  auto const dt = rc.scalar_type();
  chk(rc.dim() == 2 && rc.size(1) == 3 && rc.size(0) > 0 && rc.is_contiguous()
          && (dt == ScalarType::Float || dt == ScalarType::Double),
      "receptor_coords must be contiguous float32/float64 with shape [n_atoms "
      "> 0, 3]");
  chk(probe_atom_types.dim() == 1 && probe_atom_types.size(0) > 0,
      "at least one probe type is required");
  float const sp_f = static_cast<float>(voxel_spacing);
  chk(std::isfinite(voxel_spacing) && voxel_spacing > 0.0
          && (dt != ScalarType::Float || (std::isfinite(sp_f) && sp_f > 0.0f)),
      "voxel_spacing must be finite, positive, and representable in coordinate "
      "dtype");
  int64_t const n_rec = rc.size(0), n_probes = probe_atom_types.size(0);
  int64_t const* dp = host_values<int64_t>(dims, 3, "dims");
  int64_t const nx = dp[0], ny = dp[1], nz = dp[2];
  chk(nx > 0 && ny > 0 && nz > 0, "grid dimensions must be positive");
  auto mul = [](int64_t a, int64_t b) {
    return common::checked_count_product(a, b, "grid dimensions");
  };
  int64_t const n_vox = mul(mul(nx, ny), nz);
  chk(n_vox <= (std::numeric_limits<int32_t>::max() - 1) / n_probes,
      "grid dimensions must fit 32-bit work indices");
  chk(receptor_waters.dim() == 3
          && (!build_lk_ball || has_shape(receptor_waters, {n_rec, 4, 3})),
      "LK-Ball requires receptor_waters with shape [n_atoms, 4, 3]");
  std::array<Spec, 11> const in{{
      {K::Skip, NT(receptor_coords)},
      {K::I64, NT(receptor_atom_types)},
      {K::Real, NT(receptor_charges)},
      {K::Real, NT(receptor_waters)},
      {K::I64, NT(probe_atom_types)},
      {K::Real, NT(ljlk_type_params)},
      {K::I64, NT(cell_offsets)},
      {K::I64, NT(cell_indices)},
      {K::Real, NT(cell_origin)},
      {K::I64, NT(cell_dims)},
      {K::Real, NT(origin)},
  }};
  for (auto const& [k, x] : in) {
    if (k == K::Skip) continue;
    auto const st = k == K::Real ? dt : ScalarType::Long;
    char const* msg =
        k == K::Real
            ? " must be contiguous on the receptor device with matching dtype"
            : " must be contiguous int64 on the receptor device";
    chk(x.raw().device() == dev && x.raw().scalar_type() == st
            && x.raw().is_contiguous(),
        x.name,
        msg);
  }
  chk(has_shape(receptor_atom_types, {n_rec})
          && has_shape(receptor_charges, {n_rec}),
      "receptor_atom_types and receptor_charges must have shape [n_atoms]");
  chk(ljlk_type_params.dim() == 2 && ljlk_type_params.size(0) > 0,
      "ljlk_type_params must be a non-empty 2D table");
  chk(cell_offsets.dim() == 1 && cell_offsets.size(0) >= 2
          && cell_indices.dim() == 1,
      "cell_offsets (len >= 2) and cell_indices must be 1D");
  chk(has_shape(cell_origin, {3}) && has_shape(cell_dims, {3})
          && has_shape(origin, {3}),
      "cell_origin, cell_dims, and origin must have shape [3]");
  auto host_tbl = [&](Tensor const& t) {
    return t.device().is_cpu() && t.is_contiguous() && t.scalar_type() == dt
           && t.dim() == 2 && t.size(0) == 1;
  };
  chk(host_tbl(ljlk_global_params) && host_tbl(elec_global_params),
      "global parameter tensors must be contiguous CPU [1, *] tensors matching "
      "receptor dtype");
  auto const* w = host_values<double>(lk_ball_weights, 4, "lk_ball_weights");

  auto opts = rc.options();
  auto mk = [&](tmol::native::IntList s) {
    return tmol::native::empty(s, opts);
  };
  int64_t const lp = build_lk_ball ? n_probes : 0,
                lv = build_lk_ball ? n_vox : 0;
  Tensor atr = mk({n_probes, n_vox}), rep = mk({n_probes, n_vox}),
         sol = mk({n_probes, n_vox}), elec_grid = mk({n_vox}),
         lk_ball = mk({lp, lv}), lk_water = mk({lp, lv}),
         lk_bridge = mk({lp, lv});

  TMOL_DISPATCH_FLOATING_DEVICE(
      opts, "build_grid", ([&] {
        using Real = scalar_t;
        auto host_row = [](auto tag, NamedTensor x) {
          TView<decltype(tag), 1, tmol::Device::CPU> v = x;
          chk(v.size(0) == 1, "expected one row of global parameters");
          return v[0];
        };
        slice_apply<0, 6>(in, [&](auto const&... rec) {
          slice_apply<6, 5>(in, [&](auto const&... box) {
            GridBuildDispatch<
                common::DeviceOperations,
                device_t,
                Real,
                int64_t>::
                build(
                    interpolation_context,
                    rec.arg...,
                    host_row(LJGlobalParams<Real>{}, NT(ljlk_global_params)),
                    host_row(ElecGlobalParams<Real>{}, NT(elec_global_params)),
                    GridBuildLKWeights<Real>{
                        Real(w[0]), Real(w[1]), Real(w[2]), Real(w[3])},
                    box.arg...,
                    nx,
                    ny,
                    nz,
                    Real(voxel_spacing),
                    build_lk_ball,
                    NT(atr),
                    NT(rep),
                    NT(sol),
                    NT(lk_ball),
                    NT(lk_water),
                    NT(lk_bridge),
                    NT(elec_grid));
          });
        });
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
  auto const& c = coefficients;
  auto const& idx = indices;
  auto const& gi = grid_indices;
  std::array<Tensor, 1> const sc{std::move(scales)...};
  bool const scaled = sizeof...(Scales) != 0 || is_low_prec(c.scalar_type());
  auto const& input = scaled ? idx : c;
  ScopedCUDAGuard cuda_guard(input);
  chk(c.dim() == 4, "coefficients must have shape [n_grids, nx, ny, nz]");
  chk(idx.dim() == 2 && idx.size(1) == 3,
      "indices must have shape [n_points, 3]");
  chk(has_shape(gi, {idx.size(0)}), "grid_indices must have shape [n_points]");
  chk(c.is_contiguous() && idx.is_contiguous() && gi.is_contiguous(),
      "interpolation inputs must be contiguous");
  chk(scaled ? idx.scalar_type() == ScalarType::Float
             : c.scalar_type() == idx.scalar_type(),
      scaled
          ? "scaled/low-precision grid interpolation requires float32 indices"
          : "coefficients and indices must have the same dtype");
  chk(gi.scalar_type() == ScalarType::Long, "grid_indices must be int64");
  chk(c.device() == idx.device() && c.device() == gi.device(),
      "interpolation inputs must be on the same device");
  chk(c.size(0) > 0, "coefficient dimensions must be positive");
  check_grid_plane(c);
  chk(idx.size(0) <= kMaxInt, "too many interpolation points");
  chk(std::isfinite(out_of_bounds_penalty) && out_of_bounds_penalty >= 0.0,
      "out_of_bounds_penalty must be finite and nonnegative");

  using namespace tmol::torch_bridge;
  const auto n = idx.size(0);
  auto opts = idx.options();
  Interpolation outputs{
      tmol::native::empty({n}, opts),
      tmol::native::empty({n, 3}, opts),
      tmol::native::empty({n}, opts),
      tmol::native::empty({n, 3}, opts)};
  TensorRef args[] = {to_ref(idx), to_ref(gi), grid_ref(c), {}};
  if constexpr (sizeof...(Scales)) {
    chk(sc[0].device() == c.device(), "grid scale tensor device mismatch");
    args[3] = to_ref(sc[0]);
  }
  auto refs = std::apply(
      [](auto const&... t) { return std::array{to_ref(t)...}; }, outputs);
  tmol::kernels::StageCtx stage{
      {args, 3 + sizeof...(Scales)},
      {refs.data(), refs.size()},
      int64_t(tmol::kernels::GridOp::Interpolate),
      int64_t(grid_storage(c))};
  dispatch_cpu_cuda(input, "grid interpolation", [&](auto tag) {
    run_grid<decltype(tag)::value>(input, stage, 1.0, out_of_bounds_penalty);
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
  std::array<Spec, 18> const args{{
      {K::Skip, NT(ligand_coords)},
      {K::I64, NT(ligand_donor_atoms)},
      {K::I64, NT(ligand_donor_types)},
      {K::I64, NT(ligand_acceptor_atoms)},
      {K::I64, NT(ligand_acceptor_types)},
      {K::Real, NT(receptor_donors)},
      {K::I64, NT(receptor_donor_types)},
      {K::Real, NT(receptor_acceptors)},
      {K::I64, NT(receptor_acceptor_types)},
      {K::Real, NT(cell_origin)},
      {K::I64, NT(cell_dims)},
      {K::I64, NT(receptor_donor_cell_offsets)},
      {K::I64, NT(receptor_donor_cell_indices)},
      {K::I64, NT(receptor_acceptor_cell_offsets)},
      {K::I64, NT(receptor_acceptor_cell_indices)},
      {K::Real, NT(pair_params)},
      {K::F64, NT(pair_polynomials)},
      {K::Real, NT(global_params)},
  }};
  in.check(args);
  auto lig = [](Tensor const& a, Tensor const& t, int w) {
    return a.dim() == 3 && a.size(2) == w
           && has_shape(t, {a.size(0), a.size(1)});
  };
  auto rec = [](Tensor const& s, Tensor const& t, int w) {
    return s.dim() == 3 && s.size(1) == w && s.size(2) == 3
           && has_shape(t, {s.size(0)});
  };
  chk(lig(ligand_donor_atoms, ligand_donor_types, 2),
      "ligand donor arrays have inconsistent shapes");
  chk(lig(ligand_acceptor_atoms, ligand_acceptor_types, 3),
      "ligand acceptor arrays have inconsistent shapes");
  chk(ligand_acceptor_types.size(0) == ligand_donor_types.size(0),
      "ligand site tables need one row per pool pose, dividing the batch");
  check_table_rows(
      ligand_coords.size(0), ligand_donor_types.size(0), "ligand site tables");
  chk(rec(receptor_donors, receptor_donor_types, 2),
      "receptor donor arrays have inconsistent shapes");
  chk(rec(receptor_acceptors, receptor_acceptor_types, 3),
      "receptor acceptor arrays have inconsistent shapes");
  LiveInputs::check_cell_box(cell_origin, cell_dims);
  chk(pair_params.dim() == 3 && pair_params.size(2) == 3
          && has_shape(
              pair_polynomials, {pair_params.size(0), pair_params.size(1), 48}),
      "hbond pair parameter tables have inconsistent shapes");
  chk(has_shape(global_params, {1, 6}), "global_params must have shape [1, 6]");
  int64_t const n_d = ligand_donor_atoms.size(1),
                n_acc = ligand_acceptor_atoms.size(1);
  chk(n_d <= kMaxInt && n_acc <= kMaxInt - n_d
          && fits_grid_work(ligand_coords, 0, n_d + n_acc, 1),
      "live hbond dimensions exceed kernel integer range");
  LiveInputs::check_cell_offsets(
      receptor_donor_cell_offsets, receptor_acceptor_cell_offsets);
  chk(has_shape(receptor_donor_cell_indices, {receptor_donors.size(0)})
          && has_shape(
              receptor_acceptor_cell_indices, {receptor_acceptors.size(0)}),
      "cell index arrays must contain every receptor site once");
  return dispatch_live<WithGrad, LiveHBondDispatch>(
      WithGrad ? "live_hbond" : "live_hbond_energy", args);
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
  std::array<Spec, 19> const args{{
      {K::Skip, NT(ligand_coords)},
      {K::Real, NT(ligand_atom_params)},
      {K::I64, NT(ligand_heavy_atoms)},
      {K::I64, NT(ligand_polar_atoms)},
      {K::I64, NT(ligand_atom_to_polar)},
      {K::I64, NT(ligand_water_kinds)},
      {K::I64, NT(ligand_water_atoms)},
      {K::Real, NT(ligand_water_params)},
      {K::I64, NT(ligand_water_is_ring)},
      {K::Real, NT(receptor_coords)},
      {K::Real, NT(receptor_params)},
      {K::Real, NT(receptor_waters)},
      {K::Real, NT(cell_origin)},
      {K::I64, NT(cell_dims)},
      {K::I64, NT(receptor_cell_offsets)},
      {K::I64, NT(receptor_cell_indices)},
      {K::I64, NT(receptor_polar_cell_offsets)},
      {K::I64, NT(receptor_polar_cell_indices)},
      {K::Real, NT(global_params)},
  }};
  in.check(args);
  int64_t const n_a = ligand_coords.size(1), n_t = ligand_atom_params.size(0),
                n_r = receptor_coords.size(0);
  int64_t const n_p =
      ligand_polar_atoms.dim() == 2 ? ligand_polar_atoms.size(1) : -1;
  chk(has_shape(ligand_atom_params, {n_t, n_a, 5}),
      "ligand_atom_params must have shape [table pose, n_atoms, 5]");
  check_table_rows(ligand_coords.size(0), n_t, "ligand LK-ball tables");
  chk(ligand_heavy_atoms.dim() == 2 && ligand_polar_atoms.dim() == 2
          && ligand_heavy_atoms.size(0) == n_t
          && ligand_polar_atoms.size(0) == n_t
          && has_shape(ligand_atom_to_polar, {n_t, n_a}),
      "ligand atom index arrays have inconsistent shapes");
  chk(water_shapes(&args[5], n_t, n_p),
      "ligand water arrays have inconsistent shapes");
  chk(has_shape(receptor_coords, {n_r, 3}) && n_r > 0
          && has_shape(receptor_params, {n_r, 5})
          && has_shape(receptor_waters, {n_r, 4, 3}),
      "receptor LK-ball arrays have inconsistent shapes");
  LiveInputs::check_cell_box(cell_origin, cell_dims);
  LiveInputs::check_cell_offsets(
      receptor_cell_offsets, receptor_polar_cell_offsets);
  chk(has_shape(receptor_cell_indices, {n_r})
          && receptor_polar_cell_indices.dim() == 1,
      "receptor cell index arrays have inconsistent shapes");
  chk(has_shape(global_params, {1, 5}), "global_params must have shape [1, 5]");
  int64_t const n_h = ligand_heavy_atoms.size(1),
                n_slabs = use_cell_list ? 9 : 1;
  chk(n_t <= kMaxInt
          && fits_grid_work(
              ligand_coords, n_a, n_p, std::max<int64_t>(4, n_slabs))
          && fits_grid_work(ligand_coords, n_a, n_h, n_slabs),
      "live LK-ball dimensions exceed kernel integer range");
  return dispatch_live<WithGrad, LiveLKBallDispatch>(
      WithGrad ? "live_lk_ball" : "live_lk_ball_energy", args, use_cell_list);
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
  std::array<Tensor, 5> const sc{std::move(scales)...};
  bool const scaled = sizeof...(Scales) != 0 || is_low_prec(atr.scalar_type());
  ScopedCUDAGuard cuda_guard(coords);
  std::array<NamedTensor, 11> const in{
      NT(coords),
      NT(grid_atoms),
      NT(atom_types),
      NT(charges),
      NT(atr),
      NT(rep),
      NT(sol),
      NT(elec),
      NT(lk_ball),
      NT(origin),
      NT(weights)};
  auto const grids = {&atr, &rep, &sol, &elec, &lk_ball};
  check_grid_layout(coords, grids);
  chk(grid_atoms.dim() == 1 && grid_atoms.is_contiguous(),
      "grid_atoms must be a contiguous 1D tensor");
  chk(atom_types.is_contiguous() && charges.is_contiguous(),
      "atom_types and charges must be contiguous");
  chk(has_shape(origin, {3}) && origin.is_contiguous(),
      "origin must be a contiguous [3] tensor");
  chk(weights.dim() == 1 && weights.size(0) >= 4 && weights.is_contiguous(),
      "weights must be a contiguous 1D tensor of at least 4 elements");
  int64_t const n_types = atr.size(0);
  chk(n_types > 0 && rep.size(0) == n_types && sol.size(0) == n_types
          && elec.size(0) == 1
          && (lk_ball.size(0) == 0 || lk_ball.size(0) == n_types),
      "atom coefficient grids have incompatible channel counts");
  check_all(coords.device(), "atom grid input device mismatch", nullptr, in);
  check_scaled_inputs(coords, grids, sc.data(), sc.size(), scaled, true);
  chk(atom_types.dim() == 2 && atom_types.size(1) == grid_atoms.size(0)
          && charges.sizes() == atom_types.sizes(),
      "atom_types and charges must have shape [table pose, grid atom]");
  check_table_rows(coords.size(0), atom_types.size(0), "grid atom tables");
  chk(fits_grid_work(coords, n_types, grid_atoms.size(0), 1),
      "grid_score_atoms dimensions exceed kernel integer range");

#ifdef WITH_MPS
  if (coords.device().type() == tmol::native::kMPS) {
    chk(!scaled && coords.scalar_type() == ScalarType::Float,
        "Metal grids require float32 coefficients and coordinates");
    using Dispatch = GridScoreDispatch<
        common::DeviceOperations,
        Device::MPS,
        float,
        int64_t,
        float,
        false,
        WithGrad>;
    typename Dispatch::CtxT ctx{};
    ctx.coords = NT(coords);
    ctx.grid_atoms = NT(grid_atoms);
    ctx.atom_types = NT(atom_types);
    ctx.charges = NT(charges);
    ctx.atr = NT(atr);
    ctx.rep = NT(rep);
    ctx.sol = NT(sol);
    ctx.elec = NT(elec);
    ctx.lk_ball = NT(lk_ball);
    ctx.origin = NT(origin);
    ctx.weights = NT(weights);
    ctx.voxel_spacing = float(voxel_spacing);
    ctx.out_of_bounds_penalty = float(out_of_bounds_penalty);
    return score_result<WithGrad>(Dispatch::atoms(interpolation_context, ctx));
  }
#endif

  using namespace tmol::torch_bridge;
  auto energy = tmol::native::empty(
      {coords.size(0), grid_atoms.size(0)}, coords.options());
  Tensor grad;
  TensorRef outputs[2] = {to_ref(energy), {}};
  if constexpr (WithGrad) {
    grad = tmol::native::empty(coords.sizes(), coords.options());
    outputs[1] = to_ref(grad);
  }
  TensorRef args[11 + sizeof...(Scales)] = {
      to_ref(coords),
      to_ref(grid_atoms),
      to_ref(atom_types),
      to_ref(charges),
      grid_ref(atr),
      grid_ref(rep),
      grid_ref(sol),
      grid_ref(elec),
      grid_ref(lk_ball),
      to_ref(origin),
      to_ref(weights)};
  for (size_t i = 0; i < sizeof...(Scales); ++i) args[11 + i] = to_ref(sc[i]);
  tmol::kernels::StageCtx stage{
      {args, std::size(args)},
      {outputs, WithGrad ? 2u : 1u},
      int64_t(tmol::kernels::GridOp::Atoms),
      int64_t(grid_storage(atr))};
  dispatch_cpu_cuda(coords, "grid scoring", [&](auto tag) {
    run_grid<decltype(tag)::value>(
        coords, stage, voxel_spacing, out_of_bounds_penalty);
  });
  if constexpr (WithGrad)
    return {energy, grad};
  else
    return energy;
}

namespace {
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
    std::array<Tensor, 2> const sc{std::move(scales)...};
    ScopedCUDAGuard cuda_guard(coords);
    auto const dev = coords.device();
    auto const dt = coords.scalar_type();
    std::array<NamedTensor, 11> const in{
        NT(coords),
        NT(polar_atoms),
        NT(water_kinds),
        NT(water_atoms),
        NT(water_params),
        NT(water_is_ring),
        NT(polar_types),
        NT(water_grid),
        NT(bridge_grid),
        NT(origin),
        NT(energy)};
    auto check_inputs = [&](char const* dmsg, char const* cmsg) {
      check_all(dev, dmsg, cmsg, in);
      if (cmsg ? gradient.defined() : WithGrad)
        chk(gradient.device() == dev,
            cmsg ? "water grid gradient device mismatch" : dmsg);
    };
    if (packed.defined()) {
      chk(coords.is_cuda() && dt == ScalarType::Float
              && packed.scalar_type() == dt && bridge_enabled,
          "packed water grids require active float32 CUDA bridge coefficients");
      chk(packed.device() == dev, "packed water input device mismatch");
      check_inputs("packed water input device mismatch", nullptr);
      chk(packed.dim() == 5 && packed.size(4) == 2 && packed.is_contiguous()
              && (reinterpret_cast<uintptr_t>(packed.data_ptr()) & 7) == 0,
          "expected an aligned contiguous [types, nx, ny, nz, 2] water grid");
      chk(water_grid.dim() == 4 && bridge_grid.sizes() == water_grid.sizes()
              && water_grid.scalar_type() == dt
              && bridge_grid.scalar_type() == dt,
          "water and bridge grids must be matching 4D float32 grids");
      auto const ws = water_grid.sizes();
      chk(std::equal(ws.begin(), ws.end(), packed.sizes().begin()),
          "packed water dimensions must match");
    }
    bool const scaled =
        sizeof...(Scales) != 0 || is_low_prec(water_grid.scalar_type());
    auto const w_grids = {&water_grid, &bridge_grid};
    check_grid_layout(coords, w_grids, &origin);
    chk(has_shape(energy, {coords.size(0)}) && energy.is_contiguous()
            && energy.scalar_type() == dt,
        "energy must be a contiguous [n_poses] tensor matching coords dtype");
    if (gradient.defined())
      chk(gradient.sizes() == coords.sizes() && gradient.is_contiguous()
              && gradient.scalar_type() == dt,
          "gradient must be a contiguous tensor matching coords shape and "
          "dtype");
    int64_t const n_ch = water_grid.size(0);
    chk(n_ch > 0 && (!bridge_enabled || bridge_grid.size(0) == n_ch),
        "water and bridge coefficient grids have incompatible channel counts");
    check_inputs(
        "water grid input device mismatch",
        "water grid inputs must be contiguous");
    check_scaled_inputs(coords, w_grids, sc.data(), sc.size(), scaled, false);
    int64_t const n_t = water_kinds.size(0),
                  n_p = polar_atoms.dim() == 2 ? polar_atoms.size(1) : -1;
    chk(polar_atoms.dim() == 2 && polar_types.dim() == 2
            && water_kinds.dim() == 3 && water_atoms.dim() == 4
            && water_params.dim() == 4 && water_is_ring.dim() == 3,
        "grid LK-ball water tables must carry a leading table-pose axis");
    chk(has_shape(polar_atoms, {n_t, n_p})
            && polar_types.sizes() == polar_atoms.sizes()
            && water_shapes(&in[2], n_t, n_p),
        "grid LK-ball water tables have inconsistent shapes");
    check_table_rows(coords.size(0), n_t, "grid LK-ball tables");
    chk(fits_grid_work(coords, n_ch, n_p, 4),
        "grid_score_waters dimensions exceed kernel integer range");
    constexpr auto name =
        WithGrad ? "grid_score_waters" : "grid_score_waters_energy";
    dispatch_grid(coords, water_grid, scaled, name, [&](auto v) {
      using Views = decltype(v);
      using Real = typename Views::Scalar;
      TView<GridVec<Real, 3>, 2, Views::device> grad{};
      if constexpr (WithGrad) grad = v(NT(gradient));
      float const* pk =
          !scaled && packed.defined() ? packed.data_ptr<float>() : nullptr;
      slice_apply<0, 7>(in, [&](auto const&... h) {
        Views::template Score<WithGrad>::waters(
            interpolation_context,
            v(h)...,
            v.grid(in[7]),
            v.grid(in[8]),
            v(in[9]),
            Real(voxel_spacing),
            Real(water_distance),
            Real(fade),
            bridge_enabled,
            v(in[10]),
            grad,
            pk,
            v.scale(sc[0], water_grid),
            v.scale(sc[1], bridge_grid));
      });
    });
    return energy;
  }
};
}  // namespace

TMOL_LIBRARY(tmol_gridscore, m) {
  using T = Tensor;
  using W0 = WaterOp<>;
  using WS = WaterOp<T, T>;
  m.def(
      "bspline_prefilter_3d_inplace(Tensor(a!) coefficients) -> Tensor(a!)",
      TMOL_FN(&bspline_prefilter_3d_inplace));
#define W_IN                                                        \
  "Tensor coords, Tensor polar_atoms, Tensor water_kinds, "         \
  "Tensor water_atoms, Tensor water_params, Tensor water_is_ring, " \
  "Tensor polar_types, Tensor water_grid, Tensor bridge_grid, "
#define W_OPT                                                  \
  "Tensor origin, float voxel_spacing, float water_distance, " \
  "float fade, bool bridge_enabled, Tensor(a!) energy"
#define W_SC "Tensor water_scale, Tensor bridge_scale, "
#define W_GR ", Tensor(b!) gradient"
#define W_DEF(N, S, OP, ...) \
  m.def(#N "(" W_IN S ") -> Tensor(a!)", TMOL_FN(&OP::score<__VA_ARGS__>))
#define G_DEF(N, F) m.def(#N, TMOL_FN(F))
  W_DEF(grid_score_waters_packed, W_OPT W_GR ", Tensor packed", W0, true, T, T);
  W_DEF(grid_score_waters_energy_packed, W_OPT ", Tensor packed", W0, false, T);
  G_DEF(build_grid, &build_grid);
  G_DEF(interpolate_with_derivatives, &interpolate_with_derivatives<>);
  G_DEF(interpolate_with_derivatives_scaled, &interpolate_with_derivatives<T>);
  G_DEF(live_hbond, &live_hbond<true>);
  G_DEF(live_hbond_energy, &live_hbond<false>);
  G_DEF(live_lk_ball, &live_lk_ball<true>);
  G_DEF(live_lk_ball_energy, &live_lk_ball<false>);
  G_DEF(grid_score_atoms, &grid_score_atoms<true>);
  G_DEF(grid_score_atoms_scaled, (&grid_score_atoms<true, T, T, T, T, T>));
  G_DEF(grid_score_atoms_energy, &grid_score_atoms<false>);
  G_DEF(
      grid_score_atoms_energy_scaled,
      (&grid_score_atoms<false, T, T, T, T, T>));
  W_DEF(grid_score_waters, W_OPT W_GR, W0, true, T);
  W_DEF(grid_score_waters_scaled, W_SC W_OPT W_GR, WS, true, T);
  W_DEF(grid_score_waters_energy, W_OPT, W0, false);
  W_DEF(grid_score_waters_energy_scaled, W_SC W_OPT, WS, false);
#undef G_DEF
#undef W_DEF
#undef W_GR
#undef W_SC
#undef W_OPT
#undef W_IN
#undef NT
}

}  // namespace tmol::score::gridscore::potentials
