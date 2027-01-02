// Prepared receptor grids. Only coefficient storage may be reduced precision.
// Grid order, shape checks and launches are shared by all adapters.
#pragma once

#include <tmol/kernels/registry.hh>
#include <tmol/kernels/dlpack.hh>
#include <tmol/kernels/grid_build.hh>
#include <tmol/score/gridscore/potentials/bspline_prefilter.impl.hh>
#include <tmol/score/gridscore/potentials/grid_interp_pose_score.hh>
#include <tmol/score/gridscore/potentials/grid_score_ctx.hh>
#include <tmol/score/gridscore/potentials/grid_score_kernels.hh>

namespace tmol::kernels {

namespace grids = score::gridscore::potentials;

enum class GridOp : int64_t {
  Interpolate,
  Atoms,
  Prefilter,
  Build,
  AcceleratedAtoms
};
enum class GridStorage : int64_t { Real, Half, BF16, E4M3 };

#ifdef TMOL_METAL_OFFLOAD
template <typename Int>
using MetalGrid = grids::GridScoreAtomsCtxT<
    TViewBinder<Device::CPU>::template View,
    float,
    Int,
    float,
    true>;
template <typename Int>
bool score_metal_grid(MetalGrid<Int>& ctx, bool gradient);
#endif

// The private tensor ABI transports compact coefficients as bytes. The two
// 16-bit formats have an extra final byte pair, never a new compute dtype.
TMOL_KERNEL_ELEM(grids::GridHalf, uint8_t, 2);
TMOL_KERNEL_ELEM(grids::GridBFloat16, uint8_t, 2);
TMOL_KERNEL_ELEM(grids::GridFP8E4M3, uint8_t, 1);

template <Device D, typename Real, typename Storage>
struct GridInputs {
  Views<D> in;
  int64_t nx, ny, nz;
  GridInputs(Views<D> input, size_t first)
      : in(input),
        nx(in[first].shape[1]),
        ny(in[first].shape[2]),
        nz(in[first].shape[3]) {
    check(
        nx > 0 && ny > 0 && nz > 0 && nx <= INT32_MAX / ny / nz,
        "grid channel must have a positive, int32 voxel count");
  }
  TView<Storage, 4, D> coefficients(size_t i, int64_t channels) const {
    check(
        in[i].shape[0] >= 0 && in[i].shape[0] <= INT32_MAX,
        "invalid coefficient channel count");
    check(uintptr_t(in[i].data) % alignof(Storage) == 0, "unaligned grid");
    return in(i, {channels, nx, ny, nz});
  }
  TView<Real, 1, D> scale(size_t i, int64_t channels) const {
    if (i >= in.size()) return {};
    return in(i, {in[i].shape[0] == 0 ? 0 : channels});
  }
};

template <
    template <Device> class Ops,
    Device D,
    class Real,
    class Int,
    class Storage>
void interpolate_grid(const StageCtx& s, Real penalty) {
  check(
      (s.a.size() == 3 || s.a.size() == 4) && s.out.size() == 4,
      "expected indices, channels, coefficients and optional scale");
  Views<D> in{s.a}, out{s.out};
  GridInputs<D, Real, Storage> grids_in(in, 2);
  auto coeff = grids_in.coefficients(2, -1);
  check(coeff.size(0) > 0, "no interpolation grids");
  auto points = in.template v<Vec<Real, 3>, 1>(0, {-1});
  auto n = points.size(0);
  ContextManager mgr;
  grids::interpolate_grid_points<Ops, D, Real, Int, Storage>(
      mgr,
      coeff,
      points,
      in(1, {n}),
      penalty,
      grids_in.scale(3, coeff.size(0)),
      out(0, {n}),
      out(1, {n, 3}),
      out(2, {n}),
      out(3, {n, 3}));
}

template <
    template <Device> class Ops,
    Device D,
    class Real,
    class Int,
    class Storage,
    bool Gradient>
void score_grid_atoms(const StageCtx& s, Real spacing, Real penalty) {
  check(
      s.a.size() == 11 || (s.a.size() == 16 && std::is_same_v<Real, float>),
      "expected 11 grid inputs and optional scales");
  Views<D> in{s.a}, out{s.out};
  GridInputs<D, Real, Storage> grids_in(in, 4);
  using Ctx = grids::GridScoreAtomsCtxT<
      TViewBinder<D>::template View,
      Real,
      Int,
      Storage,
      std::is_same_v<Real, float>>;
  Ctx ctx{};
  ctx.coords = in(0, {-1, -1});
  ctx.grid_atoms = in(1, {-1});
  int const poses = ctx.coords.size(0), slots = ctx.grid_atoms.size(0);
  ctx.n_items =
      score::common::checked_dispatch_product(poses, slots, "grid atoms");
  ctx.n_grid_atoms = slots;
  ctx.atom_types = in(2, {-1, slots});
  auto rows = ctx.atom_types.size(0);
  check(
      rows && poses % rows == 0, "grid atom table rows must divide the batch");
  ctx.charges = in(3, {rows, slots});
  ctx.atr = grids_in.coefficients(4, -1);
  int const types = ctx.n_types = ctx.atr.size(0);
  check(types > 0, "no atom type grids");
  ctx.rep = grids_in.coefficients(5, types);
  ctx.sol = grids_in.coefficients(6, types);
  ctx.elec = grids_in.coefficients(7, 1);
  ctx.with_lk_ball = in[8].shape[0] != 0;
  ctx.lk_ball = grids_in.coefficients(8, ctx.with_lk_ball ? types : 0);
  ctx.origin = in(9, {3});
  ctx.weights = in(10, {-1});
  check(ctx.weights.size(0) >= 4, "expected four grid weights");
  ctx.voxel_spacing = spacing;
  ctx.out_of_bounds_penalty = penalty;
  if constexpr (Ctx::has_scales)
    ctx.scales = {
        grids_in.scale(11, types),
        grids_in.scale(12, types),
        grids_in.scale(13, types),
        grids_in.scale(14, 1),
        grids_in.scale(15, ctx.lk_ball.size(0))};
  ctx.energy = out(0, {poses, slots});
  ContextManager mgr;
  if constexpr (Gradient) {
    ctx.gradient = out(1, {poses, ctx.coords.size(1)});
  }
#ifdef TMOL_METAL_OFFLOAD
  if constexpr (
      D == Device::CPU
      && std::is_same_v<Real, float> && std::is_same_v<Storage, float>) {
    if (s.op == int64_t(GridOp::AcceleratedAtoms) && s.a.size() == 11
        && ctx.n_items > 0 && ctx.coords.size(1) > 0
        && score_metal_grid(ctx, Gradient))
      return;
  }
#endif
  if constexpr (Gradient)
    zero_values<Ops, D>(mgr, static_cast<Real*>(out[1].data), out[1].numel());
  LAUNCH_BOX_128;
  Ops<D>::template forall_grouped<launch_t>(
      mgr, poses, slots, [ctx, poses] TMOL_DEVICE_FUNC(int work) {
        if constexpr (D == Device::CUDA)
          grids::grid_score_atom_body_at<D, Real, Int, Ctx, Gradient>(
              ctx, work % poses, work / poses);
        else
          grids::grid_score_atom_body<D, Real, Int, Ctx, Gradient>(ctx, work);
      });
}

template <template <Device> class Ops, Device D, class Real, class Int>
void execute_grid_typed(const StageCtx& s, Real spacing, Real penalty) {
  check(std::isfinite(penalty) && penalty >= 0, "invalid grid penalty");
  check(std::isfinite(spacing) && spacing > 0, "invalid voxel spacing");
  auto run = [&](auto storage) {
    using Storage = decltype(storage);
    if (s.op == int64_t(GridOp::Interpolate))
      return interpolate_grid<Ops, D, Real, Int, Storage>(s, penalty);
    check(
        (s.op == int64_t(GridOp::Atoms)
         || s.op == int64_t(GridOp::AcceleratedAtoms))
            && (s.out.size() == 1 || s.out.size() == 2),
        "invalid grid operation or outputs");
    if (s.out.size() == 2)
      return score_grid_atoms<Ops, D, Real, Int, Storage, true>(
          s, spacing, penalty);
    score_grid_atoms<Ops, D, Real, Int, Storage, false>(s, spacing, penalty);
  };
  if (s.extent == int64_t(GridStorage::Real)) return run(Real{});
  if constexpr (std::is_same_v<Real, float>) {
    if (s.extent == int64_t(GridStorage::Half)) return run(grids::GridHalf{});
    if (s.extent == int64_t(GridStorage::BF16))
      return run(grids::GridBFloat16{});
    if (s.extent == int64_t(GridStorage::E4M3))
      return run(grids::GridFP8E4M3{});
  }
  throw std::invalid_argument("invalid grid storage for compute dtype");
}

template <template <Device> class Ops, Device D>
void execute_grid(const StageCtx& s, double spacing, double penalty) {
  if (s.op == int64_t(GridOp::Build)) {
    if constexpr (D == Device::CPU) {
      check(s.a.size() && s.a.ptr, "missing receptor");
      return dispatch_real(require_real(s.a[0]), [&](auto real) {
        build_receptor_grid<Ops, D, decltype(real), OwnedPack>(s, spacing);
      });
    } else {
      throw std::invalid_argument(
          "receptor grid preparation requires host parameters");
    }
  }
  if (s.op == int64_t(GridOp::Prefilter)) {
    check(
        s.a.size() == 1 && s.out.size() == 1 && s.a.ptr && s.out.ptr
            && s.a[0].data == s.out[0].data,
        "grid prefilter requires an aliased input and output");
    auto data = Views<D>{s.a}.template v<double, 4>(0);
    require_shape(
        s.out[0],
        DType::F64,
        {data.size(0), data.size(1), data.size(2), data.size(3)});
    check(
        data.size(1) > 0 && data.size(2) > 0 && data.size(3) > 0
            && s.a[0].numel() <= INT64_MAX / sizeof(double),
        "invalid spline dimensions");
    ContextManager mgr;
    return grids::BSplinePrefilterDispatch<Ops, D>::prefilter_3d_inplace(
        mgr, data);
  }
  check(s.a.size() >= 2 && s.a.ptr && s.out.ptr, "missing grid buffers");
  dispatch_real(require_real(s.a[0]), [&](auto real) {
    using Real = decltype(real);
    if (s.a[1].dtype == DType::I32)
      return execute_grid_typed<Ops, D, Real, int32_t>(s, spacing, penalty);
    execute_grid_typed<Ops, D, Real, int64_t>(s, spacing, penalty);
  });
}
}  // namespace tmol::kernels
